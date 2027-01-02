//! Zero-spill CUDA C++ lowering for canonical **`T16` Lookup-Free INT8 Trellis** (`0 B` LUT,
//! `S=10` 1,024-state tail-biting bitshift trellis, `MUL=0x9597`, exact hardware `__vavgu4 ^ 0x80`
//! -> signed `int8` for `__dp4a`) quantization and MoE CSR decode kernels across all 5 half-bit
//! bitrates `K in {3, 4, 5, 6, 7}` (`1.5625 / 2.0625 / 2.5625 / 3.0625 / 3.5625 bpw` ->
//! `48 / 64 / 80 / 96 / 112 B` codes + `2 B f16` RMS-normalized scale per 256-weight chunk).
//!
//! All 15 emitted CUDA kernels (`5` LDLQ encoders + `10` MoE CSR kernels) are verified `0B` stack
//! frame, `0B` register spills, static SMEM `< 48 KB`, and `0` `laminar audit` violations on both
//! `sm_120a` (RTX 5090) and `sm_89` (RTX 4090):
//! - `emit_t16_decode_helpers_cuda`: `0 B` LUT `t16_s10_decode4_i8` (4-`PRMT` + `__vavgu4` + XOR
//!   `0x80808080u`), zero-`__brev` LSB-first `t16_s10_extract_pair`, and on-the-fly per-256-chunk
//!   symmetric `int8` activation quantization (`__dp4a` accelerated, exact `bf16` activation ABI).
//! - `emit_t16_ldlq_chunk_cuda`: 256-thread (1 row/CTA, 4 states/thread) double-buffered
//!   radix-factored (`2^{k_t}x`) 1,024-state Viterbi-LDLQ chunk encoder (`~27.7 KB` static SMEM,
//!   1 barrier/step, 32-step Seam-Stitch exact circular tail-biting, `L_diag^2`-weighted Viterbi,
//!   exact `L_256`-weighted closed-form optimal `f16` scale, and cross-chunk `r_cross @ L_inv`).
//! - `emit_t16_moe_gate_up_swiglu_csr_cuda`: CSR multi-token (`T_TILE=6`) weight-reuse Gate+Up +
//!   clamped SwiGLU (`bc==1` hoisted `s_xi8` + pipelined `uint4` prefetch + `__dp4a`).
//! - `emit_t16_moe_down_combine_csr_cuda`: 0-atomic deterministic CSR multi-token (`T_TILE=4`)
//!   W2+Combine (`bc==1` hoisted `s_xi8` + cross-expert pipelined `uint4` prefetch + `__dp4a`).

#[cfg(feature = "backend-cuda")]
use std::fmt::Write as _;

/// Canonical `T16` trellis state width in bits (`2^10 = 1,024` states).
pub const T16_STATE_BITS: u32 = 10;

/// Extended `T16` (`S=12`) trellis state width in bits (`2^12 = 4,096` states).
pub const T16_S12_STATE_BITS: u32 = 12;

/// Bit-31 flag packed into `group_shift` (MoE CSR / verify / prefill), `k_bits` (`gain_stats`),
/// or `chunk_idx` (`ldlq_chunk`) to select 1-byte `UE4M4` chunk scales instead of `F16` (`2 B`).
///
/// Encoding: `b == 0 -> 0.0`, else IEEE-754 binary16 bit pattern `((b as u16) << 6) + 0x1000`
/// (16 steps/octave across `[0.000519, 31.0]`, `-1.98 GiB` on DeepSeek-V4.1, `-0.003 dB` at K=3).
pub const T16_SCALE_UE4M4_FLAG: u32 = 0x8000_0000;

/// Bit-30 flag packed into `group_shift` / `k_bits` / `chunk_idx` to select the 256-entry
/// `INT8` Gaussian inverse-CDF codebook (`T16_GAUSS_LUT_256_I8`) with `S=10` (1,024 states).
pub const T16_GAUSS_S10_FLAG: u32 = 0x4000_0000;

/// Bit-29 flag packed into `group_shift` / `k_bits` to select the 256-entry `INT8` Gaussian
/// inverse-CDF codebook (`T16_GAUSS_LUT_256_I8`) with `S=12` (4,096 states).
pub const T16_GAUSS_S12_FLAG: u32 = 0x2000_0000;

/// Canonical 256-entry antisymmetric `INT8` Gaussian inverse-CDF codebook for `T16` Gaussian
/// trellis (`S=10` and `S=12`): `round(clamp(norm_icdf((i + 0.5) / 256.0) * 44.0, -127, 127))`.
/// Indexed by `((state * T16_MUL) >> 8) & 0xFF`.
/// Exact sum of squares: `493,964`, `rms = 43.92660782487079274`.
pub const T16_GAUSS_LUT_256_I8: [i8; 256] = [
    -127, -111, -103, -97, -93, -89, -86, -83, -81, -79, -77, -75, -73, -71, -70, -68, -67, -65,
    -64, -63, -62, -61, -60, -59, -57, -56, -56, -55, -54, -53, -52, -51, -50, -49, -49, -48, -47,
    -46, -46, -45, -44, -43, -43, -42, -41, -41, -40, -39, -39, -38, -37, -37, -36, -36, -35, -34,
    -34, -33, -33, -32, -32, -31, -30, -30, -29, -29, -28, -28, -27, -27, -26, -26, -25, -25, -24,
    -24, -23, -23, -22, -22, -21, -21, -20, -20, -19, -19, -18, -18, -17, -17, -17, -16, -16, -15,
    -15, -14, -14, -13, -13, -12, -12, -12, -11, -11, -10, -10, -9, -9, -8, -8, -8, -7, -7, -6, -6,
    -5, -5, -5, -4, -4, -3, -3, -2, -2, -2, -1, -1, 0, 0, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5, 5, 5, 6, 6,
    7, 7, 8, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 17,
    18, 18, 19, 19, 20, 20, 21, 21, 22, 22, 23, 23, 24, 24, 25, 25, 26, 26, 27, 27, 28, 28, 29, 29,
    30, 30, 31, 32, 32, 33, 33, 34, 34, 35, 36, 36, 37, 37, 38, 39, 39, 40, 41, 41, 42, 43, 43, 44,
    45, 46, 46, 47, 48, 49, 49, 50, 51, 52, 53, 54, 55, 56, 56, 57, 59, 60, 61, 62, 63, 64, 65, 67,
    68, 70, 71, 73, 75, 77, 79, 81, 83, 86, 89, 93, 97, 103, 111, 127,
];

/// Exact inverse RMS of [`T16_GAUSS_LUT_256_I8`] (`1 / sqrt(493964 / 256)`).
pub const T16_GAUSS_INV_RMS_F64: f64 = 0.022_765_245_246_955_09;

/// Single-precision canonical inverse RMS constant matching [`T16_GAUSS_INV_RMS_F64`].
pub const T16_GAUSS_INV_RMS_F32: f32 = 0.022_765_245;

/// Decodes a signed `int8` Gaussian trellis code value for an `s_bits`-wide (`10` or `12`) state.
#[inline]
#[must_use]
pub const fn t16_gauss_decode_i8(state: u32, s_bits: u32) -> i8 {
    let mask = (1u32 << s_bits) - 1;
    let idx = ((state & mask).wrapping_mul(T16_MUL) >> 8) & 0xFF;
    T16_GAUSS_LUT_256_I8[idx as usize]
}

/// Decodes a 1-byte `UE4M4` unsigned float scale to IEEE-754 binary16 bit pattern.
#[inline]
#[must_use]
pub const fn t16_ue4m4_to_f16_bits(b: u8) -> u16 {
    if b == 0 {
        0
    } else {
        ((b as u16) << 6) + 0x1000
    }
}

/// Decodes a 1-byte `UE4M4` unsigned float scale to `f32`.
#[inline]
#[must_use]
pub fn t16_ue4m4_to_f32(b: u8) -> f32 {
    if b == 0 {
        return 0.0;
    }
    let h = u32::from(t16_ue4m4_to_f16_bits(b));
    let exp = (h >> 10) & 0x1F;
    let mant = h & 0x3FF;
    let f_bits = ((exp + 112) << 23) | (mant << 13);
    f32::from_bits(f_bits)
}

/// Quantizes a non-negative `f32` scale to the nearest 1-byte `UE4M4` scale.
#[inline]
#[must_use]
pub fn t16_f32_to_ue4m4(x: f32) -> u8 {
    if !x.is_finite() || x <= 0.0 || x < (17.0 / 65_536.0) {
        return 0;
    }
    let c = x.clamp(17.0 / 32_768.0, 31.0);
    let bits = c.to_bits();
    let exp = ((bits >> 23) & 0xFF).cast_signed() - 127;
    let mant = bits & 0x7F_FFFF;
    // Round-to-nearest-even to f16 (normal range exp in [-11, 4]).
    let f16_exp = (exp + 15).cast_unsigned();
    let round_bit = 1u32 << 12;
    let lsb = (mant >> 13) & 1;
    let rounded = mant + round_bit - 1 + lsb;
    let h = ((f16_exp << 10) + (rounded >> 13)).cast_signed();
    let diff = h - 0x1000;
    if diff <= 0 {
        return 1;
    }
    let b = ((diff + 32) >> 6).clamp(1, 255);
    u8::try_from(b).unwrap_or(255)
}

/// Canonical `T16` 16-bit odd multiplier (Pareto-optimal for `S=10`: `mean = -0.1465`,
/// `kurtosis = 2.4115`, beats `0x3A2F` by `+0.045..+0.165 dB` across `K=3..=7`).
pub const T16_MUL: u32 = 0x9597;

/// Exact inverse RMS of `t16_decode_i8(s)` across all `2^10 = 1,024` states
/// (`sum(i8^2) = 2,769,836`, `rms = 52.008825873595725`, `1 / rms = 0.01922750577816233`).
/// Folded once per chunk into `scale_f16 * x_scale * T16_INV_RMS_F64` so stored `f16` scales
/// remain RMS-normalized (`≈ rms(w_chunk)`) and never underflow to subnormals.
pub const T16_INV_RMS_F64: f64 = 0.019_227_505_778_162_33;

/// Single-precision canonical inverse RMS constant matching [`T16_INV_RMS_F64`].
pub const T16_INV_RMS_F32: f32 = 0.019_227_506;

/// Exact hardware-native signed `int8` decode for a 10-bit `T16` trellis state (`0..1024`).
/// Matches CUDA `__vavgu4 ^ 0x80808080u`, x86 `vpavgb`, ARM `vrhaddq_u8`, and Metal `char(u8 ^ 0x80u)`.
#[inline]
#[must_use]
pub const fn t16_decode_i8(state: u32) -> i8 {
    let p = (state & ((1u32 << T16_STATE_BITS) - 1)).wrapping_mul(T16_MUL) & 0xFFFF;
    let u8v = ((p & 0xFF) + (p >> 8) + 1) >> 1;
    (u8v as u8 ^ 0x80).cast_signed()
}

/// Emits self-contained `siphon_t16_cuda` device helpers for `0 B` LUT `T16` (`S=10`,
/// `MUL=0x9597`, `K in {2, 3, 4, 5, 6, 7, 8}`) LSB-first circular decode, `__dp4a` activation
/// quantization, and lower-triangular LDLQ matvec ops.
#[cfg(feature = "backend-cuda")]
#[expect(
    clippy::too_many_lines,
    reason = "Single verbatim CUDA device helper prelude covering K=2..=8 static and dynamic circular decoders."
)]
pub(crate) fn emit_t16_decode_helpers_cuda(out: &mut String) {
    out.push_str(
        r"
// --- Laminar T16 (S=10 Bates-2 & S=10/12 Gaussian INT8, MUL=0x9597) O(1)-Parallel __dp4a CUDA Helpers ---
namespace siphon_t16_cuda {
static constexpr uint32_t kT16Mul = 0x9597u;
static constexpr float kT16InvRms = 0.0192275058f;
static constexpr float kT16GaussInvRms = 0.0227652452f;
static __constant__ int8_t kT16GaussLutI8[256] = {
",
    );
    for row in T16_GAUSS_LUT_256_I8.as_chunks::<16>().0 {
        out.push_str("    ");
        for (idx, &v) in row.iter().enumerate() {
            let _ = write!(out, "{v}");
            if idx + 1 < 16 {
                out.push_str(", ");
            }
        }
        out.push_str(",\n");
    }
    out.push_str(
        r#"};

__device__ __forceinline__ uint4 t16_load_weight_u4_stream(const void* ptr) {
#if __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
#else
    return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}"#,
    );
    out.push_str(
        r"

__device__ __forceinline__ uint16_t t16_ue4m4_to_f16_bits(uint8_t b) {
    return (b == 0u) ? 0u : static_cast<uint16_t>((static_cast<uint32_t>(b) << 6u) + 0x1000u);
}

__device__ __forceinline__ float t16_ue4m4_to_f32(uint8_t b) {
    return (b == 0u) ? 0.0f : __half2float(__ushort_as_half(t16_ue4m4_to_f16_bits(b)));
}

__device__ __forceinline__ uint8_t t16_f32_to_ue4m4(float x) {
    if (!(x > 0.0f) || !isfinite(x)) return 0u;
    if (x < 0.0002593994f) return 0u;
    const float c = fminf(fmaxf(x, 0.00051879883f), 31.0f);
    const int h = static_cast<int>(__half_as_ushort(__float2half_rn(c)));
    const int diff = h - 0x1000;
    if (diff <= 0) return 1u;
    int b = (diff + 32) >> 6;
    if (b < 1) b = 1;
    if (b > 255) b = 255;
    return static_cast<uint8_t>(b);
}

__device__ __forceinline__ uint16_t t16_load_scale_u16(const uint8_t* base, uint64_t idx, bool is_ue4m4) {
    if (is_ue4m4) {
        return t16_ue4m4_to_f16_bits(__ldg(base + idx));
    }
    return __ldg(reinterpret_cast<const uint16_t*>(base) + idx);
}

__device__ __forceinline__ float t16_load_scale_f32(const uint8_t* base, uint64_t idx, bool is_ue4m4) {
    return __half2float(__ushort_as_half(t16_load_scale_u16(base, idx, is_ue4m4)));
}

__device__ __forceinline__ float bf16_lo(uint32_t pair) { return __uint_as_float(pair << 16u); }
__device__ __forceinline__ float bf16_hi(uint32_t pair) { return __uint_as_float(pair & 0xffff0000u); }

__device__ __forceinline__ float t16_unit_f32(uint32_t st) {
    const uint32_t p = (st * kT16Mul) & 0xffffu;
    const uint32_t u8 = ((p & 0xffu) + (p >> 8u) + 1u) >> 1u;
    const int32_t i8 = static_cast<int32_t>(static_cast<int8_t>(u8 ^ 0x80u));
    return static_cast<float>(i8) * kT16InvRms;
}

__device__ __forceinline__ float t16_gauss_unit_f32(uint32_t st) {
    const int32_t i8 = static_cast<int32_t>(kT16GaussLutI8[((st * kT16Mul) >> 8u) & 0xffu]);
    return static_cast<float>(i8) * kT16GaussInvRms;
}

template <uint32_t K_TOTAL>
__device__ __forceinline__ uint32_t t16_s10_decode4_i8(uint32_t win) {
    constexpr uint32_t kLo = K_TOTAL / 2u;
    constexpr uint32_t kMask = 0x3ffu;
    const uint32_t h0 = (win & kMask) * kT16Mul;
    const uint32_t h1 = ((win >> kLo) & kMask) * kT16Mul;
    const uint32_t h2 = ((win >> K_TOTAL) & kMask) * kT16Mul;
    const uint32_t h3 = ((win >> (K_TOTAL + kLo)) & kMask) * kT16Mul;
    const uint32_t p01 = __byte_perm(h0, h1, 0x5140u);
    const uint32_t p23 = __byte_perm(h2, h3, 0x5140u);
    const uint32_t lo4 = __byte_perm(p01, p23, 0x5410u);
    const uint32_t hi4 = __byte_perm(p01, p23, 0x7632u);
    return __vavgu4(lo4, hi4) ^ 0x80808080u;
}

template <uint32_t K_TOTAL>
__device__ __forceinline__ uint32_t t16_gauss_decode4_i8(
    uint32_t win,
    uint32_t st_mask,
    const uint8_t* __restrict__ s_glut
) {
    constexpr uint32_t kLo = K_TOTAL / 2u;
    const uint32_t i0 = (((win & st_mask) * kT16Mul) >> 8u) & 0xffu;
    const uint32_t i1 = ((((win >> kLo) & st_mask) * kT16Mul) >> 8u) & 0xffu;
    const uint32_t i2 = ((((win >> K_TOTAL) & st_mask) * kT16Mul) >> 8u) & 0xffu;
    const uint32_t i3 = ((((win >> (K_TOTAL + kLo)) & st_mask) * kT16Mul) >> 8u) & 0xffu;
    return static_cast<uint32_t>(s_glut[i0])
        | (static_cast<uint32_t>(s_glut[i1]) << 8u)
        | (static_cast<uint32_t>(s_glut[i2]) << 16u)
        | (static_cast<uint32_t>(s_glut[i3]) << 24u);
}

template <uint32_t K_TOTAL>
__device__ __forceinline__ void t16_s10_extract_pair(
    const uint32_t* __restrict__ w32,
    uint32_t lane,
    uint32_t& win0,
    uint32_t& win1
) {
    constexpr uint32_t kWords = 4u * K_TOTAL;
    const uint32_t bit_off = lane * (4u * K_TOTAL);
    const uint32_t w0 = bit_off >> 5u;
    const uint32_t w1 = (w0 + 1u == kWords) ? 0u : (w0 + 1u);
    const uint32_t sh = bit_off & 31u;
    if constexpr (K_TOTAL <= 5u) {
        const uint32_t w = __funnelshift_r(w32[w0], w32[w1], sh);
        win0 = w;
        win1 = w >> (2u * K_TOTAL);
    } else if constexpr (K_TOTAL <= 7u) {
        const uint64_t raw64 =
            ((static_cast<uint64_t>(w32[w1]) << 32u) | static_cast<uint64_t>(w32[w0])) >> sh;
        win0 = static_cast<uint32_t>(raw64);
        win1 = static_cast<uint32_t>(raw64 >> (2u * K_TOTAL));
    } else {
        // K_TOTAL == 8u: 100% 32-bit word-aligned (bit_off = lane * 32, sh == 0 always).
        const uint32_t word0 = w32[lane];
        const uint32_t word1 = w32[(lane + 1u) & 31u];
        win0 = word0;
        win1 = __funnelshift_r(word0, word1, 16u);
    }
}

__device__ __forceinline__ void t16_s10_extract_pair_dyn(
    const uint32_t* __restrict__ w32,
    uint32_t lane,
    uint32_t k_bits,
    uint32_t& win0,
    uint32_t& win1
) {
    const uint32_t k_words = 4u * k_bits;
    const uint32_t bit_off = lane * (4u * k_bits);
    const uint32_t w0 = bit_off >> 5u;
    const uint32_t w1 = (w0 + 1u == k_words) ? 0u : (w0 + 1u);
    const uint32_t sh = bit_off & 31u;
    const uint64_t raw64 =
        ((static_cast<uint64_t>(__ldg(w32 + w1)) << 32u) | static_cast<uint64_t>(__ldg(w32 + w0))) >> sh;
    win0 = static_cast<uint32_t>(raw64);
    win1 = static_cast<uint32_t>(raw64 >> (2u * k_bits));
}

__device__ __forceinline__ uint2 t16_quant_f32x8_to_i8x8_warp(
    const float x[8],
    float inv_rms,
    float& x_scale_out
) {
    float ma = fmaxf(
        fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3]))),
        fmaxf(fmaxf(fabsf(x[4]), fabsf(x[5])), fmaxf(fabsf(x[6]), fabsf(x[7])))
    );
    #pragma unroll
    for (int m = 4; m >= 1; m >>= 1) ma = fmaxf(ma, __shfl_xor_sync(0xffffffffu, ma, m));
    const float inv_sc = (ma > 1e-12f) ? (127.0f / ma) : 0.0f;
    x_scale_out = (ma > 1e-12f) ? (ma * (inv_rms / 127.0f)) : 0.0f;
    const uint32_t q0 = static_cast<uint32_t>(__float2int_rn(x[0] * inv_sc)) & 0xffu;
    const uint32_t q1 = static_cast<uint32_t>(__float2int_rn(x[1] * inv_sc)) & 0xffu;
    const uint32_t q2 = static_cast<uint32_t>(__float2int_rn(x[2] * inv_sc)) & 0xffu;
    const uint32_t q3 = static_cast<uint32_t>(__float2int_rn(x[3] * inv_sc)) & 0xffu;
    const uint32_t q4 = static_cast<uint32_t>(__float2int_rn(x[4] * inv_sc)) & 0xffu;
    const uint32_t q5 = static_cast<uint32_t>(__float2int_rn(x[5] * inv_sc)) & 0xffu;
    const uint32_t q6 = static_cast<uint32_t>(__float2int_rn(x[6] * inv_sc)) & 0xffu;
    const uint32_t q7 = static_cast<uint32_t>(__float2int_rn(x[7] * inv_sc)) & 0xffu;
    return make_uint2(
        q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u),
        q4 | (q5 << 8u) | (q6 << 16u) | (q7 << 24u)
    );
}

__device__ __forceinline__ uint2 t16_quant_bf16u4_to_i8x8_warp(
    uint4 xv,
    float inv_rms,
    float& x_scale_out
) {
    float x[8];
    x[0] = bf16_lo(xv.x); x[1] = bf16_hi(xv.x);
    x[2] = bf16_lo(xv.y); x[3] = bf16_hi(xv.y);
    x[4] = bf16_lo(xv.z); x[5] = bf16_hi(xv.z);
    x[6] = bf16_lo(xv.w); x[7] = bf16_hi(xv.w);
    return t16_quant_f32x8_to_i8x8_warp(x, inv_rms, x_scale_out);
}

__device__ __forceinline__ float t16_ltri_vec256_elem(
    const float* __restrict__ v,
    const float* __restrict__ mat,
    uint32_t tid
) {
    float acc = 0.0f;
    #pragma unroll 1
    for (uint32_t a = tid; a < 256u; ++a) {
        acc = fmaf(v[a], __ldg(mat + a * 256u + tid), acc);
    }
    return acc;
}
} // namespace siphon_t16_cuda
",
    );
}

#[cfg(feature = "backend-cuda")]
const fn t16_chunk_tile(k_bits: u32) -> (u32, u32) {
    match k_bits {
        2 => (8, 16),
        3 => (8, 24),
        4 => (8, 32),
        5 => (6, 30),
        6 => (5, 30),
        7 => (4, 28),
        8 => (4, 32),
        _ => panic!("T16 only supports k_bits in 2..=8"),
    }
}

/// Emits a zero-spill (`0B` stack frame, `0B` spills, `~27.7 KB` static SMEM `< 48 KB`, `3` CTAs/SM)
/// GPU 1,024-state (`S=10`, `MUL=0x9597`) radix-factored double-buffered Viterbi-LDLQ chunk encoder
/// for `T16` (`k_bits in {3, 4, 5, 6, 7}` -> `48 / 64 / 80 / 96 / 112 B` + `2 B f16` scale).
///
/// Geometry: `256` threads/CTA (`8` warps), `1` row/CTA (`4` states/thread), launch grid `(rows, 1, 1)`.
///
/// Required parameter names in `sig` (exact ABI match to `laminar_ldlq_chunk_qtip_v2_k*`):
/// `w_orig`, `r_cross`, `l_256_all`, `l_inv_all`, `factor_idx`, `codes_out`, `scales_out`,
/// `e_orig_out`, `rows`, `in_dim`, `chunk_idx`.
#[cfg(feature = "backend-cuda")]
#[expect(
    clippy::too_many_lines,
    reason = "Self-contained zero-spill CUDA kernel for 1,024-state T16 radix-factored Viterbi-LDLQ."
)]
pub(crate) fn emit_t16_ldlq_chunk_cuda(
    out: &mut String,
    sym: &str,
    k_bits: u32,
    attrs: &str,
    sig: &str,
) -> [u32; 3] {
    let _ = t16_chunk_tile(k_bits);
    let ch_bytes = u64::from(16u32 * k_bits);
    let k_lo = k_bits / 2;
    let k_hi = k_bits - k_lo;
    let init_mult = match k_bits {
        2 => "0.90f",
        3 => "1.00f",
        4 => "1.03f",
        5 => "1.06f",
        6..=7 => "1.14f",
        _ => "1.20f",
    };
    let launch_attrs = if attrs.is_empty() {
        "__launch_bounds__(256, 3)"
    } else {
        attrs
    };
    let _ = writeln!(
        out,
        "\n// T16 (K={k_bits}, S=10, MUL=0x9597, {ch_bytes}B/256w) 1,024-State Radix-Factored Viterbi-LDLQ Chunk Encoder\n\
         extern \"C\" __global__ {launch_attrs} void {sym}(\n    {sig}\n) {{\n\
             constexpr uint32_t kS = 10u, kLo = {k_lo}u, kHi = {k_hi}u;\n\
             const uint32_t g_row = blockIdx.x;\n\
             if (g_row >= rows) return;\n\
             const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;\n\
             __shared__ float s_dp[2][1024];\n\
             __shared__ uint8_t s_bp[256][64];\n\
             __shared__ float s_w[256], s_ld[256], s_red_sq[8], s_red_min[8], s_red_num[8], s_red_den[8], s_rms;\n\
             __shared__ uint32_t s_red_idx[8], s_need_seam;\n\
             __shared__ uint16_t s_states[256], s_best_sc;\n\
             const uint32_t fid = (factor_idx != nullptr) ? __ldg(factor_idx + g_row) : 0u;\n\
             const float* l_256 = (l_256_all != nullptr) ? (l_256_all + static_cast<uint64_t>(fid) * 65536ull) : nullptr;\n\
             const float* l_inv = (l_inv_all != nullptr) ? (l_inv_all + static_cast<uint64_t>(fid) * 65536ull) : nullptr;\n\
             const bool out_ue4m4 = (chunk_idx & 0x80000000u) != 0u;\n\
             const bool use_gauss = (chunk_idx & 0x40000000u) != 0u;\n\
             const uint32_t cidx = chunk_idx & 0x1fffffffu;\n\
             const uint64_t ch_off = static_cast<uint64_t>(g_row) * static_cast<uint64_t>(in_dim) + static_cast<uint64_t>(cidx) * 256ull;\n\
             const bool has_rc = (r_cross != nullptr);\n\
             const bool has_linv = (r_cross != nullptr && l_inv != nullptr);\n\
             s_w[tid] = has_linv ? __ldg(r_cross + ch_off + tid) : 0.0f;\n\
             __syncthreads();\n\
             const float w_raw = __ldg(w_orig + ch_off + tid);\n\
             const float wt_val = has_linv\n\
                 ? (w_raw - siphon_t16_cuda::t16_ltri_vec256_elem(s_w, l_inv, tid))\n\
                 : (has_rc ? (w_raw - __ldg(r_cross + ch_off + tid)) : w_raw);\n\
             const float l_diag = (l_256 != nullptr) ? __ldg(l_256 + tid * 256u + tid) : 1.0f;\n\
             const float l_sq = l_diag * l_diag;\n\
             __syncthreads();\n\
             s_w[tid] = wt_val; s_ld[tid] = l_sq;\n\
             float sq = wt_val * wt_val;\n\
             #pragma unroll\n\
             for (int m = 16; m >= 1; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);\n\
             if (lane == 0u) s_red_sq[warp] = sq;\n\
             __syncthreads();\n\
             if (tid == 0u) {{\n\
                 const float tot = s_red_sq[0] + s_red_sq[1] + s_red_sq[2] + s_red_sq[3] + s_red_sq[4] + s_red_sq[5] + s_red_sq[6] + s_red_sq[7];\n\
                 s_rms = fmaxf(sqrtf(tot * (1.0f / 256.0f)), 1e-8f);\n\
             }}\n\
             __syncthreads();\n\
             float uval[4];\n\
             #pragma unroll\n\
             for (uint32_t j = 0u; j < 4u; ++j) {{\n\
                 const uint32_t st = tid * 4u + j;\n\
                 uval[j] = use_gauss ? siphon_t16_cuda::t16_gauss_unit_f32(st) : siphon_t16_cuda::t16_unit_f32(st);\n\
             }}\n\
             auto viterbi_step = [&](uint32_t t, float s_cand, const float* __restrict__ dp_in, float* __restrict__ dp_out, uint8_t* __restrict__ bp_row) {{\n\
                 const uint32_t k_t = ((t & 1u) == 0u) ? kLo : kHi;\n\
                 const float wt = s_w[t], ldt = s_ld[t];\n\
                 float4 out4;\n\
                 if (k_t == 1u) {{\n\
                     const uint32_t lo0 = tid * 2u, lo1 = lo0 + 1u;\n\
                     const float c00 = dp_in[lo0], c01 = dp_in[512u | lo0];\n\
                     const uint32_t b0 = (c01 < c00) ? 1u : 0u; const float bc0 = fminf(c00, c01);\n\
                     const float c10 = dp_in[lo1], c11 = dp_in[512u | lo1];\n\
                     const uint32_t b1 = (c11 < c10) ? 1u : 0u; const float bc1 = fminf(c10, c11);\n\
                     const uint32_t bits2 = b0 | (b1 << 1u);\n\
                     const uint32_t b_t1 = __shfl_xor_sync(0xffffffffu, bits2, 1);\n\
                     const uint32_t b_t2 = __shfl_xor_sync(0xffffffffu, bits2, 2);\n\
                     const uint32_t b_t3 = __shfl_xor_sync(0xffffffffu, bits2, 3);\n\
                     if ((tid & 3u) == 0u) bp_row[tid >> 2u] = static_cast<uint8_t>(bits2 | (b_t1 << 2u) | (b_t2 << 4u) | (b_t3 << 6u));\n\
                     const float d0 = fmaf(uval[0], s_cand, -wt); out4.x = fmaf(d0 * d0, ldt, bc0);\n\
                     const float d1 = fmaf(uval[1], s_cand, -wt); out4.y = fmaf(d1 * d1, ldt, bc0);\n\
                     const float d2 = fmaf(uval[2], s_cand, -wt); out4.z = fmaf(d2 * d2, ldt, bc1);\n\
                     const float d3 = fmaf(uval[3], s_cand, -wt); out4.w = fmaf(d3 * d3, ldt, bc1);\n\
                 }} else if (k_t == 2u) {{\n\
                     const uint32_t lo = tid;\n\
                     const float c0 = dp_in[lo], c1 = dp_in[256u | lo], c2 = dp_in[512u | lo], c3 = dp_in[768u | lo];\n\
                     float bc = c0; uint32_t bhi = 0u;\n\
                     if (c1 < bc) {{ bc = c1; bhi = 1u; }}\n\
                     if (c2 < bc) {{ bc = c2; bhi = 2u; }}\n\
                     if (c3 < bc) {{ bc = c3; bhi = 3u; }}\n\
                     const uint32_t b1 = __shfl_xor_sync(0xffffffffu, bhi, 1);\n\
                     const uint32_t b2 = __shfl_xor_sync(0xffffffffu, bhi, 2);\n\
                     const uint32_t b3 = __shfl_xor_sync(0xffffffffu, bhi, 3);\n\
                     if ((tid & 3u) == 0u) bp_row[tid >> 2u] = static_cast<uint8_t>(bhi | (b1 << 2u) | (b2 << 4u) | (b3 << 6u));\n\
                     const float d0 = fmaf(uval[0], s_cand, -wt); out4.x = fmaf(d0 * d0, ldt, bc);\n\
                     const float d1 = fmaf(uval[1], s_cand, -wt); out4.y = fmaf(d1 * d1, ldt, bc);\n\
                     const float d2 = fmaf(uval[2], s_cand, -wt); out4.z = fmaf(d2 * d2, ldt, bc);\n\
                     const float d3 = fmaf(uval[3], s_cand, -wt); out4.w = fmaf(d3 * d3, ldt, bc);\n\
                 }} else if (k_t == 3u) {{\n\
                     const uint32_t lo = tid >> 1u, half = tid & 1u;\n\
                     const float c0 = dp_in[((half * 4u + 0u) << 7u) | lo];\n\
                     const float c1 = dp_in[((half * 4u + 1u) << 7u) | lo];\n\
                     const float c2 = dp_in[((half * 4u + 2u) << 7u) | lo];\n\
                     const float c3 = dp_in[((half * 4u + 3u) << 7u) | lo];\n\
                     float bc = c0; uint32_t bhi = half * 4u;\n\
                     if (c1 < bc) {{ bc = c1; bhi = half * 4u + 1u; }}\n\
                     if (c2 < bc) {{ bc = c2; bhi = half * 4u + 2u; }}\n\
                     if (c3 < bc) {{ bc = c3; bhi = half * 4u + 3u; }}\n\
                     const float oc = __shfl_xor_sync(0xffffffffu, bc, 1);\n\
                     const uint32_t ob = __shfl_xor_sync(0xffffffffu, bhi, 1);\n\
                     if (oc < bc || (oc == bc && ob < bhi)) {{ bc = oc; bhi = ob; }}\n\
                     const uint32_t bhi_other = __shfl_xor_sync(0xffffffffu, bhi, 2);\n\
                     if ((tid & 3u) == 0u) bp_row[tid >> 2u] = static_cast<uint8_t>(bhi | (bhi_other << 4u));\n\
                     const float d0 = fmaf(uval[0], s_cand, -wt); out4.x = fmaf(d0 * d0, ldt, bc);\n\
                     const float d1 = fmaf(uval[1], s_cand, -wt); out4.y = fmaf(d1 * d1, ldt, bc);\n\
                     const float d2 = fmaf(uval[2], s_cand, -wt); out4.z = fmaf(d2 * d2, ldt, bc);\n\
                     const float d3 = fmaf(uval[3], s_cand, -wt); out4.w = fmaf(d3 * d3, ldt, bc);\n\
                 }} else {{\n\
                     const uint32_t lo = tid >> 2u, q = tid & 3u;\n\
                     const float c0 = dp_in[((q * 4u + 0u) << 6u) | lo];\n\
                     const float c1 = dp_in[((q * 4u + 1u) << 6u) | lo];\n\
                     const float c2 = dp_in[((q * 4u + 2u) << 6u) | lo];\n\
                     const float c3 = dp_in[((q * 4u + 3u) << 6u) | lo];\n\
                     float bc = c0; uint32_t bhi = q * 4u;\n\
                     if (c1 < bc) {{ bc = c1; bhi = q * 4u + 1u; }}\n\
                     if (c2 < bc) {{ bc = c2; bhi = q * 4u + 2u; }}\n\
                     if (c3 < bc) {{ bc = c3; bhi = q * 4u + 3u; }}\n\
                     const float oc1 = __shfl_xor_sync(0xffffffffu, bc, 1); const uint32_t ob1 = __shfl_xor_sync(0xffffffffu, bhi, 1);\n\
                     if (oc1 < bc || (oc1 == bc && ob1 < bhi)) {{ bc = oc1; bhi = ob1; }}\n\
                     const float oc2 = __shfl_xor_sync(0xffffffffu, bc, 2); const uint32_t ob2 = __shfl_xor_sync(0xffffffffu, bhi, 2);\n\
                     if (oc2 < bc || (oc2 == bc && ob2 < bhi)) {{ bc = oc2; bhi = ob2; }}\n\
                     const uint32_t bhi_other = __shfl_xor_sync(0xffffffffu, bhi, 4);\n\
                     if ((tid & 7u) == 0u) bp_row[tid >> 3u] = static_cast<uint8_t>(bhi | (bhi_other << 4u));\n\
                     const float d0 = fmaf(uval[0], s_cand, -wt); out4.x = fmaf(d0 * d0, ldt, bc);\n\
                     const float d1 = fmaf(uval[1], s_cand, -wt); out4.y = fmaf(d1 * d1, ldt, bc);\n\
                     const float d2 = fmaf(uval[2], s_cand, -wt); out4.z = fmaf(d2 * d2, ldt, bc);\n\
                     const float d3 = fmaf(uval[3], s_cand, -wt); out4.w = fmaf(d3 * d3, ldt, bc);\n\
                 }}\n\
                 *reinterpret_cast<float4*>(dp_out + tid * 4u) = out4;\n\
                 __syncthreads();\n\
             }};\n\
             auto read_bp = [&](const uint8_t* bp_row, uint32_t k_t, uint32_t lo) -> uint32_t {{\n\
                 if (k_t == 1u) return (bp_row[lo >> 3u] >> (lo & 7u)) & 1u;\n\
                 if (k_t == 2u) return (bp_row[lo >> 2u] >> ((lo & 3u) * 2u)) & 3u;\n\
                 return (bp_row[lo >> 1u] >> ((lo & 1u) * 4u)) & 15u;\n\
             }};\n\
             const float rms_r = s_rms;\n\
             const float s_cand = fmaxf(__half2float(__float2half_rn(rms_r * {init_mult})), 1e-7f);\n\
             *reinterpret_cast<float4*>(&s_dp[0][tid * 4u]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n\
             __syncthreads();\n\
             uint32_t cur_buf = 0u;\n\
             // 32-step circular warmup (t = 31..0) converges tail-biting prior at wrap boundary.\n\
             #pragma unroll 1\n\
             for (int t = 31; t >= 0; --t) {{\n\
                 viterbi_step(static_cast<uint32_t>(t), s_cand, s_dp[cur_buf], s_dp[cur_buf ^ 1u], s_bp[0]);\n\
                 cur_buf ^= 1u;\n\
             }}\n\
             #pragma unroll 1\n\
             for (int t = 255; t >= 0; --t) {{\n\
                 viterbi_step(static_cast<uint32_t>(t), s_cand, s_dp[cur_buf], s_dp[cur_buf ^ 1u], s_bp[t]);\n\
                 cur_buf ^= 1u;\n\
             }}\n\
             const float4 d4 = *reinterpret_cast<const float4*>(&s_dp[0][tid * 4u]);\n\
             float bc = d4.x; uint32_t bs = tid * 4u;\n\
             if (d4.y < bc) {{ bc = d4.y; bs = tid * 4u + 1u; }}\n\
             if (d4.z < bc) {{ bc = d4.z; bs = tid * 4u + 2u; }}\n\
             if (d4.w < bc) {{ bc = d4.w; bs = tid * 4u + 3u; }}\n\
             #pragma unroll\n\
             for (int m = 16; m >= 1; m >>= 1) {{\n\
                 const float oc = __shfl_xor_sync(0xffffffffu, bc, m);\n\
                 const uint32_t os = __shfl_xor_sync(0xffffffffu, bs, m);\n\
                 if (oc < bc || (oc == bc && os < bs)) {{ bc = oc; bs = os; }}\n\
             }}\n\
             if (lane == 0u) {{ s_red_min[warp] = bc; s_red_idx[warp] = bs; }}\n\
             __syncthreads();\n\
             if (tid == 0u) {{\n\
                 float mb = s_red_min[0]; uint32_t ms = s_red_idx[0];\n\
                 #pragma unroll\n\
                 for (int i = 1; i < 8; ++i) {{\n\
                     if (s_red_min[i] < mb || (s_red_min[i] == mb && s_red_idx[i] < ms)) {{ mb = s_red_min[i]; ms = s_red_idx[i]; }}\n\
                 }}\n\
                 uint32_t cur = ms;\n\
                 #pragma unroll 1\n\
                 for (uint32_t t = 0u; t < 256u; ++t) {{\n\
                     s_states[t] = static_cast<uint16_t>(cur);\n\
                     const uint32_t k_t = ((t & 1u) == 0u) ? kLo : kHi;\n\
                     const uint32_t lo = cur >> k_t;\n\
                     cur = (read_bp(s_bp[t], k_t, lo) << (kS - k_t)) | lo;\n\
                 }}\n\
                 s_need_seam = (cur != ms) ? 1u : 0u;\n\
             }}\n\
             __syncthreads();\n\
             if (s_need_seam != 0u) {{\n\
                 const uint32_t s24 = s_states[24];\n\
                 *reinterpret_cast<float4*>(&s_dp[0][tid * 4u]) = make_float4(3.402823466e38f, 3.402823466e38f, 3.402823466e38f, 3.402823466e38f);\n\
                 __syncthreads();\n\
                 if (tid == 0u) s_dp[0][s24] = 0.0f;\n\
                 __syncthreads();\n\
                 uint32_t sb = 0u;\n\
                 #pragma unroll 1\n\
                 for (uint32_t step = 0u; step < 48u; ++step) {{\n\
                     const uint32_t t = (23u + 256u - step) & 255u;\n\
                     viterbi_step(t, s_cand, s_dp[sb], s_dp[sb ^ 1u], s_bp[step]);\n\
                     sb ^= 1u;\n\
                 }}\n\
                 if (tid == 0u) {{\n\
                     uint32_t cur = s_states[232];\n\
                     #pragma unroll 1\n\
                     for (int step = 47; step >= 0; --step) {{\n\
                         const uint32_t t = (23u + 256u - static_cast<uint32_t>(step)) & 255u;\n\
                         s_states[t] = static_cast<uint16_t>(cur);\n\
                         const uint32_t k_t = ((t & 1u) == 0u) ? kLo : kHi;\n\
                         const uint32_t lo = cur >> k_t;\n\
                         cur = (read_bp(s_bp[step], k_t, lo) << (kS - k_t)) | lo;\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
             const float qv = use_gauss ? siphon_t16_cuda::t16_gauss_unit_f32(s_states[tid]) : siphon_t16_cuda::t16_unit_f32(s_states[tid]);\n\
             const float wl = wt_val * l_diag;\n\
             const float ql = qv * l_diag;\n\
             float num = wl * ql, den = ql * ql;\n\
             #pragma unroll\n\
             for (int m = 16; m >= 1; m >>= 1) {{\n\
                 num += __shfl_xor_sync(0xffffffffu, num, m);\n\
                 den += __shfl_xor_sync(0xffffffffu, den, m);\n\
             }}\n\
             if (lane == 0u) {{ s_red_num[warp] = num; s_red_den[warp] = den; }}\n\
             __syncthreads();\n\
             if (tid == 0u) {{\n\
                 const float num_tot = s_red_num[0] + s_red_num[1] + s_red_num[2] + s_red_num[3] + s_red_num[4] + s_red_num[5] + s_red_num[6] + s_red_num[7];\n\
                 const float den_tot = s_red_den[0] + s_red_den[1] + s_red_den[2] + s_red_den[3] + s_red_den[4] + s_red_den[5] + s_red_den[6] + s_red_den[7];\n\
                 const float sc_f = (den_tot > 1e-12f) ? (num_tot / den_tot) : rms_r;\n\
                 if (out_ue4m4) {{\n\
                     const uint8_t b = siphon_t16_cuda::t16_f32_to_ue4m4(sc_f);\n\
                     s_best_sc = siphon_t16_cuda::t16_ue4m4_to_f16_bits(b);\n\
                 }} else {{\n\
                     const __half sc_h = __float2half_rn(sc_f);\n\
                     s_best_sc = __half_as_ushort(sc_h);\n\
                 }}\n\
             }}\n\
             __syncthreads();\n\
             const uint32_t n_chunks = in_dim >> 8u;\n\
             if (tid == 0u) {{\n\
                 const uint64_t sc_off = static_cast<uint64_t>(g_row) * n_chunks + cidx;\n\
                 if (out_ue4m4) {{\n\
                     const float sc_f = __half2float(__ushort_as_half(s_best_sc));\n\
                     reinterpret_cast<uint8_t*>(scales_out)[sc_off] = siphon_t16_cuda::t16_f32_to_ue4m4(sc_f);\n\
                 }} else {{\n\
                     scales_out[sc_off] = __ushort_as_half(s_best_sc);\n\
                 }}\n\
             }}\n\
             uint8_t* dst = codes_out + (static_cast<uint64_t>(g_row) * n_chunks + cidx) * {ch_bytes}ull;\n\
             if (tid < 16u) {{\n\
                 uint64_t acc = 0ull;\n\
                 uint32_t bp_off = 0u;\n\
                 #pragma unroll\n\
                 for (uint32_t i = 0u; i < 16u; ++i) {{\n\
                     const uint32_t k_t = ((i & 1u) == 0u) ? kLo : kHi;\n\
                     const uint32_t u = static_cast<uint32_t>(s_states[tid * 16u + i]) & ((1u << k_t) - 1u);\n\
                     acc |= static_cast<uint64_t>(u) << bp_off;\n\
                     bp_off += k_t;\n\
                 }}\n\
                 #pragma unroll\n\
                 for (uint32_t b = 0u; b < {k_bits}u; ++b) {{\n\
                     dst[tid * {k_bits}u + b] = static_cast<uint8_t>((acc >> (b * 8u)) & 0xffull);\n\
                 }}\n\
             }}\n\
             if (e_orig_out != nullptr) {{\n\
                 const float s_fin = __half2float(__ushort_as_half(s_best_sc));\n\
                 e_orig_out[static_cast<uint64_t>(g_row) * 256ull + tid] = fmaf(qv, s_fin, -w_raw);\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

/// Emits a zero-spill (`0B` stack frame, `0B` spills, `~35.5 KB` static SMEM `< 48 KB`, `2` CTAs/SM)
/// persistent-CTA GPU 4,096-state (`S=12`, `MUL=0x9597`, `INT8` Gaussian iCDF codebook)
/// radix-factored double-buffered Viterbi-LDLQ chunk encoder for `T16` (`k_bits in {2, 3, 4}`).
///
/// Geometry: `256` threads/CTA (`8` warps, `16` states/thread), persistent grid `(num_ctas, 1, 1)`.
/// Caller supplies `bp_scratch` of size `gridDim.x * 65_536` bytes (`256 steps * 256 B/step`).
///
/// Required parameter names in `sig`: `w_orig`, `r_cross`, `l_256_all`, `l_inv_all`,
/// `factor_idx`, `bp_scratch`, `codes_out`, `scales_out`, `e_orig_out`, `rows`, `in_dim`,
/// `chunk_idx`.
#[cfg(feature = "backend-cuda")]
#[expect(
    clippy::too_many_lines,
    reason = "Self-contained zero-spill CUDA kernel for 4,096-state S=12 Gaussian T16 Viterbi-LDLQ."
)]
pub(crate) fn emit_t16_s12_ldlq_chunk_cuda(
    out: &mut String,
    sym: &str,
    k_bits: u32,
    attrs: &str,
    sig: &str,
) -> [u32; 3] {
    assert!(
        matches!(k_bits, 2..=4),
        "T16 S=12 encoder supports k_bits in 2..=4, got {k_bits}"
    );
    let ch_bytes = u64::from(16u32 * k_bits);
    let k_lo = k_bits / 2;
    let k_hi = k_bits - k_lo;
    let init_mult = match k_bits {
        2 => "0.90f",
        3 => "1.00f",
        _ => "1.03f",
    };
    let launch_attrs = if attrs.is_empty() {
        "__launch_bounds__(256, 2)"
    } else {
        attrs
    };
    let _ = writeln!(
        out,
        "\n// T16 (K={k_bits}, S=12 Gaussian INT8, MUL=0x9597, {ch_bytes}B/256w) 4,096-State Persistent Viterbi-LDLQ Chunk Encoder\n\
         extern \"C\" __global__ {launch_attrs} void {sym}(\n    {sig}\n) {{\n\
             constexpr uint32_t kS = 12u, kLo = {k_lo}u, kHi = {k_hi}u;\n\
             const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;\n\
             __shared__ float s_dp[2][4096];\n\
             __shared__ float s_w[256], s_ld[256], s_red_sq[8], s_red_min[8], s_red_num[8], s_red_den[8], s_rms;\n\
             __shared__ uint32_t s_red_idx[8], s_need_seam;\n\
             __shared__ uint16_t s_states[256], s_best_sc;\n\
             const bool out_ue4m4 = (chunk_idx & 0x80000000u) != 0u;\n\
             const uint32_t cidx = chunk_idx & 0x1fffffffu;\n\
             const uint32_t n_chunks = in_dim >> 8u;\n\
             float uval[16];\n\
             #pragma unroll\n\
             for (uint32_t j = 0u; j < 16u; ++j) {{\n\
                 uval[j] = siphon_t16_cuda::t16_gauss_unit_f32(tid * 16u + j);\n\
             }}\n\
             uint8_t* __restrict__ my_bp = bp_scratch + static_cast<uint64_t>(blockIdx.x) * 65536ull;\n\
             auto viterbi_step = [&](uint32_t t, float s_cand, const float* __restrict__ dp_in, float* __restrict__ dp_out, uint8_t* __restrict__ bp_row) {{\n\
                 const uint32_t k_t = ((t & 1u) == 0u) ? kLo : kHi;\n\
                 const float wt = s_w[t], ldt = s_ld[t];\n\
                 if (k_t == 1u) {{\n\
                     uint32_t bits8 = 0u;\n\
                     #pragma unroll\n\
                     for (uint32_t j = 0u; j < 8u; ++j) {{\n\
                         const uint32_t lo = tid * 8u + j;\n\
                         const float c0 = dp_in[lo];\n\
                         const float c1 = dp_in[2048u | lo];\n\
                         const uint32_t b = (c1 < c0) ? 1u : 0u;\n\
                         const float bc = fminf(c0, c1);\n\
                         bits8 |= (b << j);\n\
                         const float d0 = fmaf(uval[j * 2u], s_cand, -wt);\n\
                         const float d1 = fmaf(uval[j * 2u + 1u], s_cand, -wt);\n\
                         dp_out[tid * 16u + j * 2u] = fmaf(d0 * d0, ldt, bc);\n\
                         dp_out[tid * 16u + j * 2u + 1u] = fmaf(d1 * d1, ldt, bc);\n\
                     }}\n\
                     bp_row[tid] = static_cast<uint8_t>(bits8);\n\
                 }} else {{\n\
                     uint32_t bits8 = 0u;\n\
                     #pragma unroll\n\
                     for (uint32_t j = 0u; j < 4u; ++j) {{\n\
                         const uint32_t lo = tid * 4u + j;\n\
                         const float c0 = dp_in[lo];\n\
                         const float c1 = dp_in[1024u | lo];\n\
                         const float c2 = dp_in[2048u | lo];\n\
                         const float c3 = dp_in[3072u | lo];\n\
                         float bc = c0; uint32_t bhi = 0u;\n\
                         if (c1 < bc) {{ bc = c1; bhi = 1u; }}\n\
                         if (c2 < bc) {{ bc = c2; bhi = 2u; }}\n\
                         if (c3 < bc) {{ bc = c3; bhi = 3u; }}\n\
                         bits8 |= (bhi << (j * 2u));\n\
                         #pragma unroll\n\
                         for (uint32_t m = 0u; m < 4u; ++m) {{\n\
                             const float d = fmaf(uval[j * 4u + m], s_cand, -wt);\n\
                             dp_out[tid * 16u + j * 4u + m] = fmaf(d * d, ldt, bc);\n\
                         }}\n\
                     }}\n\
                     bp_row[tid] = static_cast<uint8_t>(bits8);\n\
                 }}\n\
                 __syncthreads();\n\
             }};\n\
             auto read_bp = [&](const uint8_t* bp_row, uint32_t k_t, uint32_t lo) -> uint32_t {{\n\
                 if (k_t == 1u) return (bp_row[lo >> 3u] >> (lo & 7u)) & 1u;\n\
                 return (bp_row[lo >> 2u] >> ((lo & 3u) * 2u)) & 3u;\n\
             }};\n\
             for (uint32_t g_row = blockIdx.x; g_row < rows; g_row += gridDim.x) {{\n\
                 const uint32_t fid = (factor_idx != nullptr) ? __ldg(factor_idx + g_row) : 0u;\n\
                 const float* l_256 = (l_256_all != nullptr) ? (l_256_all + static_cast<uint64_t>(fid) * 65536ull) : nullptr;\n\
                 const float* l_inv = (l_inv_all != nullptr) ? (l_inv_all + static_cast<uint64_t>(fid) * 65536ull) : nullptr;\n\
                 const uint64_t ch_off = static_cast<uint64_t>(g_row) * static_cast<uint64_t>(in_dim) + static_cast<uint64_t>(cidx) * 256ull;\n\
                 const bool has_rc = (r_cross != nullptr);\n\
                 const bool has_linv = (r_cross != nullptr && l_inv != nullptr);\n\
                 s_w[tid] = has_linv ? __ldg(r_cross + ch_off + tid) : 0.0f;\n\
                 __syncthreads();\n\
                 const float w_raw = __ldg(w_orig + ch_off + tid);\n\
                 const float wt_val = has_linv\n\
                     ? (w_raw - siphon_t16_cuda::t16_ltri_vec256_elem(s_w, l_inv, tid))\n\
                     : (has_rc ? (w_raw - __ldg(r_cross + ch_off + tid)) : w_raw);\n\
                 const float l_diag = (l_256 != nullptr) ? __ldg(l_256 + tid * 256u + tid) : 1.0f;\n\
                 const float l_sq = l_diag * l_diag;\n\
                 __syncthreads();\n\
                 s_w[tid] = wt_val; s_ld[tid] = l_sq;\n\
                 float sq = wt_val * wt_val;\n\
                 #pragma unroll\n\
                 for (int m = 16; m >= 1; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);\n\
                 if (lane == 0u) s_red_sq[warp] = sq;\n\
                 __syncthreads();\n\
                 if (tid == 0u) {{\n\
                     const float tot = s_red_sq[0] + s_red_sq[1] + s_red_sq[2] + s_red_sq[3] + s_red_sq[4] + s_red_sq[5] + s_red_sq[6] + s_red_sq[7];\n\
                     s_rms = fmaxf(sqrtf(tot * (1.0f / 256.0f)), 1e-8f);\n\
                 }}\n\
                 __syncthreads();\n\
                 const float rms_r = s_rms;\n\
                 const float s_cand = fmaxf(__half2float(__float2half_rn(rms_r * {init_mult})), 1e-7f);\n\
                 #pragma unroll\n\
                 for (uint32_t j = 0u; j < 4u; ++j) {{\n\
                     *reinterpret_cast<float4*>(&s_dp[0][tid * 16u + j * 4u]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n\
                 }}\n\
                 __syncthreads();\n\
                 uint32_t cur_buf = 0u;\n\
                 #pragma unroll 1\n\
                 for (int t = 31; t >= 0; --t) {{\n\
                     viterbi_step(static_cast<uint32_t>(t), s_cand, s_dp[cur_buf], s_dp[cur_buf ^ 1u], my_bp);\n\
                     cur_buf ^= 1u;\n\
                 }}\n\
                 #pragma unroll 1\n\
                 for (int t = 255; t >= 0; --t) {{\n\
                     viterbi_step(static_cast<uint32_t>(t), s_cand, s_dp[cur_buf], s_dp[cur_buf ^ 1u], my_bp + static_cast<uint32_t>(t) * 256u);\n\
                     cur_buf ^= 1u;\n\
                 }}\n\
                 float bc = s_dp[0][tid * 16u];\n\
                 uint32_t bs = tid * 16u;\n\
                 #pragma unroll\n\
                 for (uint32_t j = 1u; j < 16u; ++j) {{\n\
                     const float v = s_dp[0][tid * 16u + j];\n\
                     if (v < bc) {{ bc = v; bs = tid * 16u + j; }}\n\
                 }}\n\
                 #pragma unroll\n\
                 for (int m = 16; m >= 1; m >>= 1) {{\n\
                     const float oc = __shfl_xor_sync(0xffffffffu, bc, m);\n\
                     const uint32_t os = __shfl_xor_sync(0xffffffffu, bs, m);\n\
                     if (oc < bc || (oc == bc && os < bs)) {{ bc = oc; bs = os; }}\n\
                 }}\n\
                 if (lane == 0u) {{ s_red_min[warp] = bc; s_red_idx[warp] = bs; }}\n\
                 __syncthreads();\n\
                 if (tid == 0u) {{\n\
                     float mb = s_red_min[0]; uint32_t ms = s_red_idx[0];\n\
                     #pragma unroll\n\
                     for (int i = 1; i < 8; ++i) {{\n\
                         if (s_red_min[i] < mb || (s_red_min[i] == mb && s_red_idx[i] < ms)) {{ mb = s_red_min[i]; ms = s_red_idx[i]; }}\n\
                     }}\n\
                     uint32_t cur = ms;\n\
                     #pragma unroll 1\n\
                     for (uint32_t t = 0u; t < 256u; ++t) {{\n\
                         s_states[t] = static_cast<uint16_t>(cur);\n\
                         const uint32_t k_t = ((t & 1u) == 0u) ? kLo : kHi;\n\
                         const uint32_t lo = cur >> k_t;\n\
                         cur = (read_bp(my_bp + t * 256u, k_t, lo) << (kS - k_t)) | lo;\n\
                     }}\n\
                     s_need_seam = (cur != ms) ? 1u : 0u;\n\
                 }}\n\
                 __syncthreads();\n\
                 if (s_need_seam != 0u) {{\n\
                     const uint32_t s24 = s_states[24];\n\
                     #pragma unroll\n\
                     for (uint32_t j = 0u; j < 4u; ++j) {{\n\
                         *reinterpret_cast<float4*>(&s_dp[0][tid * 16u + j * 4u]) = make_float4(3.402823466e38f, 3.402823466e38f, 3.402823466e38f, 3.402823466e38f);\n\
                     }}\n\
                     __syncthreads();\n\
                     if (tid == 0u) s_dp[0][s24] = 0.0f;\n\
                     __syncthreads();\n\
                     uint32_t sb = 0u;\n\
                     #pragma unroll 1\n\
                     for (uint32_t step = 0u; step < 48u; ++step) {{\n\
                         const uint32_t t = (23u + 256u - step) & 255u;\n\
                         viterbi_step(t, s_cand, s_dp[sb], s_dp[sb ^ 1u], my_bp + step * 256u);\n\
                         sb ^= 1u;\n\
                     }}\n\
                     if (tid == 0u) {{\n\
                         uint32_t cur = s_states[232];\n\
                         #pragma unroll 1\n\
                         for (int step = 47; step >= 0; --step) {{\n\
                             const uint32_t t = (23u + 256u - static_cast<uint32_t>(step)) & 255u;\n\
                             s_states[t] = static_cast<uint16_t>(cur);\n\
                             const uint32_t k_t = ((t & 1u) == 0u) ? kLo : kHi;\n\
                             const uint32_t lo = cur >> k_t;\n\
                             cur = (read_bp(my_bp + static_cast<uint32_t>(step) * 256u, k_t, lo) << (kS - k_t)) | lo;\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                 }}\n\
                 const float qv = siphon_t16_cuda::t16_gauss_unit_f32(s_states[tid]);\n\
                 const float wl = wt_val * l_diag;\n\
                 const float ql = qv * l_diag;\n\
                 float num = wl * ql, den = ql * ql;\n\
                 #pragma unroll\n\
                 for (int m = 16; m >= 1; m >>= 1) {{\n\
                     num += __shfl_xor_sync(0xffffffffu, num, m);\n\
                     den += __shfl_xor_sync(0xffffffffu, den, m);\n\
                 }}\n\
                 if (lane == 0u) {{ s_red_num[warp] = num; s_red_den[warp] = den; }}\n\
                 __syncthreads();\n\
                 if (tid == 0u) {{\n\
                     const float num_tot = s_red_num[0] + s_red_num[1] + s_red_num[2] + s_red_num[3] + s_red_num[4] + s_red_num[5] + s_red_num[6] + s_red_num[7];\n\
                     const float den_tot = s_red_den[0] + s_red_den[1] + s_red_den[2] + s_red_den[3] + s_red_den[4] + s_red_den[5] + s_red_den[6] + s_red_den[7];\n\
                     const float sc_f = (den_tot > 1e-12f) ? (num_tot / den_tot) : rms_r;\n\
                     const uint64_t sc_off = static_cast<uint64_t>(g_row) * n_chunks + cidx;\n\
                     if (out_ue4m4) {{\n\
                         const uint8_t b = siphon_t16_cuda::t16_f32_to_ue4m4(sc_f);\n\
                         s_best_sc = siphon_t16_cuda::t16_ue4m4_to_f16_bits(b);\n\
                         reinterpret_cast<uint8_t*>(scales_out)[sc_off] = b;\n\
                     }} else {{\n\
                         const __half sc_h = __float2half_rn(sc_f);\n\
                         s_best_sc = __half_as_ushort(sc_h);\n\
                         scales_out[sc_off] = sc_h;\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
                 uint8_t* dst = codes_out + (static_cast<uint64_t>(g_row) * n_chunks + cidx) * {ch_bytes}ull;\n\
                 if (tid < 16u) {{\n\
                     uint64_t acc = 0ull;\n\
                     uint32_t bp_off = 0u;\n\
                     #pragma unroll\n\
                     for (uint32_t i = 0u; i < 16u; ++i) {{\n\
                         const uint32_t k_t = ((i & 1u) == 0u) ? kLo : kHi;\n\
                         const uint32_t u = static_cast<uint32_t>(s_states[tid * 16u + i]) & ((1u << k_t) - 1u);\n\
                         acc |= static_cast<uint64_t>(u) << bp_off;\n\
                         bp_off += k_t;\n\
                     }}\n\
                     #pragma unroll\n\
                     for (uint32_t b = 0u; b < {k_bits}u; ++b) {{\n\
                         dst[tid * {k_bits}u + b] = static_cast<uint8_t>((acc >> (b * 8u)) & 0xffull);\n\
                     }}\n\
                 }}\n\
                 if (e_orig_out != nullptr) {{\n\
                     const float s_fin = __half2float(__ushort_as_half(s_best_sc));\n\
                     e_orig_out[static_cast<uint64_t>(g_row) * 256ull + tid] = fmaf(qv, s_fin, -w_raw);\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

/// Emits a zero-spill CUDA CSR multi-token (`T_TILE=6`) weight-reuse Gate+Up+SwiGLU kernel for
/// `T16` (`0 B` LUT, `S=10`, `MUL=0x9597`, `k_bits in {3, 4, 5, 6, 7}` -> `48 / 64 / 80 / 96 / 112 B`
/// per 256-weight chunk), using on-the-fly per-256-chunk symmetric `int8` activation quantization
/// and hardware `__dp4a` with exact `bf16` activation ABI parity to `laminar_moe_qtip_v2_k*`.
#[cfg(feature = "backend-cuda")]
#[expect(
    clippy::too_many_lines,
    reason = "Zero-spill CUDA CSR Gate+Up+SwiGLU with bc==1 hoisted-i8 pipelined prefetch and bc>1 T_TILE=6 __dp4a."
)]
pub(crate) fn emit_t16_moe_gate_up_swiglu_csr_cuda(
    out: &mut String,
    sym: &str,
    k_bits: u32,
    sig: &str,
    attrs: &str,
    inter_dim: usize,
    top_k: usize,
) -> [u32; 3] {
    let (max_cnt, sq_cols) = t16_chunk_tile(k_bits);
    let u4_pc = k_bits;
    let ch_bytes = u64::from(16u32 * k_bits);
    let launch_attrs = if attrs.is_empty() {
        "__launch_bounds__(128, 6)"
    } else {
        attrs
    };
    let _ = writeln!(
        out,
        "\n// T16 (K={k_bits}, S=10, 0B LUT, {ch_bytes}B/256w) CSR Multi-Token (T_TILE=6) __dp4a Gate+Up+SwiGLU\n\
         extern \"C\" __global__ {launch_attrs} void {sym}(\n    {sig}\n) {{\n\
             (void)cb_u8;\n\
             const uint32_t u = blockIdx.y;\n\
             if (u >= num_unique_out[0] || num_tokens == 0u || topk == 0u) return;\n\
             const uint32_t start = csr_offsets[u], end = csr_offsets[u + 1u];\n\
             if (start >= end) return;\n\
             __shared__ uint2 s_xi8[24][32]; __shared__ float s_xsc[24][4];\n\
             __shared__ uint4 s_qg[4][{sq_cols}], s_qu[4][{sq_cols}];\n\
             __shared__ uint16_t s_gs[4][32], s_us[4][32]; __shared__ uint32_t s_ts[6]; __shared__ uint64_t s_xoff[6];\n\
             __shared__ uint8_t s_glut[256];\n\
             const uint32_t tid = threadIdx.x, warp_id = tid >> 5u, lane = tid & 31u;\n\
             const uint32_t out_n = blockIdx.x * 4u + warp_id, expert_id = unique_expert_ids[u], n_chunks = hidden_dim >> 8u;\n\
             const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;\n\
             const bool is_gauss_s10 = (group_shift & 0x40000000u) != 0u;\n\
             const bool is_gauss_s12 = (group_shift & 0x20000000u) != 0u;\n\
             const bool is_gauss = is_gauss_s10 || is_gauss_s12;\n\
             const uint32_t st_mask = is_gauss_s12 ? 0xfffu : 0x3ffu;\n\
             const float inv_rms = is_gauss ? siphon_t16_cuda::kT16GaussInvRms : siphon_t16_cuda::kT16InvRms;\n\
             const uint32_t gshift = group_shift & 0x1fffffffu;\n\
             if (is_gauss) {{\n\
                 s_glut[tid] = static_cast<uint8_t>(siphon_t16_cuda::kT16GaussLutI8[tid]);\n\
                 s_glut[tid + 128u] = static_cast<uint8_t>(siphon_t16_cuda::kT16GaussLutI8[tid + 128u]);\n\
                 __syncthreads();\n\
             }}\n\
             const bool n_ok = (out_n < inter_dim), fast_sc = (gshift >= 6u && gshift <= 8u);\n\
             constexpr uint32_t max_cnt = {max_cnt}u;\n\
             const uint64_t row_bytes = static_cast<uint64_t>(n_chunks) * {ch_bytes}ull, row_scales = static_cast<uint64_t>(hidden_dim >> gshift);\n\
             const uint64_t row_scale_bytes = is_ue4m4 ? row_scales : (row_scales << 1ull);\n\
             const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(inter_dim) + (n_ok ? static_cast<uint64_t>(out_n) : 0ull);\n\
             const uint8_t *gq_ptr = w_gate_q + expert_row * row_bytes, *uq_ptr = w_up_q + expert_row * row_bytes;\n\
             const uint8_t *gs_ptr = reinterpret_cast<const uint8_t*>(w_gate_s) + expert_row * row_scale_bytes, *us_ptr = reinterpret_cast<const uint8_t*>(w_up_s) + expert_row * row_scale_bytes;\n\
             auto ld_sc = [&](const uint16_t* s_arr, const uint8_t* ptr, uint32_t ls, uint32_t c0) -> float {{\n\
                 return fast_sc ? __half2float(__ushort_as_half(s_arr[ls])) : siphon_t16_cuda::t16_load_scale_f32(ptr, (c0 + lane * 8u) >> gshift, is_ue4m4);\n\
             }};\n\
             auto decode4 = [&](uint32_t win) -> int32_t {{\n\
                 return static_cast<int32_t>(is_gauss\n\
                     ? siphon_t16_cuda::t16_gauss_decode4_i8<{k_bits}u>(win, st_mask, s_glut)\n\
                     : siphon_t16_cuda::t16_s10_decode4_i8<{k_bits}u>(win));\n\
             }};\n\
             auto quant_x_chunk = [&](const __nv_bfloat16* x_ptr, uint32_t c0, uint32_t slot) {{\n\
                 float xsc = 0.0f;\n\
                 uint2 qv;\n\
                 if (pre_rotated != 0u) {{\n\
                     qv = siphon_t16_cuda::t16_quant_bf16u4_to_i8x8_warp(__ldg(reinterpret_cast<const uint4*>(x_ptr + c0 + lane * 8u)), inv_rms, xsc);\n\
                 }} else {{\n\
                     float rx[8]; siphon_moe_cuda::load_bf16x8(x_ptr + c0 + lane * 8u, rx);\n\
                     siphon_moe_cuda::fwht256_warp(rx, lane);\n\
                     qv = siphon_t16_cuda::t16_quant_f32x8_to_i8x8_warp(rx, inv_rms, xsc);\n\
                 }}\n\
                 s_xi8[slot][lane] = qv;\n\
                 if ((lane & 7u) == 0u) s_xsc[slot][lane >> 3u] = xsc;\n\
             }};\n\
             uint32_t p = start + blockIdx.z * 6u;\n\
             if (p >= end) return;\n\
             while (p < end) {{\n\
                 const uint32_t bc = (end - p >= 6u) ? 6u : (end - p);\n\
                 if (bc == 1u) {{\n\
                     const uint32_t ts0 = sorted_tok_slot[p], first_cnt = (n_chunks >= max_cnt) ? max_cnt : n_chunks;\n\
                     const __nv_bfloat16* x0 = x + static_cast<uint64_t>(ts0 / topk) * static_cast<uint64_t>(hidden_dim);\n\
                     const bool hoist_x = (n_chunks <= 24u);\n\
                     if (hoist_x) {{\n\
                         for (uint32_t ck = warp_id; ck < n_chunks; ck += 4u) quant_x_chunk(x0, ck << 8u, ck);\n\
                         __syncthreads();\n\
                     }}\n\
                     float ag0 = 0.0f, au0 = 0.0f; uint4 g_cur = make_uint4(0u, 0u, 0u, 0u), u_cur = make_uint4(0u, 0u, 0u, 0u); uint16_t gs_cur = 0u, us_cur = 0u;\n\
                     if (n_ok) {{\n\
                         if (lane < first_cnt * {u4_pc}u) {{ g_cur = siphon_moe_cuda::load_weight_u4(gq_ptr + static_cast<uint64_t>(lane) * 16ull); u_cur = siphon_moe_cuda::load_weight_u4(uq_ptr + static_cast<uint64_t>(lane) * 16ull); }}\n\
                         if (fast_sc && lane < ((first_cnt << 8u) >> gshift)) {{ gs_cur = siphon_t16_cuda::t16_load_scale_u16(gs_ptr, lane, is_ue4m4); us_cur = siphon_t16_cuda::t16_load_scale_u16(us_ptr, lane, is_ue4m4); }}\n\
                     }}\n\
                     for (uint32_t ch = 0u; ch < n_chunks; ch += max_cnt) {{\n\
                         const uint32_t cnt = (n_chunks - ch >= max_cnt) ? max_cnt : (n_chunks - ch);\n\
                         if (!hoist_x) for (uint32_t ck = warp_id; ck < cnt; ck += 4u) quant_x_chunk(x0, (ch + ck) << 8u, ck);\n\
                         if (n_ok) {{\n\
                             if (lane < cnt * {u4_pc}u) {{ s_qg[warp_id][lane] = g_cur; s_qu[warp_id][lane] = u_cur; }}\n\
                             if (fast_sc && lane < ((cnt << 8u) >> gshift)) {{ s_gs[warp_id][lane] = gs_cur; s_us[warp_id][lane] = us_cur; }}\n\
                         }}\n\
                         if (hoist_x) __syncwarp(); else __syncthreads();\n\
                         if (n_ok && ch + max_cnt < n_chunks) {{\n\
                             const uint32_t next_cnt = (n_chunks - (ch + max_cnt) >= max_cnt) ? max_cnt : (n_chunks - (ch + max_cnt));\n\
                             if (lane < next_cnt * {u4_pc}u) {{\n\
                                 const uint64_t q_off = static_cast<uint64_t>(ch + max_cnt) * {ch_bytes}ull + static_cast<uint64_t>(lane) * 16ull;\n\
                                 g_cur = siphon_moe_cuda::load_weight_u4(gq_ptr + q_off); u_cur = siphon_moe_cuda::load_weight_u4(uq_ptr + q_off);\n\
                             }}\n\
                             if (fast_sc && lane < ((next_cnt << 8u) >> gshift)) {{\n\
                                 const uint32_t s_base = ((ch + max_cnt) << 8u) >> gshift;\n\
                                 gs_cur = siphon_t16_cuda::t16_load_scale_u16(gs_ptr, s_base + lane, is_ue4m4); us_cur = siphon_t16_cuda::t16_load_scale_u16(us_ptr, s_base + lane, is_ue4m4);\n\
                             }}\n\
                         }}\n\
                         if (n_ok) {{\n\
                             #pragma unroll 1\n\
                             for (uint32_t k = 0u; k < cnt; ++k) {{\n\
                                 const uint32_t c0 = (ch + k) << 8u, ls = ((k << 8u) + lane * 8u) >> gshift, xs = hoist_x ? (ch + k) : k;\n\
                                 const uint2 xv = s_xi8[xs][lane]; const float xsc = s_xsc[xs][lane >> 3u];\n\
                                 uint32_t g0, g1, u0, u1;\n\
                                 siphon_t16_cuda::t16_s10_extract_pair<{k_bits}u>(reinterpret_cast<const uint32_t*>(&s_qg[warp_id][k * {u4_pc}u]), lane, g0, g1);\n\
                                 int32_t dg = __dp4a(decode4(g0), static_cast<int32_t>(xv.x), 0);\n\
                                 dg = __dp4a(decode4(g1), static_cast<int32_t>(xv.y), dg);\n\
                                 ag0 = fmaf(static_cast<float>(dg), ld_sc(s_gs[warp_id], gs_ptr, ls, c0) * xsc, ag0);\n\
                                 siphon_t16_cuda::t16_s10_extract_pair<{k_bits}u>(reinterpret_cast<const uint32_t*>(&s_qu[warp_id][k * {u4_pc}u]), lane, u0, u1);\n\
                                 int32_t du = __dp4a(decode4(u0), static_cast<int32_t>(xv.x), 0);\n\
                                 du = __dp4a(decode4(u1), static_cast<int32_t>(xv.y), du);\n\
                                 au0 = fmaf(static_cast<float>(du), ld_sc(s_us[warp_id], us_ptr, ls, c0) * xsc, au0);\n\
                             }}\n\
                         }}\n\
                         if (hoist_x) __syncwarp(); else __syncthreads();\n\
                     }}\n\
                     if (n_ok) {{\n\
                         ag0 = siphon_dsl::warp_sum_f32(ag0); au0 = siphon_dsl::warp_sum_f32(au0);\n\
                         if (lane == 0u) {{\n\
                             if (swiglu_limit > 0.0f) {{ ag0 = fminf(ag0, swiglu_limit); au0 = fminf(fmaxf(au0, -swiglu_limit), swiglu_limit); }}\n\
                             expert_hidden[static_cast<uint64_t>(ts0) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag0) * au0);\n\
                         }}\n\
                     }}\n\
                     if (hoist_x) __syncthreads();\n\
                 }} else {{\n\
                     if (tid < bc) {{ const uint32_t ts = sorted_tok_slot[p + tid]; s_ts[tid] = ts; s_xoff[tid] = static_cast<uint64_t>(ts / topk) * static_cast<uint64_t>(hidden_dim); }}\n\
                     __syncthreads();\n\
                     float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f, ag4 = 0.0f, ag5 = 0.0f;\n\
                     float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f, au4 = 0.0f, au5 = 0.0f;\n\
                     const uint32_t first_cnt = (n_chunks >= max_cnt) ? max_cnt : n_chunks;\n\
                     uint4 g_cur = make_uint4(0u, 0u, 0u, 0u), u_cur = make_uint4(0u, 0u, 0u, 0u);\n\
                     uint16_t gs_cur = 0u, us_cur = 0u;\n\
                     if (n_ok) {{\n\
                         if (lane < first_cnt * {u4_pc}u) {{ g_cur = siphon_moe_cuda::load_weight_u4(gq_ptr + static_cast<uint64_t>(lane) * 16ull); u_cur = siphon_moe_cuda::load_weight_u4(uq_ptr + static_cast<uint64_t>(lane) * 16ull); }}\n\
                         if (fast_sc && lane < ((first_cnt << 8u) >> gshift)) {{ gs_cur = siphon_t16_cuda::t16_load_scale_u16(gs_ptr, lane, is_ue4m4); us_cur = siphon_t16_cuda::t16_load_scale_u16(us_ptr, lane, is_ue4m4); }}\n\
                     }}\n\
                     const uint32_t max_sub = 24u / bc;\n\
                     for (uint32_t ch = 0u; ch < n_chunks; ch += max_cnt) {{\n\
                         const uint32_t cnt = (n_chunks - ch >= max_cnt) ? max_cnt : (n_chunks - ch);\n\
                         if (n_ok) {{\n\
                             if (lane < cnt * {u4_pc}u) {{ s_qg[warp_id][lane] = g_cur; s_qu[warp_id][lane] = u_cur; }}\n\
                             if (fast_sc && lane < ((cnt << 8u) >> gshift)) {{ s_gs[warp_id][lane] = gs_cur; s_us[warp_id][lane] = us_cur; }}\n\
                         }}\n\
                         if (n_ok && ch + max_cnt < n_chunks) {{\n\
                             const uint32_t next_cnt = (n_chunks - (ch + max_cnt) >= max_cnt) ? max_cnt : (n_chunks - (ch + max_cnt));\n\
                             if (lane < next_cnt * {u4_pc}u) {{\n\
                                 const uint64_t q_off = static_cast<uint64_t>(ch + max_cnt) * {ch_bytes}ull + static_cast<uint64_t>(lane) * 16ull;\n\
                                 g_cur = siphon_moe_cuda::load_weight_u4(gq_ptr + q_off); u_cur = siphon_moe_cuda::load_weight_u4(uq_ptr + q_off);\n\
                             }}\n\
                             if (fast_sc && lane < ((next_cnt << 8u) >> gshift)) {{\n\
                                 const uint32_t s_base = ((ch + max_cnt) << 8u) >> gshift;\n\
                                 gs_cur = siphon_t16_cuda::t16_load_scale_u16(gs_ptr, s_base + lane, is_ue4m4); us_cur = siphon_t16_cuda::t16_load_scale_u16(us_ptr, s_base + lane, is_ue4m4);\n\
                             }}\n\
                         }}\n\
                         for (uint32_t k0 = 0u; k0 < cnt; k0 += max_sub) {{\n\
                             const uint32_t sub = (cnt - k0 >= max_sub) ? max_sub : (cnt - k0);\n\
                             const uint32_t tot_q = sub * bc;\n\
                             for (uint32_t qi = warp_id; qi < tot_q; qi += 4u) {{\n\
                                 const uint32_t dk = qi / bc, sl = qi - dk * bc;\n\
                                 quant_x_chunk(x + s_xoff[sl], (ch + k0 + dk) << 8u, qi);\n\
                             }}\n\
                             __syncthreads();\n\
                             if (n_ok) {{\n\
                                 #pragma unroll 1\n\
                                 for (uint32_t dk = 0u; dk < sub; ++dk) {{\n\
                                     const uint32_t k = k0 + dk, c0 = (ch + k) << 8u, ls = ((k << 8u) + lane * 8u) >> gshift, qb = dk * bc;\n\
                                     uint32_t g0, g1, u0, u1;\n\
                                     siphon_t16_cuda::t16_s10_extract_pair<{k_bits}u>(reinterpret_cast<const uint32_t*>(&s_qg[warp_id][k * {u4_pc}u]), lane, g0, g1);\n\
                                     const int32_t wg0 = decode4(g0);\n\
                                     const int32_t wg1 = decode4(g1);\n\
                                     const float gsc = ld_sc(s_gs[warp_id], gs_ptr, ls, c0);\n\
                                     auto dot_acc = [&](uint32_t ti, int32_t w0, int32_t w1, float wsc, float acc) -> float {{\n\
                                         const uint32_t slot = qb + ti;\n\
                                         const uint2 xv = s_xi8[slot][lane];\n\
                                         int32_t d = __dp4a(w0, static_cast<int32_t>(xv.x), 0);\n\
                                         d = __dp4a(w1, static_cast<int32_t>(xv.y), d);\n\
                                         return fmaf(static_cast<float>(d), wsc * s_xsc[slot][lane >> 3u], acc);\n\
                                     }};\n\
                                     ag0 = dot_acc(0u, wg0, wg1, gsc, ag0); ag1 = dot_acc(1u, wg0, wg1, gsc, ag1);\n\
                                     if (bc >= 3u) ag2 = dot_acc(2u, wg0, wg1, gsc, ag2); if (bc >= 4u) ag3 = dot_acc(3u, wg0, wg1, gsc, ag3);\n\
                                     if (bc >= 5u) ag4 = dot_acc(4u, wg0, wg1, gsc, ag4); if (bc >= 6u) ag5 = dot_acc(5u, wg0, wg1, gsc, ag5);\n\
                                     siphon_t16_cuda::t16_s10_extract_pair<{k_bits}u>(reinterpret_cast<const uint32_t*>(&s_qu[warp_id][k * {u4_pc}u]), lane, u0, u1);\n\
                                     const int32_t wu0 = decode4(u0);\n\
                                     const int32_t wu1 = decode4(u1);\n\
                                     const float usc = ld_sc(s_us[warp_id], us_ptr, ls, c0);\n\
                                     au0 = dot_acc(0u, wu0, wu1, usc, au0); au1 = dot_acc(1u, wu0, wu1, usc, au1);\n\
                                     if (bc >= 3u) au2 = dot_acc(2u, wu0, wu1, usc, au2); if (bc >= 4u) au3 = dot_acc(3u, wu0, wu1, usc, au3);\n\
                                     if (bc >= 5u) au4 = dot_acc(4u, wu0, wu1, usc, au4); if (bc >= 6u) au5 = dot_acc(5u, wu0, wu1, usc, au5);\n\
                                 }}\n\
                             }}\n\
                             __syncthreads();\n\
                         }}\n\
                     }}\n\
                     if (n_ok) {{\n\
                         auto finish_tok = [&](uint32_t ti, float ag, float au) {{\n\
                             ag = siphon_dsl::warp_sum_f32(ag); au = siphon_dsl::warp_sum_f32(au);\n\
                             if (lane == 0u) {{\n\
                                 if (swiglu_limit > 0.0f) {{ ag = fminf(ag, swiglu_limit); au = fminf(fmaxf(au, -swiglu_limit), swiglu_limit); }}\n\
                                 expert_hidden[static_cast<uint64_t>(s_ts[ti]) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag) * au);\n\
                             }}\n\
                         }};\n\
                         finish_tok(0u, ag0, au0); finish_tok(1u, ag1, au1);\n\
                         if (bc >= 3u) finish_tok(2u, ag2, au2); if (bc >= 4u) finish_tok(3u, ag3, au3);\n\
                         if (bc >= 5u) finish_tok(4u, ag4, au4); if (bc >= 6u) finish_tok(5u, ag5, au5);\n\
                     }}\n\
                     __syncthreads();\n\
                 }}\n\
                 p += gridDim.z * 6u;\n\
             }}\n\
         }}\n\
         \n\
         // T16 (K={k_bits}, {ch_bytes}B/256w) Full-MLP B=1 Decode Gate+Up+SwiGLU (hoisted x0 quant across multi-expert loop, 30-32 lane uint4 MLP, decoupled warps)\n\
         extern \"C\" __global__ __launch_bounds__(128, 6) void {sym}_b1(\n    {sig}\n) {{\n\
             (void)cb_u8;\n\
             const uint32_t n_uniq = num_unique_out[0];\n\
             if (n_uniq == 0u || blockIdx.y >= n_uniq || num_tokens == 0u || topk == 0u) return;\n\
             constexpr uint32_t kB1MaxCnt = (32u / {u4_pc}u);\n\
             constexpr uint32_t kB1SqCols = kB1MaxCnt * {u4_pc}u;\n\
             constexpr uint32_t kB1MaxSc = (kB1MaxCnt << 2u);\n\
             constexpr uint32_t kHoistMax = 24u;\n\
             __shared__ uint2 s_xi8[kHoistMax][32]; __shared__ float s_xsc[kHoistMax][4];\n\
             __shared__ uint4 s_qg[4][kB1SqCols], s_qu[4][kB1SqCols];\n\
             __shared__ uint16_t s_gs[4][kB1MaxSc], s_us[4][kB1MaxSc];\n\
             __shared__ uint8_t s_glut[256];\n\
             const uint32_t tid = threadIdx.x, warp_id = tid >> 5u, lane = tid & 31u;\n\
             const uint32_t out_n = blockIdx.x * 4u + warp_id, n_chunks = hidden_dim >> 8u;\n\
             const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;\n\
             const bool is_gauss_s10 = (group_shift & 0x40000000u) != 0u;\n\
             const bool is_gauss_s12 = (group_shift & 0x20000000u) != 0u;\n\
             const bool is_gauss = is_gauss_s10 || is_gauss_s12;\n\
             const uint32_t st_mask = is_gauss_s12 ? 0xfffu : 0x3ffu;\n\
             const float inv_rms = is_gauss ? siphon_t16_cuda::kT16GaussInvRms : siphon_t16_cuda::kT16InvRms;\n\
             const uint32_t gshift = group_shift & 0x1fffffffu;\n\
             if (is_gauss) {{\n\
                 s_glut[tid] = static_cast<uint8_t>(siphon_t16_cuda::kT16GaussLutI8[tid]);\n\
                 s_glut[tid + 128u] = static_cast<uint8_t>(siphon_t16_cuda::kT16GaussLutI8[tid + 128u]);\n\
             }}\n\
             const bool n_ok = (out_n < inter_dim), fast_sc = (gshift >= 6u && gshift <= 8u), hoist_x = (n_chunks <= kHoistMax);\n\
             const uint64_t row_bytes = static_cast<uint64_t>(n_chunks) * {ch_bytes}ull, row_scales = static_cast<uint64_t>(hidden_dim >> gshift);\n\
             const uint64_t row_scale_bytes = is_ue4m4 ? row_scales : (row_scales << 1ull);\n\
             auto quant_x_ptr = [&](const __nv_bfloat16* x_src, uint32_t c0, uint32_t slot) {{\n\
                 float xsc = 0.0f; uint2 qv;\n\
                 if (pre_rotated != 0u) {{\n\
                     qv = siphon_t16_cuda::t16_quant_bf16u4_to_i8x8_warp(*reinterpret_cast<const uint4*>(x_src + c0 + lane * 8u), inv_rms, xsc);\n\
                 }} else {{\n\
                     float rx[8]; siphon_moe_cuda::load_bf16x8(x_src + c0 + lane * 8u, rx);\n\
                     siphon_moe_cuda::fwht256_warp(rx, lane);\n\
                     qv = siphon_t16_cuda::t16_quant_f32x8_to_i8x8_warp(rx, inv_rms, xsc);\n\
                 }}\n\
                 s_xi8[slot][lane] = qv;\n\
                 if ((lane & 7u) == 0u) s_xsc[slot][lane >> 3u] = xsc;\n\
             }};\n\
             const uint32_t first_cnt = (n_chunks >= kB1MaxCnt) ? kB1MaxCnt : n_chunks;\n\
             if (num_tokens == 1u && hoist_x && gshift == 8u && is_gauss && !is_ue4m4 && n_chunks <= kB1MaxSc) {{\n\
                 for (uint32_t ck = warp_id; ck < n_chunks; ck += 4u) quant_x_ptr(x, ck << 8u, ck);\n\
                 __syncthreads();\n\
                 if (!n_ok) return;\n\
                 for (uint32_t u = blockIdx.y; u < n_uniq; u += gridDim.y) {{\n\
                     const uint32_t start = csr_offsets[u];\n\
                     if (start >= csr_offsets[u + 1u]) continue;\n\
                     const uint32_t ts0 = sorted_tok_slot[start];\n\
                     const uint32_t expert_id = unique_expert_ids[u];\n\
                     const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(inter_dim) + static_cast<uint64_t>(out_n);\n\
                     const uint8_t *gq_ptr = w_gate_q + expert_row * row_bytes, *uq_ptr = w_up_q + expert_row * row_bytes;\n\
                     const uint16_t *gs_ptr = reinterpret_cast<const uint16_t*>(w_gate_s) + expert_row * row_scales;\n\
                     const uint16_t *us_ptr = reinterpret_cast<const uint16_t*>(w_up_s) + expert_row * row_scales;\n\
                     uint4 g_cur = make_uint4(0u, 0u, 0u, 0u), u_cur = make_uint4(0u, 0u, 0u, 0u);\n\
                     if (lane < first_cnt * {u4_pc}u) {{\n\
                         g_cur = siphon_t16_cuda::t16_load_weight_u4_stream(gq_ptr + static_cast<uint64_t>(lane) * 16ull);\n\
                         u_cur = siphon_t16_cuda::t16_load_weight_u4_stream(uq_ptr + static_cast<uint64_t>(lane) * 16ull);\n\
                     }}\n\
                     if (lane < n_chunks) {{ s_gs[warp_id][lane] = __ldg(gs_ptr + lane); s_us[warp_id][lane] = __ldg(us_ptr + lane); }}\n\
                     float ag0 = 0.0f, au0 = 0.0f;\n\
                     for (uint32_t ch = 0u; ch < n_chunks; ch += kB1MaxCnt) {{\n\
                         const uint32_t cnt = (n_chunks - ch >= kB1MaxCnt) ? kB1MaxCnt : (n_chunks - ch);\n\
                         if (lane < cnt * {u4_pc}u) {{ s_qg[warp_id][lane] = g_cur; s_qu[warp_id][lane] = u_cur; }}\n\
                         __syncwarp();\n\
                         if (ch + kB1MaxCnt < n_chunks) {{\n\
                             const uint32_t next_cnt = (n_chunks - (ch + kB1MaxCnt) >= kB1MaxCnt) ? kB1MaxCnt : (n_chunks - (ch + kB1MaxCnt));\n\
                             if (lane < next_cnt * {u4_pc}u) {{\n\
                                 const uint64_t q_off = static_cast<uint64_t>(ch + kB1MaxCnt) * {ch_bytes}ull + static_cast<uint64_t>(lane) * 16ull;\n\
                                 g_cur = siphon_t16_cuda::t16_load_weight_u4_stream(gq_ptr + q_off);\n\
                                 u_cur = siphon_t16_cuda::t16_load_weight_u4_stream(uq_ptr + q_off);\n\
                             }}\n\
                         }}\n\
                         #pragma unroll 1\n\
                         for (uint32_t k = 0u; k < cnt; ++k) {{\n\
                             const uint2 xv = s_xi8[ch + k][lane]; const float xsc = s_xsc[ch + k][lane >> 3u];\n\
                             const float gsc = __half2float(__ushort_as_half(s_gs[warp_id][ch + k]));\n\
                             const float usc = __half2float(__ushort_as_half(s_us[warp_id][ch + k]));\n\
                             uint32_t g0, g1, u0, u1;\n\
                             siphon_t16_cuda::t16_s10_extract_pair<{k_bits}u>(reinterpret_cast<const uint32_t*>(&s_qg[warp_id][k * {u4_pc}u]), lane, g0, g1);\n\
                             siphon_t16_cuda::t16_s10_extract_pair<{k_bits}u>(reinterpret_cast<const uint32_t*>(&s_qu[warp_id][k * {u4_pc}u]), lane, u0, u1);\n\
                             int32_t dg = __dp4a(static_cast<int32_t>(siphon_t16_cuda::t16_gauss_decode4_i8<{k_bits}u>(g0, st_mask, s_glut)), static_cast<int32_t>(xv.x), 0);\n\
                             dg = __dp4a(static_cast<int32_t>(siphon_t16_cuda::t16_gauss_decode4_i8<{k_bits}u>(g1, st_mask, s_glut)), static_cast<int32_t>(xv.y), dg);\n\
                             ag0 = fmaf(static_cast<float>(dg), gsc * xsc, ag0);\n\
                             int32_t du = __dp4a(static_cast<int32_t>(siphon_t16_cuda::t16_gauss_decode4_i8<{k_bits}u>(u0, st_mask, s_glut)), static_cast<int32_t>(xv.x), 0);\n\
                             du = __dp4a(static_cast<int32_t>(siphon_t16_cuda::t16_gauss_decode4_i8<{k_bits}u>(u1, st_mask, s_glut)), static_cast<int32_t>(xv.y), du);\n\
                             au0 = fmaf(static_cast<float>(du), usc * xsc, au0);\n\
                         }}\n\
                         __syncwarp();\n\
                     }}\n\
                     ag0 = siphon_dsl::warp_sum_f32(ag0); au0 = siphon_dsl::warp_sum_f32(au0);\n\
                     if (lane == 0u) {{\n\
                         if (swiglu_limit > 0.0f) {{ ag0 = fminf(ag0, swiglu_limit); au0 = fminf(fmaxf(au0, -swiglu_limit), swiglu_limit); }}\n\
                         expert_hidden[static_cast<uint64_t>(ts0) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag0) * au0);\n\
                     }}\n\
                 }}\n\
                 return;\n\
             }}\n\
             if (is_gauss) __syncthreads();\n\
             for (uint32_t u = blockIdx.y; u < n_uniq; u += gridDim.y) {{\n\
                 const uint32_t start = csr_offsets[u];\n\
                 if (start >= csr_offsets[u + 1u]) continue;\n\
                 const uint32_t ts0 = sorted_tok_slot[start];\n\
                 const uint32_t expert_id = unique_expert_ids[u];\n\
                 const __nv_bfloat16* x0 = x + static_cast<uint64_t>(ts0 / topk) * static_cast<uint64_t>(hidden_dim);\n\
                 const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(inter_dim) + (n_ok ? static_cast<uint64_t>(out_n) : 0ull);\n\
                 const uint8_t *gq_ptr = w_gate_q + expert_row * row_bytes, *uq_ptr = w_up_q + expert_row * row_bytes;\n\
                 const uint8_t *gs_ptr = reinterpret_cast<const uint8_t*>(w_gate_s) + expert_row * row_scale_bytes, *us_ptr = reinterpret_cast<const uint8_t*>(w_up_s) + expert_row * row_scale_bytes;\n\
                 uint4 g_cur = make_uint4(0u, 0u, 0u, 0u), u_cur = make_uint4(0u, 0u, 0u, 0u);\n\
                 if (n_ok && lane < first_cnt * {u4_pc}u) {{\n\
                     g_cur = siphon_t16_cuda::t16_load_weight_u4_stream(gq_ptr + static_cast<uint64_t>(lane) * 16ull);\n\
                     u_cur = siphon_t16_cuda::t16_load_weight_u4_stream(uq_ptr + static_cast<uint64_t>(lane) * 16ull);\n\
                 }}\n\
                 if (hoist_x) {{\n\
                     for (uint32_t ck = warp_id; ck < n_chunks; ck += 4u) quant_x_ptr(x0, ck << 8u, ck);\n\
                     __syncthreads();\n\
                 }}\n\
                 float ag0 = 0.0f, au0 = 0.0f;\n\
                 for (uint32_t ch = 0u; ch < n_chunks; ch += kB1MaxCnt) {{\n\
                     const uint32_t cnt = (n_chunks - ch >= kB1MaxCnt) ? kB1MaxCnt : (n_chunks - ch);\n\
                     if (!hoist_x) {{\n\
                         for (uint32_t ck = warp_id; ck < cnt; ck += 4u) quant_x_ptr(x0, (ch + ck) << 8u, ck);\n\
                     }}\n\
                     if (n_ok) {{\n\
                         if (lane < cnt * {u4_pc}u) {{ s_qg[warp_id][lane] = g_cur; s_qu[warp_id][lane] = u_cur; }}\n\
                         if (fast_sc) {{\n\
                             const uint32_t n_sc = (cnt << 8u) >> gshift, s_base = (ch << 8u) >> gshift;\n\
                             for (uint32_t si = lane; si < n_sc; si += 32u) {{\n\
                                 s_gs[warp_id][si] = siphon_t16_cuda::t16_load_scale_u16(gs_ptr, s_base + si, is_ue4m4);\n\
                                 s_us[warp_id][si] = siphon_t16_cuda::t16_load_scale_u16(us_ptr, s_base + si, is_ue4m4);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     if (hoist_x) __syncwarp(); else __syncthreads();\n\
                     if (n_ok && ch + kB1MaxCnt < n_chunks) {{\n\
                         const uint32_t next_cnt = (n_chunks - (ch + kB1MaxCnt) >= kB1MaxCnt) ? kB1MaxCnt : (n_chunks - (ch + kB1MaxCnt));\n\
                         if (lane < next_cnt * {u4_pc}u) {{\n\
                             const uint64_t q_off = static_cast<uint64_t>(ch + kB1MaxCnt) * {ch_bytes}ull + static_cast<uint64_t>(lane) * 16ull;\n\
                             g_cur = siphon_t16_cuda::t16_load_weight_u4_stream(gq_ptr + q_off); u_cur = siphon_t16_cuda::t16_load_weight_u4_stream(uq_ptr + q_off);\n\
                         }}\n\
                     }}\n\
                     if (n_ok) {{\n\
                         #pragma unroll 1\n\
                         for (uint32_t k = 0u; k < cnt; ++k) {{\n\
                             const uint32_t c0 = (ch + k) << 8u, ls = ((k << 8u) + lane * 8u) >> gshift, xs = hoist_x ? (ch + k) : k;\n\
                             const uint2 xv = s_xi8[xs][lane]; const float xsc = s_xsc[xs][lane >> 3u];\n\
                             const float gsc = fast_sc ? __half2float(__ushort_as_half(s_gs[warp_id][ls])) : siphon_t16_cuda::t16_load_scale_f32(gs_ptr, (c0 + lane * 8u) >> gshift, is_ue4m4);\n\
                             const float usc = fast_sc ? __half2float(__ushort_as_half(s_us[warp_id][ls])) : siphon_t16_cuda::t16_load_scale_f32(us_ptr, (c0 + lane * 8u) >> gshift, is_ue4m4);\n\
                             uint32_t g0, g1, u0, u1;\n\
                             siphon_t16_cuda::t16_s10_extract_pair<{k_bits}u>(reinterpret_cast<const uint32_t*>(&s_qg[warp_id][k * {u4_pc}u]), lane, g0, g1);\n\
                             int32_t dg = __dp4a(static_cast<int32_t>(is_gauss ? siphon_t16_cuda::t16_gauss_decode4_i8<{k_bits}u>(g0, st_mask, s_glut) : siphon_t16_cuda::t16_s10_decode4_i8<{k_bits}u>(g0)), static_cast<int32_t>(xv.x), 0);\n\
                             dg = __dp4a(static_cast<int32_t>(is_gauss ? siphon_t16_cuda::t16_gauss_decode4_i8<{k_bits}u>(g1, st_mask, s_glut) : siphon_t16_cuda::t16_s10_decode4_i8<{k_bits}u>(g1)), static_cast<int32_t>(xv.y), dg);\n\
                             ag0 = fmaf(static_cast<float>(dg), gsc * xsc, ag0);\n\
                             siphon_t16_cuda::t16_s10_extract_pair<{k_bits}u>(reinterpret_cast<const uint32_t*>(&s_qu[warp_id][k * {u4_pc}u]), lane, u0, u1);\n\
                             int32_t du = __dp4a(static_cast<int32_t>(is_gauss ? siphon_t16_cuda::t16_gauss_decode4_i8<{k_bits}u>(u0, st_mask, s_glut) : siphon_t16_cuda::t16_s10_decode4_i8<{k_bits}u>(u0)), static_cast<int32_t>(xv.x), 0);\n\
                             du = __dp4a(static_cast<int32_t>(is_gauss ? siphon_t16_cuda::t16_gauss_decode4_i8<{k_bits}u>(u1, st_mask, s_glut) : siphon_t16_cuda::t16_s10_decode4_i8<{k_bits}u>(u1)), static_cast<int32_t>(xv.y), du);\n\
                             au0 = fmaf(static_cast<float>(du), usc * xsc, au0);\n\
                         }}\n\
                     }}\n\
                     if (hoist_x) __syncwarp(); else __syncthreads();\n\
                 }}\n\
                 if (hoist_x) __syncthreads();\n\
                 if (n_ok) {{\n\
                     ag0 = siphon_dsl::warp_sum_f32(ag0); au0 = siphon_dsl::warp_sum_f32(au0);\n\
                     if (lane == 0u) {{\n\
                         if (swiglu_limit > 0.0f) {{ ag0 = fminf(ag0, swiglu_limit); au0 = fminf(fmaxf(au0, -swiglu_limit), swiglu_limit); }}\n\
                         expert_hidden[static_cast<uint64_t>(ts0) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag0) * au0);\n\
                     }}\n\
                 }}\n\
             }}\n\
         }}\n\
         \n\
         // T16 (K={k_bits}, {ch_bytes}B/256w) INT8 Tensor Core MMA (m16n8k32, M_TILE=32) Prefill Gate+Up+SwiGLU\n\
         // Grid: ((inter_dim + 31)/32, max_unique, 1). Block: 128 (4 warps x 8 rows x up to 32 tokens).\n\
         extern \"C\" __global__ __launch_bounds__(128, 3) void {sym}_mma(\n    {sig}\n) {{\n\
             (void)cb_u8;\n\
             #if __CUDA_ARCH__ >= 800\n\
             const uint32_t u = blockIdx.y;\n\
             if (u >= num_unique_out[0] || num_tokens == 0u || topk == 0u) return;\n\
             const uint32_t p_start = csr_offsets[u], p_end = csr_offsets[u + 1u];\n\
             if (p_start >= p_end) return;\n\
             const uint32_t tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;\n\
             const uint32_t n_base = blockIdx.x * 32u + wid * 8u;\n\
             const uint32_t expert_id = unique_expert_ids[u], n_chunks = hidden_dim >> 8u;\n\
             const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;\n\
             const bool is_gauss_s10 = (group_shift & 0x40000000u) != 0u;\n\
             const bool is_gauss_s12 = (group_shift & 0x20000000u) != 0u;\n\
             const bool is_gauss = is_gauss_s10 || is_gauss_s12;\n\
             const uint32_t st_mask = is_gauss_s12 ? 0xfffu : 0x3ffu;\n\
             const float inv_rms = is_gauss ? siphon_t16_cuda::kT16GaussInvRms : siphon_t16_cuda::kT16InvRms;\n\
             const uint32_t gshift = group_shift & 0x1fffffffu;\n\
             constexpr uint32_t kWords = 4u * {k_bits}u;\n\
             __shared__ uint8_t s_glut[256];\n\
             __shared__ uint2 s_xi8[32][32];\n\
             __shared__ float s_xsc[32][4];\n\
             __shared__ uint32_t s_wq[4][8][kWords];\n\
             __shared__ float s_wsc[4][8][4];\n\
             __shared__ uint32_t s_ts[32];\n\
             __shared__ uint64_t s_xoff[32];\n\
             if (is_gauss) {{\n\
                 s_glut[tid] = static_cast<uint8_t>(siphon_t16_cuda::kT16GaussLutI8[tid]);\n\
                 s_glut[tid + 128u] = static_cast<uint8_t>(siphon_t16_cuda::kT16GaussLutI8[tid + 128u]);\n\
             }}\n\
             __syncthreads();\n\
             const uint64_t row_bytes = static_cast<uint64_t>(n_chunks) * {ch_bytes}ull;\n\
             const uint64_t row_scales = static_cast<uint64_t>(hidden_dim >> gshift);\n\
             const uint64_t row_scale_bytes = is_ue4m4 ? row_scales : (row_scales << 1ull);\n\
             const uint64_t exp_base = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(inter_dim);\n\
             const uint32_t gid = lane >> 2u, tig = lane & 3u;\n\
             auto decode4 = [&](uint32_t win) -> uint32_t {{\n\
                 return is_gauss\n\
                     ? siphon_t16_cuda::t16_gauss_decode4_i8<{k_bits}u>(win, st_mask, s_glut)\n\
                     : siphon_t16_cuda::t16_s10_decode4_i8<{k_bits}u>(win);\n\
             }};\n\
             auto run_mat = [&](const uint8_t* wq_base, const uint8_t* ws_base, uint32_t ch, bool has_m1,\n\
                                float& c0, float& c1, float& c2, float& c3,\n\
                                float& c4, float& c5, float& c6, float& c7) {{\n\
                 constexpr uint32_t kTotalU4 = 8u * {k_bits}u;\n\
                 for (uint32_t idx = lane; idx < kTotalU4; idx += 32u) {{\n\
                     const uint32_t rr = idx / {k_bits}u, cc = idx % {k_bits}u;\n\
                     const uint32_t gr = (n_base + rr < inter_dim) ? (n_base + rr) : (inter_dim - 1u);\n\
                     *reinterpret_cast<uint4*>(&s_wq[wid][rr][cc * 4u]) = siphon_moe_cuda::load_weight_u4(\n\
                         wq_base + (exp_base + gr) * row_bytes + static_cast<uint64_t>(ch) * {ch_bytes}ull + static_cast<uint64_t>(cc) * 16ull);\n\
                 }}\n\
                 {{\n\
                     const uint32_t rr = lane >> 2u, sg = lane & 3u;\n\
                     const uint32_t gr = (n_base + rr < inter_dim) ? (n_base + rr) : (inter_dim - 1u);\n\
                     s_wsc[wid][rr][sg] = siphon_t16_cuda::t16_load_scale_f32(ws_base + (exp_base + gr) * row_scale_bytes, ((ch << 8u) + (sg << 6u)) >> gshift, is_ue4m4);\n\
                 }}\n\
                 __syncwarp();\n\
                 const uint32_t* w32 = s_wq[wid][gid];\n\
                 const uint8_t* sx_bytes = reinterpret_cast<const uint8_t*>(s_xi8);\n\
                 #pragma unroll\n\
                 for (uint32_t sg = 0u; sg < 4u; ++sg) {{\n\
                     int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;\n\
                     int32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;\n\
                     #pragma unroll\n\
                     for (uint32_t ks = 0u; ks < 2u; ++ks) {{\n\
                         const uint32_t step = sg * 2u + ks;\n\
                         const uint32_t k0 = step * 32u;\n\
                         const uint32_t bo0 = (step * 8u + tig) * (2u * {k_bits}u);\n\
                         const uint32_t w0i = bo0 >> 5u, w0n = (w0i + 1u == kWords) ? 0u : (w0i + 1u);\n\
                         const uint32_t b0 = decode4(__funnelshift_r(w32[w0i], w32[w0n], bo0 & 31u));\n\
                         const uint32_t bo1 = (step * 8u + 4u + tig) * (2u * {k_bits}u);\n\
                         const uint32_t w1i = bo1 >> 5u, w1n = (w1i + 1u == kWords) ? 0u : (w1i + 1u);\n\
                         const uint32_t b1 = decode4(__funnelshift_r(w32[w1i], w32[w1n], bo1 & 31u));\n\
                         {{\n\
                             const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sx_bytes + gid * 256u + k0 + tig * 4u);\n\
                             const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sx_bytes + (gid + 8u) * 256u + k0 + tig * 4u);\n\
                             const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sx_bytes + gid * 256u + k0 + 16u + tig * 4u);\n\
                             const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sx_bytes + (gid + 8u) * 256u + k0 + 16u + tig * 4u);\n\
                             asm volatile(\n\
                                 \"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 \"\n\
                                 \"{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\\n\"\n\
                                 : \"+r\"(d0), \"+r\"(d1), \"+r\"(d2), \"+r\"(d3)\n\
                                 : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1)\n\
                             );\n\
                         }}\n\
                         if (has_m1) {{\n\
                             const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sx_bytes + (16u + gid) * 256u + k0 + tig * 4u);\n\
                             const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sx_bytes + (24u + gid) * 256u + k0 + tig * 4u);\n\
                             const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sx_bytes + (16u + gid) * 256u + k0 + 16u + tig * 4u);\n\
                             const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sx_bytes + (24u + gid) * 256u + k0 + 16u + tig * 4u);\n\
                             asm volatile(\n\
                                 \"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 \"\n\
                                 \"{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\\n\"\n\
                                 : \"+r\"(e0), \"+r\"(e1), \"+r\"(e2), \"+r\"(e3)\n\
                                 : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1)\n\
                             );\n\
                         }}\n\
                     }}\n\
                     const float ws0 = s_wsc[wid][tig * 2u][sg], ws1 = s_wsc[wid][tig * 2u + 1u][sg];\n\
                     const float xs0 = s_xsc[gid][sg], xs1 = s_xsc[gid + 8u][sg];\n\
                     c0 = fmaf(static_cast<float>(d0), xs0 * ws0, c0);\n\
                     c1 = fmaf(static_cast<float>(d1), xs0 * ws1, c1);\n\
                     c2 = fmaf(static_cast<float>(d2), xs1 * ws0, c2);\n\
                     c3 = fmaf(static_cast<float>(d3), xs1 * ws1, c3);\n\
                     if (has_m1) {{\n\
                         const float xs2 = s_xsc[16u + gid][sg], xs3 = s_xsc[24u + gid][sg];\n\
                         c4 = fmaf(static_cast<float>(e0), xs2 * ws0, c4);\n\
                         c5 = fmaf(static_cast<float>(e1), xs2 * ws1, c5);\n\
                         c6 = fmaf(static_cast<float>(e2), xs3 * ws0, c6);\n\
                         c7 = fmaf(static_cast<float>(e3), xs3 * ws1, c7);\n\
                     }}\n\
                 }}\n\
                 __syncwarp();\n\
             }};\n\
             for (uint32_t p = p_start + blockIdx.z * 32u; p < p_end; p += gridDim.z * 32u) {{\n\
                 const uint32_t bc = (p_end - p < 32u) ? (p_end - p) : 32u;\n\
                 const bool has_m1 = bc > 16u;\n\
                 if (tid < 32u) {{\n\
                     const uint32_t ts = sorted_tok_slot[p + (tid < bc ? tid : 0u)];\n\
                     s_ts[tid] = ts;\n\
                     s_xoff[tid] = static_cast<uint64_t>(ts / topk) * static_cast<uint64_t>(hidden_dim);\n\
                 }}\n\
                 __syncthreads();\n\
                 float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;\n\
                 float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;\n\
                 for (uint32_t ch = 0u; ch < n_chunks; ++ch) {{\n\
                     const uint32_t c0 = ch << 8u;\n\
                     for (uint32_t sl = wid; sl < bc; sl += 4u) {{\n\
                         const __nv_bfloat16* xp = x + s_xoff[sl];\n\
                         float xsc = 0.0f; uint2 qv;\n\
                         if (pre_rotated != 0u) {{\n\
                             qv = siphon_t16_cuda::t16_quant_bf16u4_to_i8x8_warp(__ldg(reinterpret_cast<const uint4*>(xp + c0 + lane * 8u)), inv_rms, xsc);\n\
                         }} else {{\n\
                             float rx[8]; siphon_moe_cuda::load_bf16x8(xp + c0 + lane * 8u, rx);\n\
                             siphon_moe_cuda::fwht256_warp(rx, lane);\n\
                             qv = siphon_t16_cuda::t16_quant_f32x8_to_i8x8_warp(rx, inv_rms, xsc);\n\
                         }}\n\
                         s_xi8[sl][lane] = qv;\n\
                         if ((lane & 7u) == 0u) s_xsc[sl][lane >> 3u] = xsc;\n\
                     }}\n\
                     __syncthreads();\n\
                     if (n_base < inter_dim) {{\n\
                         run_mat(w_gate_q, reinterpret_cast<const uint8_t*>(w_gate_s), ch, has_m1, g0, g1, g2, g3, g4, g5, g6, g7);\n\
                         run_mat(w_up_q, reinterpret_cast<const uint8_t*>(w_up_s), ch, has_m1, u0, u1, u2, u3, u4, u5, u6, u7);\n\
                     }}\n\
                     __syncthreads();\n\
                 }}\n\
                 auto store_act = [&](uint32_t r, uint32_t col, float gv, float uv) {{\n\
                     if (r < bc && col < inter_dim) {{\n\
                         if (swiglu_limit > 0.0f) {{ gv = fminf(gv, swiglu_limit); uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit); }}\n\
                         expert_hidden[static_cast<uint64_t>(s_ts[r]) * static_cast<uint64_t>(inter_dim) + col] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(gv) * uv);\n\
                     }}\n\
                 }};\n\
                 store_act(gid, n_base + tig * 2u, g0, u0);\n\
                 store_act(gid, n_base + tig * 2u + 1u, g1, u1);\n\
                 store_act(gid + 8u, n_base + tig * 2u, g2, u2);\n\
                 store_act(gid + 8u, n_base + tig * 2u + 1u, g3, u3);\n\
                 if (has_m1) {{\n\
                     store_act(16u + gid, n_base + tig * 2u, g4, u4);\n\
                     store_act(16u + gid, n_base + tig * 2u + 1u, g5, u5);\n\
                     store_act(24u + gid, n_base + tig * 2u, g6, u6);\n\
                     store_act(24u + gid, n_base + tig * 2u + 1u, g7, u7);\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
             #endif\n\
         }}"
    );
    [
        u32::try_from(inter_dim.div_ceil(4)).unwrap_or(1).max(1),
        u32::try_from(top_k).unwrap_or(1).max(1),
        1,
    ]
}

/// Emits a zero-spill 0-atomic deterministic CUDA CSR multi-token (`T_TILE=4`) W2+Combine kernel
/// for `T16` (`0 B` LUT, `S=10`, `MUL=0x9597`, `k_bits in {3, 4, 5, 6, 7}` -> `48 / 64 / 80 / 96 / 112 B`
/// per 256-weight chunk), using on-the-fly per-256-chunk symmetric `int8` activation quantization
/// and hardware `__dp4a` with exact `bf16` activation ABI parity to `laminar_moe_qtip_v2_k*`.
#[cfg(feature = "backend-cuda")]
#[expect(
    clippy::too_many_lines,
    reason = "Zero-spill CUDA CSR W2+Combine with cross-expert pipelined prefetch and bc>1 T_TILE=4 __dp4a."
)]
pub(crate) fn emit_t16_moe_down_combine_csr_cuda(
    out: &mut String,
    sym: &str,
    k_bits: u32,
    sig: &str,
    attrs: &str,
    hidden_dim: usize,
    is_sm89: bool,
) -> [u32; 3] {
    let (max_cnt, sq_cols) = t16_chunk_tile(k_bits);
    let u4_pc = k_bits;
    let ch_bytes = u64::from(16u32 * k_bits);
    let default_lb = if is_sm89 {
        "__launch_bounds__(128, 6)"
    } else {
        "__launch_bounds__(128, 8)"
    };
    let launch_attrs = if attrs.is_empty() { default_lb } else { attrs };
    let _ = writeln!(
        out,
        "\n// T16 (K={k_bits}, S=10, 0B LUT, {ch_bytes}B/256w) CSR Multi-Token (T_TILE=4) 0-Atomic __dp4a W2+Combine\n\
         extern \"C\" __global__ {launch_attrs} void {sym}(\n    {sig}\n) {{\n\
             (void)cb_u8;\n\
             const uint32_t t_base = blockIdx.y * 8u;\n\
             if (t_base >= num_tokens || topk == 0u) return;\n\
             const uint32_t tid = threadIdx.x, warp_id = tid >> 5u, lane = tid & 31u;\n\
             const uint32_t out_d = blockIdx.x * 4u + warp_id, tc = (num_tokens - t_base < 8u) ? (num_tokens - t_base) : 8u, n_uniq = num_unique_out[0];\n\
             const bool d_ok = (out_d < latent_dim);\n\
             if (n_uniq == 0u) {{ if (d_ok && lane < tc) latent_out[static_cast<uint64_t>(t_base + lane) * static_cast<uint64_t>(latent_dim) + out_d] = __float2bfloat16_rn(0.0f); return; }}\n\
             __shared__ float s_tot[4][8], s_xsc[24][4]; __shared__ uint2 s_xi8[24][32];\n\
             __shared__ uint4 s_q[4][{sq_cols}]; __shared__ uint16_t s_sc[4][32];\n\
             __shared__ uint32_t s_ts[8], s_lt[8]; __shared__ uint64_t s_hoff[8];\n\
             __shared__ uint8_t s_glut[256];\n\
             const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;\n\
             const bool is_gauss_s10 = (group_shift & 0x40000000u) != 0u;\n\
             const bool is_gauss_s12 = (group_shift & 0x20000000u) != 0u;\n\
             const bool is_gauss = is_gauss_s10 || is_gauss_s12;\n\
             const uint32_t st_mask = is_gauss_s12 ? 0xfffu : 0x3ffu;\n\
             const float inv_rms = is_gauss ? siphon_t16_cuda::kT16GaussInvRms : siphon_t16_cuda::kT16InvRms;\n\
             const uint32_t gshift = group_shift & 0x1fffffffu;\n\
             if (lane < 8u) s_tot[warp_id][lane] = 0.0f;\n\
             if (is_gauss) {{\n\
                 s_glut[tid] = static_cast<uint8_t>(siphon_t16_cuda::kT16GaussLutI8[tid]);\n\
                 s_glut[tid + 128u] = static_cast<uint8_t>(siphon_t16_cuda::kT16GaussLutI8[tid + 128u]);\n\
             }}\n\
             __syncthreads();\n\
             const uint32_t n_chunks = hidden_dim >> 8u, row_bytes = n_chunks * {ch_bytes}u, row_scales = hidden_dim >> gshift;\n\
             const uint64_t row_scale_bytes = is_ue4m4 ? static_cast<uint64_t>(row_scales) : (static_cast<uint64_t>(row_scales) << 1ull);\n\
             const bool fast_sc = (gshift >= 6u && gshift <= 8u); constexpr uint32_t max_cnt = {max_cnt}u;\n\
             const uint32_t first_cnt = (n_chunks >= max_cnt) ? max_cnt : n_chunks, d_off = d_ok ? out_d : 0u;\n\
             auto er_of = [&](uint32_t ui) -> uint64_t {{ return static_cast<uint64_t>(unique_expert_ids[ui]) * static_cast<uint64_t>(latent_dim) + static_cast<uint64_t>(d_off); }};\n\
             auto decode4 = [&](uint32_t win) -> int32_t {{\n\
                 return static_cast<int32_t>(is_gauss\n\
                     ? siphon_t16_cuda::t16_gauss_decode4_i8<{k_bits}u>(win, st_mask, s_glut)\n\
                     : siphon_t16_cuda::t16_s10_decode4_i8<{k_bits}u>(win));\n\
             }};\n\
             auto quant_h_chunk = [&](const __nv_bfloat16* h_ptr, uint32_t c0, uint32_t slot) {{\n\
                 float xsc = 0.0f; uint2 qv;\n\
                 if (pre_rotated != 0u) {{\n\
                     qv = siphon_t16_cuda::t16_quant_bf16u4_to_i8x8_warp(__ldg(reinterpret_cast<const uint4*>(h_ptr + c0 + lane * 8u)), inv_rms, xsc);\n\
                 }} else {{\n\
                     float x[8]; siphon_moe_cuda::load_bf16x8(h_ptr + c0 + lane * 8u, x);\n\
                     siphon_moe_cuda::fwht256_warp(x, lane);\n\
                     qv = siphon_t16_cuda::t16_quant_f32x8_to_i8x8_warp(x, inv_rms, xsc);\n\
                 }}\n\
                 s_xi8[slot][lane] = qv;\n\
                 if ((lane & 7u) == 0u) s_xsc[slot][lane >> 3u] = xsc;\n\
             }};\n\
             uint4 w_cur = make_uint4(0u, 0u, 0u, 0u);\n\
             if (d_ok && lane < first_cnt * {u4_pc}u) w_cur = siphon_moe_cuda::load_weight_u4(w2_q + er_of(0u) * static_cast<uint64_t>(row_bytes) + static_cast<uint64_t>(lane) * 16ull);\n\
             for (uint32_t u = 0u; u < n_uniq; ++u) {{\n\
                 const uint64_t er_u = er_of(u);\n\
                 const uint8_t* q_ptr = w2_q + er_u * static_cast<uint64_t>(row_bytes); const uint8_t* s_ptr = reinterpret_cast<const uint8_t*>(w2_s) + er_u * row_scale_bytes;\n\
                 const uint32_t end = csr_offsets[u + 1u]; uint32_t p = csr_offsets[u]; bool consumed_any = false;\n\
                 while (p < end) {{\n\
                     uint32_t bc = 0u, ts0 = 0u, lt0 = 0u;\n\
                     while (p < end && bc < 8u) {{\n\
                         const uint32_t ts = sorted_tok_slot[p++], tok = ts / topk;\n\
                         if (tok >= t_base && tok < t_base + tc) {{\n\
                             const uint32_t lt = tok - t_base;\n\
                             if (bc == 0u) {{ ts0 = ts; lt0 = lt; }}\n\
                             else if (tid == 0u) {{\n\
                                 if (bc == 1u) {{ s_ts[0] = ts0; s_lt[0] = lt0; s_hoff[0] = static_cast<uint64_t>(ts0) * static_cast<uint64_t>(hidden_dim); }}\n\
                                 s_ts[bc] = ts; s_lt[bc] = lt; s_hoff[bc] = static_cast<uint64_t>(ts) * static_cast<uint64_t>(hidden_dim);\n\
                             }}\n\
                             bc += 1u;\n\
                         }}\n\
                     }}\n\
                     if (bc == 0u) break; consumed_any = true;\n\
                     auto prefetch_next = [&]() {{\n\
                         if ((p < end || u + 1u < n_uniq) && lane < first_cnt * {u4_pc}u) {{\n\
                             const uint8_t* nq = (p < end) ? q_ptr : (w2_q + er_of(u + 1u) * static_cast<uint64_t>(row_bytes));\n\
                             w_cur = siphon_moe_cuda::load_weight_u4(nq + static_cast<uint64_t>(lane) * 16ull);\n\
                         }}\n\
                     }};\n\
                     if (bc == 1u) {{\n\
                         const __nv_bfloat16* h0 = expert_hidden + static_cast<uint64_t>(ts0) * static_cast<uint64_t>(hidden_dim);\n\
                         float acc0 = 0.0f; const bool hoist_x = (n_chunks <= 24u);\n\
                         if (hoist_x) {{\n\
                             for (uint32_t ck = warp_id; ck < n_chunks; ck += 4u) quant_h_chunk(h0, ck << 8u, ck);\n\
                             __syncthreads();\n\
                         }}\n\
                         for (uint32_t ch = 0u; ch < n_chunks; ch += max_cnt) {{\n\
                             const uint32_t cnt = (n_chunks - ch >= max_cnt) ? max_cnt : (n_chunks - ch);\n\
                             if (!hoist_x) for (uint32_t ck = warp_id; ck < cnt; ck += 4u) quant_h_chunk(h0, (ch + ck) << 8u, ck);\n\
                             if (d_ok) {{\n\
                                 if (lane < cnt * {u4_pc}u) s_q[warp_id][lane] = w_cur;\n\
                                 if (fast_sc && lane < ((cnt << 8u) >> gshift)) s_sc[warp_id][lane] = siphon_t16_cuda::t16_load_scale_u16(s_ptr, ((ch << 8u) >> gshift) + lane, is_ue4m4);\n\
                             }}\n\
                             if (hoist_x) __syncwarp(); else __syncthreads();\n\
                             if (d_ok) {{\n\
                                 if (ch + cnt < n_chunks) {{\n\
                                     const uint32_t next_cnt = (n_chunks - (ch + cnt) >= max_cnt) ? max_cnt : (n_chunks - (ch + cnt));\n\
                                     if (lane < next_cnt * {u4_pc}u) w_cur = siphon_moe_cuda::load_weight_u4(q_ptr + static_cast<uint64_t>(ch + cnt) * {ch_bytes}ull + static_cast<uint64_t>(lane) * 16ull);\n\
                                 }} else {{ prefetch_next(); }}\n\
                                 #pragma unroll 1\n\
                                 for (uint32_t k = 0u; k < cnt; ++k) {{\n\
                                     const uint32_t c0 = (ch + k) << 8u, ls = ((k << 8u) + lane * 8u) >> gshift, xs = hoist_x ? (ch + k) : k;\n\
                                     const uint2 xv = s_xi8[xs][lane]; const float xsc = s_xsc[xs][lane >> 3u];\n\
                                     const float sc = fast_sc ? __half2float(__ushort_as_half(s_sc[warp_id][ls])) : siphon_t16_cuda::t16_load_scale_f32(s_ptr, (c0 + lane * 8u) >> gshift, is_ue4m4);\n\
                                     uint32_t w0, w1;\n\
                                     siphon_t16_cuda::t16_s10_extract_pair<{k_bits}u>(reinterpret_cast<const uint32_t*>(&s_q[warp_id][k * {u4_pc}u]), lane, w0, w1);\n\
                                     int32_t d = __dp4a(decode4(w0), static_cast<int32_t>(xv.x), 0);\n\
                                     d = __dp4a(decode4(w1), static_cast<int32_t>(xv.y), d);\n\
                                     acc0 = fmaf(static_cast<float>(d), sc * xsc, acc0);\n\
                                 }}\n\
                             }}\n\
                             if (hoist_x) __syncwarp(); else __syncthreads();\n\
                         }}\n\
                         if (hoist_x) __syncthreads();\n\
                         if (d_ok) {{ acc0 = siphon_dsl::warp_sum_f32(acc0); if (lane == 0u) s_tot[warp_id][lt0] = fmaf(acc0, topk_weights[ts0], s_tot[warp_id][lt0]); }}\n\
                     }} else {{\n\
                         __syncthreads(); float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n\
                         float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;\n\
                         const uint32_t max_sub = 24u / bc;\n\
                         for (uint32_t ch = 0u; ch < n_chunks; ch += max_cnt) {{\n\
                             const uint32_t cnt = (n_chunks - ch >= max_cnt) ? max_cnt : (n_chunks - ch);\n\
                             if (d_ok) {{\n\
                                 if (lane < cnt * {u4_pc}u) s_q[warp_id][lane] = w_cur;\n\
                                 if (fast_sc && lane < ((cnt << 8u) >> gshift)) s_sc[warp_id][lane] = siphon_t16_cuda::t16_load_scale_u16(s_ptr, ((ch << 8u) >> gshift) + lane, is_ue4m4);\n\
                             }}\n\
                             if (d_ok) {{\n\
                                 if (ch + cnt < n_chunks) {{\n\
                                     const uint32_t next_cnt = (n_chunks - (ch + cnt) >= max_cnt) ? max_cnt : (n_chunks - (ch + cnt));\n\
                                     if (lane < next_cnt * {u4_pc}u) w_cur = siphon_moe_cuda::load_weight_u4(q_ptr + static_cast<uint64_t>(ch + cnt) * {ch_bytes}ull + static_cast<uint64_t>(lane) * 16ull);\n\
                                 }} else {{ prefetch_next(); }}\n\
                             }}\n\
                             for (uint32_t k0 = 0u; k0 < cnt; k0 += max_sub) {{\n\
                                 const uint32_t sub = (cnt - k0 >= max_sub) ? max_sub : (cnt - k0);\n\
                                 const uint32_t tot_q = sub * bc;\n\
                                 for (uint32_t qi = warp_id; qi < tot_q; qi += 4u) {{\n\
                                     const uint32_t dk = qi / bc, sl = qi - dk * bc;\n\
                                     quant_h_chunk(expert_hidden + s_hoff[sl], (ch + k0 + dk) << 8u, qi);\n\
                                 }}\n\
                                 __syncthreads();\n\
                                 if (d_ok) {{\n\
                                     #pragma unroll 1\n\
                                     for (uint32_t dk = 0u; dk < sub; ++dk) {{\n\
                                         const uint32_t k = k0 + dk, c0 = (ch + k) << 8u, ls = ((k << 8u) + lane * 8u) >> gshift, qb = dk * bc;\n\
                                         const float sc = fast_sc ? __half2float(__ushort_as_half(s_sc[warp_id][ls])) : siphon_t16_cuda::t16_load_scale_f32(s_ptr, (c0 + lane * 8u) >> gshift, is_ue4m4);\n\
                                         uint32_t w0, w1;\n\
                                         siphon_t16_cuda::t16_s10_extract_pair<{k_bits}u>(reinterpret_cast<const uint32_t*>(&s_q[warp_id][k * {u4_pc}u]), lane, w0, w1);\n\
                                         const int32_t wi0 = decode4(w0);\n\
                                         const int32_t wi1 = decode4(w1);\n\
                                         auto dot_acc = [&](uint32_t ti, float acc) -> float {{\n\
                                             const uint32_t slot = qb + ti;\n\
                                             const uint2 xv = s_xi8[slot][lane];\n\
                                             int32_t d = __dp4a(wi0, static_cast<int32_t>(xv.x), 0);\n\
                                             d = __dp4a(wi1, static_cast<int32_t>(xv.y), d);\n\
                                             return fmaf(static_cast<float>(d), sc * s_xsc[slot][lane >> 3u], acc);\n\
                                         }};\n\
                                         acc0 = dot_acc(0u, acc0); acc1 = dot_acc(1u, acc1);\n\
                                         if (bc >= 3u) acc2 = dot_acc(2u, acc2); if (bc >= 4u) acc3 = dot_acc(3u, acc3);\n\
                                         if (bc >= 5u) acc4 = dot_acc(4u, acc4); if (bc >= 6u) acc5 = dot_acc(5u, acc5);\n\
                                         if (bc >= 7u) acc6 = dot_acc(6u, acc6); if (bc >= 8u) acc7 = dot_acc(7u, acc7);\n\
                                     }}\n\
                                 }}\n\
                                 __syncthreads();\n\
                             }}\n\
                         }}\n\
                         if (d_ok) {{\n\
                             auto finish_tok = [&](uint32_t ti, float acc) {{ acc = siphon_dsl::warp_sum_f32(acc); if (lane == 0u) s_tot[warp_id][s_lt[ti]] = fmaf(acc, topk_weights[s_ts[ti]], s_tot[warp_id][s_lt[ti]]); }};\n\
                             finish_tok(0u, acc0); finish_tok(1u, acc1); if (bc >= 3u) finish_tok(2u, acc2); if (bc >= 4u) finish_tok(3u, acc3);\n\
                             if (bc >= 5u) finish_tok(4u, acc4); if (bc >= 6u) finish_tok(5u, acc5); if (bc >= 7u) finish_tok(6u, acc6); if (bc >= 8u) finish_tok(7u, acc7);\n\
                         }}\n\
                         __syncthreads();\n\
                     }}\n\
                 }}\n\
                 if (!consumed_any && d_ok && u + 1u < n_uniq && lane < first_cnt * {u4_pc}u) w_cur = siphon_moe_cuda::load_weight_u4(w2_q + er_of(u + 1u) * static_cast<uint64_t>(row_bytes) + static_cast<uint64_t>(lane) * 16ull);\n\
             }}\n\
             if (!d_ok) return; __syncwarp();\n\
             if (lane < tc) latent_out[static_cast<uint64_t>(t_base + lane) * static_cast<uint64_t>(latent_dim) + out_d] = __float2bfloat16_rn(s_tot[warp_id][lane]);\n\
         }}\n\
         \n\
         // T16 (K={k_bits}, {ch_bytes}B/256w) Expert-Parallel Prefill/Batch (T_TILE=8) FP32-Atomic W2+Combine\n\
         // Grid: ((latent_dim + 3)/4, max_unique, 1). Expects zeroed float* in `latent_out`.\n\
         extern \"C\" __global__ __launch_bounds__(128, 6) void {sym}_ep(\n    {sig}\n) {{\n\
             (void)cb_u8; (void)num_tokens;\n\
             const uint32_t u = blockIdx.y;\n\
             const uint32_t n_uniq = num_unique_out[0];\n\
             if (u >= n_uniq || topk == 0u) return;\n\
             const uint32_t tid = threadIdx.x, warp_id = tid >> 5u, lane = tid & 31u;\n\
             const uint32_t out_d = blockIdx.x * 4u + warp_id;\n\
             const bool d_ok = (out_d < latent_dim);\n\
             const uint32_t p_start = csr_offsets[u], p_end = csr_offsets[u + 1u];\n\
             if (p_start >= p_end) return;\n\
             __shared__ uint4 s_q[4][{sq_cols}]; __shared__ uint16_t s_sc[4][32];\n\
             __shared__ uint2 s_xi8[24][32]; __shared__ float s_xsc[24][4];\n\
             __shared__ uint32_t s_tok[8]; __shared__ float s_tw[8]; __shared__ uint64_t s_hoff[8];\n\
             __shared__ uint8_t s_glut[256];\n\
             const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;\n\
             const bool is_gauss_s10 = (group_shift & 0x40000000u) != 0u;\n\
             const bool is_gauss_s12 = (group_shift & 0x20000000u) != 0u;\n\
             const bool is_gauss = is_gauss_s10 || is_gauss_s12;\n\
             const uint32_t st_mask = is_gauss_s12 ? 0xfffu : 0x3ffu;\n\
             const float inv_rms = is_gauss ? siphon_t16_cuda::kT16GaussInvRms : siphon_t16_cuda::kT16InvRms;\n\
             const uint32_t gshift = group_shift & 0x1fffffffu;\n\
             if (is_gauss) {{\n\
                 s_glut[tid] = static_cast<uint8_t>(siphon_t16_cuda::kT16GaussLutI8[tid]);\n\
                 s_glut[tid + 128u] = static_cast<uint8_t>(siphon_t16_cuda::kT16GaussLutI8[tid + 128u]);\n\
             }}\n\
             __syncthreads();\n\
             const uint32_t n_chunks = hidden_dim >> 8u, row_bytes = n_chunks * {ch_bytes}u, row_scales = hidden_dim >> gshift;\n\
             const uint64_t row_scale_bytes = is_ue4m4 ? static_cast<uint64_t>(row_scales) : (static_cast<uint64_t>(row_scales) << 1ull);\n\
             const bool fast_sc = (gshift >= 6u && gshift <= 8u); constexpr uint32_t max_cnt = {max_cnt}u;\n\
             const uint64_t er = static_cast<uint64_t>(unique_expert_ids[u]) * static_cast<uint64_t>(latent_dim) + static_cast<uint64_t>(d_ok ? out_d : 0u);\n\
             const uint8_t* q_ptr = w2_q + er * static_cast<uint64_t>(row_bytes);\n\
             const uint8_t* s_ptr = reinterpret_cast<const uint8_t*>(w2_s) + er * row_scale_bytes;\n\
             float* out_f32 = reinterpret_cast<float*>(latent_out);\n\
             auto decode4 = [&](uint32_t win) -> int32_t {{\n\
                 return static_cast<int32_t>(is_gauss\n\
                     ? siphon_t16_cuda::t16_gauss_decode4_i8<{k_bits}u>(win, st_mask, s_glut)\n\
                     : siphon_t16_cuda::t16_s10_decode4_i8<{k_bits}u>(win));\n\
             }};\n\
             auto quant_h_chunk = [&](const __nv_bfloat16* h_ptr, uint32_t c0, uint32_t slot) {{\n\
                 float xsc = 0.0f; uint2 qv;\n\
                 if (pre_rotated != 0u) {{\n\
                     qv = siphon_t16_cuda::t16_quant_bf16u4_to_i8x8_warp(__ldg(reinterpret_cast<const uint4*>(h_ptr + c0 + lane * 8u)), inv_rms, xsc);\n\
                 }} else {{\n\
                     float x[8]; siphon_moe_cuda::load_bf16x8(h_ptr + c0 + lane * 8u, x);\n\
                     siphon_moe_cuda::fwht256_warp(x, lane);\n\
                     qv = siphon_t16_cuda::t16_quant_f32x8_to_i8x8_warp(x, inv_rms, xsc);\n\
                 }}\n\
                 s_xi8[slot][lane] = qv;\n\
                 if ((lane & 7u) == 0u) s_xsc[slot][lane >> 3u] = xsc;\n\
             }};\n\
             for (uint32_t p = p_start + blockIdx.z * 8u; p < p_end; p += gridDim.z * 8u) {{\n\
                 const uint32_t bc = (p_end - p < 8u) ? (p_end - p) : 8u;\n\
                 if (tid < bc) {{\n\
                     const uint32_t ts = sorted_tok_slot[p + tid];\n\
                     s_tok[tid] = ts / topk;\n\
                     s_tw[tid] = topk_weights[ts];\n\
                     s_hoff[tid] = static_cast<uint64_t>(ts) * static_cast<uint64_t>(hidden_dim);\n\
                 }}\n\
                 __syncthreads();\n\
                 const uint32_t first_cnt = (n_chunks >= max_cnt) ? max_cnt : n_chunks;\n\
                 uint4 w_cur = make_uint4(0u, 0u, 0u, 0u);\n\
                 uint16_t sc_cur = 0u;\n\
                 if (d_ok) {{\n\
                     if (lane < first_cnt * {u4_pc}u) w_cur = siphon_moe_cuda::load_weight_u4(q_ptr + static_cast<uint64_t>(lane) * 16ull);\n\
                     if (fast_sc && lane < ((first_cnt << 8u) >> gshift)) sc_cur = siphon_t16_cuda::t16_load_scale_u16(s_ptr, lane, is_ue4m4);\n\
                 }}\n\
                 if (bc == 1u) {{\n\
                     const __nv_bfloat16* h0 = expert_hidden + s_hoff[0];\n\
                     const bool hoist_h = (n_chunks <= 24u);\n\
                     if (hoist_h) {{\n\
                         for (uint32_t ck = warp_id; ck < n_chunks; ck += 4u) quant_h_chunk(h0, ck << 8u, ck);\n\
                         __syncthreads();\n\
                     }}\n\
                     float acc0 = 0.0f;\n\
                     for (uint32_t ch = 0u; ch < n_chunks; ch += max_cnt) {{\n\
                         const uint32_t cnt = (n_chunks - ch >= max_cnt) ? max_cnt : (n_chunks - ch);\n\
                         if (!hoist_h) for (uint32_t ck = warp_id; ck < cnt; ck += 4u) quant_h_chunk(h0, (ch + ck) << 8u, ck);\n\
                         if (d_ok) {{\n\
                             if (lane < cnt * {u4_pc}u) s_q[warp_id][lane] = w_cur;\n\
                             if (fast_sc && lane < ((cnt << 8u) >> gshift)) s_sc[warp_id][lane] = sc_cur;\n\
                         }}\n\
                         if (hoist_h) __syncwarp(); else __syncthreads();\n\
                         if (d_ok && ch + max_cnt < n_chunks) {{\n\
                             const uint32_t next_cnt = (n_chunks - (ch + max_cnt) >= max_cnt) ? max_cnt : (n_chunks - (ch + max_cnt));\n\
                             if (lane < next_cnt * {u4_pc}u) w_cur = siphon_moe_cuda::load_weight_u4(q_ptr + static_cast<uint64_t>(ch + max_cnt) * {ch_bytes}ull + static_cast<uint64_t>(lane) * 16ull);\n\
                             if (fast_sc && lane < ((next_cnt << 8u) >> gshift)) sc_cur = siphon_t16_cuda::t16_load_scale_u16(s_ptr, (((ch + max_cnt) << 8u) >> gshift) + lane, is_ue4m4);\n\
                         }}\n\
                         if (d_ok) {{\n\
                             #pragma unroll 1\n\
                             for (uint32_t k = 0u; k < cnt; ++k) {{\n\
                                 const uint32_t c0 = (ch + k) << 8u, ls = ((k << 8u) + lane * 8u) >> gshift, xs = hoist_h ? (ch + k) : k;\n\
                                 const uint2 xv = s_xi8[xs][lane]; const float xsc = s_xsc[xs][lane >> 3u];\n\
                                 const float sc = fast_sc ? __half2float(__ushort_as_half(s_sc[warp_id][ls])) : siphon_t16_cuda::t16_load_scale_f32(s_ptr, (c0 + lane * 8u) >> gshift, is_ue4m4);\n\
                                 uint32_t w0, w1;\n\
                                 siphon_t16_cuda::t16_s10_extract_pair<{k_bits}u>(reinterpret_cast<const uint32_t*>(&s_q[warp_id][k * {u4_pc}u]), lane, w0, w1);\n\
                                 int32_t d = __dp4a(decode4(w0), static_cast<int32_t>(xv.x), 0);\n\
                                 d = __dp4a(decode4(w1), static_cast<int32_t>(xv.y), d);\n\
                                 acc0 = fmaf(static_cast<float>(d), sc * xsc, acc0);\n\
                             }}\n\
                         }}\n\
                         if (hoist_h) __syncwarp(); else __syncthreads();\n\
                     }}\n\
                     if (d_ok) {{\n\
                         acc0 = siphon_dsl::warp_sum_f32(acc0);\n\
                         if (lane == 0u) atomicAdd(&out_f32[static_cast<uint64_t>(s_tok[0]) * static_cast<uint64_t>(latent_dim) + out_d], acc0 * s_tw[0]);\n\
                     }}\n\
                     __syncthreads();\n\
                 }} else {{\n\
                     float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n\
                     float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;\n\
                     const uint32_t max_sub = 24u / bc;\n\
                     for (uint32_t ch = 0u; ch < n_chunks; ch += max_cnt) {{\n\
                         const uint32_t cnt = (n_chunks - ch >= max_cnt) ? max_cnt : (n_chunks - ch);\n\
                         if (d_ok) {{\n\
                             if (lane < cnt * {u4_pc}u) s_q[warp_id][lane] = w_cur;\n\
                             if (fast_sc && lane < ((cnt << 8u) >> gshift)) s_sc[warp_id][lane] = sc_cur;\n\
                         }}\n\
                         if (d_ok && ch + max_cnt < n_chunks) {{\n\
                             const uint32_t next_cnt = (n_chunks - (ch + max_cnt) >= max_cnt) ? max_cnt : (n_chunks - (ch + max_cnt));\n\
                             if (lane < next_cnt * {u4_pc}u) w_cur = siphon_moe_cuda::load_weight_u4(q_ptr + static_cast<uint64_t>(ch + max_cnt) * {ch_bytes}ull + static_cast<uint64_t>(lane) * 16ull);\n\
                             if (fast_sc && lane < ((next_cnt << 8u) >> gshift)) sc_cur = siphon_t16_cuda::t16_load_scale_u16(s_ptr, (((ch + max_cnt) << 8u) >> gshift) + lane, is_ue4m4);\n\
                         }}\n\
                         for (uint32_t k0 = 0u; k0 < cnt; k0 += max_sub) {{\n\
                             const uint32_t sub = (cnt - k0 >= max_sub) ? max_sub : (cnt - k0);\n\
                             const uint32_t tot_q = sub * bc;\n\
                             for (uint32_t qi = warp_id; qi < tot_q; qi += 4u) {{\n\
                                 const uint32_t dk = qi / bc, sl = qi - dk * bc;\n\
                                 quant_h_chunk(expert_hidden + s_hoff[sl], (ch + k0 + dk) << 8u, qi);\n\
                             }}\n\
                             __syncthreads();\n\
                             if (d_ok) {{\n\
                                 #pragma unroll 1\n\
                                 for (uint32_t dk = 0u; dk < sub; ++dk) {{\n\
                                     const uint32_t k = k0 + dk, c0 = (ch + k) << 8u, ls = ((k << 8u) + lane * 8u) >> gshift, qb = dk * bc;\n\
                                     const float sc = fast_sc ? __half2float(__ushort_as_half(s_sc[warp_id][ls])) : siphon_t16_cuda::t16_load_scale_f32(s_ptr, (c0 + lane * 8u) >> gshift, is_ue4m4);\n\
                                     uint32_t w0, w1;\n\
                                     siphon_t16_cuda::t16_s10_extract_pair<{k_bits}u>(reinterpret_cast<const uint32_t*>(&s_q[warp_id][k * {u4_pc}u]), lane, w0, w1);\n\
                                     const int32_t wi0 = decode4(w0);\n\
                                     const int32_t wi1 = decode4(w1);\n\
                                     auto dot_acc = [&](uint32_t ti, float acc) -> float {{\n\
                                         const uint32_t slot = qb + ti;\n\
                                         const uint2 xv = s_xi8[slot][lane];\n\
                                         int32_t d = __dp4a(wi0, static_cast<int32_t>(xv.x), 0);\n\
                                         d = __dp4a(wi1, static_cast<int32_t>(xv.y), d);\n\
                                         return fmaf(static_cast<float>(d), sc * s_xsc[slot][lane >> 3u], acc);\n\
                                     }};\n\
                                     acc0 = dot_acc(0u, acc0);\n\
                                     if (bc >= 2u) acc1 = dot_acc(1u, acc1);\n\
                                     if (bc >= 3u) acc2 = dot_acc(2u, acc2);\n\
                                     if (bc >= 4u) acc3 = dot_acc(3u, acc3);\n\
                                     if (bc >= 5u) acc4 = dot_acc(4u, acc4);\n\
                                     if (bc >= 6u) acc5 = dot_acc(5u, acc5);\n\
                                     if (bc >= 7u) acc6 = dot_acc(6u, acc6);\n\
                                     if (bc >= 8u) acc7 = dot_acc(7u, acc7);\n\
                                 }}\n\
                             }}\n\
                             __syncthreads();\n\
                         }}\n\
                     }}\n\
                     if (d_ok) {{\n\
                         auto finish_tok = [&](uint32_t ti, float acc) {{\n\
                             acc = siphon_dsl::warp_sum_f32(acc);\n\
                             if (lane == 0u) atomicAdd(&out_f32[static_cast<uint64_t>(s_tok[ti]) * static_cast<uint64_t>(latent_dim) + out_d], acc * s_tw[ti]);\n\
                         }};\n\
                         finish_tok(0u, acc0);\n\
                         if (bc >= 2u) finish_tok(1u, acc1);\n\
                         if (bc >= 3u) finish_tok(2u, acc2);\n\
                         if (bc >= 4u) finish_tok(3u, acc3);\n\
                         if (bc >= 5u) finish_tok(4u, acc4);\n\
                         if (bc >= 6u) finish_tok(5u, acc5);\n\
                         if (bc >= 7u) finish_tok(6u, acc6);\n\
                         if (bc >= 8u) finish_tok(7u, acc7);\n\
                     }}\n\
                     __syncthreads();\n\
                 }}\n\
             }}\n\
         }}\n\
         \n\
         // T16 (K={k_bits}, {ch_bytes}B/256w) Full-MLP B=1 Decode W2+Combine (hoisted h0 quant, 27-32 lane uint4 MLP, decoupled warps)\n\
         extern \"C\" __global__ __launch_bounds__(128, 6) void {sym}_b1(\n    {sig}\n) {{\n\
             (void)cb_u8;\n\
             if (num_tokens == 0u || topk == 0u) return;\n\
             const uint32_t tid = threadIdx.x, warp_id = tid >> 5u, lane = tid & 31u;\n\
             const uint32_t out_d = blockIdx.x * 4u + warp_id, n_uniq = num_unique_out[0];\n\
             const bool d_ok = (out_d < latent_dim);\n\
             if (n_uniq == 0u) {{ if (d_ok && lane == 0u) latent_out[out_d] = __float2bfloat16_rn(0.0f); return; }}\n\
             constexpr uint32_t kB1MaxCnt = (32u / {u4_pc}u);\n\
             constexpr uint32_t kB1SqCols = kB1MaxCnt * {u4_pc}u;\n\
             constexpr uint32_t kB1MaxSc = (kB1MaxCnt << 2u);\n\
             constexpr uint32_t kHoistMax = 16u;\n\
             __shared__ uint2 s_xi8[36][32]; __shared__ float s_xsc[36][4];\n\
             __shared__ uint4 s_q[4][36]; __shared__ uint16_t s_sc[4][kB1MaxSc];\n\
             __shared__ uint8_t s_glut[256];\n\
             const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;\n\
             const bool is_gauss_s10 = (group_shift & 0x40000000u) != 0u;\n\
             const bool is_gauss_s12 = (group_shift & 0x20000000u) != 0u;\n\
             const bool is_gauss = is_gauss_s10 || is_gauss_s12;\n\
             const uint32_t st_mask = is_gauss_s12 ? 0xfffu : 0x3ffu;\n\
             const float inv_rms = is_gauss ? siphon_t16_cuda::kT16GaussInvRms : siphon_t16_cuda::kT16InvRms;\n\
             const uint32_t gshift = group_shift & 0x1fffffffu;\n\
             if (is_gauss) {{\n\
                 s_glut[tid] = static_cast<uint8_t>(siphon_t16_cuda::kT16GaussLutI8[tid]);\n\
                 s_glut[tid + 128u] = static_cast<uint8_t>(siphon_t16_cuda::kT16GaussLutI8[tid + 128u]);\n\
                 __syncthreads();\n\
             }}\n\
             const uint32_t n_chunks = hidden_dim >> 8u, row_bytes = n_chunks * {ch_bytes}u, row_scales = hidden_dim >> gshift;\n\
             const uint64_t row_scale_bytes = is_ue4m4 ? static_cast<uint64_t>(row_scales) : (static_cast<uint64_t>(row_scales) << 1ull);\n\
             const bool fast_sc = (gshift >= 6u && gshift <= 8u), hoist_h = (n_chunks <= kHoistMax);\n\
             const uint32_t first_cnt = (n_chunks >= kB1MaxCnt) ? kB1MaxCnt : n_chunks, d_off = d_ok ? out_d : 0u;\n\
             auto er_of = [&](uint32_t ui) -> uint64_t {{ return static_cast<uint64_t>(unique_expert_ids[ui]) * static_cast<uint64_t>(latent_dim) + static_cast<uint64_t>(d_off); }};\n\
             auto quant_h = [&](const __nv_bfloat16* hp, uint32_t c0, uint32_t slot) {{\n\
                 float xsc = 0.0f; uint2 qv;\n\
                 if (pre_rotated != 0u) {{\n\
                     qv = siphon_t16_cuda::t16_quant_bf16u4_to_i8x8_warp(__ldg(reinterpret_cast<const uint4*>(hp + c0 + lane * 8u)), inv_rms, xsc);\n\
                 }} else {{\n\
                     float x[8]; siphon_moe_cuda::load_bf16x8(hp + c0 + lane * 8u, x);\n\
                     siphon_moe_cuda::fwht256_warp(x, lane);\n\
                     qv = siphon_t16_cuda::t16_quant_f32x8_to_i8x8_warp(x, inv_rms, xsc);\n\
                 }}\n\
                 s_xi8[slot][lane] = qv;\n\
                 if ((lane & 7u) == 0u) s_xsc[slot][lane >> 3u] = xsc;\n\
             }};\n\
             // Coalesced 128-thread 4-row + tiled hoist-all-experts fast path (91.5% DRAM BW on GB10!)\n\
             const uint32_t r0 = blockIdx.x * 4u;\n\
             const uint32_t row_u4 = n_chunks * {u4_pc}u;\n\
             const uint32_t blk_u4 = 4u * row_u4;\n\
             const uint32_t blk_sc = 4u * n_chunks;\n\
             if (gshift == 8u && n_chunks >= 1u && n_chunks <= 9u && row_u4 <= 36u && blk_u4 <= 144u && blk_sc <= 4u * kB1MaxSc && (r0 + 3u) < latent_dim) {{\n\
                 uint4* s_q_flat = &s_q[0][0];\n\
                 uint16_t* s_sc_flat = &s_sc[0][0];\n\
                 const uint32_t max_u_tile = 36u / n_chunks;\n\
                 float tot = 0.0f;\n\
                 for (uint32_t u_base = 0u; u_base < n_uniq; u_base += max_u_tile) {{\n\
                     const uint32_t u_cnt = (n_uniq - u_base < max_u_tile) ? (n_uniq - u_base) : max_u_tile;\n\
                     uint4 w_lo = make_uint4(0u, 0u, 0u, 0u), w_hi = make_uint4(0u, 0u, 0u, 0u);\n\
                     uint16_t sc_cur = 0u;\n\
                     {{\n\
                         const uint64_t e0 = static_cast<uint64_t>(unique_expert_ids[u_base]) * static_cast<uint64_t>(latent_dim) + static_cast<uint64_t>(r0);\n\
                         const uint4* qp0 = reinterpret_cast<const uint4*>(w2_q + e0 * static_cast<uint64_t>(row_bytes));\n\
                         const uint8_t* sp0 = reinterpret_cast<const uint8_t*>(w2_s) + e0 * row_scale_bytes;\n\
                         if (tid < blk_u4) w_lo = siphon_t16_cuda::t16_load_weight_u4_stream(qp0 + tid);\n\
                         if (128u + tid < blk_u4) w_hi = siphon_t16_cuda::t16_load_weight_u4_stream(qp0 + 128u + tid);\n\
                         if (tid < blk_sc) sc_cur = siphon_t16_cuda::t16_load_scale_u16(sp0, tid, is_ue4m4);\n\
                     }}\n\
                     const uint32_t tot_ck = u_cnt * n_chunks;\n\
                     for (uint32_t idx = warp_id; idx < tot_ck; idx += 4u) {{\n\
                         const uint32_t lu = idx / n_chunks, ck = idx - lu * n_chunks;\n\
                         const uint32_t p = csr_offsets[u_base + lu];\n\
                         if (p < csr_offsets[u_base + lu + 1u]) {{\n\
                             const uint32_t ts = sorted_tok_slot[p];\n\
                             const __nv_bfloat16* hp = expert_hidden + static_cast<uint64_t>(ts) * static_cast<uint64_t>(hidden_dim);\n\
                             quant_h(hp, ck << 8u, idx);\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                     for (uint32_t lu = 0u; lu < u_cnt; ++lu) {{\n\
                         const uint32_t u = u_base + lu;\n\
                         if (tid < blk_u4) s_q_flat[tid] = w_lo;\n\
                         if (128u + tid < blk_u4) s_q_flat[128u + tid] = w_hi;\n\
                         if (tid < blk_sc) s_sc_flat[tid] = sc_cur;\n\
                         __syncthreads();\n\
                         if (lu + 1u < u_cnt) {{\n\
                             const uint64_t en = static_cast<uint64_t>(unique_expert_ids[u + 1u]) * static_cast<uint64_t>(latent_dim) + static_cast<uint64_t>(r0);\n\
                             const uint4* qpn = reinterpret_cast<const uint4*>(w2_q + en * static_cast<uint64_t>(row_bytes));\n\
                             const uint8_t* spn = reinterpret_cast<const uint8_t*>(w2_s) + en * row_scale_bytes;\n\
                             if (tid < blk_u4) w_lo = siphon_t16_cuda::t16_load_weight_u4_stream(qpn + tid);\n\
                             if (128u + tid < blk_u4) w_hi = siphon_t16_cuda::t16_load_weight_u4_stream(qpn + 128u + tid);\n\
                             if (tid < blk_sc) sc_cur = siphon_t16_cuda::t16_load_scale_u16(spn, tid, is_ue4m4);\n\
                         }}\n\
                         const uint32_t p = csr_offsets[u];\n\
                         if (p < csr_offsets[u + 1u]) {{\n\
                             const uint32_t ts0 = sorted_tok_slot[p];\n\
                             float acc0 = 0.0f;\n\
                             const uint32_t base_ck = lu * n_chunks;\n\
                             const uint4* my_q = s_q_flat + warp_id * row_u4;\n\
                             const uint16_t* my_sc = s_sc_flat + warp_id * n_chunks;\n\
                             #pragma unroll 1\n\
                             for (uint32_t k = 0u; k < n_chunks; ++k) {{\n\
                                 const uint2 xv = s_xi8[base_ck + k][lane];\n\
                                 const float xsc = s_xsc[base_ck + k][lane >> 3u];\n\
                                 const float sc = __half2float(__ushort_as_half(my_sc[k]));\n\
                                 uint32_t w0, w1;\n\
                                 siphon_t16_cuda::t16_s10_extract_pair<{k_bits}u>(reinterpret_cast<const uint32_t*>(my_q + k * {u4_pc}u), lane, w0, w1);\n\
                                 int32_t d = __dp4a(static_cast<int32_t>(is_gauss ? siphon_t16_cuda::t16_gauss_decode4_i8<{k_bits}u>(w0, st_mask, s_glut) : siphon_t16_cuda::t16_s10_decode4_i8<{k_bits}u>(w0)), static_cast<int32_t>(xv.x), 0);\n\
                                 d = __dp4a(static_cast<int32_t>(is_gauss ? siphon_t16_cuda::t16_gauss_decode4_i8<{k_bits}u>(w1, st_mask, s_glut) : siphon_t16_cuda::t16_s10_decode4_i8<{k_bits}u>(w1)), static_cast<int32_t>(xv.y), d);\n\
                                 acc0 = fmaf(static_cast<float>(d), sc * xsc, acc0);\n\
                             }}\n\
                             acc0 = siphon_dsl::warp_sum_f32(acc0);\n\
                             if (lane == 0u) tot = fmaf(acc0, topk_weights[ts0], tot);\n\
                         }}\n\
                         __syncthreads();\n\
                     }}\n\
                 }}\n\
                 if (lane == 0u) latent_out[out_d] = __float2bfloat16_rn(tot);\n\
                 return;\n\
             }}\n\
             uint4 w_cur = make_uint4(0u, 0u, 0u, 0u);\n\
             if (d_ok && lane < first_cnt * {u4_pc}u) w_cur = siphon_t16_cuda::t16_load_weight_u4_stream(w2_q + er_of(0u) * static_cast<uint64_t>(row_bytes) + static_cast<uint64_t>(lane) * 16ull);\n\
             float tot = 0.0f;\n\
             for (uint32_t u = 0u; u < n_uniq; ++u) {{\n\
                 const uint32_t p = csr_offsets[u];\n\
                 if (p >= csr_offsets[u + 1u]) {{\n\
                     if (d_ok && u + 1u < n_uniq && lane < first_cnt * {u4_pc}u) w_cur = siphon_moe_cuda::load_weight_u4(w2_q + er_of(u + 1u) * static_cast<uint64_t>(row_bytes) + static_cast<uint64_t>(lane) * 16ull);\n\
                     continue;\n\
                 }}\n\
                 const uint32_t ts0 = sorted_tok_slot[p];\n\
                 const __nv_bfloat16* h0 = expert_hidden + static_cast<uint64_t>(ts0) * static_cast<uint64_t>(hidden_dim);\n\
                 const uint64_t er_u = er_of(u);\n\
                 const uint8_t* q_ptr = w2_q + er_u * static_cast<uint64_t>(row_bytes);\n\
                 const uint8_t* s_ptr = reinterpret_cast<const uint8_t*>(w2_s) + er_u * row_scale_bytes;\n\
                 if (hoist_h) {{\n\
                     for (uint32_t ck = warp_id; ck < n_chunks; ck += 4u) quant_h(h0, ck << 8u, ck);\n\
                     __syncthreads();\n\
                 }}\n\
                 float acc0 = 0.0f;\n\
                 for (uint32_t ch = 0u; ch < n_chunks; ch += kB1MaxCnt) {{\n\
                     const uint32_t cnt = (n_chunks - ch >= kB1MaxCnt) ? kB1MaxCnt : (n_chunks - ch);\n\
                     if (!hoist_h) {{\n\
                         for (uint32_t ck = warp_id; ck < cnt; ck += 4u) quant_h(h0, (ch + ck) << 8u, ck);\n\
                     }}\n\
                     if (d_ok) {{\n\
                         if (lane < cnt * {u4_pc}u) s_q[warp_id][lane] = w_cur;\n\
                         if (fast_sc) {{\n\
                             const uint32_t n_sc = (cnt << 8u) >> gshift, s_base = (ch << 8u) >> gshift;\n\
                             for (uint32_t si = lane; si < n_sc; si += 32u) s_sc[warp_id][si] = siphon_t16_cuda::t16_load_scale_u16(s_ptr, s_base + si, is_ue4m4);\n\
                         }}\n\
                     }}\n\
                     if (hoist_h) __syncwarp(); else __syncthreads();\n\
                     if (d_ok) {{\n\
                         if (ch + cnt < n_chunks) {{\n\
                             const uint32_t next_cnt = (n_chunks - (ch + cnt) >= kB1MaxCnt) ? kB1MaxCnt : (n_chunks - (ch + cnt));\n\
                             if (lane < next_cnt * {u4_pc}u) w_cur = siphon_moe_cuda::load_weight_u4(q_ptr + static_cast<uint64_t>(ch + cnt) * {ch_bytes}ull + static_cast<uint64_t>(lane) * 16ull);\n\
                         }} else if (u + 1u < n_uniq && lane < first_cnt * {u4_pc}u) {{\n\
                             w_cur = siphon_moe_cuda::load_weight_u4(w2_q + er_of(u + 1u) * static_cast<uint64_t>(row_bytes) + static_cast<uint64_t>(lane) * 16ull);\n\
                         }}\n\
                         #pragma unroll 1\n\
                         for (uint32_t k = 0u; k < cnt; ++k) {{\n\
                             const uint32_t c0 = (ch + k) << 8u, ls = ((k << 8u) + lane * 8u) >> gshift, xs = hoist_h ? (ch + k) : k;\n\
                             const uint2 xv = s_xi8[xs][lane]; const float xsc = s_xsc[xs][lane >> 3u];\n\
                             const float sc = fast_sc ? __half2float(__ushort_as_half(s_sc[warp_id][ls])) : siphon_t16_cuda::t16_load_scale_f32(s_ptr, (c0 + lane * 8u) >> gshift, is_ue4m4);\n\
                             uint32_t w0, w1;\n\
                             siphon_t16_cuda::t16_s10_extract_pair<{k_bits}u>(reinterpret_cast<const uint32_t*>(&s_q[warp_id][k * {u4_pc}u]), lane, w0, w1);\n\
                             int32_t d = __dp4a(static_cast<int32_t>(is_gauss ? siphon_t16_cuda::t16_gauss_decode4_i8<{k_bits}u>(w0, st_mask, s_glut) : siphon_t16_cuda::t16_s10_decode4_i8<{k_bits}u>(w0)), static_cast<int32_t>(xv.x), 0);\n\
                             d = __dp4a(static_cast<int32_t>(is_gauss ? siphon_t16_cuda::t16_gauss_decode4_i8<{k_bits}u>(w1, st_mask, s_glut) : siphon_t16_cuda::t16_s10_decode4_i8<{k_bits}u>(w1)), static_cast<int32_t>(xv.y), d);\n\
                             acc0 = fmaf(static_cast<float>(d), sc * xsc, acc0);\n\
                         }}\n\
                     }}\n\
                     if (hoist_h) __syncwarp(); else __syncthreads();\n\
                 }}\n\
                 if (hoist_h) __syncthreads();\n\
                 if (d_ok) {{ acc0 = siphon_dsl::warp_sum_f32(acc0); if (lane == 0u) tot = fmaf(acc0, topk_weights[ts0], tot); }}\n\
             }}\n\
             if (d_ok && lane == 0u) latent_out[out_d] = __float2bfloat16_rn(tot);\n\
         }}\n\
         \n\
         // T16 (K={k_bits}, {ch_bytes}B/256w) 2-Row-Per-Warp (8 rows/CTA, 128t) B=1 Decode W2+Combine\n\
         // Grid: (latent_dim / 8, 1, 1). Requires gshift == 8, n_chunks <= 5, 8*n_chunks*K <= 256, latent_dim % 8 == 0.\n\
         extern \"C\" __global__ __launch_bounds__(128, 6) void {sym}_b1_r8(\n    {sig}\n) {{\n\
             (void)cb_u8;\n\
             if (num_tokens == 0u || topk == 0u) return;\n\
             const uint32_t tid = threadIdx.x, warp_id = tid >> 5u, lane = tid & 31u;\n\
             const uint32_t r0 = blockIdx.x * 8u;\n\
             const uint32_t row0 = r0 + warp_id * 2u, row1 = row0 + 1u;\n\
             const uint32_t n_uniq = num_unique_out[0];\n\
             if (r0 >= latent_dim) return;\n\
             if (n_uniq == 0u) {{\n\
                 if (lane == 0u) {{\n\
                     if (row0 < latent_dim) latent_out[row0] = __float2bfloat16_rn(0.0f);\n\
                     if (row1 < latent_dim) latent_out[row1] = __float2bfloat16_rn(0.0f);\n\
                 }}\n\
                 return;\n\
             }}\n\
             constexpr uint32_t kR8MaxU4 = (8u * 5u * {u4_pc}u <= 256u) ? (8u * 5u * {u4_pc}u) : 256u;\n\
             __shared__ uint2 s_xi8[36][32];\n\
             __shared__ float s_xsc[36][4];\n\
             __shared__ uint4 s_q[kR8MaxU4];\n\
             __shared__ uint16_t s_sc[40];\n\
             __shared__ uint8_t s_glut[256];\n\
             const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;\n\
             const bool is_gauss_s10 = (group_shift & 0x40000000u) != 0u;\n\
             const bool is_gauss_s12 = (group_shift & 0x20000000u) != 0u;\n\
             const bool is_gauss = is_gauss_s10 || is_gauss_s12;\n\
             const uint32_t st_mask = is_gauss_s12 ? 0xfffu : 0x3ffu;\n\
             const float inv_rms = is_gauss ? siphon_t16_cuda::kT16GaussInvRms : siphon_t16_cuda::kT16InvRms;\n\
             if (is_gauss) {{\n\
                 s_glut[tid] = static_cast<uint8_t>(siphon_t16_cuda::kT16GaussLutI8[tid]);\n\
                 s_glut[tid + 128u] = static_cast<uint8_t>(siphon_t16_cuda::kT16GaussLutI8[tid + 128u]);\n\
                 __syncthreads();\n\
             }}\n\
             const uint32_t n_chunks = hidden_dim >> 8u;\n\
             const uint32_t row_bytes = n_chunks * {ch_bytes}u;\n\
             const uint64_t row_scale_bytes = is_ue4m4 ? static_cast<uint64_t>(n_chunks) : (static_cast<uint64_t>(n_chunks) << 1ull);\n\
             const uint32_t row_u4 = n_chunks * {u4_pc}u;\n\
             const uint32_t blk_u4 = 8u * row_u4;\n\
             const uint32_t blk_sc = 8u * n_chunks;\n\
             const uint32_t max_u_tile = (n_chunks > 0u) ? (36u / n_chunks) : 1u;\n\
             auto quant_h = [&](const __nv_bfloat16* hp, uint32_t c0, uint32_t slot) {{\n\
                 float xsc = 0.0f; uint2 qv;\n\
                 if (pre_rotated != 0u) {{\n\
                     qv = siphon_t16_cuda::t16_quant_bf16u4_to_i8x8_warp(__ldg(reinterpret_cast<const uint4*>(hp + c0 + lane * 8u)), inv_rms, xsc);\n\
                 }} else {{\n\
                     float x[8]; siphon_moe_cuda::load_bf16x8(hp + c0 + lane * 8u, x);\n\
                     siphon_moe_cuda::fwht256_warp(x, lane);\n\
                     qv = siphon_t16_cuda::t16_quant_f32x8_to_i8x8_warp(x, inv_rms, xsc);\n\
                 }}\n\
                 s_xi8[slot][lane] = qv;\n\
                 if ((lane & 7u) == 0u) s_xsc[slot][lane >> 3u] = xsc;\n\
             }};\n\
             float tot0 = 0.0f, tot1 = 0.0f;\n\
             for (uint32_t u_base = 0u; u_base < n_uniq; u_base += max_u_tile) {{\n\
                 const uint32_t u_cnt = (n_uniq - u_base < max_u_tile) ? (n_uniq - u_base) : max_u_tile;\n\
                 uint4 w_lo = make_uint4(0u, 0u, 0u, 0u), w_hi = make_uint4(0u, 0u, 0u, 0u);\n\
                 uint16_t sc_cur = 0u;\n\
                 {{\n\
                     const uint64_t e0 = static_cast<uint64_t>(unique_expert_ids[u_base]) * static_cast<uint64_t>(latent_dim) + static_cast<uint64_t>(r0);\n\
                     const uint4* qp0 = reinterpret_cast<const uint4*>(w2_q + e0 * static_cast<uint64_t>(row_bytes));\n\
                     const uint8_t* sp0 = reinterpret_cast<const uint8_t*>(w2_s) + e0 * row_scale_bytes;\n\
                     if (tid < blk_u4) w_lo = siphon_t16_cuda::t16_load_weight_u4_stream(qp0 + tid);\n\
                     if (128u + tid < blk_u4) w_hi = siphon_t16_cuda::t16_load_weight_u4_stream(qp0 + 128u + tid);\n\
                     if (tid < blk_sc) sc_cur = siphon_t16_cuda::t16_load_scale_u16(sp0, tid, is_ue4m4);\n\
                 }}\n\
                 const uint32_t tot_ck = u_cnt * n_chunks;\n\
                 for (uint32_t idx = warp_id; idx < tot_ck; idx += 4u) {{\n\
                     const uint32_t lu = idx / n_chunks, ck = idx - lu * n_chunks;\n\
                     const uint32_t p = csr_offsets[u_base + lu];\n\
                     if (p < csr_offsets[u_base + lu + 1u]) {{\n\
                         const uint32_t ts = sorted_tok_slot[p];\n\
                         const __nv_bfloat16* hp = expert_hidden + static_cast<uint64_t>(ts) * static_cast<uint64_t>(hidden_dim);\n\
                         quant_h(hp, ck << 8u, idx);\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
                 for (uint32_t lu = 0u; lu < u_cnt; ++lu) {{\n\
                     const uint32_t u = u_base + lu;\n\
                     if (tid < blk_u4) s_q[tid] = w_lo;\n\
                     if (128u + tid < blk_u4) s_q[128u + tid] = w_hi;\n\
                     if (tid < blk_sc) s_sc[tid] = sc_cur;\n\
                     __syncthreads();\n\
                     if (lu + 1u < u_cnt) {{\n\
                         const uint64_t en = static_cast<uint64_t>(unique_expert_ids[u + 1u]) * static_cast<uint64_t>(latent_dim) + static_cast<uint64_t>(r0);\n\
                         const uint4* qpn = reinterpret_cast<const uint4*>(w2_q + en * static_cast<uint64_t>(row_bytes));\n\
                         const uint8_t* spn = reinterpret_cast<const uint8_t*>(w2_s) + en * row_scale_bytes;\n\
                         if (tid < blk_u4) w_lo = siphon_t16_cuda::t16_load_weight_u4_stream(qpn + tid);\n\
                         if (128u + tid < blk_u4) w_hi = siphon_t16_cuda::t16_load_weight_u4_stream(qpn + 128u + tid);\n\
                         if (tid < blk_sc) sc_cur = siphon_t16_cuda::t16_load_scale_u16(spn, tid, is_ue4m4);\n\
                     }}\n\
                     const uint32_t p = csr_offsets[u];\n\
                     if (p < csr_offsets[u + 1u]) {{\n\
                         const uint32_t ts0 = sorted_tok_slot[p];\n\
                         float acc0 = 0.0f, acc1 = 0.0f;\n\
                         const uint32_t base_ck = lu * n_chunks;\n\
                         const uint4* my_q0 = s_q + (warp_id * 2u) * row_u4;\n\
                         const uint4* my_q1 = my_q0 + row_u4;\n\
                         const uint16_t* my_sc0 = s_sc + (warp_id * 2u) * n_chunks;\n\
                         const uint16_t* my_sc1 = my_sc0 + n_chunks;\n\
                         #pragma unroll 1\n\
                         for (uint32_t k = 0u; k < n_chunks; ++k) {{\n\
                             const uint2 xv = s_xi8[base_ck + k][lane];\n\
                             const float xsc = s_xsc[base_ck + k][lane >> 3u];\n\
                             const float sc0 = __half2float(__ushort_as_half(my_sc0[k])) * xsc;\n\
                             const float sc1 = __half2float(__ushort_as_half(my_sc1[k])) * xsc;\n\
                             uint32_t w0, w1, w2, w3;\n\
                             siphon_t16_cuda::t16_s10_extract_pair<{k_bits}u>(reinterpret_cast<const uint32_t*>(my_q0 + k * {u4_pc}u), lane, w0, w1);\n\
                             int32_t d0 = __dp4a(static_cast<int32_t>(is_gauss ? siphon_t16_cuda::t16_gauss_decode4_i8<{k_bits}u>(w0, st_mask, s_glut) : siphon_t16_cuda::t16_s10_decode4_i8<{k_bits}u>(w0)), static_cast<int32_t>(xv.x), 0);\n\
                             d0 = __dp4a(static_cast<int32_t>(is_gauss ? siphon_t16_cuda::t16_gauss_decode4_i8<{k_bits}u>(w1, st_mask, s_glut) : siphon_t16_cuda::t16_s10_decode4_i8<{k_bits}u>(w1)), static_cast<int32_t>(xv.y), d0);\n\
                             acc0 = fmaf(static_cast<float>(d0), sc0, acc0);\n\
                             siphon_t16_cuda::t16_s10_extract_pair<{k_bits}u>(reinterpret_cast<const uint32_t*>(my_q1 + k * {u4_pc}u), lane, w2, w3);\n\
                             int32_t d1 = __dp4a(static_cast<int32_t>(is_gauss ? siphon_t16_cuda::t16_gauss_decode4_i8<{k_bits}u>(w2, st_mask, s_glut) : siphon_t16_cuda::t16_s10_decode4_i8<{k_bits}u>(w2)), static_cast<int32_t>(xv.x), 0);\n\
                             d1 = __dp4a(static_cast<int32_t>(is_gauss ? siphon_t16_cuda::t16_gauss_decode4_i8<{k_bits}u>(w3, st_mask, s_glut) : siphon_t16_cuda::t16_s10_decode4_i8<{k_bits}u>(w3)), static_cast<int32_t>(xv.y), d1);\n\
                             acc1 = fmaf(static_cast<float>(d1), sc1, acc1);\n\
                         }}\n\
                         acc0 = siphon_dsl::warp_sum_f32(acc0);\n\
                         acc1 = siphon_dsl::warp_sum_f32(acc1);\n\
                         if (lane == 0u) {{\n\
                             const float tw = topk_weights[ts0];\n\
                             tot0 = fmaf(acc0, tw, tot0);\n\
                             tot1 = fmaf(acc1, tw, tot1);\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                 }}\n\
             }}\n\
             if (lane == 0u) {{\n\
                 latent_out[row0] = __float2bfloat16_rn(tot0);\n\
                 latent_out[row1] = __float2bfloat16_rn(tot1);\n\
             }}\n\
         }}\n\
         \n\
         // T16 (K={k_bits}, {ch_bytes}B/256w) INT8 Tensor Core MMA (m16n8k32, M_TILE=32) Expert-Parallel Prefill W2+Combine\n\
         // Grid: ((latent_dim + 31)/32, max_unique, 1). Expects zeroed float* in `latent_out`.\n\
         extern \"C\" __global__ __launch_bounds__(128, 4) void {sym}_mma(\n    {sig}\n) {{\n\
             (void)cb_u8; (void)num_tokens;\n\
             #if __CUDA_ARCH__ >= 800\n\
             const uint32_t u = blockIdx.y;\n\
             if (u >= num_unique_out[0] || topk == 0u) return;\n\
             const uint32_t p_start = csr_offsets[u], p_end = csr_offsets[u + 1u];\n\
             if (p_start >= p_end) return;\n\
             const uint32_t tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;\n\
             const uint32_t d_base = blockIdx.x * 32u + wid * 8u;\n\
             const uint32_t expert_id = unique_expert_ids[u], n_chunks = hidden_dim >> 8u;\n\
             const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;\n\
             const bool is_gauss_s10 = (group_shift & 0x40000000u) != 0u;\n\
             const bool is_gauss_s12 = (group_shift & 0x20000000u) != 0u;\n\
             const bool is_gauss = is_gauss_s10 || is_gauss_s12;\n\
             const uint32_t st_mask = is_gauss_s12 ? 0xfffu : 0x3ffu;\n\
             const float inv_rms = is_gauss ? siphon_t16_cuda::kT16GaussInvRms : siphon_t16_cuda::kT16InvRms;\n\
             const uint32_t gshift = group_shift & 0x1fffffffu;\n\
             constexpr uint32_t kWords = 4u * {k_bits}u;\n\
             __shared__ uint8_t s_glut[256];\n\
             __shared__ uint2 s_xi8[32][32];\n\
             __shared__ float s_xsc[32][4];\n\
             __shared__ uint32_t s_wq[4][8][kWords];\n\
             __shared__ float s_wsc[4][8][4];\n\
             __shared__ uint32_t s_tok[32];\n\
             __shared__ float s_tw[32];\n\
             __shared__ uint64_t s_hoff[32];\n\
             if (is_gauss) {{\n\
                 s_glut[tid] = static_cast<uint8_t>(siphon_t16_cuda::kT16GaussLutI8[tid]);\n\
                 s_glut[tid + 128u] = static_cast<uint8_t>(siphon_t16_cuda::kT16GaussLutI8[tid + 128u]);\n\
             }}\n\
             __syncthreads();\n\
             const uint64_t row_bytes = static_cast<uint64_t>(n_chunks) * {ch_bytes}ull;\n\
             const uint64_t row_scales = static_cast<uint64_t>(hidden_dim >> gshift);\n\
             const uint64_t row_scale_bytes = is_ue4m4 ? row_scales : (row_scales << 1ull);\n\
             const uint64_t exp_base = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(latent_dim);\n\
             const uint8_t* ws_base = reinterpret_cast<const uint8_t*>(w2_s);\n\
             float* out_f32 = reinterpret_cast<float*>(latent_out);\n\
             const uint32_t gid = lane >> 2u, tig = lane & 3u;\n\
             auto decode4 = [&](uint32_t win) -> uint32_t {{\n\
                 return is_gauss\n\
                     ? siphon_t16_cuda::t16_gauss_decode4_i8<{k_bits}u>(win, st_mask, s_glut)\n\
                     : siphon_t16_cuda::t16_s10_decode4_i8<{k_bits}u>(win);\n\
             }};\n\
             for (uint32_t p = p_start + blockIdx.z * 32u; p < p_end; p += gridDim.z * 32u) {{\n\
                 const uint32_t bc = (p_end - p < 32u) ? (p_end - p) : 32u;\n\
                 const bool has_m1 = bc > 16u;\n\
                 if (tid < 32u) {{\n\
                     const uint32_t ts = sorted_tok_slot[p + (tid < bc ? tid : 0u)];\n\
                     s_tok[tid] = ts / topk;\n\
                     s_tw[tid] = topk_weights[ts];\n\
                     s_hoff[tid] = static_cast<uint64_t>(ts) * static_cast<uint64_t>(hidden_dim);\n\
                 }}\n\
                 __syncthreads();\n\
                 float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;\n\
                 float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;\n\
                 for (uint32_t ch = 0u; ch < n_chunks; ++ch) {{\n\
                     const uint32_t ch0 = ch << 8u;\n\
                     for (uint32_t sl = wid; sl < bc; sl += 4u) {{\n\
                         const __nv_bfloat16* hp = expert_hidden + s_hoff[sl];\n\
                         float xsc = 0.0f; uint2 qv;\n\
                         if (pre_rotated != 0u) {{\n\
                             qv = siphon_t16_cuda::t16_quant_bf16u4_to_i8x8_warp(__ldg(reinterpret_cast<const uint4*>(hp + ch0 + lane * 8u)), inv_rms, xsc);\n\
                         }} else {{\n\
                             float rx[8]; siphon_moe_cuda::load_bf16x8(hp + ch0 + lane * 8u, rx);\n\
                             siphon_moe_cuda::fwht256_warp(rx, lane);\n\
                             qv = siphon_t16_cuda::t16_quant_f32x8_to_i8x8_warp(rx, inv_rms, xsc);\n\
                         }}\n\
                         s_xi8[sl][lane] = qv;\n\
                         if ((lane & 7u) == 0u) s_xsc[sl][lane >> 3u] = xsc;\n\
                     }}\n\
                     if (d_base < latent_dim) {{\n\
                         constexpr uint32_t kTotalU4 = 8u * {k_bits}u;\n\
                         for (uint32_t idx = lane; idx < kTotalU4; idx += 32u) {{\n\
                             const uint32_t rr = idx / {k_bits}u, cc = idx % {k_bits}u;\n\
                             const uint32_t gr = (d_base + rr < latent_dim) ? (d_base + rr) : (latent_dim - 1u);\n\
                             *reinterpret_cast<uint4*>(&s_wq[wid][rr][cc * 4u]) = siphon_moe_cuda::load_weight_u4(\n\
                                 w2_q + (exp_base + gr) * row_bytes + static_cast<uint64_t>(ch) * {ch_bytes}ull + static_cast<uint64_t>(cc) * 16ull);\n\
                         }}\n\
                         {{\n\
                             const uint32_t rr = lane >> 2u, sg = lane & 3u;\n\
                             const uint32_t gr = (d_base + rr < latent_dim) ? (d_base + rr) : (latent_dim - 1u);\n\
                             s_wsc[wid][rr][sg] = siphon_t16_cuda::t16_load_scale_f32(ws_base + (exp_base + gr) * row_scale_bytes, (ch0 + (sg << 6u)) >> gshift, is_ue4m4);\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                     if (d_base < latent_dim) {{\n\
                         const uint32_t* w32 = s_wq[wid][gid];\n\
                         const uint8_t* sx_bytes = reinterpret_cast<const uint8_t*>(s_xi8);\n\
                         #pragma unroll\n\
                         for (uint32_t sg = 0u; sg < 4u; ++sg) {{\n\
                             int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;\n\
                             int32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;\n\
                             #pragma unroll\n\
                             for (uint32_t ks = 0u; ks < 2u; ++ks) {{\n\
                                 const uint32_t step = sg * 2u + ks;\n\
                                 const uint32_t k0 = step * 32u;\n\
                                 const uint32_t bo0 = (step * 8u + tig) * (2u * {k_bits}u);\n\
                                 const uint32_t w0i = bo0 >> 5u, w0n = (w0i + 1u == kWords) ? 0u : (w0i + 1u);\n\
                                 const uint32_t b0 = decode4(__funnelshift_r(w32[w0i], w32[w0n], bo0 & 31u));\n\
                                 const uint32_t bo1 = (step * 8u + 4u + tig) * (2u * {k_bits}u);\n\
                                 const uint32_t w1i = bo1 >> 5u, w1n = (w1i + 1u == kWords) ? 0u : (w1i + 1u);\n\
                                 const uint32_t b1 = decode4(__funnelshift_r(w32[w1i], w32[w1n], bo1 & 31u));\n\
                                 {{\n\
                                     const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sx_bytes + gid * 256u + k0 + tig * 4u);\n\
                                     const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sx_bytes + (gid + 8u) * 256u + k0 + tig * 4u);\n\
                                     const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sx_bytes + gid * 256u + k0 + 16u + tig * 4u);\n\
                                     const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sx_bytes + (gid + 8u) * 256u + k0 + 16u + tig * 4u);\n\
                                     asm volatile(\n\
                                         \"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 \"\n\
                                         \"{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\\n\"\n\
                                         : \"+r\"(d0), \"+r\"(d1), \"+r\"(d2), \"+r\"(d3)\n\
                                         : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1)\n\
                                     );\n\
                                 }}\n\
                                 if (has_m1) {{\n\
                                     const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sx_bytes + (16u + gid) * 256u + k0 + tig * 4u);\n\
                                     const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sx_bytes + (24u + gid) * 256u + k0 + tig * 4u);\n\
                                     const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sx_bytes + (16u + gid) * 256u + k0 + 16u + tig * 4u);\n\
                                     const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sx_bytes + (24u + gid) * 256u + k0 + 16u + tig * 4u);\n\
                                     asm volatile(\n\
                                         \"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 \"\n\
                                         \"{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\\n\"\n\
                                         : \"+r\"(e0), \"+r\"(e1), \"+r\"(e2), \"+r\"(e3)\n\
                                         : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1)\n\
                                     );\n\
                                 }}\n\
                             }}\n\
                             const float ws0 = s_wsc[wid][tig * 2u][sg], ws1 = s_wsc[wid][tig * 2u + 1u][sg];\n\
                             const float xs0 = s_xsc[gid][sg], xs1 = s_xsc[gid + 8u][sg];\n\
                             c0 = fmaf(static_cast<float>(d0), xs0 * ws0, c0);\n\
                             c1 = fmaf(static_cast<float>(d1), xs0 * ws1, c1);\n\
                             c2 = fmaf(static_cast<float>(d2), xs1 * ws0, c2);\n\
                             c3 = fmaf(static_cast<float>(d3), xs1 * ws1, c3);\n\
                             if (has_m1) {{\n\
                                 const float xs2 = s_xsc[16u + gid][sg], xs3 = s_xsc[24u + gid][sg];\n\
                                 c4 = fmaf(static_cast<float>(e0), xs2 * ws0, c4);\n\
                                 c5 = fmaf(static_cast<float>(e1), xs2 * ws1, c5);\n\
                                 c6 = fmaf(static_cast<float>(e2), xs3 * ws0, c6);\n\
                                 c7 = fmaf(static_cast<float>(e3), xs3 * ws1, c7);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                 }}\n\
                 auto add_out = [&](uint32_t r, uint32_t col, float val) {{\n\
                     if (r < bc && col < latent_dim) {{\n\
                         atomicAdd(&out_f32[static_cast<uint64_t>(s_tok[r]) * static_cast<uint64_t>(latent_dim) + col], val * s_tw[r]);\n\
                     }}\n\
                 }};\n\
                 add_out(gid, d_base + tig * 2u, c0);\n\
                 add_out(gid, d_base + tig * 2u + 1u, c1);\n\
                 add_out(gid + 8u, d_base + tig * 2u, c2);\n\
                 add_out(gid + 8u, d_base + tig * 2u + 1u, c3);\n\
                 if (has_m1) {{\n\
                     add_out(16u + gid, d_base + tig * 2u, c4);\n\
                     add_out(16u + gid, d_base + tig * 2u + 1u, c5);\n\
                     add_out(24u + gid, d_base + tig * 2u, c6);\n\
                     add_out(24u + gid, d_base + tig * 2u + 1u, c7);\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
             #endif\n\
         }}"
    );
    [
        u32::try_from(hidden_dim.div_ceil(4)).unwrap_or(1).max(1),
        1,
        1,
    ]
}

/// Emits a zero-spill (`0B` stack frame, `0B` spills, `1,028 B` static SMEM) GPU batched
/// right-looking in-place lower-triangular Cholesky kernel (`256x256` blocks) for Block-256 LDLQ.
///
/// Geometry: `1` CTA (`256` threads) per `256x256` block (`grid = (n_blocks, 1, 1)`).
/// Clamps diagonal pivots to `>= max(diag_floor, 1e-30f)` and zeroes the strict upper triangle.
///
/// Required parameter names in `sig`: `blocks`, `n_blocks`, `diag_floor`.
#[cfg(feature = "backend-cuda")]
pub(crate) fn emit_ldlq_batched_chol256_cuda(
    out: &mut String,
    sym: &str,
    attrs: &str,
    sig: &str,
) -> [u32; 3] {
    let launch_attrs = if attrs.is_empty() {
        "__launch_bounds__(256, 4)"
    } else {
        attrs
    };
    let _ = writeln!(
        out,
        "\n// Batched 256x256 In-Place Lower-Triangular Cholesky (1 CTA/block, zero strict upper triangle)\n\
         extern \"C\" __global__ {launch_attrs} void {sym}(\n    {sig}\n) {{\n\
             const uint32_t b = blockIdx.x;\n\
             if (b >= n_blocks) return;\n\
             float* M = blocks + static_cast<uint64_t>(b) * 65536ull;\n\
             __shared__ float s_col_k[256];\n\
             __shared__ float s_inv_d;\n\
             const uint32_t tid = threadIdx.x;\n\
             const float floor_v = fmaxf(diag_floor, 1e-30f);\n\
             #pragma unroll 1\n\
             for (uint32_t k = 0u; k < 256u; ++k) {{\n\
                 if (tid == 0u) {{\n\
                     const float d = sqrtf(fmaxf(M[k * 256u + k], floor_v));\n\
                     M[k * 256u + k] = d;\n\
                     s_inv_d = 1.0f / d;\n\
                 }}\n\
                 __syncthreads();\n\
                 const float inv_d = s_inv_d;\n\
                 if (tid > k) {{\n\
                     const float v = M[tid * 256u + k] * inv_d;\n\
                     M[tid * 256u + k] = v;\n\
                     s_col_k[tid] = v;\n\
                 }} else if (tid < k) {{\n\
                     M[tid * 256u + k] = 0.0f;\n\
                 }}\n\
                 __syncthreads();\n\
                 if (tid > k) {{\n\
                     const float li = s_col_k[tid];\n\
                     float* row = M + tid * 256u;\n\
                     #pragma unroll 1\n\
                     for (uint32_t j = k + 1u; j <= tid; ++j) {{\n\
                         row[j] = fmaf(-li, s_col_k[j], row[j]);\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

/// Emits a zero-spill (`0B` stack frame, `0B` spills, `64 B` static SMEM) GPU per-expert
/// `T16` (`K in 2..=8`) Data-Free output-gain statistics accumulator (`[sum_w2, sum_qw]` in `f64`).
///
/// Geometry: `128` threads/CTA (`4` warps = `4` rows/CTA), `grid = (out_dim.div_ceil(4), n_experts, 1)`.
/// Accumulates in exact IEEE-754 `double` across each row, block-reduces across the 4 warps,
/// and issues only 2 native `atomicAdd(double*, double)` ops per CTA into `stats_out[e*2 + {0,1}]`.
/// Caller must zero `stats_out[0..n_experts*2]` before launch.
///
/// Required parameter names in `sig`: `w_rot`, `codes`, `scales`, `stats_out`, `n_experts`,
/// `out_dim`, `in_dim`, `k_bits`.
#[cfg(feature = "backend-cuda")]
pub(crate) fn emit_t16_gain_stats_cuda(
    out: &mut String,
    sym: &str,
    attrs: &str,
    sig: &str,
) -> [u32; 3] {
    let launch_attrs = if attrs.is_empty() {
        "__launch_bounds__(128, 6)"
    } else {
        attrs
    };
    let _ = writeln!(
        out,
        "\n// T16 (K=2..=8) Per-Expert Output-Gain Stats ([sum_w2, sum_qw] in f64 via native double atomicAdd)\n\
         extern \"C\" __global__ {launch_attrs} void {sym}(\n    {sig}\n) {{\n\
             const uint32_t e = blockIdx.y;\n\
             if (e >= n_experts || out_dim == 0u || in_dim == 0u) return;\n\
             const uint32_t tid = threadIdx.x, warp = tid >> 5u, lane = tid & 31u;\n\
             const uint32_t row = blockIdx.x * 4u + warp;\n\
             double sum_w2 = 0.0, sum_qw = 0.0;\n\
             if (row < out_dim) {{\n\
                 const bool is_ue4m4 = (k_bits & 0x80000000u) != 0u;\n\
                 const bool is_gauss_s10 = (k_bits & 0x40000000u) != 0u;\n\
                 const bool is_gauss_s12 = (k_bits & 0x20000000u) != 0u;\n\
                 const bool is_gauss = is_gauss_s10 || is_gauss_s12;\n\
                 const uint32_t st_mask = is_gauss_s12 ? 0xfffu : 0x3ffu;\n\
                 const uint32_t kb = k_bits & 0x1fffffffu;\n\
                 const uint32_t n_chunks = in_dim >> 8u;\n\
                 const uint32_t k_lo = kb >> 1u;\n\
                 const uint32_t ch_bytes = 16u * kb;\n\
                 const uint64_t g_row = static_cast<uint64_t>(e) * static_cast<uint64_t>(out_dim) + static_cast<uint64_t>(row);\n\
                 const float* w_ptr = w_rot + g_row * static_cast<uint64_t>(in_dim);\n\
                 const uint8_t* c_ptr = codes + g_row * static_cast<uint64_t>(n_chunks) * static_cast<uint64_t>(ch_bytes);\n\
                 const uint64_t sc_row_bytes = is_ue4m4 ? static_cast<uint64_t>(n_chunks) : (static_cast<uint64_t>(n_chunks) << 1ull);\n\
                 const uint8_t* s_ptr = reinterpret_cast<const uint8_t*>(scales) + g_row * sc_row_bytes;\n\
                 auto dec_unit = [&](uint32_t st) -> float {{\n\
                     return is_gauss\n\
                         ? siphon_t16_cuda::t16_gauss_unit_f32(st & st_mask)\n\
                         : siphon_t16_cuda::t16_unit_f32(st & 0x3ffu);\n\
                 }};\n\
                 #pragma unroll 1\n\
                 for (uint32_t ch = 0u; ch < n_chunks; ++ch) {{\n\
                     const float sc = siphon_t16_cuda::t16_load_scale_f32(s_ptr, ch, is_ue4m4);\n\
                     uint32_t win0, win1;\n\
                     siphon_t16_cuda::t16_s10_extract_pair_dyn(\n\
                         reinterpret_cast<const uint32_t*>(c_ptr + static_cast<uint64_t>(ch) * static_cast<uint64_t>(ch_bytes)),\n\
                         lane, kb, win0, win1\n\
                     );\n\
                     const float4 v0 = __ldg(reinterpret_cast<const float4*>(w_ptr + (ch << 8u) + lane * 8u));\n\
                     const float4 v1 = __ldg(reinterpret_cast<const float4*>(w_ptr + (ch << 8u) + lane * 8u + 4u));\n\
                     const float q0 = dec_unit(win0) * sc;\n\
                     const float q1 = dec_unit(win0 >> k_lo) * sc;\n\
                     const float q2 = dec_unit(win0 >> kb) * sc;\n\
                     const float q3 = dec_unit(win0 >> (kb + k_lo)) * sc;\n\
                     const float q4 = dec_unit(win1) * sc;\n\
                     const float q5 = dec_unit(win1 >> k_lo) * sc;\n\
                     const float q6 = dec_unit(win1 >> kb) * sc;\n\
                     const float q7 = dec_unit(win1 >> (kb + k_lo)) * sc;\n\
                     const double w2_loc = static_cast<double>(v0.x) * static_cast<double>(v0.x)\n\
                         + static_cast<double>(v0.y) * static_cast<double>(v0.y)\n\
                         + static_cast<double>(v0.z) * static_cast<double>(v0.z)\n\
                         + static_cast<double>(v0.w) * static_cast<double>(v0.w)\n\
                         + static_cast<double>(v1.x) * static_cast<double>(v1.x)\n\
                         + static_cast<double>(v1.y) * static_cast<double>(v1.y)\n\
                         + static_cast<double>(v1.z) * static_cast<double>(v1.z)\n\
                         + static_cast<double>(v1.w) * static_cast<double>(v1.w);\n\
                     const double qw_loc = static_cast<double>(v0.x) * static_cast<double>(q0)\n\
                         + static_cast<double>(v0.y) * static_cast<double>(q1)\n\
                         + static_cast<double>(v0.z) * static_cast<double>(q2)\n\
                         + static_cast<double>(v0.w) * static_cast<double>(q3)\n\
                         + static_cast<double>(v1.x) * static_cast<double>(q4)\n\
                         + static_cast<double>(v1.y) * static_cast<double>(q5)\n\
                         + static_cast<double>(v1.z) * static_cast<double>(q6)\n\
                         + static_cast<double>(v1.w) * static_cast<double>(q7);\n\
                     sum_w2 += w2_loc;\n\
                     sum_qw += qw_loc;\n\
                 }}\n\
             }}\n\
             #pragma unroll\n\
             for (int m = 16; m >= 1; m >>= 1) {{\n\
                 sum_w2 += __shfl_xor_sync(0xffffffffu, sum_w2, m);\n\
                 sum_qw += __shfl_xor_sync(0xffffffffu, sum_qw, m);\n\
             }}\n\
             __shared__ double s_w2[4], s_qw[4];\n\
             if (lane == 0u) {{ s_w2[warp] = sum_w2; s_qw[warp] = sum_qw; }}\n\
             __syncthreads();\n\
             if (tid == 0u) {{\n\
                 const double tw2 = s_w2[0] + s_w2[1] + s_w2[2] + s_w2[3];\n\
                 const double tqw = s_qw[0] + s_qw[1] + s_qw[2] + s_qw[3];\n\
                 atomicAdd(stats_out + static_cast<uint64_t>(e) * 2ull, tw2);\n\
                 atomicAdd(stats_out + static_cast<uint64_t>(e) * 2ull + 1ull, tqw);\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}
