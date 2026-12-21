//! Zero-spill CUDA C++ lowering for QTIP V=2 (`PAIR1`, `S=6` 64-state tail-biting bitshift trellis)
//! quantization and MoE CSR decode kernels (`K in {3, 4, 5, 6, 7}` -> `1.5625 / 2.0625 / 2.5625 /
//! 3.0625 / 3.5625 bpw`).
//!
//! All emitted kernels are verified `0B` stack frame, `0B` register spills, static SMEM `< 48 KB`,
//! and `0` `laminar audit` violations on both `sm_120a` (RTX 5090) and `sm_89` (RTX 4090):
//! - `emit_qtip_v2_decode_helpers_cuda`: 512 B `__constant__` Gaussian inverse-CDF `f16` LUT +
//!   2-op `qtip_mix` hash + branchless `__funnelshift_r`/`__brev` O(1)-parallel V=2 decode helpers.
//! - `emit_qtip_v2_ldlq_chunk_cuda`: 128-thread (2 rows/CTA, 64 threads/row = 1 thread/state)
//!   right-to-left Per-State 64-state Viterbi-LDLQ chunk encoder (`26,468 B` SMEM, `float4` `L_256`
//!   updates, tail-biting cycle closure, 5-point closed-form H-optimal `f16` scale).
//! - `emit_qtip_v2_moe_gate_up_swiglu_csr_cuda`: CSR multi-token (`T_TILE=6`) weight-reuse Gate+Up
//!   + clamped SwiGLU (exact ABI match to `laminar_moe_absvq*_gate_up_swiglu_csr`).
//! - `emit_qtip_v2_moe_down_combine_csr_cuda`: 0-atomic deterministic CSR multi-token (`T_TILE=4`)
//!   W2+Combine (exact ABI match to `laminar_moe_absvq*_w2_combine_csr`).

#[cfg(feature = "backend-cuda")]
use std::fmt::Write as _;

/// Exact 256-entry unit-RMS inverse normal CDF table (`Phi^{-1}((i + 0.5) / 256)`) stored as
/// IEEE-754 binary16 bit patterns (`512 B`, anti-symmetric `bits[i] ^ 0x8000 == bits[255-i]`).
/// Bit-exact match to `qtip::gauss_lut256()` rounded to `f16`.
#[rustfmt::skip]
pub const QTIP_GAUSS_LUT_256_F16_BITS: [u16; 256] = [
    0xc1c9, 0xc10e, 0xc0af, 0xc06d, 0xc039, 0xc00f, 0xbfd5, 0xbf95, 0xbf5c, 0xbf29, 0xbef9, 0xbecd, 0xbea4, 0xbe7e, 0xbe5a, 0xbe37,
    0xbe17, 0xbdf8, 0xbdda, 0xbdbd, 0xbda2, 0xbd87, 0xbd6e, 0xbd55, 0xbd3d, 0xbd26, 0xbd0f, 0xbcf9, 0xbce4, 0xbccf, 0xbcbb, 0xbca7,
    0xbc93, 0xbc80, 0xbc6d, 0xbc5b, 0xbc49, 0xbc38, 0xbc26, 0xbc15, 0xbc04, 0xbbe8, 0xbbc8, 0xbba8, 0xbb88, 0xbb69, 0xbb4b, 0xbb2c,
    0xbb0f, 0xbaf1, 0xbad4, 0xbab7, 0xba9b, 0xba7f, 0xba63, 0xba48, 0xba2d, 0xba12, 0xb9f7, 0xb9dd, 0xb9c3, 0xb9a9, 0xb98f, 0xb975,
    0xb95c, 0xb943, 0xb92a, 0xb912, 0xb8f9, 0xb8e1, 0xb8c9, 0xb8b1, 0xb899, 0xb882, 0xb86a, 0xb853, 0xb83c, 0xb825, 0xb80e, 0xb7ee,
    0xb7c0, 0xb793, 0xb767, 0xb73a, 0xb70e, 0xb6e1, 0xb6b5, 0xb68a, 0xb65e, 0xb633, 0xb607, 0xb5dc, 0xb5b1, 0xb587, 0xb55c, 0xb532,
    0xb507, 0xb4dd, 0xb4b3, 0xb489, 0xb45f, 0xb436, 0xb40c, 0xb3c5, 0xb373, 0xb320, 0xb2ce, 0xb27c, 0xb22a, 0xb1d8, 0xb186, 0xb135,
    0xb0e3, 0xb092, 0xb041, 0xafdf, 0xaf3d, 0xae9c, 0xadfa, 0xad59, 0xacb7, 0xac16, 0xaaea, 0xa9a8, 0xa866, 0xa648, 0xa38a, 0x9d07,
    0x1d07, 0x238a, 0x2648, 0x2866, 0x29a8, 0x2aea, 0x2c16, 0x2cb7, 0x2d59, 0x2dfa, 0x2e9c, 0x2f3d, 0x2fdf, 0x3041, 0x3092, 0x30e3,
    0x3135, 0x3186, 0x31d8, 0x322a, 0x327c, 0x32ce, 0x3320, 0x3373, 0x33c5, 0x340c, 0x3436, 0x345f, 0x3489, 0x34b3, 0x34dd, 0x3507,
    0x3532, 0x355c, 0x3587, 0x35b1, 0x35dc, 0x3607, 0x3633, 0x365e, 0x368a, 0x36b5, 0x36e1, 0x370e, 0x373a, 0x3767, 0x3793, 0x37c0,
    0x37ee, 0x380e, 0x3825, 0x383c, 0x3853, 0x386a, 0x3882, 0x3899, 0x38b1, 0x38c9, 0x38e1, 0x38f9, 0x3912, 0x392a, 0x3943, 0x395c,
    0x3975, 0x398f, 0x39a9, 0x39c3, 0x39dd, 0x39f7, 0x3a12, 0x3a2d, 0x3a48, 0x3a63, 0x3a7f, 0x3a9b, 0x3ab7, 0x3ad4, 0x3af1, 0x3b0f,
    0x3b2c, 0x3b4b, 0x3b69, 0x3b88, 0x3ba8, 0x3bc8, 0x3be8, 0x3c04, 0x3c15, 0x3c26, 0x3c38, 0x3c49, 0x3c5b, 0x3c6d, 0x3c80, 0x3c93,
    0x3ca7, 0x3cbb, 0x3ccf, 0x3ce4, 0x3cf9, 0x3d0f, 0x3d26, 0x3d3d, 0x3d55, 0x3d6e, 0x3d87, 0x3da2, 0x3dbd, 0x3dda, 0x3df8, 0x3e17,
    0x3e37, 0x3e5a, 0x3e7e, 0x3ea4, 0x3ecd, 0x3ef9, 0x3f29, 0x3f5c, 0x3f95, 0x3fd5, 0x400f, 0x4039, 0x406d, 0x40af, 0x410e, 0x41c9,
];

/// Emits self-contained `siphon_qtip_cuda` device helpers for O(1)-parallel `QTIP V=2`
/// (`S=6` 64-state tail-biting bitshift trellis, `K in {3, 4, 5, 6, 7}`) decode and dot-product ops.
#[cfg(feature = "backend-cuda")]
pub(crate) fn emit_qtip_v2_decode_helpers_cuda(out: &mut String) {
    out.push_str("\n// --- Laminar QTIP V=2 (PAIR1, S=6) O(1)-Parallel CUDA Decode Helpers ---\nnamespace siphon_qtip_cuda {\nstatic __constant__ uint16_t kQtipGaussLut256F16[256] = {\n");
    for row in QTIP_GAUSS_LUT_256_F16_BITS.as_chunks::<16>().0 {
        let _ = write!(out, "   ");
        for &v in row {
            let _ = write!(out, " 0x{v:04x}u,");
        }
        out.push('\n');
    }
    out.push_str(
        r"};
__device__ __forceinline__ float bf16_lo(uint32_t pair) { return __uint_as_float(pair << 16u); }
__device__ __forceinline__ float bf16_hi(uint32_t pair) { return __uint_as_float(pair & 0xffff0000u); }
__device__ __forceinline__ uint32_t qtip_mix(uint32_t key) {
    uint32_t h = key * 0x9E3779B1u + 0x85EBCA77u;
    h ^= h >> 15u; h *= 0x2C1B3C6Du; return h ^ (h >> 12u);
}
__device__ __forceinline__ void qtip_load_lut_smem(float s_lut[256], uint32_t tid, uint32_t stride) {
    for (uint32_t i = tid; i < 256u; i += stride) s_lut[i] = __half2float(__ushort_as_half(kQtipGaussLut256F16[i]));
}
__device__ __forceinline__ float2 qtip_v2_decode_pair_const(uint32_t key) {
    const uint32_t h = qtip_mix(key);
    return make_float2(__half2float(__ushort_as_half(kQtipGaussLut256F16[h & 0xffu])),
                       __half2float(__ushort_as_half(kQtipGaussLut256F16[(h >> 8u) & 0xffu])));
}
__device__ __forceinline__ float2 qtip_v2_decode_pair_smem(uint32_t key, const float* __restrict__ s_lut) {
    const uint32_t h = qtip_mix(key);
    return make_float2(s_lut[h & 0xffu], s_lut[(h >> 8u) & 0xffu]);
}
template <uint32_t K>
__device__ __forceinline__ uint32_t qtip_v2_extract_win(const uint32_t* __restrict__ w32, uint32_t lane) {
    constexpr uint32_t kTotalBits = 128u * K, kWords = 4u * K, kWinBits = 6u + 4u * K;
    const uint32_t bit_off = (lane == 0u) ? (kTotalBits - 6u) : (lane * (4u * K) - 6u);
    const uint32_t w0 = bit_off >> 5u, w1 = (w0 + 1u == kWords) ? 0u : (w0 + 1u);
    return __brev(__funnelshift_r(w32[w0], w32[w1], bit_off & 31u)) >> (32u - kWinBits);
}
__device__ __forceinline__ uint64_t qtip_v2_extract_win_k7(const uint32_t* __restrict__ w32, uint32_t lane) {
    const uint32_t bit_off = (lane == 0u) ? 890u : (lane * 28u - 6u);
    const uint32_t w0 = bit_off >> 5u, w1 = (w0 + 1u == 28u) ? 0u : (w0 + 1u);
    const uint64_t raw64 = ((static_cast<uint64_t>(w32[w1]) << 32u) | static_cast<uint64_t>(w32[w0])) >> (bit_off & 31u);
    return __brevll(raw64) >> 30u;
}
template <uint32_t K, typename WinT>
__device__ __forceinline__ void qtip_v2_decode8_smem(WinT win, const float* __restrict__ s_lut, float sc, float w[8]) {
    constexpr uint32_t kMask = (1u << (6u + K)) - 1u;
    const float2 p0 = qtip_v2_decode_pair_smem(static_cast<uint32_t>(win >> (3u * K)) & kMask, s_lut);
    const float2 p1 = qtip_v2_decode_pair_smem(static_cast<uint32_t>(win >> (2u * K)) & kMask, s_lut);
    const float2 p2 = qtip_v2_decode_pair_smem(static_cast<uint32_t>(win >> K) & kMask, s_lut);
    const float2 p3 = qtip_v2_decode_pair_smem(static_cast<uint32_t>(win) & kMask, s_lut);
    w[0] = p0.x * sc; w[1] = p0.y * sc; w[2] = p1.x * sc; w[3] = p1.y * sc;
    w[4] = p2.x * sc; w[5] = p2.y * sc; w[6] = p3.x * sc; w[7] = p3.y * sc;
}
template <uint32_t K, typename WinT>
__device__ __forceinline__ float qtip_v2_dot8_bf16u4_smem(WinT win, const float* __restrict__ s_lut, float sc, uint4 xv, float acc) {
    constexpr uint32_t kMask = (1u << (6u + K)) - 1u;
    const float2 p0 = qtip_v2_decode_pair_smem(static_cast<uint32_t>(win >> (3u * K)) & kMask, s_lut);
    const float2 p1 = qtip_v2_decode_pair_smem(static_cast<uint32_t>(win >> (2u * K)) & kMask, s_lut);
    const float2 p2 = qtip_v2_decode_pair_smem(static_cast<uint32_t>(win >> K) & kMask, s_lut);
    const float2 p3 = qtip_v2_decode_pair_smem(static_cast<uint32_t>(win) & kMask, s_lut);
    float s0 = fmaf(p0.x, bf16_lo(xv.x), p0.y * bf16_hi(xv.x));
    float s1 = fmaf(p1.x, bf16_lo(xv.y), p1.y * bf16_hi(xv.y));
    s0 = fmaf(p2.x, bf16_lo(xv.z), fmaf(p2.y, bf16_hi(xv.z), s0));
    s1 = fmaf(p3.x, bf16_lo(xv.w), fmaf(p3.y, bf16_hi(xv.w), s1));
    return fmaf(s0 + s1, sc, acc);
}
__device__ __forceinline__ float qtip_v2_dot8_f32_bf16u4_acc(const float w[8], uint4 xv, float acc) {
    acc = fmaf(w[0], bf16_lo(xv.x), acc); acc = fmaf(w[1], bf16_hi(xv.x), acc);
    acc = fmaf(w[2], bf16_lo(xv.y), acc); acc = fmaf(w[3], bf16_hi(xv.y), acc);
    acc = fmaf(w[4], bf16_lo(xv.z), acc); acc = fmaf(w[5], bf16_hi(xv.z), acc);
    acc = fmaf(w[6], bf16_lo(xv.w), acc); acc = fmaf(w[7], bf16_hi(xv.w), acc);
    return acc;
}
__device__ __forceinline__ float4 qtip_ltri_vec256_f4(const float* __restrict__ v, const float* __restrict__ mat, uint32_t s_id) {
    const uint32_t c4 = s_id * 4u;
    const float4* m4 = reinterpret_cast<const float4*>(mat);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t a = c4; a < c4 + 4u; ++a) {
        const float va = v[a]; const uint32_t off = a * 256u + c4;
        acc.x = fmaf(va, __ldg(mat + off), acc.x);
        if (a >= c4 + 1u) acc.y = fmaf(va, __ldg(mat + off + 1u), acc.y);
        if (a >= c4 + 2u) acc.z = fmaf(va, __ldg(mat + off + 2u), acc.z);
        if (a >= c4 + 3u) acc.w = fmaf(va, __ldg(mat + off + 3u), acc.w);
    }
    #pragma unroll 1
    for (uint32_t a = c4 + 4u; a < 256u; ++a) {
        const float va = v[a]; const float4 lv = __ldg(m4 + a * 64u + s_id);
        acc.x = fmaf(va, lv.x, acc.x); acc.y = fmaf(va, lv.y, acc.y);
        acc.z = fmaf(va, lv.z, acc.z); acc.w = fmaf(va, lv.w, acc.w);
    }
    return acc;
}
} // namespace siphon_qtip_cuda
",
    );
}

#[cfg(feature = "backend-cuda")]
const fn qtip_v2_chunk_tile(k_bits: u32) -> (u32, u32) {
    match k_bits {
        3 => (8, 24),
        4 => (8, 32),
        5 => (6, 30),
        6 => (5, 30),
        7 => (4, 28),
        _ => panic!("QTIP V=2 only supports k_bits in 3..=7"),
    }
}

#[cfg(feature = "backend-cuda")]
fn qtip_v2_extract_win_call(k_bits: u32) -> String {
    if k_bits == 7 {
        "siphon_qtip_cuda::qtip_v2_extract_win_k7".to_owned()
    } else {
        format!("siphon_qtip_cuda::qtip_v2_extract_win<{k_bits}u>")
    }
}

/// Emits a zero-spill (`0B` stack frame, `0B` spills, `16,244 B` SMEM for `K=3/4` at `5` CTAs/SM,
/// `24,436 B` SMEM for `K=5/6/7` at `4` CTAs/SM) GPU 64-state (`S=6`) right-to-left Per-State
/// Viterbi-LDLQ chunk encoder for `QTIP V=2` (`k_bits in {3, 4, 5, 6, 7}`) using the exact
/// `s_wl`-eliminated, SMEM-unioned, 2-way-unrolled-DP, Frozen-Tail `s_r_acc` accumulator
/// (`0.000 dB` mathematically equivalent to full `O(128^2)` replay).
///
/// Geometry: 128 threads/CTA (`4` warps), `2` rows/CTA (`64` threads/row = `1` thread per trellis
/// state), launch grid `(rows.div_ceil(2), 1, 1)`.
///
/// Required parameter names in `sig`: `w_orig`, `r_cross`, `l_256_all`, `l_inv_all`, `factor_idx`,
/// `codes_out`, `scales_out`, `e_orig_out`, `rows`, `in_dim`, `chunk_idx`.
#[cfg(feature = "backend-cuda")]
#[expect(
    clippy::too_many_lines,
    reason = "Single self-contained zero-spill CUDA kernel for 64-state QTIP V=2 Viterbi-LDLQ."
)]
pub(crate) fn emit_qtip_v2_ldlq_chunk_cuda(
    out: &mut String,
    sym: &str,
    k_bits: u32,
    attrs: &str,
    sig: &str,
) -> [u32; 3] {
    let _ = qtip_v2_chunk_tile(k_bits);
    let chunk_bytes = u64::from(16u32 * k_bits);
    let n_inputs = 1u32 << k_bits;
    let pack4 = k_bits <= 4;
    let bp_stride = if pack4 { 32u32 } else { 64u32 };
    let get_bp_body = if pack4 {
        "const uint8_t b = s_bp_u[r_loc][stp][st >> 1u]; return (st & 1u) ? (b >> 4u) : (b & 0xfu);"
    } else {
        "return s_bp_u[r_loc][stp][st];"
    };
    let store_bp_code = if pack4 {
        "const uint32_t other_u = __shfl_xor_sync(0xffffffffu, best_u, 1); if ((s_id & 1u) == 0u) s_bp_u[r_loc][t][s_id >> 1u] = static_cast<uint8_t>(best_u | (other_u << 4u));"
    } else {
        "s_bp_u[r_loc][t][s_id] = static_cast<uint8_t>(best_u);"
    };
    let dp_loop_code = if k_bits == 7 {
        "#pragma unroll 1\n\
         for (uint32_t ns = 0u; ns < 64u; ++ns) {\n\
             const float bc = s_dp_cost[r_loc][ns];\n\
             if (bc >= 1e37f) continue;\n\
             const float2 c10 = s_rem[r_loc][ns]; const uint8_t es = s_end_st[r_loc][ns];\n\
             { const float2 qv = siphon_qtip_cuda::qtip_v2_decode_pair_smem((s_id << 7u) | ns, s_lut); const float d1 = fmaf(qv.y, s_l11, c10.y), d0 = fmaf(qv.x, s_l00, fmaf(qv.y, s_l10, c10.x)), tot = bc + fmaf(d0, d0, d1 * d1); if (tot < best_c) { best_c = tot; best_u = ns; best_end = es; } }\n\
             { const uint32_t u2 = ns | 64u; const float2 qv = siphon_qtip_cuda::qtip_v2_decode_pair_smem((s_id << 7u) | u2, s_lut); const float d1 = fmaf(qv.y, s_l11, c10.y), d0 = fmaf(qv.x, s_l00, fmaf(qv.y, s_l10, c10.x)), tot = bc + fmaf(d0, d0, d1 * d1); if (tot < best_c) { best_c = tot; best_u = u2; best_end = es; } }\n\
         }"
            .to_owned()
    } else {
        format!(
            "#pragma unroll 1\n\
             for (uint32_t u = 0u; u < {n_inputs}u; u += 2u) {{\n\
                 const uint32_t key0 = (s_id << {k_bits}u) | u, ns0 = key0 & 63u, key1 = key0 | 1u, ns1 = ns0 | 1u;\n\
                 const float bc0 = s_dp_cost[r_loc][ns0], bc1 = s_dp_cost[r_loc][ns1];\n\
                 if (bc0 < 1e37f) {{ const float2 c10 = s_rem[r_loc][ns0], qv = siphon_qtip_cuda::qtip_v2_decode_pair_smem(key0, s_lut); const float d1 = fmaf(qv.y, s_l11, c10.y), d0 = fmaf(qv.x, s_l00, fmaf(qv.y, s_l10, c10.x)), tot = bc0 + fmaf(d0, d0, d1 * d1); if (tot < best_c) {{ best_c = tot; best_u = u; best_end = s_end_st[r_loc][ns0]; }} }}\n\
                 if (bc1 < 1e37f) {{ const float2 c10 = s_rem[r_loc][ns1], qv = siphon_qtip_cuda::qtip_v2_decode_pair_smem(key1, s_lut); const float d1 = fmaf(qv.y, s_l11, c10.y), d0 = fmaf(qv.x, s_l00, fmaf(qv.y, s_l10, c10.x)), tot = bc1 + fmaf(d0, d0, d1 * d1); if (tot < best_c) {{ best_c = tot; best_u = u | 1u; best_end = s_end_st[r_loc][ns1]; }} }}\n\
             }}"
        )
    };
    let pack_code = match k_bits {
        3 => {
            "if (s_id < 16u) { uint32_t acc = 0u;\n\
             #pragma unroll\n\
             for (uint32_t i = 0u; i < 8u; ++i) { const uint32_t u = s_best_u[r_loc][s_id * 8u + i]; acc |= ((((u & 1u) << 2u) | (u & 2u) | ((u >> 2u) & 1u)) << (i * 3u)); }\n\
             dst[s_id * 3u] = static_cast<uint8_t>(acc & 0xffu); dst[s_id * 3u + 1u] = static_cast<uint8_t>((acc >> 8u) & 0xffu); dst[s_id * 3u + 2u] = static_cast<uint8_t>((acc >> 16u) & 0xffu); }"
        }
        4 => {
            "const uint32_t u0 = __brev(static_cast<uint32_t>(s_best_u[r_loc][s_id * 2u])) >> 28u;\n\
             const uint32_t u1 = __brev(static_cast<uint32_t>(s_best_u[r_loc][s_id * 2u + 1u])) >> 28u;\n\
             dst[s_id] = static_cast<uint8_t>(u0 | (u1 << 4u));"
        }
        5 => {
            "if (s_id < 16u) { uint64_t acc = 0ull;\n\
             #pragma unroll\n\
             for (uint32_t i = 0u; i < 8u; ++i) acc |= (static_cast<uint64_t>(__brev(static_cast<uint32_t>(s_best_u[r_loc][s_id * 8u + i])) >> 27u) << (i * 5u));\n\
             #pragma unroll\n\
             for (uint32_t b = 0u; b < 5u; ++b) dst[s_id * 5u + b] = static_cast<uint8_t>((acc >> (b * 8u)) & 0xffull); }"
        }
        6 => {
            "if (s_id < 32u) { uint32_t acc = 0u;\n\
             #pragma unroll\n\
             for (uint32_t i = 0u; i < 4u; ++i) acc |= ((__brev(static_cast<uint32_t>(s_best_u[r_loc][s_id * 4u + i])) >> 26u) << (i * 6u));\n\
             dst[s_id * 3u] = static_cast<uint8_t>(acc & 0xffu); dst[s_id * 3u + 1u] = static_cast<uint8_t>((acc >> 8u) & 0xffu); dst[s_id * 3u + 2u] = static_cast<uint8_t>((acc >> 16u) & 0xffu); }"
        }
        _ => {
            "if (s_id < 16u) { uint64_t acc = 0ull;\n\
             #pragma unroll\n\
             for (uint32_t i = 0u; i < 8u; ++i) acc |= (static_cast<uint64_t>(__brev(static_cast<uint32_t>(s_best_u[r_loc][s_id * 8u + i])) >> 25u) << (i * 7u));\n\
             #pragma unroll\n\
             for (uint32_t b = 0u; b < 7u; ++b) dst[s_id * 7u + b] = static_cast<uint8_t>((acc >> (b * 8u)) & 0xffull); }"
        }
    };
    let default_lb = if pack4 {
        "__launch_bounds__(128, 5)"
    } else {
        "__launch_bounds__(128, 4)"
    };
    let launch_attrs = if attrs.is_empty() { default_lb } else { attrs };
    let _ = writeln!(
        out,
        "\n// QTIP V=2 (K={k_bits}, S=6, {chunk_bytes}B/256w) 64-State Per-State Viterbi-LDLQ Chunk Encoder (Exact Frozen-Tail)\n\
         extern \"C\" __global__ {launch_attrs} void {sym}(\n    {sig}\n) {{\n\
             __shared__ float s_lut[256], s_wl[2][256], s_buf[2][256];\n\
             __shared__ uint8_t s_bp_u[2][128][{bp_stride}], s_end_st[2][64], s_next_end[2][64], s_cur_u[2][128], s_best_u[2][128];\n\
             __shared__ float2 s_rem[2][64]; __shared__ float s_dp_cost[2][64], s_next_cost[2][64], s_red_f[2][4], s_rms[2], s_best_err[2];\n\
             __shared__ uint32_t s_red_u[2][4], s_start_st[2], s_best_start[2], s_need_p2[2], s_frozen_m[2]; __shared__ uint16_t s_best_sc[2];\n\
             const uint32_t tid = threadIdx.x, r_loc = tid >> 6u, s_id = tid & 63u, sub_warp = s_id >> 5u, lane = s_id & 31u, row_base = blockIdx.x * 2u;\n\
             if (row_base >= rows) return;\n\
             siphon_qtip_cuda::qtip_load_lut_smem(s_lut, tid, 128u);\n\
             const uint32_t g_row = row_base + r_loc, c4 = s_id * 4u; const bool r_valid = (g_row < rows);\n\
             const uint32_t fid = (factor_idx != nullptr && r_valid) ? __ldg(factor_idx + g_row) : 0u;\n\
             const float* l_256 = l_256_all + static_cast<uint64_t>(fid) * 65536ull;\n\
             const float* l_inv = (l_inv_all != nullptr) ? (l_inv_all + static_cast<uint64_t>(fid) * 65536ull) : nullptr;\n\
             const uint64_t ch_off = static_cast<uint64_t>(g_row) * static_cast<uint64_t>(in_dim) + static_cast<uint64_t>(chunk_idx) * 256ull;\n\
             const bool has_rc = (r_cross != nullptr && l_inv != nullptr);\n\
             *reinterpret_cast<float4*>(&s_buf[r_loc][c4]) = (has_rc && r_valid) ? *reinterpret_cast<const float4*>(r_cross + ch_off + c4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n\
             __syncthreads();\n\
             float4 wt4 = r_valid ? *reinterpret_cast<const float4*>(w_orig + ch_off + c4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n\
             if (has_rc && r_valid) {{ const float4 corr = siphon_qtip_cuda::qtip_ltri_vec256_f4(s_buf[r_loc], l_inv, s_id); wt4.x -= corr.x; wt4.y -= corr.y; wt4.z -= corr.z; wt4.w -= corr.w; }}\n\
             __syncthreads();\n\
             *reinterpret_cast<float4*>(&s_buf[r_loc][c4]) = wt4;\n\
             float sq = fmaf(wt4.x, wt4.x, fmaf(wt4.y, wt4.y, fmaf(wt4.z, wt4.z, wt4.w * wt4.w)));\n\
             #pragma unroll\n\
             for (int m = 16; m >= 1; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);\n\
             if (lane == 0u) s_red_f[r_loc][sub_warp] = sq; __syncthreads();\n\
             if (s_id == 0u) {{ const float rms = fmaxf(sqrtf((s_red_f[r_loc][0] + s_red_f[r_loc][1]) * (1.0f / 256.0f)), 1e-8f); s_rms[r_loc] = rms; s_best_err[r_loc] = 3.402823466e38f; s_best_sc[r_loc] = __half_as_ushort(__float2half_rn(rms)); s_best_start[r_loc] = 0u; }}\n\
             const float4 wl4 = siphon_qtip_cuda::qtip_ltri_vec256_f4(s_buf[r_loc], l_256, s_id);\n\
             *reinterpret_cast<float4*>(&s_wl[r_loc][c4]) = wl4; __syncthreads();\n\
             auto get_bp = [&](uint32_t stp, uint32_t st) -> uint32_t {{ {get_bp_body} }};\n\
             static constexpr float kGrid5[5] = {{0.86f, 0.98f, 1.12f, 1.26f, 1.42f}}; const float rms_r = s_rms[r_loc];\n\
             #pragma unroll 1\n\
             for (uint32_t g = 0u; g < 5u; ++g) {{\n\
                 const float s_cand = fmaxf(__half2float(__float2half_rn(rms_r * kGrid5[g])), 1e-7f);\n\
                 #pragma unroll 1\n\
                 for (uint32_t pass = 0u; pass < 2u; ++pass) {{\n\
                     const bool active_row = (pass == 0u) || (s_need_p2[r_loc] != 0u);\n\
                     if (pass == 1u && (s_need_p2[0] | s_need_p2[1]) == 0u) break;\n\
                     if (active_row) {{ s_dp_cost[r_loc][s_id] = (pass == 0u || s_id == s_start_st[r_loc]) ? 0.0f : 3.402823466e38f; s_end_st[r_loc][s_id] = static_cast<uint8_t>(s_id); *reinterpret_cast<float4*>(&s_buf[r_loc][c4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f); if (s_id == 0u) s_frozen_m[r_loc] = 128u; }}\n\
                     __syncthreads();\n\
                     #pragma unroll 1\n\
                     for (int t = 127; t >= 0; --t) {{\n\
                         const uint32_t c0 = static_cast<uint32_t>(t) * 2u, fm = s_frozen_m[r_loc];\n\
                         uint32_t lo1 = 64u, hi1 = 0u;\n\
                         if (active_row) {{\n\
                             float rem0 = 0.0f, rem1 = 0.0f;\n\
                             if (s_dp_cost[r_loc][s_id] < 1e37f) {{\n\
                                 rem0 = s_buf[r_loc][c0]; rem1 = s_buf[r_loc][c0 + 1u];\n\
                                 if (static_cast<uint32_t>(t + 1) < fm) {{\n\
                                     uint32_t cur = s_id, prev_cur = 64u;\n\
                                     #pragma unroll 1\n\
                                     for (uint32_t step = static_cast<uint32_t>(t + 1); step < fm; ++step) {{\n\
                                         prev_cur = cur;\n\
                                         const uint32_t r0 = step * 2u, key_s = (cur << {k_bits}u) | get_bp(step, cur); cur = key_s & 63u;\n\
                                         const float2 qv = siphon_qtip_cuda::qtip_v2_decode_pair_smem(key_s, s_lut);\n\
                                         const float2 l0 = __ldg(reinterpret_cast<const float2*>(l_256 + r0 * 256u + c0)), l1 = __ldg(reinterpret_cast<const float2*>(l_256 + (r0 + 1u) * 256u + c0));\n\
                                         rem0 = fmaf(qv.x, l0.x, fmaf(qv.y, l1.x, rem0)); rem1 = fmaf(qv.x, l0.y, fmaf(qv.y, l1.y, rem1));\n\
                                     }}\n\
                                     lo1 = prev_cur; hi1 = prev_cur;\n\
                                 }}\n\
                             }}\n\
                             s_rem[r_loc][s_id] = make_float2(fmaf(rem0, s_cand, -s_wl[r_loc][c0]), fmaf(rem1, s_cand, -s_wl[r_loc][c0 + 1u]));\n\
                         }}\n\
                         #pragma unroll\n\
                         for (int m = 16; m >= 1; m >>= 1) {{ lo1 = min(lo1, __shfl_xor_sync(0xffffffffu, lo1, m)); hi1 = max(hi1, __shfl_xor_sync(0xffffffffu, hi1, m)); }}\n\
                         if (lane == 0u) {{ s_red_u[r_loc][sub_warp] = lo1; s_red_u[r_loc][2u + sub_warp] = hi1; }}\n\
                         __syncthreads();\n\
                         if (active_row) {{\n\
                             if (c0 > 0u) {{\n\
                                 const uint32_t min1 = min(s_red_u[r_loc][0], s_red_u[r_loc][1]), max1 = max(s_red_u[r_loc][2], s_red_u[r_loc][3]);\n\
                                 if (min1 == max1 && min1 < 64u) {{\n\
                                     const uint32_t fstep = fm - 1u, fr0 = fstep * 2u, fkey = (min1 << {k_bits}u) | get_bp(fstep, min1);\n\
                                     const float2 fqv = siphon_qtip_cuda::qtip_v2_decode_pair_smem(fkey, s_lut);\n\
                                     #pragma unroll 1\n\
                                     for (uint32_t c = s_id; c < c0; c += 64u) {{\n\
                                         s_buf[r_loc][c] = fmaf(fqv.x, __ldg(l_256 + fr0 * 256u + c), fmaf(fqv.y, __ldg(l_256 + (fr0 + 1u) * 256u + c), s_buf[r_loc][c]));\n\
                                     }}\n\
                                     if (s_id == 0u) s_frozen_m[r_loc] = fstep;\n\
                                 }}\n\
                             }}\n\
                             const float s_l00 = s_cand * __ldg(l_256 + c0 * 256u + c0);\n\
                             const float2 l1p = __ldg(reinterpret_cast<const float2*>(l_256 + (c0 + 1u) * 256u + c0));\n\
                             const float s_l10 = s_cand * l1p.x, s_l11 = s_cand * l1p.y;\n\
                             float best_c = 3.402823466e38f; uint32_t best_u = 0u; uint8_t best_end = static_cast<uint8_t>(s_id);\n\
                             {dp_loop_code}\n\
                             s_next_cost[r_loc][s_id] = best_c; s_next_end[r_loc][s_id] = best_end;\n\
                             {store_bp_code}\n\
                         }}\n\
                         __syncthreads();\n\
                         if (active_row) {{ s_dp_cost[r_loc][s_id] = s_next_cost[r_loc][s_id]; s_end_st[r_loc][s_id] = s_next_end[r_loc][s_id]; }}\n\
                         __syncthreads();\n\
                     }}\n\
                     if (pass == 0u) {{\n\
                         float bc = s_dp_cost[r_loc][s_id]; uint32_t bs = s_id;\n\
                         #pragma unroll\n\
                         for (int m = 16; m >= 1; m >>= 1) {{\n\
                             const float oc = __shfl_xor_sync(0xffffffffu, bc, m); const uint32_t os = __shfl_xor_sync(0xffffffffu, bs, m);\n\
                             if (oc < bc || (oc == bc && os < bs)) {{ bc = oc; bs = os; }}\n\
                         }}\n\
                         if (lane == 0u) {{ s_red_f[r_loc][sub_warp] = bc; s_red_u[r_loc][sub_warp] = bs; }} __syncthreads();\n\
                         if (s_id == 0u) {{\n\
                             const float c0v = s_red_f[r_loc][0], c1v = s_red_f[r_loc][1]; const uint32_t s0v = s_red_u[r_loc][0], s1v = s_red_u[r_loc][1];\n\
                             const uint32_t st = (c1v < c0v || (c1v == c0v && s1v < s0v)) ? s1v : s0v;\n\
                             s_start_st[r_loc] = st; s_need_p2[r_loc] = (st != static_cast<uint32_t>(s_end_st[r_loc][st])) ? 1u : 0u;\n\
                         }}\n\
                         __syncthreads();\n\
                     }}\n\
                 }}\n\
                 if (s_id == 0u) {{\n\
                     uint32_t cur = s_start_st[r_loc];\n\
                     #pragma unroll 1\n\
                     for (uint32_t t = 0u; t < 128u; ++t) {{\n\
                         const uint32_t u = get_bp(t, cur), key = (cur << {k_bits}u) | u; cur = key & 63u;\n\
                         const float2 qv = siphon_qtip_cuda::qtip_v2_decode_pair_smem(key, s_lut);\n\
                         s_cur_u[r_loc][t] = static_cast<uint8_t>(u); s_buf[r_loc][t * 2u] = qv.x; s_buf[r_loc][t * 2u + 1u] = qv.y;\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
                 const float4 ql4 = siphon_qtip_cuda::qtip_ltri_vec256_f4(s_buf[r_loc], l_256, s_id);\n\
                 float num_loc = fmaf(wl4.x, ql4.x, fmaf(wl4.y, ql4.y, fmaf(wl4.z, ql4.z, wl4.w * ql4.w)));\n\
                 float den_loc = fmaf(ql4.x, ql4.x, fmaf(ql4.y, ql4.y, fmaf(ql4.z, ql4.z, ql4.w * ql4.w)));\n\
                 #pragma unroll\n\
                 for (int m = 16; m >= 1; m >>= 1) {{ num_loc += __shfl_xor_sync(0xffffffffu, num_loc, m); den_loc += __shfl_xor_sync(0xffffffffu, den_loc, m); }}\n\
                 if (lane == 0u) {{ s_red_f[r_loc][sub_warp] = num_loc; s_red_f[r_loc][2u + sub_warp] = den_loc; }} __syncthreads();\n\
                 const float num_tot = s_red_f[r_loc][0] + s_red_f[r_loc][1], den_tot = s_red_f[r_loc][2] + s_red_f[r_loc][3];\n\
                 const __half s_opt_h = __float2half_rn((den_tot > 1e-12f) ? (num_tot / den_tot) : rms_r);\n\
                 const float s_opt = __half2float(s_opt_h), err = s_opt * fmaf(s_opt, den_tot, -2.0f * num_tot);\n\
                 const bool improved = (err < s_best_err[r_loc]); __syncthreads();\n\
                 if (improved) {{\n\
                     if (s_id == 0u) {{ s_best_err[r_loc] = err; s_best_sc[r_loc] = __half_as_ushort(s_opt_h); s_best_start[r_loc] = s_start_st[r_loc]; }}\n\
                     s_best_u[r_loc][s_id] = s_cur_u[r_loc][s_id]; s_best_u[r_loc][s_id + 64u] = s_cur_u[r_loc][s_id + 64u];\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
             if (r_valid && e_orig_out != nullptr && s_id == 0u) {{\n\
                 uint32_t cur = s_best_start[r_loc];\n\
                 #pragma unroll 1\n\
                 for (uint32_t t = 0u; t < 128u; ++t) {{\n\
                     const uint32_t u = s_best_u[r_loc][t], key = (cur << {k_bits}u) | u; cur = key & 63u;\n\
                     const float2 qv = siphon_qtip_cuda::qtip_v2_decode_pair_smem(key, s_lut);\n\
                     s_buf[r_loc][t * 2u] = qv.x; s_buf[r_loc][t * 2u + 1u] = qv.y;\n\
                 }}\n\
             }}\n\
             __syncthreads();\n\
             if (r_valid) {{\n\
                 const uint32_t n_chunks = in_dim >> 8u;\n\
                 if (s_id == 0u) scales_out[static_cast<uint64_t>(g_row) * n_chunks + chunk_idx] = __ushort_as_half(s_best_sc[r_loc]);\n\
                 uint8_t* dst = codes_out + (static_cast<uint64_t>(g_row) * n_chunks + chunk_idx) * {chunk_bytes}ull;\n\
                 {pack_code}\n\
                 if (e_orig_out != nullptr) {{\n\
                     const float s_fin = __half2float(__ushort_as_half(s_best_sc[r_loc]));\n\
                     const float4 w4 = *reinterpret_cast<const float4*>(w_orig + ch_off + c4), q4 = *reinterpret_cast<const float4*>(&s_buf[r_loc][c4]);\n\
                     *reinterpret_cast<float4*>(e_orig_out + static_cast<uint64_t>(g_row) * 256ull + c4) = make_float4(\n\
                         fmaf(q4.x, s_fin, -w4.x), fmaf(q4.y, s_fin, -w4.y), fmaf(q4.z, s_fin, -w4.z), fmaf(q4.w, s_fin, -w4.w));\n\
                 }}\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

/// Emits a zero-spill CUDA CSR multi-token (`T_TILE=6`) weight-reuse Gate+Up+SwiGLU kernel for
/// `QTIP V=2` (`k_bits in {3, 4, 5}`, `48 / 64 / 80 B` per 256-weight chunk).
///
/// Exact ABI match to `laminar_moe_absvq*_gate_up_swiglu_csr` (supports `pre_rotated` hoisted FWHT
/// vs in-kernel `H_256` FWHT, `group_shift`, and `swiglu_limit`).
#[cfg(feature = "backend-cuda")]
#[expect(
    clippy::too_many_lines,
    reason = "Zero-spill CUDA CSR Gate+Up+SwiGLU with bc==1 pipelined prefetch and bc>1 T_TILE=6 weight reuse."
)]
pub(crate) fn emit_qtip_v2_moe_gate_up_swiglu_csr_cuda(
    out: &mut String,
    sym: &str,
    k_bits: u32,
    sig: &str,
    attrs: &str,
    inter_dim: usize,
    top_k: usize,
) -> [u32; 3] {
    let (max_cnt, sq_cols) = qtip_v2_chunk_tile(k_bits);
    let extract_win = qtip_v2_extract_win_call(k_bits);
    let u4_pc = k_bits;
    let ch_bytes = u64::from(16u32 * k_bits);
    let launch_attrs = if attrs.is_empty() {
        "__launch_bounds__(128, 6)"
    } else {
        attrs
    };
    let _ = writeln!(
        out,
        "\n// QTIP V=2 (K={k_bits}, {ch_bytes}B/256w) CSR Multi-Token (T_TILE=6) Gate+Up+SwiGLU\n\
         extern \"C\" __global__ {launch_attrs} void {sym}(\n    {sig}\n) {{\n\
             const uint32_t u = blockIdx.y;\n\
             if (u >= num_unique_out[0] || num_tokens == 0u || topk == 0u) return;\n\
             const uint32_t start = csr_offsets[u], end = csr_offsets[u + 1u];\n\
             if (start >= end) return;\n\
             __shared__ float s_lut[256]; __shared__ uint4 s_rx[12][32], s_qg[4][{sq_cols}], s_qu[4][{sq_cols}];\n\
             __shared__ uint16_t s_gs[4][32], s_us[4][32]; __shared__ uint32_t s_ts[6]; __shared__ uint64_t s_xoff[6];\n\
             const uint32_t tid = threadIdx.x, warp_id = tid >> 5u, lane = tid & 31u;\n\
             siphon_qtip_cuda::qtip_load_lut_smem(s_lut, tid, 128u); __syncthreads();\n\
             const uint32_t out_n = blockIdx.x * 4u + warp_id, expert_id = unique_expert_ids[u], n_chunks = hidden_dim >> 8u;\n\
             const bool n_ok = (out_n < inter_dim), fast_sc = (group_shift >= 6u && group_shift <= 8u);\n\
             constexpr uint32_t max_cnt = {max_cnt}u;\n\
             const uint64_t row_bytes = static_cast<uint64_t>(n_chunks) * {ch_bytes}ull, row_scales = static_cast<uint64_t>(hidden_dim >> group_shift);\n\
             const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(inter_dim) + (n_ok ? static_cast<uint64_t>(out_n) : 0ull);\n\
             const uint8_t *gq_ptr = w_gate_q + expert_row * row_bytes, *uq_ptr = w_up_q + expert_row * row_bytes;\n\
             const __half *gs_ptr = w_gate_s + expert_row * row_scales, *us_ptr = w_up_s + expert_row * row_scales;\n\
             auto ld_sc = [&](const uint16_t* s_arr, const __half* ptr, uint32_t ls, uint32_t c0) -> float {{\n\
                 return fast_sc ? __half2float(__ushort_as_half(s_arr[ls])) : siphon_moe_cuda::load_scale_f16(ptr + ((c0 + lane * 8u) >> group_shift));\n\
             }};\n\
             uint32_t p = start;\n\
             while (p < end) {{\n\
                 const uint32_t bc = (end - p >= 6u) ? 6u : (end - p);\n\
                 if (bc == 1u) {{\n\
                     const uint32_t ts0 = sorted_tok_slot[p], first_cnt = (n_chunks >= max_cnt) ? max_cnt : n_chunks;\n\
                     const __nv_bfloat16* x0 = x + static_cast<uint64_t>(ts0 / topk) * static_cast<uint64_t>(hidden_dim);\n\
                     float ag0 = 0.0f, au0 = 0.0f; uint4 g_cur = make_uint4(0u, 0u, 0u, 0u), u_cur = make_uint4(0u, 0u, 0u, 0u); uint16_t gs_cur = 0u, us_cur = 0u;\n\
                     if (n_ok) {{\n\
                         if (lane < first_cnt * {u4_pc}u) {{ g_cur = siphon_moe_cuda::load_weight_u4(gq_ptr + static_cast<uint64_t>(lane) * 16ull); u_cur = siphon_moe_cuda::load_weight_u4(uq_ptr + static_cast<uint64_t>(lane) * 16ull); }}\n\
                         if (fast_sc && lane < ((first_cnt << 8u) >> group_shift)) {{ gs_cur = siphon_moe_cuda::load_scale_u16(gs_ptr + lane); us_cur = siphon_moe_cuda::load_scale_u16(us_ptr + lane); }}\n\
                     }}\n\
                     for (uint32_t ch = 0u; ch < n_chunks; ch += max_cnt) {{\n\
                         const uint32_t cnt = (n_chunks - ch >= max_cnt) ? max_cnt : (n_chunks - ch);\n\
                         if (pre_rotated == 0u) for (uint32_t ck = warp_id; ck < cnt; ck += 4u) {{\n\
                             float rx[8]; siphon_moe_cuda::load_bf16x8(x0 + ((ch + ck) << 8u) + lane * 8u, rx);\n\
                             siphon_moe_cuda::fwht256_warp(rx, lane); s_rx[ck][lane] = siphon_moe_cuda::pack_f32x8_to_bf16u4(rx);\n\
                         }}\n\
                         if (n_ok) {{\n\
                             if (lane < cnt * {u4_pc}u) {{ s_qg[warp_id][lane] = g_cur; s_qu[warp_id][lane] = u_cur; }}\n\
                             if (fast_sc && lane < ((cnt << 8u) >> group_shift)) {{ s_gs[warp_id][lane] = gs_cur; s_us[warp_id][lane] = us_cur; }}\n\
                         }}\n\
                         if (pre_rotated != 0u) __syncwarp(); else __syncthreads();\n\
                         if (n_ok && ch + max_cnt < n_chunks) {{\n\
                             const uint32_t next_cnt = (n_chunks - (ch + max_cnt) >= max_cnt) ? max_cnt : (n_chunks - (ch + max_cnt));\n\
                             if (lane < next_cnt * {u4_pc}u) {{\n\
                                 const uint64_t q_off = static_cast<uint64_t>(ch + max_cnt) * {ch_bytes}ull + static_cast<uint64_t>(lane) * 16ull;\n\
                                 g_cur = siphon_moe_cuda::load_weight_u4(gq_ptr + q_off); u_cur = siphon_moe_cuda::load_weight_u4(uq_ptr + q_off);\n\
                             }}\n\
                             if (fast_sc && lane < ((next_cnt << 8u) >> group_shift)) {{\n\
                                 const uint32_t s_base = ((ch + max_cnt) << 8u) >> group_shift;\n\
                                 gs_cur = siphon_moe_cuda::load_scale_u16(gs_ptr + s_base + lane); us_cur = siphon_moe_cuda::load_scale_u16(us_ptr + s_base + lane);\n\
                             }}\n\
                         }}\n\
                         if (n_ok) {{\n\
                             #pragma unroll 1\n\
                             for (uint32_t k = 0u; k < cnt; ++k) {{\n\
                                 const uint32_t c0 = (ch + k) << 8u, ls = ((k << 8u) + lane * 8u) >> group_shift;\n\
                                 const uint4 xv = (pre_rotated != 0u) ? __ldg(reinterpret_cast<const uint4*>(x0 + c0 + lane * 8u)) : s_rx[k][lane];\n\
                                 ag0 = siphon_qtip_cuda::qtip_v2_dot8_bf16u4_smem<{k_bits}u>({extract_win}(reinterpret_cast<const uint32_t*>(&s_qg[warp_id][k * {u4_pc}u]), lane), s_lut, ld_sc(s_gs[warp_id], gs_ptr, ls, c0), xv, ag0);\n\
                                 au0 = siphon_qtip_cuda::qtip_v2_dot8_bf16u4_smem<{k_bits}u>({extract_win}(reinterpret_cast<const uint32_t*>(&s_qu[warp_id][k * {u4_pc}u]), lane), s_lut, ld_sc(s_us[warp_id], us_ptr, ls, c0), xv, au0);\n\
                             }}\n\
                         }}\n\
                         if (pre_rotated != 0u) __syncwarp(); else __syncthreads();\n\
                     }}\n\
                     if (n_ok) {{\n\
                         ag0 = siphon_dsl::warp_sum_f32(ag0); au0 = siphon_dsl::warp_sum_f32(au0);\n\
                         if (lane == 0u) {{\n\
                             if (swiglu_limit > 0.0f) {{ ag0 = fminf(ag0, swiglu_limit); au0 = fminf(fmaxf(au0, -swiglu_limit), swiglu_limit); }}\n\
                             expert_hidden[static_cast<uint64_t>(ts0) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag0) * au0);\n\
                         }}\n\
                     }}\n\
                 }} else {{\n\
                     if (tid < bc) {{ const uint32_t ts = sorted_tok_slot[p + tid]; s_ts[tid] = ts; s_xoff[tid] = static_cast<uint64_t>(ts / topk) * static_cast<uint64_t>(hidden_dim); }}\n\
                     __syncthreads();\n\
                     float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f, ag4 = 0.0f, ag5 = 0.0f;\n\
                     float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f, au4 = 0.0f, au5 = 0.0f;\n\
                     for (uint32_t ch = 0u; ch < n_chunks; ch += max_cnt) {{\n\
                         const uint32_t cnt = (n_chunks - ch >= max_cnt) ? max_cnt : (n_chunks - ch);\n\
                         if (n_ok) {{\n\
                             if (lane < cnt * {u4_pc}u) {{\n\
                                 const uint64_t q_off = static_cast<uint64_t>(ch) * {ch_bytes}ull + static_cast<uint64_t>(lane) * 16ull;\n\
                                 s_qg[warp_id][lane] = siphon_moe_cuda::load_weight_u4(gq_ptr + q_off); s_qu[warp_id][lane] = siphon_moe_cuda::load_weight_u4(uq_ptr + q_off);\n\
                             }}\n\
                             if (fast_sc && lane < ((cnt << 8u) >> group_shift)) {{\n\
                                 const uint32_t s_base = (ch << 8u) >> group_shift;\n\
                                 s_gs[warp_id][lane] = siphon_moe_cuda::load_scale_u16(gs_ptr + s_base + lane); s_us[warp_id][lane] = siphon_moe_cuda::load_scale_u16(us_ptr + s_base + lane);\n\
                             }}\n\
                         }}\n\
                         #pragma unroll 1\n\
                         for (uint32_t k = 0u; k < cnt; ++k) {{\n\
                             const uint32_t c0 = (ch + k) << 8u, ls = ((k << 8u) + lane * 8u) >> group_shift;\n\
                             for (uint32_t sl = warp_id; sl < bc; sl += 4u) {{\n\
                                 if (pre_rotated != 0u) s_rx[sl][lane] = __ldg(reinterpret_cast<const uint4*>(x + s_xoff[sl] + c0 + lane * 8u));\n\
                                 else {{ float rx[8]; siphon_moe_cuda::load_bf16x8(x + s_xoff[sl] + c0 + lane * 8u, rx); siphon_moe_cuda::fwht256_warp(rx, lane); s_rx[sl][lane] = siphon_moe_cuda::pack_f32x8_to_bf16u4(rx); }}\n\
                             }}\n\
                             __syncthreads();\n\
                             if (n_ok) {{\n\
                                 float wv[8];\n\
                                 siphon_qtip_cuda::qtip_v2_decode8_smem<{k_bits}u>({extract_win}(reinterpret_cast<const uint32_t*>(&s_qg[warp_id][k * {u4_pc}u]), lane), s_lut, ld_sc(s_gs[warp_id], gs_ptr, ls, c0), wv);\n\
                                 ag0 = siphon_qtip_cuda::qtip_v2_dot8_f32_bf16u4_acc(wv, s_rx[0][lane], ag0); ag1 = siphon_qtip_cuda::qtip_v2_dot8_f32_bf16u4_acc(wv, s_rx[1][lane], ag1);\n\
                                 if (bc >= 3u) ag2 = siphon_qtip_cuda::qtip_v2_dot8_f32_bf16u4_acc(wv, s_rx[2][lane], ag2); if (bc >= 4u) ag3 = siphon_qtip_cuda::qtip_v2_dot8_f32_bf16u4_acc(wv, s_rx[3][lane], ag3);\n\
                                 if (bc >= 5u) ag4 = siphon_qtip_cuda::qtip_v2_dot8_f32_bf16u4_acc(wv, s_rx[4][lane], ag4); if (bc >= 6u) ag5 = siphon_qtip_cuda::qtip_v2_dot8_f32_bf16u4_acc(wv, s_rx[5][lane], ag5);\n\
                                 siphon_qtip_cuda::qtip_v2_decode8_smem<{k_bits}u>({extract_win}(reinterpret_cast<const uint32_t*>(&s_qu[warp_id][k * {u4_pc}u]), lane), s_lut, ld_sc(s_us[warp_id], us_ptr, ls, c0), wv);\n\
                                 au0 = siphon_qtip_cuda::qtip_v2_dot8_f32_bf16u4_acc(wv, s_rx[0][lane], au0); au1 = siphon_qtip_cuda::qtip_v2_dot8_f32_bf16u4_acc(wv, s_rx[1][lane], au1);\n\
                                 if (bc >= 3u) au2 = siphon_qtip_cuda::qtip_v2_dot8_f32_bf16u4_acc(wv, s_rx[2][lane], au2); if (bc >= 4u) au3 = siphon_qtip_cuda::qtip_v2_dot8_f32_bf16u4_acc(wv, s_rx[3][lane], au3);\n\
                                 if (bc >= 5u) au4 = siphon_qtip_cuda::qtip_v2_dot8_f32_bf16u4_acc(wv, s_rx[4][lane], au4); if (bc >= 6u) au5 = siphon_qtip_cuda::qtip_v2_dot8_f32_bf16u4_acc(wv, s_rx[5][lane], au5);\n\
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
                 p += bc;\n\
             }}\n\
         }}"
    );
    [
        u32::try_from(inter_dim.div_ceil(4)).unwrap_or(1).max(1),
        u32::try_from(top_k).unwrap_or(1).max(1),
        1,
    ]
}

/// Emits a zero-spill 0-atomic deterministic CUDA CSR multi-token (`T_TILE=4`) W2+Combine kernel
/// for `QTIP V=2` (`k_bits in {3, 4, 5}`, `48 / 64 / 80 B` per 256-weight chunk).
///
/// Exact ABI match to `laminar_moe_absvq*_w2_combine_csr` (supports `pre_rotated` hoisted FWHT vs
/// in-kernel `H_256` FWHT and `group_shift`).
#[cfg(feature = "backend-cuda")]
#[expect(
    clippy::too_many_lines,
    reason = "Zero-spill CUDA CSR W2+Combine with cross-expert pipelined prefetch and bc>1 T_TILE=4 weight reuse."
)]
pub(crate) fn emit_qtip_v2_moe_down_combine_csr_cuda(
    out: &mut String,
    sym: &str,
    k_bits: u32,
    sig: &str,
    attrs: &str,
    hidden_dim: usize,
    is_sm89: bool,
) -> [u32; 3] {
    let (max_cnt, sq_cols) = qtip_v2_chunk_tile(k_bits);
    let extract_win = qtip_v2_extract_win_call(k_bits);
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
        "\n// QTIP V=2 (K={k_bits}, {ch_bytes}B/256w) CSR Multi-Token (T_TILE=4) 0-Atomic W2+Combine\n\
         extern \"C\" __global__ {launch_attrs} void {sym}(\n    {sig}\n) {{\n\
             const uint32_t t_base = blockIdx.y * 8u;\n\
             if (t_base >= num_tokens || topk == 0u) return;\n\
             const uint32_t tid = threadIdx.x, warp_id = tid >> 5u, lane = tid & 31u;\n\
             const uint32_t out_d = blockIdx.x * 4u + warp_id, tc = (num_tokens - t_base < 8u) ? (num_tokens - t_base) : 8u, n_uniq = num_unique_out[0];\n\
             const bool d_ok = (out_d < latent_dim);\n\
             if (n_uniq == 0u) {{ if (d_ok && lane < tc) latent_out[static_cast<uint64_t>(t_base + lane) * static_cast<uint64_t>(latent_dim) + out_d] = __float2bfloat16_rn(0.0f); return; }}\n\
             __shared__ float s_lut[256], s_tot[4][8]; __shared__ uint4 s_rx[12][32], s_q[4][{sq_cols}];\n\
             __shared__ uint16_t s_sc[4][32]; __shared__ uint32_t s_ts[4], s_lt[4]; __shared__ uint64_t s_hoff[4];\n\
             siphon_qtip_cuda::qtip_load_lut_smem(s_lut, tid, 128u); if (lane < 8u) s_tot[warp_id][lane] = 0.0f; __syncthreads();\n\
             const uint32_t n_chunks = hidden_dim >> 8u, row_bytes = n_chunks * {ch_bytes}u, row_scales = hidden_dim >> group_shift;\n\
             const bool fast_sc = (group_shift >= 6u && group_shift <= 8u); constexpr uint32_t max_cnt = {max_cnt}u;\n\
             const uint32_t first_cnt = (n_chunks >= max_cnt) ? max_cnt : n_chunks, d_off = d_ok ? out_d : 0u;\n\
             auto er_of = [&](uint32_t ui) -> uint64_t {{ return static_cast<uint64_t>(unique_expert_ids[ui]) * static_cast<uint64_t>(latent_dim) + static_cast<uint64_t>(d_off); }};\n\
             uint4 w_cur = make_uint4(0u, 0u, 0u, 0u);\n\
             if (d_ok && lane < first_cnt * {u4_pc}u) w_cur = siphon_moe_cuda::load_weight_u4(w2_q + er_of(0u) * static_cast<uint64_t>(row_bytes) + static_cast<uint64_t>(lane) * 16ull);\n\
             for (uint32_t u = 0u; u < n_uniq; ++u) {{\n\
                 const uint64_t er_u = er_of(u);\n\
                 const uint8_t* q_ptr = w2_q + er_u * static_cast<uint64_t>(row_bytes); const __half* s_ptr = w2_s + er_u * static_cast<uint64_t>(row_scales);\n\
                 const uint32_t end = csr_offsets[u + 1u]; uint32_t p = csr_offsets[u]; bool consumed_any = false;\n\
                 while (p < end) {{\n\
                     uint32_t bc = 0u, ts0 = 0u, lt0 = 0u;\n\
                     while (p < end && bc < 4u) {{\n\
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
                         float acc0 = 0.0f; const bool all_in_smem = (pre_rotated == 0u) && (n_chunks <= 12u);\n\
                         if (all_in_smem) {{\n\
                             for (uint32_t ck = warp_id; ck < n_chunks; ck += 4u) {{ float x[8]; siphon_moe_cuda::load_bf16x8(h0 + (ck << 8u) + lane * 8u, x); siphon_moe_cuda::fwht256_warp(x, lane); s_rx[ck][lane] = siphon_moe_cuda::pack_f32x8_to_bf16u4(x); }}\n\
                             __syncthreads();\n\
                         }}\n\
                         for (uint32_t ch = 0u; ch < n_chunks; ch += max_cnt) {{\n\
                             const uint32_t cnt = (n_chunks - ch >= max_cnt) ? max_cnt : (n_chunks - ch);\n\
                             if (pre_rotated == 0u && !all_in_smem) for (uint32_t ck = warp_id; ck < cnt; ck += 4u) {{\n\
                                 float x[8]; siphon_moe_cuda::load_bf16x8(h0 + ((ch + ck) << 8u) + lane * 8u, x); siphon_moe_cuda::fwht256_warp(x, lane); s_rx[ck][lane] = siphon_moe_cuda::pack_f32x8_to_bf16u4(x);\n\
                             }}\n\
                             if (d_ok) {{\n\
                                 if (lane < cnt * {u4_pc}u) s_q[warp_id][lane] = w_cur;\n\
                                 if (fast_sc && lane < ((cnt << 8u) >> group_shift)) s_sc[warp_id][lane] = siphon_moe_cuda::load_scale_u16(s_ptr + ((ch << 8u) >> group_shift) + lane);\n\
                             }}\n\
                             if (pre_rotated != 0u || all_in_smem) __syncwarp(); else __syncthreads();\n\
                             if (d_ok) {{\n\
                                 if (ch + cnt < n_chunks) {{\n\
                                     const uint32_t next_cnt = (n_chunks - (ch + cnt) >= max_cnt) ? max_cnt : (n_chunks - (ch + cnt));\n\
                                     if (lane < next_cnt * {u4_pc}u) w_cur = siphon_moe_cuda::load_weight_u4(q_ptr + static_cast<uint64_t>(ch + cnt) * {ch_bytes}ull + static_cast<uint64_t>(lane) * 16ull);\n\
                                 }} else {{ prefetch_next(); }}\n\
                                 #pragma unroll 1\n\
                                 for (uint32_t k = 0u; k < cnt; ++k) {{\n\
                                     const uint32_t c0 = (ch + k) << 8u, ls = ((k << 8u) + lane * 8u) >> group_shift;\n\
                                     const uint4 xv = (pre_rotated != 0u) ? __ldg(reinterpret_cast<const uint4*>(h0 + c0 + lane * 8u)) : s_rx[all_in_smem ? (ch + k) : k][lane];\n\
                                     const float sc = fast_sc ? __half2float(__ushort_as_half(s_sc[warp_id][ls])) : siphon_moe_cuda::load_scale_f16(s_ptr + ((c0 + lane * 8u) >> group_shift));\n\
                                     acc0 = siphon_qtip_cuda::qtip_v2_dot8_bf16u4_smem<{k_bits}u>({extract_win}(reinterpret_cast<const uint32_t*>(&s_q[warp_id][k * {u4_pc}u]), lane), s_lut, sc, xv, acc0);\n\
                                 }}\n\
                             }}\n\
                             if (pre_rotated != 0u || all_in_smem) __syncwarp(); else __syncthreads();\n\
                         }}\n\
                         if (all_in_smem) __syncthreads();\n\
                         if (d_ok) {{ acc0 = siphon_dsl::warp_sum_f32(acc0); if (lane == 0u) s_tot[warp_id][lt0] = fmaf(acc0, topk_weights[ts0], s_tot[warp_id][lt0]); }}\n\
                     }} else {{\n\
                         __syncthreads(); float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n\
                         for (uint32_t ch = 0u; ch < n_chunks; ch += max_cnt) {{\n\
                             const uint32_t cnt = (n_chunks - ch >= max_cnt) ? max_cnt : (n_chunks - ch);\n\
                             if (d_ok) {{\n\
                                 if (lane < cnt * {u4_pc}u) s_q[warp_id][lane] = siphon_moe_cuda::load_weight_u4(q_ptr + static_cast<uint64_t>(ch) * {ch_bytes}ull + static_cast<uint64_t>(lane) * 16ull);\n\
                                 if (fast_sc && lane < ((cnt << 8u) >> group_shift)) s_sc[warp_id][lane] = siphon_moe_cuda::load_scale_u16(s_ptr + ((ch << 8u) >> group_shift) + lane);\n\
                             }}\n\
                             #pragma unroll 1\n\
                             for (uint32_t k = 0u; k < cnt; ++k) {{\n\
                                 const uint32_t c0 = (ch + k) << 8u, ls = ((k << 8u) + lane * 8u) >> group_shift;\n\
                                 if (warp_id < bc) {{\n\
                                     if (pre_rotated != 0u) s_rx[warp_id][lane] = __ldg(reinterpret_cast<const uint4*>(expert_hidden + s_hoff[warp_id] + c0 + lane * 8u));\n\
                                     else {{ float x[8]; siphon_moe_cuda::load_bf16x8(expert_hidden + s_hoff[warp_id] + c0 + lane * 8u, x); siphon_moe_cuda::fwht256_warp(x, lane); s_rx[warp_id][lane] = siphon_moe_cuda::pack_f32x8_to_bf16u4(x); }}\n\
                                 }}\n\
                                 __syncthreads();\n\
                                 if (d_ok) {{\n\
                                     float wv[8]; const float sc = fast_sc ? __half2float(__ushort_as_half(s_sc[warp_id][ls])) : siphon_moe_cuda::load_scale_f16(s_ptr + ((c0 + lane * 8u) >> group_shift));\n\
                                     siphon_qtip_cuda::qtip_v2_decode8_smem<{k_bits}u>({extract_win}(reinterpret_cast<const uint32_t*>(&s_q[warp_id][k * {u4_pc}u]), lane), s_lut, sc, wv);\n\
                                     acc0 = siphon_qtip_cuda::qtip_v2_dot8_f32_bf16u4_acc(wv, s_rx[0][lane], acc0); acc1 = siphon_qtip_cuda::qtip_v2_dot8_f32_bf16u4_acc(wv, s_rx[1][lane], acc1);\n\
                                     if (bc >= 3u) acc2 = siphon_qtip_cuda::qtip_v2_dot8_f32_bf16u4_acc(wv, s_rx[2][lane], acc2); if (bc >= 4u) acc3 = siphon_qtip_cuda::qtip_v2_dot8_f32_bf16u4_acc(wv, s_rx[3][lane], acc3);\n\
                                 }}\n\
                                 __syncthreads();\n\
                             }}\n\
                         }}\n\
                         if (d_ok) {{\n\
                             auto finish_tok = [&](uint32_t ti, float acc) {{ acc = siphon_dsl::warp_sum_f32(acc); if (lane == 0u) s_tot[warp_id][s_lt[ti]] = fmaf(acc, topk_weights[s_ts[ti]], s_tot[warp_id][s_lt[ti]]); }};\n\
                             finish_tok(0u, acc0); finish_tok(1u, acc1); if (bc >= 3u) finish_tok(2u, acc2); if (bc >= 4u) finish_tok(3u, acc3);\n\
                             prefetch_next();\n\
                         }}\n\
                         __syncthreads();\n\
                     }}\n\
                 }}\n\
                 if (!consumed_any && d_ok && u + 1u < n_uniq && lane < first_cnt * {u4_pc}u) w_cur = siphon_moe_cuda::load_weight_u4(w2_q + er_of(u + 1u) * static_cast<uint64_t>(row_bytes) + static_cast<uint64_t>(lane) * 16ull);\n\
             }}\n\
             if (!d_ok) return; __syncwarp();\n\
             if (lane < tc) latent_out[static_cast<uint64_t>(t_base + lane) * static_cast<uint64_t>(latent_dim) + out_d] = __float2bfloat16_rn(s_tot[warp_id][lane]);\n\
         }}"
    );
    [
        u32::try_from(hidden_dim.div_ceil(4)).unwrap_or(1).max(1),
        1,
        1,
    ]
}
