//! Overflow-proof MSL 3.1+ (Metal 3.1 & Apple10 Metal 4.0) 4-row-per-SG / 2-row-per-SG `half4`-dot
//! FP8 E4M3 + block-32x32 UE8M0 GEMM kernels (`T = 1..=8`) and fused T=1 INT8 rowwise GEMV + F32
//! base logits add:
//! - `laminar_fp8_b32_gemm_4r_h4_bf16_t1..t8`
//! - `laminar_fp8_b32_gemm_4r_h4_rope_bf16_t1..t8` (fused tail interleaved partial forward RoPE)
//! - `laminar_grouped_fp8_4r_h4_bf16_t1..t8`
//! - `laminar_fp8_gate_up_swiglu_2r_h4_bf16_t1..t8`
//! - `laminar_gemv_int8_rowwise_add_base_f32`
//!
//! Uses `FP8_E4M3_H256 / 16.0h` (`* 0.0625h` -> exact normal `half` in `[-28.0h, 28.0h]`) paired
//! with exact UE8M0 scale shift `(b + 4u) << 23u` so `half4` dot products remain overflow-proof up
//! to `|x| < 585` while keeping full native FP16 ALU throughput.

use std::fmt::Write as _;

use crate::dsl::metal4_abi::Metal4FastPathFlags;

const METAL4_FP8_4R_H4_HELPERS: &str = r"
// --- Laminar MSL 3.1+ Overflow-Proof 4r_h4 / 2r_h4 FP8 Fast-Path Kernels ---
struct LaminarFp8Gemm4rH4Params {
    uint n;
    uint k;
    uint s_stride;
    uint add_inplace;
};

struct LaminarFp8Gemm4rH4RopeParams {
    uint n;
    uint k;
    uint s_stride;
    uint head_dim;
    uint rope_dim;
};

struct LaminarGroupedFp84rH4Params {
    uint o_groups;
    uint o_rank;
    uint group_in;
    uint s_stride;
};

struct LaminarFp8GateUp2rH4Params {
    uint n;
    uint k;
    uint s_stride;
    float limit;
};

namespace laminar_m4_fp8_fast {

constant half FP8_E4M3_H256[256] = {
    0.0h, 0.001953125h, 0.00390625h, 0.005859375h, 0.0078125h, 0.009765625h, 0.01171875h, 0.013671875h,
    0.015625h, 0.017578125h, 0.01953125h, 0.021484375h, 0.0234375h, 0.025390625h, 0.02734375h, 0.029296875h,
    0.03125h, 0.03515625h, 0.0390625h, 0.04296875h, 0.046875h, 0.05078125h, 0.0546875h, 0.05859375h,
    0.0625h, 0.0703125h, 0.078125h, 0.0859375h, 0.09375h, 0.1015625h, 0.109375h, 0.1171875h,
    0.125h, 0.140625h, 0.15625h, 0.171875h, 0.1875h, 0.203125h, 0.21875h, 0.234375h,
    0.25h, 0.28125h, 0.3125h, 0.34375h, 0.375h, 0.40625h, 0.4375h, 0.46875h,
    0.5h, 0.5625h, 0.625h, 0.6875h, 0.75h, 0.8125h, 0.875h, 0.9375h,
    1.0h, 1.125h, 1.25h, 1.375h, 1.5h, 1.625h, 1.75h, 1.875h,
    2.0h, 2.25h, 2.5h, 2.75h, 3.0h, 3.25h, 3.5h, 3.75h,
    4.0h, 4.5h, 5.0h, 5.5h, 6.0h, 6.5h, 7.0h, 7.5h,
    8.0h, 9.0h, 10.0h, 11.0h, 12.0h, 13.0h, 14.0h, 15.0h,
    16.0h, 18.0h, 20.0h, 22.0h, 24.0h, 26.0h, 28.0h, 30.0h,
    32.0h, 36.0h, 40.0h, 44.0h, 48.0h, 52.0h, 56.0h, 60.0h,
    64.0h, 72.0h, 80.0h, 88.0h, 96.0h, 104.0h, 112.0h, 120.0h,
    128.0h, 144.0h, 160.0h, 176.0h, 192.0h, 208.0h, 224.0h, 240.0h,
    256.0h, 288.0h, 320.0h, 352.0h, 384.0h, 416.0h, 448.0h, 0.0h,
    -0.0h, -0.001953125h, -0.00390625h, -0.005859375h, -0.0078125h, -0.009765625h, -0.01171875h, -0.013671875h,
    -0.015625h, -0.017578125h, -0.01953125h, -0.021484375h, -0.0234375h, -0.025390625h, -0.02734375h, -0.029296875h,
    -0.03125h, -0.03515625h, -0.0390625h, -0.04296875h, -0.046875h, -0.05078125h, -0.0546875h, -0.05859375h,
    -0.0625h, -0.0703125h, -0.078125h, -0.0859375h, -0.09375h, -0.1015625h, -0.109375h, -0.1171875h,
    -0.125h, -0.140625h, -0.15625h, -0.171875h, -0.1875h, -0.203125h, -0.21875h, -0.234375h,
    -0.25h, -0.28125h, -0.3125h, -0.34375h, -0.375h, -0.40625h, -0.4375h, -0.46875h,
    -0.5h, -0.5625h, -0.625h, -0.6875h, -0.75h, -0.8125h, -0.875h, -0.9375h,
    -1.0h, -1.125h, -1.25h, -1.375h, -1.5h, -1.625h, -1.75h, -1.875h,
    -2.0h, -2.25h, -2.5h, -2.75h, -3.0h, -3.25h, -3.5h, -3.75h,
    -4.0h, -4.5h, -5.0h, -5.5h, -6.0h, -6.5h, -7.0h, -7.5h,
    -8.0h, -9.0h, -10.0h, -11.0h, -12.0h, -13.0h, -14.0h, -15.0h,
    -16.0h, -18.0h, -20.0h, -22.0h, -24.0h, -26.0h, -28.0h, -30.0h,
    -32.0h, -36.0h, -40.0h, -44.0h, -48.0h, -52.0h, -56.0h, -60.0h,
    -64.0h, -72.0h, -80.0h, -88.0h, -96.0h, -104.0h, -112.0h, -120.0h,
    -128.0h, -144.0h, -160.0h, -176.0h, -192.0h, -208.0h, -224.0h, -240.0h,
    -256.0h, -288.0h, -320.0h, -352.0h, -384.0h, -416.0h, -448.0h, 0.0h,
};

static inline float ue8m0_f32(uchar bits) {
    uint b = uint(bits);
    return as_type<float>((b == 0u) ? 0x00400000u : (b << 23u));
}

// Exact FP8 E4M3 / 16.0h -> normal half in [-28.0h, 28.0h] (min nonzero = 2^-13 > half normal 2^-14).
// Eliminates half4 dot overflow up to |x| < 585 while keeping full FP16 ALU throughput.
static inline float ue8m0_mul16_f32(uchar bits) {
    uint b = uint(bits);
    return (b <= 250u)
        ? as_type<float>((b == 0u) ? (4u << 23u) : ((b + 4u) << 23u))
        : (ue8m0_f32(bits) * 16.0f);
}

static inline half4 decode4_h_div16(uchar4 w) {
    return half4(
        FP8_E4M3_H256[w.x],
        FP8_E4M3_H256[w.y],
        FP8_E4M3_H256[w.z],
        FP8_E4M3_H256[w.w]
    ) * 0.0625h;
}

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

template <uint N_TOK>
static inline void fp8_b32_gemm_4r_h4_run(
    device const bfloat* x,
    device const uchar* w,
    device const uchar* scale,
    device bfloat* y,
    constant LaminarFp8Gemm4rH4Params& p,
    uint2 tgid,
    uint sg,
    uint lane
) {
    uint t_base = tgid.y * N_TOK;
    uint n0 = tgid.x * 16u + sg * 4u;
    if (n0 >= p.n) return;
    bool ok1 = (n0 + 1u) < p.n;
    bool ok2 = (n0 + 2u) < p.n;
    bool ok3 = (n0 + 3u) < p.n;

    ulong k_u64 = ulong(p.k);
    ulong n_u64 = ulong(p.n);
    ulong x_base0 = ulong(t_base) * k_u64;
    ulong y_off0 = ulong(t_base) * n_u64 + ulong(n0);
    ulong w_base0 = ulong(n0) * k_u64;
    ulong w_base1 = ok1 ? (w_base0 + k_u64) : w_base0;
    ulong w_base2 = ok2 ? (w_base0 + 2ul * k_u64) : w_base0;
    ulong w_base3 = ok3 ? (w_base0 + 3ul * k_u64) : w_base0;
    ulong s_row_base = ulong(n0 >> 5u) * ulong(p.s_stride);

    uint n_blk_k = p.k >> 5u;
    uint blk_off = lane >> 3u;
    uint elem_off = lane << 2u;

    float a0[N_TOK], a1[N_TOK], a2[N_TOK], a3[N_TOK];
    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) {
        a0[i] = 0.0f; a1[i] = 0.0f; a2[i] = 0.0f; a3[i] = 0.0f;
    }

    for (uint bk4 = 0u; bk4 < n_blk_k; bk4 += 4u) {
        float sc = ue8m0_mul16_f32(scale[s_row_base + ulong(bk4 + blk_off)]);
        ulong col64 = ulong((bk4 << 5u) + elem_off);
        ulong xo = x_base0 + col64;
        half4 xv[N_TOK];
        #pragma unroll
        for (uint i = 0u; i < N_TOK; ++i) {
            xv[i] = half4(*(device const bfloat4*)(&x[xo + k_u64 * ulong(i)]));
        }
        half4 w0 = decode4_h_div16(*(device const uchar4*)(&w[w_base0 + col64]));
        half4 w1 = decode4_h_div16(*(device const uchar4*)(&w[w_base1 + col64]));
        half4 w2 = decode4_h_div16(*(device const uchar4*)(&w[w_base2 + col64]));
        half4 w3 = decode4_h_div16(*(device const uchar4*)(&w[w_base3 + col64]));
        #pragma unroll
        for (uint i = 0u; i < N_TOK; ++i) {
            a0[i] = fma(float(dot(xv[i], w0)), sc, a0[i]);
            a1[i] = fma(float(dot(xv[i], w1)), sc, a1[i]);
            a2[i] = fma(float(dot(xv[i], w2)), sc, a2[i]);
            a3[i] = fma(float(dot(xv[i], w3)), sc, a3[i]);
        }
    }

    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) {
        float s0 = simd_sum(a0[i]);
        float s1 = simd_sum(a1[i]);
        float s2 = simd_sum(a2[i]);
        float s3 = simd_sum(a3[i]);
        if (lane == 0u) {
            ulong di0 = y_off0 + n_u64 * ulong(i);
            if (p.add_inplace != 0u) {
                y[di0] = bfloat(float(y[di0]) + s0);
                if (ok1) y[di0 + 1ul] = bfloat(float(y[di0 + 1ul]) + s1);
                if (ok2) y[di0 + 2ul] = bfloat(float(y[di0 + 2ul]) + s2);
                if (ok3) y[di0 + 3ul] = bfloat(float(y[di0 + 3ul]) + s3);
            } else {
                y[di0] = bfloat(s0);
                if (ok1) y[di0 + 1ul] = bfloat(s1);
                if (ok2) y[di0 + 2ul] = bfloat(s2);
                if (ok3) y[di0 + 3ul] = bfloat(s3);
            }
        }
    }
}

template <uint N_TOK>
static inline void fp8_b32_gemm_4r_h4_rope_run(
    device const bfloat* x,
    device const uchar* w,
    device const uchar* scale,
    device bfloat* y,
    device const float* cos_tbl,
    device const float* sin_tbl,
    device const uint* pos_ids,
    constant LaminarFp8Gemm4rH4RopeParams& p,
    uint2 tgid,
    uint sg,
    uint lane
) {
    uint t_base = tgid.y * N_TOK;
    uint n0 = tgid.x * 16u + sg * 4u;
    if (n0 >= p.n) return;
    bool ok1 = (n0 + 1u) < p.n;
    bool ok2 = (n0 + 2u) < p.n;
    bool ok3 = (n0 + 3u) < p.n;

    ulong k_u64 = ulong(p.k);
    ulong n_u64 = ulong(p.n);
    ulong x_base0 = ulong(t_base) * k_u64;
    ulong y_off0 = ulong(t_base) * n_u64 + ulong(n0);
    ulong w_base0 = ulong(n0) * k_u64;
    ulong w_base1 = ok1 ? (w_base0 + k_u64) : w_base0;
    ulong w_base2 = ok2 ? (w_base0 + 2ul * k_u64) : w_base0;
    ulong w_base3 = ok3 ? (w_base0 + 3ul * k_u64) : w_base0;
    ulong s_row_base = ulong(n0 >> 5u) * ulong(p.s_stride);

    uint n_blk_k = p.k >> 5u;
    uint blk_off = lane >> 3u;
    uint elem_off = lane << 2u;

    float a0[N_TOK], a1[N_TOK], a2[N_TOK], a3[N_TOK];
    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) {
        a0[i] = 0.0f; a1[i] = 0.0f; a2[i] = 0.0f; a3[i] = 0.0f;
    }

    for (uint bk4 = 0u; bk4 < n_blk_k; bk4 += 4u) {
        float sc = ue8m0_mul16_f32(scale[s_row_base + ulong(bk4 + blk_off)]);
        ulong col64 = ulong((bk4 << 5u) + elem_off);
        ulong xo = x_base0 + col64;
        half4 xv[N_TOK];
        #pragma unroll
        for (uint i = 0u; i < N_TOK; ++i) {
            xv[i] = half4(*(device const bfloat4*)(&x[xo + k_u64 * ulong(i)]));
        }
        half4 w0 = decode4_h_div16(*(device const uchar4*)(&w[w_base0 + col64]));
        half4 w1 = decode4_h_div16(*(device const uchar4*)(&w[w_base1 + col64]));
        half4 w2 = decode4_h_div16(*(device const uchar4*)(&w[w_base2 + col64]));
        half4 w3 = decode4_h_div16(*(device const uchar4*)(&w[w_base3 + col64]));
        #pragma unroll
        for (uint i = 0u; i < N_TOK; ++i) {
            a0[i] = fma(float(dot(xv[i], w0)), sc, a0[i]);
            a1[i] = fma(float(dot(xv[i], w1)), sc, a1[i]);
            a2[i] = fma(float(dot(xv[i], w2)), sc, a2[i]);
            a3[i] = fma(float(dot(xv[i], w3)), sc, a3[i]);
        }
    }

    uint ch0 = (p.head_dim > 0u) ? (n0 % p.head_dim) : 0u;
    uint ch2 = ch0 + 2u;
    uint rope_start = p.head_dim - p.rope_dim;
    bool do_rope0 = ok1 && (p.rope_dim > 0u) && (ch0 >= rope_start);
    bool do_rope2 = ok3 && (p.rope_dim > 0u) && (ch2 >= rope_start);
    uint half_rope = p.rope_dim >> 1u;
    uint pair0 = (ch0 >= rope_start) ? ((ch0 - rope_start) >> 1u) : 0u;
    uint pair2 = (ch2 >= rope_start) ? ((ch2 - rope_start) >> 1u) : 0u;

    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) {
        float s0 = simd_sum(a0[i]);
        float s1 = simd_sum(a1[i]);
        float s2 = simd_sum(a2[i]);
        float s3 = simd_sum(a3[i]);
        if (lane == 0u) {
            ulong di0 = y_off0 + n_u64 * ulong(i);
            ulong pos_base = (do_rope0 || do_rope2)
                ? (ulong(pos_ids[t_base + i]) * ulong(half_rope))
                : 0ul;
            if (do_rope0) {
                ulong cs0 = pos_base + ulong(pair0);
                float c0 = cos_tbl[cs0], sn0 = sin_tbl[cs0];
                y[di0]       = bfloat(fma(s0, c0, -s1 * sn0));
                y[di0 + 1ul] = bfloat(fma(s0, sn0, s1 * c0));
            } else {
                y[di0] = bfloat(s0);
                if (ok1) y[di0 + 1ul] = bfloat(s1);
            }
            if (do_rope2) {
                ulong cs2 = pos_base + ulong(pair2);
                float c2 = cos_tbl[cs2], sn2 = sin_tbl[cs2];
                y[di0 + 2ul] = bfloat(fma(s2, c2, -s3 * sn2));
                y[di0 + 3ul] = bfloat(fma(s2, sn2, s3 * c2));
            } else {
                if (ok2) y[di0 + 2ul] = bfloat(s2);
                if (ok3) y[di0 + 3ul] = bfloat(s3);
            }
        }
    }
}

template <uint N_TOK>
static inline void grouped_fp8_4r_h4_run(
    device const bfloat* x,
    device const uchar* w,
    device const uchar* scale,
    device bfloat* y,
    constant LaminarGroupedFp84rH4Params& p,
    uint3 tgid,
    uint sg,
    uint lane
) {
    uint g = tgid.z;
    if (g >= p.o_groups) return;
    uint t_base = tgid.y * N_TOK;
    uint local_n0 = tgid.x * 16u + sg * 4u;
    if (local_n0 >= p.o_rank) return;
    bool ok1 = (local_n0 + 1u) < p.o_rank;
    bool ok2 = (local_n0 + 2u) < p.o_rank;
    bool ok3 = (local_n0 + 3u) < p.o_rank;
    uint out_n0 = g * p.o_rank + local_n0;

    ulong k_u64 = ulong(p.group_in);
    ulong x_stride = ulong(p.o_groups) * k_u64;
    ulong y_stride = ulong(p.o_groups) * ulong(p.o_rank);
    ulong x_base0 = ulong(t_base) * x_stride + ulong(g) * k_u64;
    ulong y_off0 = ulong(t_base) * y_stride + ulong(out_n0);
    ulong w_base0 = ulong(out_n0) * k_u64;
    ulong w_base1 = ok1 ? (w_base0 + k_u64) : w_base0;
    ulong w_base2 = ok2 ? (w_base0 + 2ul * k_u64) : w_base0;
    ulong w_base3 = ok3 ? (w_base0 + 3ul * k_u64) : w_base0;
    ulong s_row_base = ulong(out_n0 >> 5u) * ulong(p.s_stride);

    uint n_blk_k = p.group_in >> 5u;
    uint blk_off = lane >> 3u;
    uint elem_off = lane << 2u;

    float a0[N_TOK], a1[N_TOK], a2[N_TOK], a3[N_TOK];
    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) {
        a0[i] = 0.0f; a1[i] = 0.0f; a2[i] = 0.0f; a3[i] = 0.0f;
    }

    for (uint bk4 = 0u; bk4 < n_blk_k; bk4 += 4u) {
        float sc = ue8m0_mul16_f32(scale[s_row_base + ulong(bk4 + blk_off)]);
        ulong col64 = ulong((bk4 << 5u) + elem_off);
        ulong xo = x_base0 + col64;
        half4 xv[N_TOK];
        #pragma unroll
        for (uint i = 0u; i < N_TOK; ++i) {
            xv[i] = half4(*(device const bfloat4*)(&x[xo + x_stride * ulong(i)]));
        }
        half4 w0 = decode4_h_div16(*(device const uchar4*)(&w[w_base0 + col64]));
        half4 w1 = decode4_h_div16(*(device const uchar4*)(&w[w_base1 + col64]));
        half4 w2 = decode4_h_div16(*(device const uchar4*)(&w[w_base2 + col64]));
        half4 w3 = decode4_h_div16(*(device const uchar4*)(&w[w_base3 + col64]));
        #pragma unroll
        for (uint i = 0u; i < N_TOK; ++i) {
            a0[i] = fma(float(dot(xv[i], w0)), sc, a0[i]);
            a1[i] = fma(float(dot(xv[i], w1)), sc, a1[i]);
            a2[i] = fma(float(dot(xv[i], w2)), sc, a2[i]);
            a3[i] = fma(float(dot(xv[i], w3)), sc, a3[i]);
        }
    }

    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) {
        float s0 = simd_sum(a0[i]);
        float s1 = simd_sum(a1[i]);
        float s2 = simd_sum(a2[i]);
        float s3 = simd_sum(a3[i]);
        if (lane == 0u) {
            ulong di0 = y_off0 + y_stride * ulong(i);
            y[di0] = bfloat(s0);
            if (ok1) y[di0 + 1ul] = bfloat(s1);
            if (ok2) y[di0 + 2ul] = bfloat(s2);
            if (ok3) y[di0 + 3ul] = bfloat(s3);
        }
    }
}

template <uint N_TOK>
static inline void fp8_gate_up_swiglu_2r_h4_run(
    device const bfloat* x,
    device const uchar* w1,
    device const uchar* s1,
    device const uchar* w3,
    device const uchar* s3,
    device bfloat* y,
    constant LaminarFp8GateUp2rH4Params& p,
    uint2 tgid,
    uint sg,
    uint lane
) {
    uint t_base = tgid.y * N_TOK;
    uint out_n0 = tgid.x * 8u + sg * 2u;
    if (out_n0 >= p.n) return;
    bool ok1 = (out_n0 + 1u) < p.n;

    ulong k_u64 = ulong(p.k);
    ulong n_u64 = ulong(p.n);
    ulong x_base0 = ulong(t_base) * k_u64;
    ulong y_off0 = ulong(t_base) * n_u64 + ulong(out_n0);
    ulong w_base0 = ulong(out_n0) * k_u64;
    ulong w_base1 = ok1 ? (w_base0 + k_u64) : w_base0;
    ulong s_row_base = ulong(out_n0 >> 5u) * ulong(p.s_stride);
    uint n_blk_k = p.k >> 5u;
    uint blk_off = lane >> 3u;
    uint elem_off = lane << 2u;

    float g0[N_TOK], g1[N_TOK], u0[N_TOK], u1[N_TOK];
    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) {
        g0[i] = 0.0f; g1[i] = 0.0f; u0[i] = 0.0f; u1[i] = 0.0f;
    }

    for (uint bk4 = 0u; bk4 < n_blk_k; bk4 += 4u) {
        float sc1 = ue8m0_mul16_f32(s1[s_row_base + ulong(bk4 + blk_off)]);
        float sc3 = ue8m0_mul16_f32(s3[s_row_base + ulong(bk4 + blk_off)]);
        ulong col64 = ulong((bk4 << 5u) + elem_off);
        ulong xo = x_base0 + col64;
        half4 xv[N_TOK];
        #pragma unroll
        for (uint i = 0u; i < N_TOK; ++i) {
            xv[i] = half4(*(device const bfloat4*)(&x[xo + k_u64 * ulong(i)]));
        }
        half4 fg0 = decode4_h_div16(*(device const uchar4*)(&w1[w_base0 + col64]));
        half4 fg1 = decode4_h_div16(*(device const uchar4*)(&w1[w_base1 + col64]));
        half4 fu0 = decode4_h_div16(*(device const uchar4*)(&w3[w_base0 + col64]));
        half4 fu1 = decode4_h_div16(*(device const uchar4*)(&w3[w_base1 + col64]));
        #pragma unroll
        for (uint i = 0u; i < N_TOK; ++i) {
            g0[i] = fma(float(dot(xv[i], fg0)), sc1, g0[i]);
            g1[i] = fma(float(dot(xv[i], fg1)), sc1, g1[i]);
            u0[i] = fma(float(dot(xv[i], fu0)), sc3, u0[i]);
            u1[i] = fma(float(dot(xv[i], fu1)), sc3, u1[i]);
        }
    }

    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) {
        float gs0 = simd_sum(g0[i]), us0 = simd_sum(u0[i]);
        float gs1 = simd_sum(g1[i]), us1 = simd_sum(u1[i]);
        if (lane == 0u) {
            ulong di0 = y_off0 + n_u64 * ulong(i);
            float gc0 = (p.limit > 0.0f) ? clamp(gs0, -p.limit, p.limit) : gs0;
            float uc0 = (p.limit > 0.0f) ? clamp(us0, -p.limit, p.limit) : us0;
            y[di0] = bfloat((gc0 * sigmoid_f32(gc0)) * uc0);
            if (ok1) {
                float gc1 = (p.limit > 0.0f) ? clamp(gs1, -p.limit, p.limit) : gs1;
                float uc1 = (p.limit > 0.0f) ? clamp(us1, -p.limit, p.limit) : us1;
                y[di0 + 1ul] = bfloat((gc1 * sigmoid_f32(gc1)) * uc1);
            }
        }
    }
}

} // namespace laminar_m4_fp8_fast
";

const METAL4_INT8_ADD_BASE_MSL: &str = r"
// --- Laminar MSL 3.1+ Rowwise INT8 GEMM (t1..t8) & Fused T=1 4-Row-Per-SG + F32 Base Add ---
struct LaminarInt8RowwiseAddBaseParams {
    uint n;
    uint k;
};

namespace laminar_m4_int8_fast {

template <uint N_TOK>
static inline void gemv_int8_rowwise_t8_f32_run(
    device const bfloat* x,
    device const char* w_q,
    device const float* w_scale,
    device float* y_f32,
    constant LaminarInt8RowwiseAddBaseParams& p,
    uint2 tgid,
    uint sg,
    uint lane
) {
    uint t_base = tgid.y * N_TOK;
    uint n0 = tgid.x * 8u + sg * 2u;
    uint n1 = n0 + 1u;
    if (n0 >= p.n) return;
    bool ok1 = (n1 < p.n);

    ulong k_u64 = ulong(p.k);
    ulong n_u64 = ulong(p.n);
    ulong x_base0 = ulong(t_base) * k_u64;
    ulong y_off0 = ulong(t_base) * n_u64 + ulong(n0);
    ulong y_off1 = y_off0 + 1ul;
    ulong w_base0 = ulong(n0) * k_u64;
    ulong w_base1 = ok1 ? (w_base0 + k_u64) : w_base0;
    float sc0 = w_scale[n0];
    float sc1 = ok1 ? w_scale[n1] : 0.0f;
    uint elem_off = lane << 2u;

    float a[N_TOK];
    float b[N_TOK];
    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) {
        a[i] = 0.0f;
        b[i] = 0.0f;
    }

    for (uint c = 0u; c < p.k; c += 128u) {
        ulong col = ulong(c + elem_off);
        float4 wa = float4(*(device const char4*)(w_q + w_base0 + col));
        float4 wb = float4(*(device const char4*)(w_q + w_base1 + col));
        ulong xo = x_base0 + col;
        #pragma unroll
        for (uint i = 0u; i < N_TOK; ++i) {
            float4 xv = float4(*(device const bfloat4*)(x + xo + k_u64 * ulong(i)));
            a[i] += dot(xv, wa);
            b[i] += dot(xv, wb);
        }
    }

    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) {
        float sa = simd_sum(a[i]) * sc0;
        float sb = simd_sum(b[i]) * sc1;
        if (lane == 0u) {
            y_f32[y_off0 + n_u64 * ulong(i)] = sa;
            if (ok1) {
                y_f32[y_off1 + n_u64 * ulong(i)] = sb;
            }
        }
    }
}

} // namespace laminar_m4_int8_fast

kernel void laminar_gemv_int8_rowwise_add_base_f32(
    device const bfloat* x [[buffer(0)]],
    device const char* w_q [[buffer(1)]],
    device const float* w_scale [[buffer(2)]],
    device const float* base_f32 [[buffer(3)]],
    device float* y_f32 [[buffer(4)]],
    constant LaminarInt8RowwiseAddBaseParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n0 = tgid.x * 16u + sg * 4u;
    if (n0 >= p.n) return;
    bool ok1 = (n0 + 1u) < p.n;
    bool ok2 = (n0 + 2u) < p.n;
    bool ok3 = (n0 + 3u) < p.n;

    ulong k_u64 = ulong(p.k);
    ulong w_base0 = ulong(n0) * k_u64;
    ulong w_base1 = ok1 ? (w_base0 + k_u64) : w_base0;
    ulong w_base2 = ok2 ? (w_base0 + 2ul * k_u64) : w_base0;
    ulong w_base3 = ok3 ? (w_base0 + 3ul * k_u64) : w_base0;
    uint elem_off = lane << 2u;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint c = 0u; c < p.k; c += 128u) {
        ulong col = ulong(c + elem_off);
        half4 xv = half4(*(device const bfloat4*)(x + col));
        a0 += float(dot(xv, half4(*(device const char4*)(w_q + w_base0 + col))));
        a1 += float(dot(xv, half4(*(device const char4*)(w_q + w_base1 + col))));
        a2 += float(dot(xv, half4(*(device const char4*)(w_q + w_base2 + col))));
        a3 += float(dot(xv, half4(*(device const char4*)(w_q + w_base3 + col))));
    }

    float s0 = simd_sum(a0) * w_scale[n0];
    float s1 = simd_sum(a1) * (ok1 ? w_scale[n0 + 1u] : 0.0f);
    float s2 = simd_sum(a2) * (ok2 ? w_scale[n0 + 2u] : 0.0f);
    float s3 = simd_sum(a3) * (ok3 ? w_scale[n0 + 3u] : 0.0f);
    if (lane == 0u) {
        y_f32[n0] = base_f32[n0] + s0;
        if (ok1) y_f32[n0 + 1u] = base_f32[n0 + 1u] + s1;
        if (ok2) y_f32[n0 + 2u] = base_f32[n0 + 2u] + s2;
        if (ok3) y_f32[n0 + 3u] = base_f32[n0 + 3u] + s3;
    }
}
";

const METAL4_BF16_SCALE_FAST_MSL: &str = r"
// --- Laminar MSL 3.1+ Specialized BF16 GEMM -> F32 * scale (t1..t8) ---
struct LaminarBf16GemmScaleFastParams {
    uint n;
    uint k;
    float scale;
};

namespace laminar_m4_bf16_fast {

template <uint N_TOK>
static inline void bf16_gemm_f32_scale_fast_run(
    device const bfloat* x,
    device const bfloat* w,
    device float* y_f32,
    constant LaminarBf16GemmScaleFastParams& p,
    uint2 tgid,
    uint sg,
    uint lane
) {
    uint t_base = tgid.y * N_TOK;
    uint out_n = tgid.x * 4u + sg;
    if (out_n >= p.n) return;

    ulong k_u64 = ulong(p.k);
    ulong n_u64 = ulong(p.n);
    ulong x_base0 = ulong(t_base) * k_u64;
    ulong y_off = ulong(t_base) * n_u64 + ulong(out_n);
    ulong w_base = ulong(out_n) * k_u64;
    uint elem_off = lane << 2u;

    if (N_TOK == 1u && (p.k & 255u) == 0u) {
        float acc_a = 0.0f;
        uint e0 = lane << 3u;
        for (uint c = 0u; c < p.k; c += 256u) {
            ulong col = ulong(c + e0);
            float4 w0 = float4(*(device const bfloat4*)(w + w_base + col));
            float4 w1 = float4(*(device const bfloat4*)(w + w_base + col + 4ul));
            float4 x0 = float4(*(device const bfloat4*)(x + x_base0 + col));
            float4 x1 = float4(*(device const bfloat4*)(x + x_base0 + col + 4ul));
            acc_a += dot(x0, w0) + dot(x1, w1);
        }
        float s = simd_sum(acc_a) * p.scale;
        if (lane == 0u) {
            y_f32[y_off] = s;
        }
        return;
    }

    float acc[N_TOK];
    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) {
        acc[i] = 0.0f;
    }

    for (uint c = 0u; c < p.k; c += 128u) {
        ulong col = ulong(c + elem_off);
        float4 wv = float4(*(device const bfloat4*)(w + w_base + col));
        ulong xo = x_base0 + col;
        #pragma unroll
        for (uint i = 0u; i < N_TOK; ++i) {
            float4 xv = float4(*(device const bfloat4*)(x + xo + k_u64 * ulong(i)));
            acc[i] += dot(xv, wv);
        }
    }

    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) {
        float s = simd_sum(acc[i]) * p.scale;
        if (lane == 0u) {
            y_f32[y_off + n_u64 * ulong(i)] = s;
        }
    }
}

} // namespace laminar_m4_bf16_fast
";

/// Emits the requested MSL 3.1+ overflow-proof `4r_h4` / `2r_h4` FP8 fast-path kernels,
/// specialized INT8 rowwise (`t1..t8` + fused base add), and BF16 scaled (`t1..t8`) kernels.
#[expect(
    clippy::too_many_lines,
    reason = "Stamps t1..t8 MSL entry wrappers for FP8, INT8 rowwise, and BF16 scaled fast paths."
)]
pub(super) fn emit_metal4_fp8_fast_kernels(out: &mut String, flags: Metal4FastPathFlags) {
    if flags.fp8_4r_h4 {
        out.push_str(METAL4_FP8_4R_H4_HELPERS);
        for nt in 1u32..=8u32 {
            let _ = write!(
                out,
                r"
kernel void laminar_fp8_b32_gemm_4r_h4_bf16_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant LaminarFp8Gemm4rH4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    laminar_m4_fp8_fast::fp8_b32_gemm_4r_h4_run<{nt}u>(x, w, scale, y, p, tgid, sg, lane);
}}
"
            );
        }
        for nt in 1u32..=8u32 {
            let _ = write!(
                out,
                r"
kernel void laminar_fp8_b32_gemm_4r_h4_rope_bf16_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    device const float* cos_tbl [[buffer(4)]],
    device const float* sin_tbl [[buffer(5)]],
    device const uint* pos_ids [[buffer(6)]],
    constant LaminarFp8Gemm4rH4RopeParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    laminar_m4_fp8_fast::fp8_b32_gemm_4r_h4_rope_run<{nt}u>(
        x, w, scale, y, cos_tbl, sin_tbl, pos_ids, p, tgid, sg, lane
    );
}}
"
            );
        }
        for nt in 1u32..=8u32 {
            let _ = write!(
                out,
                r"
kernel void laminar_grouped_fp8_4r_h4_bf16_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant LaminarGroupedFp84rH4Params& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    laminar_m4_fp8_fast::grouped_fp8_4r_h4_run<{nt}u>(x, w, scale, y, p, tgid, sg, lane);
}}
"
            );
        }
        for nt in 1u32..=8u32 {
            let _ = write!(
                out,
                r"
kernel void laminar_fp8_gate_up_swiglu_2r_h4_bf16_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w1 [[buffer(1)]],
    device const uchar* s1 [[buffer(2)]],
    device const uchar* w3 [[buffer(3)]],
    device const uchar* s3 [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant LaminarFp8GateUp2rH4Params& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    laminar_m4_fp8_fast::fp8_gate_up_swiglu_2r_h4_run<{nt}u>(
        x, w1, s1, w3, s3, y, p, tgid, sg, lane
    );
}}
"
            );
        }
    }
    if flags.int8_rowwise {
        out.push_str(METAL4_INT8_ADD_BASE_MSL);
        for nt in 1u32..=8u32 {
            let _ = write!(
                out,
                r"
kernel void laminar_gemv_int8_rowwise_t8_f32_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const char* w_q [[buffer(1)]],
    device const float* w_scale [[buffer(2)]],
    device float* y_f32 [[buffer(3)]],
    constant LaminarInt8RowwiseAddBaseParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    laminar_m4_int8_fast::gemv_int8_rowwise_t8_f32_run<{nt}u>(
        x, w_q, w_scale, y_f32, p, tgid, sg, lane
    );
}}
"
            );
        }
    }
    if flags.bf16_scale {
        out.push_str(METAL4_BF16_SCALE_FAST_MSL);
        for nt in 1u32..=8u32 {
            let _ = write!(
                out,
                r"
kernel void laminar_bf16_gemm_f32_scale_fast_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device float* y_f32 [[buffer(2)]],
    constant LaminarBf16GemmScaleFastParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    laminar_m4_bf16_fast::bf16_gemm_f32_scale_fast_run<{nt}u>(
        x, w, y_f32, p, tgid, sg, lane
    );
}}
"
            );
        }
    }
}
