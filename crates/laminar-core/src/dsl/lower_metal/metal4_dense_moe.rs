//! Apple Silicon Metal 3.1+ low-register `M=1..8` GEMV/MoE fast paths and Apple10 Metal 4
//! (`__METAL_VERSION__ >= 400`, `mpp::tensor_ops::matmul2d`) prefill kernels for:
//! - Dense BF16 GEMV (`1r`/`2r`/`4r`/`coop` 128-bit `M=1`, `t2..t8`) + Direct-Device Metal 4 `matmul2d`
//! - Block-128×128 FP8 E4M3fn (`uint4` + hoisted scale `M=1`, `t2..t8`) + Metal 4 `matmul2d`
//! - Strided Batched BF16 BMM (`2r` `M=2..8`) + Metal 4 `matmul2d`
//! - Symmetric Packed INT4-G128 MoE (`2r_u2` `M=1`, `u2` CSR2 `M=2..64`, Metal 4 `16×32×64` CSR)

use std::fmt::Write as _;

const DENSE_MOE_HELPERS_MSL: &str = r"
// --- Laminar Dense BF16 / FP8-B128 / Strided BMM / INT4-G128 MoE Metal Fast Paths ---
#ifndef LAMINAR_E4M3_H256_DEFINED
#define LAMINAR_E4M3_H256_DEFINED
constant half kLaminarE4m3H256[256] = {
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
    -256.0h, -288.0h, -320.0h, -352.0h, -384.0h, -416.0h, -448.0h, 0.0h
};
#endif

namespace laminar_dm {

struct GemmDimsParams {
    uint m;
    uint n;
    uint k;
};

struct BmmStridedParams {
    uint m;
    uint h;
    uint n;
    uint k;
    uint sx;
    uint sy;
};

struct MoeInt4GuParams {
    uint num_tokens;
    uint topk;
    uint hidden_dim;
    uint inter_dim;
    uint num_experts;
    float swiglu_limit;
};

struct MoeInt4DnParams {
    uint num_tokens;
    uint topk;
    uint hidden_dim;
    uint inter_dim;
    uint num_experts;
};

static inline float4 fp8x4_f4(uint w) {
    return float4(
        float(kLaminarE4m3H256[w & 0xffu]),
        float(kLaminarE4m3H256[(w >> 8u) & 0xffu]),
        float(kLaminarE4m3H256[(w >> 16u) & 0xffu]),
        float(kLaminarE4m3H256[w >> 24u])
    );
}

// Lossless E4M3 (3 mantissa bits) -> bfloat16 (7 mantissa bits): 0-ULP exact!
static inline bfloat4 fp8x4_bf4(uint w) {
    return bfloat4(
        bfloat(kLaminarE4m3H256[w & 0xffu]),
        bfloat(kLaminarE4m3H256[(w >> 8u) & 0xffu]),
        bfloat(kLaminarE4m3H256[(w >> 16u) & 0xffu]),
        bfloat(kLaminarE4m3H256[w >> 24u])
    );
}

// Pre-scaled E4M3 * f32 -> bfloat4 (same 8-bit exponent range as f32 -> zero overflow/underflow,
// enables single-accumulator Metal 4 matmul2d at 49+ TFLOPS).
static inline bfloat4 fp8x4_bf4_s(uint w, float sc) {
    return bfloat4(
        float4(
            float(kLaminarE4m3H256[w & 0xffu]),
            float(kLaminarE4m3H256[(w >> 8u) & 0xffu]),
            float(kLaminarE4m3H256[(w >> 16u) & 0xffu]),
            float(kLaminarE4m3H256[w >> 24u])
        ) * sc
    );
}

// Symmetric signed INT4 [-8..+7] stored as unsigned (v+8) in [0..15] via magic-bias FP16 unpack.
static inline float q4_sym_dot(uint w, float4 xa, float4 xb) {
    ushort4 ua = ushort4((w & 0xfu) | 0x6400u, ((w >> 4u) & 0xfu) | 0x6400u,
                         ((w >> 8u) & 0xfu) | 0x6400u, ((w >> 12u) & 0xfu) | 0x6400u);
    ushort4 ub = ushort4(((w >> 16u) & 0xfu) | 0x6400u, ((w >> 20u) & 0xfu) | 0x6400u,
                         ((w >> 24u) & 0xfu) | 0x6400u, (w >> 28u) | 0x6400u);
    float4 qa = float4(as_type<half4>(ua) - half4(1032.0h));
    float4 qb = float4(as_type<half4>(ub) - half4(1032.0h));
    return dot(xa, qa) + dot(xb, qb);
}

static inline void q4_sym_unpack(uint w, thread float4& qa, thread float4& qb) {
    ushort4 ua = ushort4((w & 0xfu) | 0x6400u, ((w >> 4u) & 0xfu) | 0x6400u,
                         ((w >> 8u) & 0xfu) | 0x6400u, ((w >> 12u) & 0xfu) | 0x6400u);
    ushort4 ub = ushort4(((w >> 16u) & 0xfu) | 0x6400u, ((w >> 20u) & 0xfu) | 0x6400u,
                         ((w >> 24u) & 0xfu) | 0x6400u, (w >> 28u) | 0x6400u);
    qa = float4(as_type<half4>(ua) - half4(1032.0h));
    qb = float4(as_type<half4>(ub) - half4(1032.0h));
}

static inline float swiglu_act(float g, float u, float lim) {
    if (lim > 0.0f) {
        g = min(g, lim);
        u = clamp(u, -lim, lim);
    }
    return (g / (1.0f + exp(-g))) * u;
}

template <uint R>
static inline void bf16_gemv_128b_impl(
    device const bfloat* x,
    device const bfloat* w,
    device bfloat* y,
    GemmDimsParams p,
    uint2 tgid,
    uint sg,
    uint lane
) {
    uint n0 = tgid.x * (4u * R) + sg * R;
    if (n0 >= p.n) return;
    uint k8 = p.k >> 3u;
    float acc[R];
    device const bfloat4* w4[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        acc[r] = 0.0f;
        uint row = min(n0 + r, p.n - 1u);
        w4[r] = (device const bfloat4*)(w + ulong(row) * ulong(p.k));
    }
    device const bfloat4* x4 = (device const bfloat4*)x;
    for (uint i = lane; i < k8; i += 32u) {
        float4 xa = float4(x4[i * 2u]);
        float4 xb = float4(x4[i * 2u + 1u]);
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            acc[r] += dot(xa, float4(w4[r][i * 2u]))
                    + dot(xb, float4(w4[r][i * 2u + 1u]));
        }
    }
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        float v = simd_sum(acc[r]);
        if (lane == 0u && n0 + r < p.n) y[n0 + r] = bfloat(v);
    }
}

template <uint NT>
static inline void bf16_gemm_tn_impl(
    device const bfloat* x,
    device const bfloat* w,
    device bfloat* y,
    GemmDimsParams p,
    uint2 tgid,
    uint sg,
    uint lane
) {
    uint n0 = tgid.x * 8u + sg * 2u;
    if (n0 >= p.n) return;
    uint r0 = n0;
    uint r1 = min(n0 + 1u, p.n - 1u);
    float a0[NT], a1[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }
    if ((p.k & 7u) == 0u) {
        uint k8 = p.k >> 3u;
        device const bfloat4* w0 = (device const bfloat4*)(w + ulong(r0) * ulong(p.k));
        device const bfloat4* w1 = (device const bfloat4*)(w + ulong(r1) * ulong(p.k));
        for (uint i = lane; i < k8; i += 32u) {
            float4 w0a = float4(w0[i * 2u]), w0b = float4(w0[i * 2u + 1u]);
            float4 w1a = float4(w1[i * 2u]), w1b = float4(w1[i * 2u + 1u]);
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                device const bfloat4* xt = (device const bfloat4*)(x + ulong(t) * ulong(p.k));
                float4 xa = float4(xt[i * 2u]), xb = float4(xt[i * 2u + 1u]);
                a0[t] += dot(xa, w0a) + dot(xb, w0b);
                a1[t] += dot(xa, w1a) + dot(xb, w1b);
            }
        }
    } else {
        uint k4 = p.k >> 2u;
        device const bfloat4* w0 = (device const bfloat4*)(w + ulong(r0) * ulong(p.k));
        device const bfloat4* w1 = (device const bfloat4*)(w + ulong(r1) * ulong(p.k));
        for (uint i = lane; i < k4; i += 32u) {
            float4 wv0 = float4(w0[i]);
            float4 wv1 = float4(w1[i]);
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                float4 xv = float4(((device const bfloat4*)(x + ulong(t) * ulong(p.k)))[i]);
                a0[t] += dot(xv, wv0);
                a1[t] += dot(xv, wv1);
            }
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v0 = simd_sum(a0[t]);
        float v1 = simd_sum(a1[t]);
        if (lane == 0u) {
            y[ulong(t) * ulong(p.n) + ulong(r0)] = bfloat(v0);
            if (n0 + 1u < p.n) y[ulong(t) * ulong(p.n) + ulong(r1)] = bfloat(v1);
        }
    }
}

// 16-lane sub-SG, 2-row/sub-SG (16 rows/TG, 128t, k % 8 == 0): 585 GB/s on large-N BF16 M=2..8!
template <uint NT>
static inline void bf16_gemm_16l2r_tn_impl(
    device const bfloat* x,
    device const bfloat* w,
    device bfloat* y,
    GemmDimsParams p,
    uint2 tgid,
    uint tid
) {
    uint sub = tid >> 4u;
    uint sl = tid & 15u;
    uint r0 = tgid.x * 16u + sub * 2u;
    if (r0 >= p.n) return;
    bool ok1 = (r0 + 1u) < p.n;
    uint r1 = ok1 ? (r0 + 1u) : r0;
    uint k8 = p.k >> 3u;
    device const bfloat4* w0 = (device const bfloat4*)(w + ulong(r0) * ulong(p.k));
    device const bfloat4* w1 = (device const bfloat4*)(w + ulong(r1) * ulong(p.k));
    float a0[NT], a1[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }
    for (uint i = sl; i < k8; i += 16u) {
        float4 w0a = float4(w0[i * 2u]), w0b = float4(w0[i * 2u + 1u]);
        float4 w1a = float4(w1[i * 2u]), w1b = float4(w1[i * 2u + 1u]);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            device const bfloat4* xt = (device const bfloat4*)(x + ulong(t) * ulong(p.k));
            float4 xa = float4(xt[i * 2u]), xb = float4(xt[i * 2u + 1u]);
            a0[t] += dot(xa, w0a) + dot(xb, w0b);
            a1[t] += dot(xa, w1a) + dot(xb, w1b);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v0 = a0[t], v1 = a1[t];
        v0 += simd_shuffle_xor(v0, 8); v1 += simd_shuffle_xor(v1, 8);
        v0 += simd_shuffle_xor(v0, 4); v1 += simd_shuffle_xor(v1, 4);
        v0 += simd_shuffle_xor(v0, 2); v1 += simd_shuffle_xor(v1, 2);
        v0 += simd_shuffle_xor(v0, 1); v1 += simd_shuffle_xor(v1, 1);
        if (sl == 0u) {
            ulong base = ulong(t) * ulong(p.n);
            y[base + ulong(r0)] = bfloat(v0);
            if (ok1) y[base + ulong(r1)] = bfloat(v1);
        }
    }
}

template <uint R, uint NSG = 4u, bool USE_U2 = false>
static inline void fp8_b128_gemv_u4_impl(
    device const bfloat* x,
    device const uchar* w,
    device const float* s,
    device bfloat* y,
    GemmDimsParams p,
    uint2 tgid,
    uint sg,
    uint lane
) {
    uint n0 = tgid.x * (NSG * R) + sg * R;
    if (n0 >= p.n) return;
    uint kb = (p.k + 127u) >> 7u;
    uint k16 = p.k >> 4u;
    // NSG*R divides 128 (8, 16, or 32), so n0..n0+R-1 never crosses a 128-row scale block.
    device const float* s_row = s + ulong(n0 >> 7u) * ulong(kb);
    float acc[R];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) acc[r] = 0.0f;
    device const uint4* xu = (device const uint4*)x;
    if constexpr (!USE_U2) {
        device const uint4* wu[R];
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            uint row = min(n0 + r, p.n - 1u);
            wu[r] = (device const uint4*)(w + ulong(row) * ulong(p.k));
        }
        for (uint i = lane; i < k16; i += 32u) {
            float sc = s_row[i >> 3u];
            uint4 xva = xu[i * 2u];
            uint4 xvb = xu[i * 2u + 1u];
            float4 x0 = float4(as_type<bfloat4>(xva.xy));
            float4 x1 = float4(as_type<bfloat4>(xva.zw));
            float4 x2 = float4(as_type<bfloat4>(xvb.xy));
            float4 x3 = float4(as_type<bfloat4>(xvb.zw));
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                uint4 wv = wu[r][i];
                float d = (dot(x0, fp8x4_f4(wv.x)) + dot(x1, fp8x4_f4(wv.y)))
                        + (dot(x2, fp8x4_f4(wv.z)) + dot(x3, fp8x4_f4(wv.w)));
                acc[r] = fma(d, sc, acc[r]);
            }
        }
    } else {
        device const uint2* wu[R];
        #pragma unroll
        for (uint r = 0u; r < R; ++r) {
            uint row = min(n0 + r, p.n - 1u);
            wu[r] = (device const uint2*)(w + ulong(row) * ulong(p.k));
        }
        for (uint i = lane; i < k16; i += 32u) {
            float sc = s_row[i >> 3u];
            uint4 xva = xu[i * 2u];
            uint4 xvb = xu[i * 2u + 1u];
            float4 x0 = float4(as_type<bfloat4>(xva.xy));
            float4 x1 = float4(as_type<bfloat4>(xva.zw));
            float4 x2 = float4(as_type<bfloat4>(xvb.xy));
            float4 x3 = float4(as_type<bfloat4>(xvb.zw));
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                uint2 wa = wu[r][i * 2u];
                uint2 wb = wu[r][i * 2u + 1u];
                float d = (dot(x0, fp8x4_f4(wa.x)) + dot(x1, fp8x4_f4(wa.y)))
                        + (dot(x2, fp8x4_f4(wb.x)) + dot(x3, fp8x4_f4(wb.y)));
                acc[r] = fma(d, sc, acc[r]);
            }
        }
    }
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        float v = simd_sum(acc[r]);
        if (lane == 0u && n0 + r < p.n) y[n0 + r] = bfloat(v);
    }
}

template <uint NT>
static inline void fp8_b128_gemm_tn_impl(
    device const bfloat* x,
    device const uchar* w,
    device const float* s,
    device bfloat* y,
    GemmDimsParams p,
    uint2 tgid,
    uint sg,
    uint lane
) {
    uint n0 = tgid.x * 8u + sg * 2u;
    if (n0 >= p.n) return;
    uint k4 = p.k >> 2u;
    uint kb = (p.k + 127u) >> 7u;
    uint r0 = n0;
    uint r1 = min(n0 + 1u, p.n - 1u);
    device const uint* w0 = (device const uint*)(w + ulong(r0) * ulong(p.k));
    device const uint* w1 = (device const uint*)(w + ulong(r1) * ulong(p.k));
    device const float* s_row = s + ulong(n0 >> 7u) * ulong(kb);
    float a0[NT], a1[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }
    for (uint b = 0u; b < kb; ++b) {
        uint idx = b * 32u + lane;
        if (idx < k4) {
            float sc = s_row[b];
            float4 wv0 = fp8x4_f4(w0[idx]) * sc;
            float4 wv1 = fp8x4_f4(w1[idx]) * sc;
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                float4 xv = float4(((device const bfloat4*)(x + ulong(t) * ulong(p.k)))[idx]);
                a0[t] += dot(xv, wv0);
                a1[t] += dot(xv, wv1);
            }
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v0 = simd_sum(a0[t]);
        float v1 = simd_sum(a1[t]);
        if (lane == 0u) {
            y[ulong(t) * ulong(p.n) + ulong(r0)] = bfloat(v0);
            if (n0 + 1u < p.n) y[ulong(t) * ulong(p.n) + ulong(r1)] = bfloat(v1);
        }
    }
}

// 1-row/SG 128-bit uint4 FP8-B128 GEMM for M=2..8 (k % 16 == 0, 16B-aligned w -> 476-536 GB/s).
template <uint NT>
static inline void fp8_b128_gemm_tn_u4_impl(
    device const bfloat* x,
    device const uchar* w,
    device const float* s,
    device bfloat* y,
    GemmDimsParams p,
    uint2 tgid,
    uint sg,
    uint lane
) {
    uint r = tgid.x * 4u + sg;
    if (r >= p.n) return;
    uint k16 = p.k >> 4u;
    uint kb = (p.k + 127u) >> 7u;
    device const uint4* wu = (device const uint4*)(w + ulong(r) * ulong(p.k));
    device const float* s_row = s + ulong(r >> 7u) * ulong(kb);
    float acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) acc[t] = 0.0f;
    for (uint i = lane; i < k16; i += 32u) {
        float sc = s_row[i >> 3u];
        uint4 wv = wu[i];
        float4 f0 = fp8x4_f4(wv.x) * sc;
        float4 f1 = fp8x4_f4(wv.y) * sc;
        float4 f2 = fp8x4_f4(wv.z) * sc;
        float4 f3 = fp8x4_f4(wv.w) * sc;
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            device const uint4* xu = (device const uint4*)(x + ulong(t) * ulong(p.k));
            uint4 xa = xu[i * 2u];
            uint4 xb = xu[i * 2u + 1u];
            acc[t] += (dot(float4(as_type<bfloat4>(xa.xy)), f0)
                     + dot(float4(as_type<bfloat4>(xa.zw)), f1))
                    + (dot(float4(as_type<bfloat4>(xb.xy)), f2)
                     + dot(float4(as_type<bfloat4>(xb.zw)), f3));
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v = simd_sum(acc[t]);
        if (lane == 0u) y[ulong(t) * ulong(p.n) + ulong(r)] = bfloat(v);
    }
}

// 8-lane sub-SG, 2-row/sub-SG (32 rows/TG, 128t), 128-bit uint4 + 512B kLaminarE4m3H256 + full
// FP32 float4 dot (zero FP16 overflow risk): 475-566 GB/s SLC-cold on Apple10 M5 Max!
template <uint NT>
static inline void fp8_b128_gemm_tn_u4_8l2r_impl(
    device const bfloat* x,
    device const uchar* w,
    device const float* s,
    device bfloat* y,
    GemmDimsParams p,
    uint2 tgid,
    uint tid
) {
    uint sub = tid >> 3u;
    uint sl = tid & 7u;
    uint r0 = tgid.x * 32u + sub * 2u;
    if (r0 >= p.n) return;
    bool ok1 = (r0 + 1u) < p.n;
    uint r1 = ok1 ? (r0 + 1u) : r0;
    uint k16 = p.k >> 4u;
    uint kb = (p.k + 127u) >> 7u;
    device const uint4* wu0 = (device const uint4*)(w + ulong(r0) * ulong(p.k));
    device const uint4* wu1 = (device const uint4*)(w + ulong(r1) * ulong(p.k));
    device const float* s_row0 = s + ulong(r0 >> 7u) * ulong(kb);
    device const float* s_row1 = s + ulong(r1 >> 7u) * ulong(kb);
    float acc0[NT], acc1[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    for (uint i = sl; i < k16; i += 8u) {
        float sc0 = s_row0[i >> 3u];
        float sc1 = s_row1[i >> 3u];
        uint4 v0 = wu0[i];
        uint4 v1 = wu1[i];
        float4 a0 = fp8x4_f4(v0.x), a1 = fp8x4_f4(v0.y), a2 = fp8x4_f4(v0.z), a3 = fp8x4_f4(v0.w);
        float4 b0 = fp8x4_f4(v1.x), b1 = fp8x4_f4(v1.y), b2 = fp8x4_f4(v1.z), b3 = fp8x4_f4(v1.w);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            device const bfloat4* xp = (device const bfloat4*)(x + ulong(t) * ulong(p.k) + ulong(i) * 16ul);
            float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            acc0[t] = fma((dot(x0, a0) + dot(x1, a1)) + (dot(x2, a2) + dot(x3, a3)), sc0, acc0[t]);
            acc1[t] = fma((dot(x0, b0) + dot(x1, b1)) + (dot(x2, b2) + dot(x3, b3)), sc1, acc1[t]);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v0 = acc0[t], v1 = acc1[t];
        v0 += simd_shuffle_xor(v0, 4); v1 += simd_shuffle_xor(v1, 4);
        v0 += simd_shuffle_xor(v0, 2); v1 += simd_shuffle_xor(v1, 2);
        v0 += simd_shuffle_xor(v0, 1); v1 += simd_shuffle_xor(v1, 1);
        if (sl == 0u) {
            ulong base = ulong(t) * ulong(p.n);
            y[base + ulong(r0)] = bfloat(v0);
            if (ok1) y[base + ulong(r1)] = bfloat(v1);
        }
    }
}

// Small-N 16-lane sub-SG, 1-row/sub-SG (4 rows/TG, 64t) for N <= 2048 GPU saturation!
template <uint NT>
static inline void fp8_b128_gemm_tn_u4_sn_impl(
    device const bfloat* x,
    device const uchar* w,
    device const float* s,
    device bfloat* y,
    GemmDimsParams p,
    uint2 tgid,
    uint tid
) {
    uint sub = tid >> 4u;
    uint sl = tid & 15u;
    uint r = tgid.x * 4u + sub;
    if (r >= p.n) return;
    uint k16 = p.k >> 4u;
    uint kb = (p.k + 127u) >> 7u;
    device const uint4* wu = (device const uint4*)(w + ulong(r) * ulong(p.k));
    device const float* s_row = s + ulong(r >> 7u) * ulong(kb);
    float acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) acc[t] = 0.0f;
    for (uint i = sl; i < k16; i += 16u) {
        float sc = s_row[i >> 3u];
        uint4 v = wu[i];
        float4 a0 = fp8x4_f4(v.x), a1 = fp8x4_f4(v.y), a2 = fp8x4_f4(v.z), a3 = fp8x4_f4(v.w);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            device const bfloat4* xp = (device const bfloat4*)(x + ulong(t) * ulong(p.k) + ulong(i) * 16ul);
            float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            acc[t] = fma((dot(x0, a0) + dot(x1, a1)) + (dot(x2, a2) + dot(x3, a3)), sc, acc[t]);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v = acc[t];
        v += simd_shuffle_xor(v, 8);
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (sl == 0u) y[ulong(t) * ulong(p.n) + ulong(r)] = bfloat(v);
    }
}

// 16-lane sub-SG, 1-row/sub-SG (8 rows/TG, 128t): eliminates 8l2r register pressure and tail-wave
// underfill on medium-N / large-K FP8-B128 GEMM at M=2..6 (up to 1.48x faster on o_proj_swa!).
template <uint NT>
static inline void fp8_b128_gemm_tn_u4_16l1r_impl(
    device const bfloat* x,
    device const uchar* w,
    device const float* s,
    device bfloat* y,
    GemmDimsParams p,
    uint2 tgid,
    uint tid
) {
    uint sub = tid >> 4u;
    uint sl = tid & 15u;
    uint r = tgid.x * 8u + sub;
    if (r >= p.n) return;
    uint k16 = p.k >> 4u;
    uint kb = (p.k + 127u) >> 7u;
    device const uint4* wu = (device const uint4*)(w + ulong(r) * ulong(p.k));
    device const float* s_row = s + ulong(r >> 7u) * ulong(kb);
    float acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) acc[t] = 0.0f;
    for (uint i = sl; i < k16; i += 16u) {
        float sc = s_row[i >> 3u];
        uint4 v = wu[i];
        float4 a0 = fp8x4_f4(v.x), a1 = fp8x4_f4(v.y), a2 = fp8x4_f4(v.z), a3 = fp8x4_f4(v.w);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            device const bfloat4* xp = (device const bfloat4*)(x + ulong(t) * ulong(p.k) + ulong(i) * 16ul);
            float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            acc[t] = fma((dot(x0, a0) + dot(x1, a1)) + (dot(x2, a2) + dot(x3, a3)), sc, acc[t]);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v = acc[t];
        v += simd_shuffle_xor(v, 8);
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (sl == 0u) y[ulong(t) * ulong(p.n) + ulong(r)] = bfloat(v);
    }
}

// 8-lane sub-SG, 1-row/sub-SG (16 rows/TG, 128t): lowest-register M=7..8 FP8-B128 fast path
// (up to 1.60x faster than 8l2r on o_proj_swa / dfly_down at M=8!).
template <uint NT>
static inline void fp8_b128_gemm_tn_u4_8l1r_impl(
    device const bfloat* x,
    device const uchar* w,
    device const float* s,
    device bfloat* y,
    GemmDimsParams p,
    uint2 tgid,
    uint tid
) {
    uint sub = tid >> 3u;
    uint sl = tid & 7u;
    uint r = tgid.x * 16u + sub;
    if (r >= p.n) return;
    uint k16 = p.k >> 4u;
    uint kb = (p.k + 127u) >> 7u;
    device const uint4* wu = (device const uint4*)(w + ulong(r) * ulong(p.k));
    device const float* s_row = s + ulong(r >> 7u) * ulong(kb);
    float acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) acc[t] = 0.0f;
    for (uint i = sl; i < k16; i += 8u) {
        float sc = s_row[i >> 3u];
        uint4 v = wu[i];
        float4 a0 = fp8x4_f4(v.x), a1 = fp8x4_f4(v.y), a2 = fp8x4_f4(v.z), a3 = fp8x4_f4(v.w);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            device const bfloat4* xp = (device const bfloat4*)(x + ulong(t) * ulong(p.k) + ulong(i) * 16ul);
            float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            acc[t] = fma((dot(x0, a0) + dot(x1, a1)) + (dot(x2, a2) + dot(x3, a3)), sc, acc[t]);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v = acc[t];
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (sl == 0u) y[ulong(t) * ulong(p.n) + ulong(r)] = bfloat(v);
    }
}

// Compile-time NT-specialized Dense INT4-G128 M=2..8 128-bit uint4 + 16-lane sub-SG with hoisted
// per-uint nibble unpack (unpacks each weight word ONCE across all NT tokens instead of NT times).
template <uint NT>
static inline void int4_g128_gemm_tn_u4_impl(
    device const bfloat* x,
    device const uint* w_packed,
    device const bfloat* scales,
    device bfloat* y,
    GemmDimsParams p,
    uint tgid,
    uint sg,
    uint lane
) {
    uint sub = lane >> 4u;
    uint sl = lane & 15u;
    uint row = tgid * 8u + sg * 2u + sub;
    if (row >= p.n) return;
    uint kw4 = p.k >> 5u;
    ulong kw = ulong(p.k >> 3u);
    uint kg = (p.k + 127u) >> 7u;
    device const uint4* wp = (device const uint4*)(w_packed + ulong(row) * kw);
    device const bfloat* sp = scales + ulong(row) * ulong(kg);
    float acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) acc[t] = 0.0f;
    for (uint wi = sl; wi < kw4; wi += 16u) {
        uint grp = wi >> 2u;
        uint4 w4 = wp[wi];
        float sc = float(sp[grp]);
        uint wa[4] = {w4.x, w4.y, w4.z, w4.w};
        float d[NT];
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) d[t] = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            float4 qa, qb;
            q4_sym_unpack(wa[j], qa, qb);
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                device const bfloat4* x4 = (device const bfloat4*)(x + ulong(t) * ulong(p.k));
                float4 xa = float4(x4[wi * 8u + j * 2u]);
                float4 xb = float4(x4[wi * 8u + j * 2u + 1u]);
                d[t] += dot(xa, qa) + dot(xb, qb);
            }
        }
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) acc[t] = fma(d[t], sc, acc[t]);
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v = acc[t];
        v += simd_shuffle_xor(v, 8);
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (sl == 0u) y[ulong(t) * ulong(p.n) + ulong(row)] = bfloat(v);
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)

template <uint BM, uint BN, uint BK>
static inline void bf16_m4_impl(
    device const bfloat* x,
    device const bfloat* w,
    device bfloat* y,
    GemmDimsParams p,
    uint2 tgid
) {
    uint m0 = tgid.y * BM;
    uint n0 = tgid.x * BN;
    if (m0 >= p.m || n0 >= p.n) return;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(p.m - m0))
    );
    auto tB0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(w) + ulong(n0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(p.n - n0))
    );
    auto cc = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB0.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) if (cc.is_valid_element(i)) cc[i] = 0.0f;
    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        auto tA = tA0.slice(int(k0), 0);
        auto tB = tB0.slice(int(k0), 0);
        op.run(tA, tB, cc);
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) {
        if (cc.is_valid_element(i)) {
            auto idx = cc.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < p.m && gn < p.n) y[ulong(gm) * ulong(p.n) + ulong(gn)] = bfloat(cc[i]);
        }
    }
}

template <uint BM, uint BN, uint BK>
static inline void fp8_b128_m4_impl(
    device const bfloat* x,
    device const uchar* w,
    device const float* s,
    device bfloat* y,
    threadgroup bfloat* s_w,
    GemmDimsParams p,
    uint2 tgid,
    uint tid
) {
    uint m0 = tgid.y * BM;
    uint n0 = tgid.x * BN;
    if (m0 >= p.m || n0 >= p.n) return;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(p.m - m0))
    );
    auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_w, dextents<int, 2>(BK, BN));
    auto cc = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) if (cc.is_valid_element(i)) cc[i] = 0.0f;

    constexpr uint kTPR = 128u / BN;
    constexpr uint kCPT = BK / kTPR;
    uint wr_l = tid / kTPR;
    uint wc_l = (tid % kTPR) * kCPT;
    uint wg = n0 + wr_l;
    uint kb = (p.k + 127u) >> 7u;
    // BN (32 or 64) divides 128, so every row in this tile shares one 128x128 scale row.
    device const float* s_row = s + ulong(n0 >> 7u) * ulong(kb);
    if constexpr (BM < 64u) {
        auto cb = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB), float>();
        for (uint k_blk = 0u; k_blk < p.k; k_blk += 128u) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < cb.get_capacity(); ++i) if (cb.is_valid_element(i)) cb[i] = 0.0f;
            for (uint sub = 0u; sub < 2u; ++sub) {
                uint k0 = k_blk + sub * BK;
                if (k0 >= p.k) break;
                threadgroup bfloat4* sw4 = (threadgroup bfloat4*)(&s_w[wr_l * BK + wc_l]);
                uint kc = k0 + wc_l;
                if (wg < p.n && kc < p.k) {
                    device const uint* wp = (device const uint*)(w + ulong(wg) * ulong(p.k) + ulong(kc));
                    #pragma unroll
                    for (uint j = 0u; j < kCPT / 4u; ++j) sw4[j] = fp8x4_bf4(wp[j]);
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < kCPT / 4u; ++j) sw4[j] = bfloat4(0.0bf);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto tA = tA0.slice(int(k0), 0);
                op.run(tA, tB, cb);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            float sc = s_row[k_blk >> 7u];
            #pragma clang loop unroll(full)
            for (int i = 0; i < cc.get_capacity(); ++i) if (cc.is_valid_element(i)) cc[i] = fma(cb[i], sc, cc[i]);
        }
    } else {
        for (uint k0 = 0u; k0 < p.k; k0 += BK) {
            float sc = s_row[k0 >> 7u];
            threadgroup bfloat4* sw4 = (threadgroup bfloat4*)(&s_w[wr_l * BK + wc_l]);
            uint kc = k0 + wc_l;
            if (wg < p.n && kc < p.k) {
                device const uint* wp = (device const uint*)(w + ulong(wg) * ulong(p.k) + ulong(kc));
                #pragma unroll
                for (uint j = 0u; j < kCPT / 4u; ++j) sw4[j] = fp8x4_bf4_s(wp[j], sc);
            } else {
                #pragma unroll
                for (uint j = 0u; j < kCPT / 4u; ++j) sw4[j] = bfloat4(0.0bf);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tA = tA0.slice(int(k0), 0);
            op.run(tA, tB, cc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) {
        if (cc.is_valid_element(i)) {
            auto idx = cc.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < p.m && gn < p.n) y[ulong(gm) * ulong(p.n) + ulong(gn)] = bfloat(cc[i]);
        }
    }
}

template <uint BM, uint BN, uint BK>
static inline void bmm_strided_m4_impl(
    device const bfloat* x,
    device const bfloat* w,
    device bfloat* y,
    BmmStridedParams p,
    uint3 tgid
) {
    uint m0 = tgid.z * BM;
    uint n0 = tgid.x * BN;
    uint h  = tgid.y;
    if (m0 >= p.m || n0 >= p.n || h >= p.h) return;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    ulong x_row_s = ulong(p.h) * ulong(p.sx);
    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * x_row_s + ulong(h) * ulong(p.sx),
        dextents<int, 2>(int(x_row_s), int(p.m - m0))
    );
    auto tB0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(w) + (ulong(h) * ulong(p.n) + ulong(n0)) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(p.n - n0))
    );
    auto cc = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB0.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) if (cc.is_valid_element(i)) cc[i] = 0.0f;
    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        auto tA = tA0.slice(int(k0), 0);
        auto tB = tB0.slice(int(k0), 0);
        op.run(tA, tB, cc);
    }
    ulong y_row_s = ulong(p.h) * ulong(p.sy);
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) {
        if (cc.is_valid_element(i)) {
            auto idx = cc.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < p.m && gn < p.n) {
                y[ulong(gm) * y_row_s + ulong(h) * ulong(p.sy) + ulong(gn)] = bfloat(cc[i]);
            }
        }
    }
}

#endif

// --- Strided Batched BF16 BMM M=2..8 128-bit 16-lane sub-SG (k % 8 == 0, 500+ GB/s) ---
template <uint NT>
static inline void bmm_strided_bf16_128b_tn_impl(
    device const bfloat* x,
    device const bfloat* w,
    device bfloat* y,
    BmmStridedParams p,
    uint3 tgid,
    uint sg,
    uint lane
) {
    uint sub = lane >> 4u;
    uint sl = lane & 15u;
    uint r = tgid.x * 8u + sg * 2u + sub;
    uint h = tgid.y;
    if (r >= p.n || h >= p.h) return;
    uint k8 = p.k >> 3u;
    device const bfloat4* w4 = (device const bfloat4*)(w + (ulong(h) * ulong(p.n) + ulong(r)) * ulong(p.k));
    ulong x_row_s = ulong(p.h) * ulong(p.sx);
    ulong y_row_s = ulong(p.h) * ulong(p.sy);
    ulong xh = ulong(h) * ulong(p.sx);
    ulong yh = ulong(h) * ulong(p.sy);
    device const bfloat4* x_ptrs[NT];
    float acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        x_ptrs[t] = (device const bfloat4*)(x + ulong(t) * x_row_s + xh);
        acc[t] = 0.0f;
    }
    for (uint i = sl; i < k8; i += 16u) {
        float4 wv0 = float4(w4[i * 2u + 0u]);
        float4 wv1 = float4(w4[i * 2u + 1u]);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            float4 xv0 = float4(x_ptrs[t][i * 2u + 0u]);
            float4 xv1 = float4(x_ptrs[t][i * 2u + 1u]);
            acc[t] += dot(xv0, wv0) + dot(xv1, wv1);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v = acc[t];
        v += simd_shuffle_xor(v, 8);
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (sl == 0u) {
            y[ulong(t) * y_row_s + yh + ulong(r)] = bfloat(v);
        }
    }
}

// --- Strided Batched BF16 BMM M=2..8 128-bit 16-lane sub-SG, 2-row/sub-SG (16 rows/TG) ---
template <uint NT>
static inline void bmm_strided_bf16_128b_2r_tn_impl(
    device const bfloat* x,
    device const bfloat* w,
    device bfloat* y,
    BmmStridedParams p,
    uint3 tgid,
    uint sg,
    uint lane
) {
    uint sub = lane >> 4u;
    uint sl = lane & 15u;
    uint r0 = tgid.x * 16u + (sg * 2u + sub) * 2u;
    uint h = tgid.y;
    if (r0 >= p.n || h >= p.h) return;
    bool ok1 = (r0 + 1u) < p.n;
    uint r1 = ok1 ? (r0 + 1u) : r0;
    uint k8 = p.k >> 3u;
    device const bfloat4* w0 = (device const bfloat4*)(w + (ulong(h) * ulong(p.n) + ulong(r0)) * ulong(p.k));
    device const bfloat4* w1 = (device const bfloat4*)(w + (ulong(h) * ulong(p.n) + ulong(r1)) * ulong(p.k));
    ulong x_row_s = ulong(p.h) * ulong(p.sx);
    ulong y_row_s = ulong(p.h) * ulong(p.sy);
    ulong xh = ulong(h) * ulong(p.sx);
    ulong yh = ulong(h) * ulong(p.sy);
    device const bfloat4* x_ptrs[NT];
    float acc0[NT], acc1[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        x_ptrs[t] = (device const bfloat4*)(x + ulong(t) * x_row_s + xh);
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }
    for (uint i = sl; i < k8; i += 16u) {
        float4 a0 = float4(w0[i * 2u + 0u]), a1 = float4(w0[i * 2u + 1u]);
        float4 b0 = float4(w1[i * 2u + 0u]), b1 = float4(w1[i * 2u + 1u]);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            float4 xv0 = float4(x_ptrs[t][i * 2u + 0u]);
            float4 xv1 = float4(x_ptrs[t][i * 2u + 1u]);
            acc0[t] += dot(xv0, a0) + dot(xv1, a1);
            acc1[t] += dot(xv0, b0) + dot(xv1, b1);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v0 = acc0[t], v1 = acc1[t];
        v0 += simd_shuffle_xor(v0, 8); v1 += simd_shuffle_xor(v1, 8);
        v0 += simd_shuffle_xor(v0, 4); v1 += simd_shuffle_xor(v1, 4);
        v0 += simd_shuffle_xor(v0, 2); v1 += simd_shuffle_xor(v1, 2);
        v0 += simd_shuffle_xor(v0, 1); v1 += simd_shuffle_xor(v1, 1);
        if (sl == 0u) {
            ulong yb = ulong(t) * y_row_s + yh;
            y[yb + ulong(r0)] = bfloat(v0);
            if (ok1) y[yb + ulong(r1)] = bfloat(v1);
        }
    }
}

// --- Strided Batched BF16 BMM M=2..8 128-bit 8-lane sub-SG, 2-row/sub-SG (32 rows/TG) ---
// Eliminates 50% warp divergence on K=192 (k8=24 -> 3 even iters/lane -> 3.0-3.36x faster on w_kc_t!).
template <uint NT>
static inline void bmm_strided_bf16_128b_8l2r_tn_impl(
    device const bfloat* x,
    device const bfloat* w,
    device bfloat* y,
    BmmStridedParams p,
    uint3 tgid,
    uint tid
) {
    uint sub = tid >> 3u;
    uint sl = tid & 7u;
    uint r0 = tgid.x * 32u + sub * 2u;
    uint h = tgid.y;
    if (r0 >= p.n || h >= p.h) return;
    bool ok1 = (r0 + 1u) < p.n;
    uint r1 = ok1 ? (r0 + 1u) : r0;
    uint k8 = p.k >> 3u;
    device const bfloat4* w0 = (device const bfloat4*)(w + (ulong(h) * ulong(p.n) + ulong(r0)) * ulong(p.k));
    device const bfloat4* w1 = (device const bfloat4*)(w + (ulong(h) * ulong(p.n) + ulong(r1)) * ulong(p.k));
    ulong x_row_s = ulong(p.h) * ulong(p.sx);
    ulong y_row_s = ulong(p.h) * ulong(p.sy);
    ulong xh = ulong(h) * ulong(p.sx);
    ulong yh = ulong(h) * ulong(p.sy);
    float acc0[NT], acc1[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    for (uint i = sl; i < k8; i += 8u) {
        float4 a0 = float4(w0[i * 2u + 0u]), a1 = float4(w0[i * 2u + 1u]);
        float4 b0 = float4(w1[i * 2u + 0u]), b1 = float4(w1[i * 2u + 1u]);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            device const bfloat4* xt = (device const bfloat4*)(x + ulong(t) * x_row_s + xh);
            float4 xv0 = float4(xt[i * 2u + 0u]);
            float4 xv1 = float4(xt[i * 2u + 1u]);
            acc0[t] += dot(xv0, a0) + dot(xv1, a1);
            acc1[t] += dot(xv0, b0) + dot(xv1, b1);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v0 = acc0[t], v1 = acc1[t];
        v0 += simd_shuffle_xor(v0, 4); v1 += simd_shuffle_xor(v1, 4);
        v0 += simd_shuffle_xor(v0, 2); v1 += simd_shuffle_xor(v1, 2);
        v0 += simd_shuffle_xor(v0, 1); v1 += simd_shuffle_xor(v1, 1);
        if (sl == 0u) {
            ulong yb = ulong(t) * y_row_s + yh;
            y[yb + ulong(r0)] = bfloat(v0);
            if (ok1) y[yb + ulong(r1)] = bfloat(v1);
        }
    }
}

} // namespace laminar_dm
";

const DENSE_MOE_ENTRYPOINTS_MSL: &str = r"
// --- Dense BF16 M=1 Zero-TGEMEM GEMV ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_bf16_fast_1r_128b(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    laminar_dm::bf16_gemv_128b_impl<1u>(x, w, y, p, tgid, sg, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_bf16_fast_2r_128b(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    laminar_dm::bf16_gemv_128b_impl<2u>(x, w, y, p, tgid, sg, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_bf16_fast_4r_128b(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    laminar_dm::bf16_gemv_128b_impl<4u>(x, w, y, p, tgid, sg, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_bf16_fast_coop_1r(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x;
    if (row >= p.n) return;
    uint k8 = p.k >> 3u;
    device const bfloat4* x4 = (device const bfloat4*)x;
    device const bfloat4* w4 = (device const bfloat4*)(w + ulong(row) * ulong(p.k));
    float acc = 0.0f;
    for (uint i = tid; i < k8; i += 128u) {
        acc += dot(float4(x4[i * 2u]), float4(w4[i * 2u]))
             + dot(float4(x4[i * 2u + 1u]), float4(w4[i * 2u + 1u]));
    }
    acc = simd_sum(acc);
    threadgroup float s_sg[4];
    if (lane == 0u) s_sg[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) y[row] = bfloat(s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3]);
}

// --- FP8 B128 M=1 Zero-TGEMEM GEMV (uint4 + hoisted f32 scale) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_fp8_b128_fast_2r_u4(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    laminar_dm::fp8_b128_gemv_u4_impl<2u>(x, w, s, y, p, tgid, sg, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_fp8_b128_fast_4r_u4(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    laminar_dm::fp8_b128_gemv_u4_impl<4u, 4u>(x, w, s, y, p, tgid, sg, lane);
}

kernel void laminar_gemm_fp8_b128_fast_2r_u4_256(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    laminar_dm::fp8_b128_gemv_u4_impl<2u, 8u, false>(x, w, s, y, p, tgid, sg, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_fp8_b128_fast_2r_u2(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    laminar_dm::fp8_b128_gemv_u4_impl<2u, 4u, true>(x, w, s, y, p, tgid, sg, lane);
}

kernel void laminar_gemm_fp8_b128_fast_2r_u2_256(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    laminar_dm::fp8_b128_gemv_u4_impl<2u, 8u, true>(x, w, s, y, p, tgid, sg, lane);
}

// --- Strided Batched BF16 BMM M=1 Vectorized 2r 128-bit ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_bmm_strided_bf16_fast_m1_2r_128b(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::BmmStridedParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n0 = tgid.x * 8u + sg * 2u;
    uint h = tgid.y;
    if (n0 >= p.n || h >= p.h) return;
    uint k8 = p.k >> 3u;
    uint r0 = n0;
    uint r1 = min(n0 + 1u, p.n - 1u);
    device const bfloat4* x4 = (device const bfloat4*)(x + ulong(h) * ulong(p.sx));
    device const bfloat4* w0 = (device const bfloat4*)(w + (ulong(h) * ulong(p.n) + ulong(r0)) * ulong(p.k));
    device const bfloat4* w1 = (device const bfloat4*)(w + (ulong(h) * ulong(p.n) + ulong(r1)) * ulong(p.k));
    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = lane; i < k8; i += 32u) {
        float4 xa = float4(x4[i * 2u]);
        float4 xb = float4(x4[i * 2u + 1u]);
        a0 += dot(xa, float4(w0[i * 2u])) + dot(xb, float4(w0[i * 2u + 1u]));
        a1 += dot(xa, float4(w1[i * 2u])) + dot(xb, float4(w1[i * 2u + 1u]));
    }
    a0 = simd_sum(a0);
    a1 = simd_sum(a1);
    if (lane == 0u) {
        ulong yb = ulong(h) * ulong(p.sy);
        y[yb + ulong(r0)] = bfloat(a0);
        if (n0 + 1u < p.n) y[yb + ulong(r1)] = bfloat(a1);
    }
}

// --- Strided Batched BF16 BMM M=2..8 Vectorized 2r ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_bmm_strided_bf16_fast_2r(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::BmmStridedParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n0 = tgid.x * 8u + sg * 2u;
    uint h = tgid.y;
    uint m0 = tgid.z * 8u;
    if (n0 >= p.n || h >= p.h || m0 >= p.m) return;
    uint bm = min(8u, p.m - m0);
    uint k4 = p.k >> 2u;
    uint r0 = n0;
    uint r1 = min(n0 + 1u, p.n - 1u);
    device const bfloat4* w0 = (device const bfloat4*)(w + (ulong(h) * ulong(p.n) + ulong(r0)) * ulong(p.k));
    device const bfloat4* w1 = (device const bfloat4*)(w + (ulong(h) * ulong(p.n) + ulong(r1)) * ulong(p.k));
    ulong x_row_s = ulong(p.h) * ulong(p.sx);
    ulong y_row_s = ulong(p.h) * ulong(p.sy);
    ulong xh = ulong(h) * ulong(p.sx);
    ulong yh = ulong(h) * ulong(p.sy);
    float a0[8] = {0,0,0,0,0,0,0,0};
    float a1[8] = {0,0,0,0,0,0,0,0};
    for (uint i = lane; i < k4; i += 32u) {
        float4 wv0 = float4(w0[i]);
        float4 wv1 = float4(w1[i]);
        for (uint t = 0u; t < bm; ++t) {
            float4 xv = float4(((device const bfloat4*)(x + ulong(m0 + t) * x_row_s + xh))[i]);
            a0[t] += dot(xv, wv0);
            a1[t] += dot(xv, wv1);
        }
    }
    for (uint t = 0u; t < bm; ++t) {
        float v0 = simd_sum(a0[t]);
        float v1 = simd_sum(a1[t]);
        if (lane == 0u) {
            ulong yb = ulong(m0 + t) * y_row_s + yh;
            y[yb + ulong(r0)] = bfloat(v0);
            if (n0 + 1u < p.n) y[yb + ulong(r1)] = bfloat(v1);
        }
    }
}

// --- INT4-G128 MoE M=1 128-bit uint4 + 16-lane sub-SG (hidden_dim % 32 == 0, 505+ GB/s SLC-cold) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_gu_fast_u4_16l(
    device const bfloat* x [[buffer(0)]],
    device const uint* gu_p [[buffer(1)]],
    device const bfloat* gu_s [[buffer(2)]],
    device const uint* topk_ids [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant laminar_dm::MoeInt4GuParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint slot = tgid.y;
    uint tok = tgid.z;
    uint sub = lane >> 4u;
    uint sl = lane & 15u;
    uint c = tgid.x * 8u + sg * 2u + sub;
    if (tok >= p.num_tokens || slot >= p.topk || c >= p.inter_dim) return;
    uint eid = topk_ids[ulong(tok) * ulong(p.topk) + ulong(slot)];
    ulong ob = (ulong(tok) * ulong(p.topk) + ulong(slot)) * ulong(p.inter_dim);
    if (eid >= p.num_experts) {
        if (sl == 0u) y[ob + ulong(c)] = bfloat(0.0f);
        return;
    }
    uint kw4 = p.hidden_dim >> 5u;
    uint kg = (p.hidden_dim + 127u) >> 7u;
    ulong kw = ulong(p.hidden_dim >> 3u);
    ulong two_i = ulong(p.inter_dim) * 2ul;
    ulong gr = ulong(eid) * two_i + ulong(c);
    ulong ur = gr + ulong(p.inter_dim);
    device const bfloat* gs = gu_s + gr * ulong(kg);
    device const bfloat* us = gu_s + ur * ulong(kg);
    device const bfloat4* x4 = (device const bfloat4*)(x + ulong(tok) * ulong(p.hidden_dim));
    float ga = 0.0f, ua = 0.0f;
    if ((ulong(gu_p) & 15ul) == 0ul) {
        device const uint4* gw = (device const uint4*)(gu_p + gr * kw);
        device const uint4* uw = (device const uint4*)(gu_p + ur * kw);
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            float4 f0 = float4(x4[wi * 8u + 0u]), f1 = float4(x4[wi * 8u + 1u]);
            float4 f2 = float4(x4[wi * 8u + 2u]), f3 = float4(x4[wi * 8u + 3u]);
            float4 f4 = float4(x4[wi * 8u + 4u]), f5 = float4(x4[wi * 8u + 5u]);
            float4 f6 = float4(x4[wi * 8u + 6u]), f7 = float4(x4[wi * 8u + 7u]);
            uint4 g4 = gw[wi];
            uint4 u4 = uw[wi];
            float gd = (laminar_dm::q4_sym_dot(g4.x, f0, f1) + laminar_dm::q4_sym_dot(g4.y, f2, f3))
                     + (laminar_dm::q4_sym_dot(g4.z, f4, f5) + laminar_dm::q4_sym_dot(g4.w, f6, f7));
            float ud = (laminar_dm::q4_sym_dot(u4.x, f0, f1) + laminar_dm::q4_sym_dot(u4.y, f2, f3))
                     + (laminar_dm::q4_sym_dot(u4.z, f4, f5) + laminar_dm::q4_sym_dot(u4.w, f6, f7));
            ga = fma(gd, float(gs[grp]), ga);
            ua = fma(ud, float(us[grp]), ua);
        }
    } else {
        device const uint2* gw = (device const uint2*)(gu_p + gr * kw);
        device const uint2* uw = (device const uint2*)(gu_p + ur * kw);
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            float4 f0 = float4(x4[wi * 8u + 0u]), f1 = float4(x4[wi * 8u + 1u]);
            float4 f2 = float4(x4[wi * 8u + 2u]), f3 = float4(x4[wi * 8u + 3u]);
            float4 f4 = float4(x4[wi * 8u + 4u]), f5 = float4(x4[wi * 8u + 5u]);
            float4 f6 = float4(x4[wi * 8u + 6u]), f7 = float4(x4[wi * 8u + 7u]);
            uint2 g2a = gw[wi * 2u], g2b = gw[wi * 2u + 1u];
            uint2 u2a = uw[wi * 2u], u2b = uw[wi * 2u + 1u];
            float gd = (laminar_dm::q4_sym_dot(g2a.x, f0, f1) + laminar_dm::q4_sym_dot(g2a.y, f2, f3))
                     + (laminar_dm::q4_sym_dot(g2b.x, f4, f5) + laminar_dm::q4_sym_dot(g2b.y, f6, f7));
            float ud = (laminar_dm::q4_sym_dot(u2a.x, f0, f1) + laminar_dm::q4_sym_dot(u2a.y, f2, f3))
                     + (laminar_dm::q4_sym_dot(u2b.x, f4, f5) + laminar_dm::q4_sym_dot(u2b.y, f6, f7));
            ga = fma(gd, float(gs[grp]), ga);
            ua = fma(ud, float(us[grp]), ua);
        }
    }
    ga += simd_shuffle_xor(ga, 8); ua += simd_shuffle_xor(ua, 8);
    ga += simd_shuffle_xor(ga, 4); ua += simd_shuffle_xor(ua, 4);
    ga += simd_shuffle_xor(ga, 2); ua += simd_shuffle_xor(ua, 2);
    ga += simd_shuffle_xor(ga, 1); ua += simd_shuffle_xor(ua, 1);
    if (sl == 0u) {
        y[ob + ulong(c)] = bfloat(laminar_dm::swiglu_act(ga, ua, p.swiglu_limit));
    }
}

// --- INT4-G128 MoE M=1 Vectorized 2r uint2 ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_gu_fast_2r_u2(
    device const bfloat* x [[buffer(0)]],
    device const uint* gu_p [[buffer(1)]],
    device const bfloat* gu_s [[buffer(2)]],
    device const uint* topk_ids [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant laminar_dm::MoeInt4GuParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint slot = tgid.y;
    uint tok = tgid.z;
    uint c0 = tgid.x * 8u + sg * 2u;
    if (tok >= p.num_tokens || slot >= p.topk || c0 >= p.inter_dim) return;
    bool ok1 = (c0 + 1u) < p.inter_dim;
    uint c1 = ok1 ? (c0 + 1u) : c0;
    uint eid = topk_ids[ulong(tok) * ulong(p.topk) + ulong(slot)];
    ulong ob = (ulong(tok) * ulong(p.topk) + ulong(slot)) * ulong(p.inter_dim);
    if (eid >= p.num_experts) {
        if (lane == 0u) {
            y[ob + ulong(c0)] = bfloat(0.0f);
            if (ok1) y[ob + ulong(c1)] = bfloat(0.0f);
        }
        return;
    }
    uint kw2 = p.hidden_dim >> 4u;
    uint kg = (p.hidden_dim + 127u) >> 7u;
    ulong two_i = ulong(p.inter_dim) * 2ul;
    ulong gr0 = ulong(eid) * two_i + ulong(c0);
    ulong gr1 = ulong(eid) * two_i + ulong(c1);
    ulong ur0 = gr0 + ulong(p.inter_dim);
    ulong ur1 = gr1 + ulong(p.inter_dim);
    ulong kw = ulong(p.hidden_dim >> 3u);
    device const uint2* gw0 = (device const uint2*)(gu_p + gr0 * kw);
    device const uint2* gw1 = (device const uint2*)(gu_p + gr1 * kw);
    device const uint2* uw0 = (device const uint2*)(gu_p + ur0 * kw);
    device const uint2* uw1 = (device const uint2*)(gu_p + ur1 * kw);
    device const bfloat* gs0 = gu_s + gr0 * ulong(kg);
    device const bfloat* gs1 = gu_s + gr1 * ulong(kg);
    device const bfloat* us0 = gu_s + ur0 * ulong(kg);
    device const bfloat* us1 = gu_s + ur1 * ulong(kg);
    device const bfloat4* x4 = (device const bfloat4*)(x + ulong(tok) * ulong(p.hidden_dim));
    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
    for (uint wi = lane; wi < kw2; wi += 32u) {
        uint grp = wi >> 3u;
        float4 x0 = float4(x4[wi * 4u + 0u]);
        float4 x1 = float4(x4[wi * 4u + 1u]);
        float4 x2 = float4(x4[wi * 4u + 2u]);
        float4 x3 = float4(x4[wi * 4u + 3u]);
        uint2 g2 = gw0[wi];
        uint2 u2 = uw0[wi];
        ga0 = fma(laminar_dm::q4_sym_dot(g2.x, x0, x1) + laminar_dm::q4_sym_dot(g2.y, x2, x3), float(gs0[grp]), ga0);
        ua0 = fma(laminar_dm::q4_sym_dot(u2.x, x0, x1) + laminar_dm::q4_sym_dot(u2.y, x2, x3), float(us0[grp]), ua0);
        uint2 g2b = gw1[wi];
        uint2 u2b = uw1[wi];
        ga1 = fma(laminar_dm::q4_sym_dot(g2b.x, x0, x1) + laminar_dm::q4_sym_dot(g2b.y, x2, x3), float(gs1[grp]), ga1);
        ua1 = fma(laminar_dm::q4_sym_dot(u2b.x, x0, x1) + laminar_dm::q4_sym_dot(u2b.y, x2, x3), float(us1[grp]), ua1);
    }
    ga0 = simd_sum(ga0); ua0 = simd_sum(ua0);
    ga1 = simd_sum(ga1); ua1 = simd_sum(ua1);
    if (lane == 0u) {
        y[ob + ulong(c0)] = bfloat(laminar_dm::swiglu_act(ga0, ua0, p.swiglu_limit));
        if (ok1) y[ob + ulong(c1)] = bfloat(laminar_dm::swiglu_act(ga1, ua1, p.swiglu_limit));
    }
}

// --- INT4-G128 MoE M=1 Per-Expert Down-Proj (uint4 16-lane x 2r -> tmp[tk, hd], 500 GB/s) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_dn_per_exp_u4_16l_2r(
    device const bfloat* h [[buffer(0)]],
    device const uint* dn_p [[buffer(1)]],
    device const bfloat* dn_s [[buffer(2)]],
    device const uint* topk_ids [[buffer(3)]],
    device bfloat* tmp [[buffer(4)]],
    constant laminar_dm::MoeInt4DnParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint slot = tgid.y;
    uint tok = tgid.z;
    uint sub = lane >> 4u;
    uint sl = lane & 15u;
    uint c0 = tgid.x * 16u + (sg * 2u + sub) * 2u;
    if (tok >= p.num_tokens || slot >= p.topk || c0 >= p.hidden_dim) return;
    bool ok1 = (c0 + 1u) < p.hidden_dim;
    uint c1 = ok1 ? (c0 + 1u) : c0;
    uint eid = topk_ids[ulong(tok) * ulong(p.topk) + ulong(slot)];
    ulong ob = (ulong(tok) * ulong(p.topk) + ulong(slot)) * ulong(p.hidden_dim);
    if (eid >= p.num_experts) {
        if (sl == 0u) {
            tmp[ob + ulong(c0)] = bfloat(0.0f);
            if (ok1) tmp[ob + ulong(c1)] = bfloat(0.0f);
        }
        return;
    }
    uint kw4 = p.inter_dim >> 5u;
    uint kg = (p.inter_dim + 127u) >> 7u;
    ulong kw = ulong(p.inter_dim >> 3u);
    ulong dr0 = ulong(eid) * ulong(p.hidden_dim) + ulong(c0);
    ulong dr1 = ulong(eid) * ulong(p.hidden_dim) + ulong(c1);
    device const bfloat* ds0 = dn_s + dr0 * ulong(kg);
    device const bfloat* ds1 = dn_s + dr1 * ulong(kg);
    device const bfloat4* h4 = (device const bfloat4*)(h + (ulong(tok) * ulong(p.topk) + ulong(slot)) * ulong(p.inter_dim));
    float a0 = 0.0f, a1 = 0.0f;
    if ((ulong(dn_p) & 15ul) == 0ul) {
        device const uint4* dw0 = (device const uint4*)(dn_p + dr0 * kw);
        device const uint4* dw1 = (device const uint4*)(dn_p + dr1 * kw);
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            float4 f0 = float4(h4[wi * 8u + 0u]), f1 = float4(h4[wi * 8u + 1u]);
            float4 f2 = float4(h4[wi * 8u + 2u]), f3 = float4(h4[wi * 8u + 3u]);
            float4 f4 = float4(h4[wi * 8u + 4u]), f5 = float4(h4[wi * 8u + 5u]);
            float4 f6 = float4(h4[wi * 8u + 6u]), f7 = float4(h4[wi * 8u + 7u]);
            uint4 d4a = dw0[wi];
            uint4 d4b = dw1[wi];
            float da = (laminar_dm::q4_sym_dot(d4a.x, f0, f1) + laminar_dm::q4_sym_dot(d4a.y, f2, f3))
                     + (laminar_dm::q4_sym_dot(d4a.z, f4, f5) + laminar_dm::q4_sym_dot(d4a.w, f6, f7));
            float db = (laminar_dm::q4_sym_dot(d4b.x, f0, f1) + laminar_dm::q4_sym_dot(d4b.y, f2, f3))
                     + (laminar_dm::q4_sym_dot(d4b.z, f4, f5) + laminar_dm::q4_sym_dot(d4b.w, f6, f7));
            a0 = fma(da, float(ds0[grp]), a0);
            a1 = fma(db, float(ds1[grp]), a1);
        }
    } else {
        device const uint2* dw0 = (device const uint2*)(dn_p + dr0 * kw);
        device const uint2* dw1 = (device const uint2*)(dn_p + dr1 * kw);
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            float4 f0 = float4(h4[wi * 8u + 0u]), f1 = float4(h4[wi * 8u + 1u]);
            float4 f2 = float4(h4[wi * 8u + 2u]), f3 = float4(h4[wi * 8u + 3u]);
            float4 f4 = float4(h4[wi * 8u + 4u]), f5 = float4(h4[wi * 8u + 5u]);
            float4 f6 = float4(h4[wi * 8u + 6u]), f7 = float4(h4[wi * 8u + 7u]);
            uint2 da0 = dw0[wi * 2u], da1 = dw0[wi * 2u + 1u];
            uint2 db0 = dw1[wi * 2u], db1 = dw1[wi * 2u + 1u];
            float da = (laminar_dm::q4_sym_dot(da0.x, f0, f1) + laminar_dm::q4_sym_dot(da0.y, f2, f3))
                     + (laminar_dm::q4_sym_dot(da1.x, f4, f5) + laminar_dm::q4_sym_dot(da1.y, f6, f7));
            float db = (laminar_dm::q4_sym_dot(db0.x, f0, f1) + laminar_dm::q4_sym_dot(db0.y, f2, f3))
                     + (laminar_dm::q4_sym_dot(db1.x, f4, f5) + laminar_dm::q4_sym_dot(db1.y, f6, f7));
            a0 = fma(da, float(ds0[grp]), a0);
            a1 = fma(db, float(ds1[grp]), a1);
        }
    }
    a0 += simd_shuffle_xor(a0, 8); a1 += simd_shuffle_xor(a1, 8);
    a0 += simd_shuffle_xor(a0, 4); a1 += simd_shuffle_xor(a1, 4);
    a0 += simd_shuffle_xor(a0, 2); a1 += simd_shuffle_xor(a1, 2);
    a0 += simd_shuffle_xor(a0, 1); a1 += simd_shuffle_xor(a1, 1);
    if (sl == 0u) {
        tmp[ob + ulong(c0)] = bfloat(a0);
        if (ok1) tmp[ob + ulong(c1)] = bfloat(a1);
    }
}

// --- Vectorized bfloat4 Weighted Combine for Per-Expert MoE Down-Proj (hidden_dim % 4 == 0) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_weighted_combine_fast_bf4(
    device const bfloat* tmp [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const float* topk_w [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::MoeInt4DnParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c4 = gid.x;
    uint tok = gid.y;
    uint hd4 = p.hidden_dim >> 2u;
    if (tok >= p.num_tokens || c4 >= hd4) return;
    float4 acc = float4(0.0f);
    ulong tb = ulong(tok) * ulong(p.topk);
    for (uint s = 0u; s < p.topk; ++s) {
        uint eid = topk_ids[tb + ulong(s)];
        if (eid >= p.num_experts) continue;
        float wt = topk_w[tb + ulong(s)];
        device const bfloat4* t4 = (device const bfloat4*)(tmp + (tb + ulong(s)) * ulong(p.hidden_dim));
        acc = fma(float4(wt), float4(t4[c4]), acc);
    }
    device bfloat4* y4 = (device bfloat4*)(y + ulong(tok) * ulong(p.hidden_dim));
    y4[c4] = bfloat4(acc);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_dn_fast_2r_u2(
    device const bfloat* h [[buffer(0)]],
    device const uint* dn_p [[buffer(1)]],
    device const bfloat* dn_s [[buffer(2)]],
    device const uint* topk_ids [[buffer(3)]],
    device const float* topk_w [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant laminar_dm::MoeInt4DnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tok = tgid.y;
    uint c0 = tgid.x * 8u + sg * 2u;
    if (tok >= p.num_tokens || c0 >= p.hidden_dim) return;
    bool ok1 = (c0 + 1u) < p.hidden_dim;
    uint c1 = ok1 ? (c0 + 1u) : c0;
    uint kw2 = p.inter_dim >> 4u;
    ulong kw = ulong(p.inter_dim >> 3u);
    uint kg = (p.inter_dim + 127u) >> 7u;
    float tot0 = 0.0f, tot1 = 0.0f;
    for (uint s = 0u; s < p.topk; ++s) {
        uint eid = topk_ids[ulong(tok) * ulong(p.topk) + ulong(s)];
        if (eid >= p.num_experts) continue;
        float wt = topk_w[ulong(tok) * ulong(p.topk) + ulong(s)];
        ulong r0 = ulong(eid) * ulong(p.hidden_dim) + ulong(c0);
        ulong r1 = ulong(eid) * ulong(p.hidden_dim) + ulong(c1);
        device const uint2* dw0 = (device const uint2*)(dn_p + r0 * kw);
        device const uint2* dw1 = (device const uint2*)(dn_p + r1 * kw);
        device const bfloat* ds0 = dn_s + r0 * ulong(kg);
        device const bfloat* ds1 = dn_s + r1 * ulong(kg);
        device const bfloat4* h4 = (device const bfloat4*)(h + (ulong(tok) * ulong(p.topk) + ulong(s)) * ulong(p.inter_dim));
        float a0 = 0.0f, a1 = 0.0f;
        for (uint wi = lane; wi < kw2; wi += 32u) {
            uint grp = wi >> 3u;
            float4 h0 = float4(h4[wi * 4u + 0u]);
            float4 h1 = float4(h4[wi * 4u + 1u]);
            float4 h2 = float4(h4[wi * 4u + 2u]);
            float4 h3 = float4(h4[wi * 4u + 3u]);
            uint2 d2a = dw0[wi];
            uint2 d2b = dw1[wi];
            a0 = fma(laminar_dm::q4_sym_dot(d2a.x, h0, h1) + laminar_dm::q4_sym_dot(d2a.y, h2, h3), float(ds0[grp]), a0);
            a1 = fma(laminar_dm::q4_sym_dot(d2b.x, h0, h1) + laminar_dm::q4_sym_dot(d2b.y, h2, h3), float(ds1[grp]), a1);
        }
        tot0 = fma(wt, a0, tot0);
        tot1 = fma(wt, a1, tot1);
    }
    tot0 = simd_sum(tot0);
    tot1 = simd_sum(tot1);
    if (lane == 0u) {
        ulong ob = ulong(tok) * ulong(p.hidden_dim);
        y[ob + ulong(c0)] = bfloat(tot0);
        if (ok1) y[ob + ulong(c1)] = bfloat(tot1);
    }
}

// --- INT4-G128 MoE Vectorized CSR 2r x 8-token (M=2..512 GU & DN, halves TGs & activation reads) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_gu_csr_fast_u2(
    device const bfloat* x [[buffer(0)]],
    device const uint* gu_p [[buffer(1)]],
    device const bfloat* gu_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_dm::MoeInt4GuParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint u = tgid.y;
    if (u >= num_u[0]) return;
    uint lo = offs[u], hi = offs[u + 1u];
    uint c0 = tgid.x * 8u + sg * 2u;
    if (lo >= hi || c0 >= p.inter_dim) return;
    uint eid = uniq[u];
    if (eid >= p.num_experts) return;
    bool ok1 = (c0 + 1u) < p.inter_dim;
    uint c1 = ok1 ? (c0 + 1u) : c0;
    uint kw2 = p.hidden_dim >> 4u;
    ulong kw = ulong(p.hidden_dim >> 3u);
    uint kg = (p.hidden_dim + 127u) >> 7u;
    ulong two_i = ulong(p.inter_dim) * 2ul;
    ulong gr0 = ulong(eid) * two_i + ulong(c0);
    ulong gr1 = ulong(eid) * two_i + ulong(c1);
    ulong ur0 = gr0 + ulong(p.inter_dim);
    ulong ur1 = gr1 + ulong(p.inter_dim);
    device const uint2* gw0 = (device const uint2*)(gu_p + gr0 * kw);
    device const uint2* gw1 = (device const uint2*)(gu_p + gr1 * kw);
    device const uint2* uw0 = (device const uint2*)(gu_p + ur0 * kw);
    device const uint2* uw1 = (device const uint2*)(gu_p + ur1 * kw);
    device const bfloat* gs0 = gu_s + gr0 * ulong(kg);
    device const bfloat* gs1 = gu_s + gr1 * ulong(kg);
    device const bfloat* us0 = gu_s + ur0 * ulong(kg);
    device const bfloat* us1 = gu_s + ur1 * ulong(kg);
    for (uint ti = lo; ti < hi; ti += 8u) {
        uint cnt = min(8u, hi - ti);
        uint s_arr[8];
        ulong x_off[8];
        float ga0[8], ua0[8], ga1[8], ua1[8];
        for (uint k = 0u; k < cnt; ++k) {
            uint s = srt[ti + k];
            s_arr[k] = s;
            x_off[k] = ulong(s / p.topk) * ulong(p.hidden_dim);
            ga0[k] = 0.0f;
            ua0[k] = 0.0f;
            ga1[k] = 0.0f;
            ua1[k] = 0.0f;
        }
        for (uint wi = lane; wi < kw2; wi += 32u) {
            uint grp = wi >> 3u;
            uint2 g2a = gw0[wi];
            uint2 u2a = uw0[wi];
            uint2 g2b = gw1[wi];
            uint2 u2b = uw1[wi];
            float gsca = float(gs0[grp]);
            float usca = float(us0[grp]);
            float gscb = float(gs1[grp]);
            float uscb = float(us1[grp]);
            for (uint k = 0u; k < cnt; ++k) {
                device const bfloat4* x4 = (device const bfloat4*)(x + x_off[k]);
                float4 a0 = float4(x4[wi * 4u + 0u]), a1 = float4(x4[wi * 4u + 1u]);
                float4 a2 = float4(x4[wi * 4u + 2u]), a3 = float4(x4[wi * 4u + 3u]);
                ga0[k] = fma(laminar_dm::q4_sym_dot(g2a.x, a0, a1) + laminar_dm::q4_sym_dot(g2a.y, a2, a3), gsca, ga0[k]);
                ua0[k] = fma(laminar_dm::q4_sym_dot(u2a.x, a0, a1) + laminar_dm::q4_sym_dot(u2a.y, a2, a3), usca, ua0[k]);
                ga1[k] = fma(laminar_dm::q4_sym_dot(g2b.x, a0, a1) + laminar_dm::q4_sym_dot(g2b.y, a2, a3), gscb, ga1[k]);
                ua1[k] = fma(laminar_dm::q4_sym_dot(u2b.x, a0, a1) + laminar_dm::q4_sym_dot(u2b.y, a2, a3), uscb, ua1[k]);
            }
        }
        for (uint k = 0u; k < cnt; ++k) {
            float gv0 = simd_sum(ga0[k]);
            float uv0 = simd_sum(ua0[k]);
            float gv1 = simd_sum(ga1[k]);
            float uv1 = simd_sum(ua1[k]);
            if (lane == 0u) {
                ulong ob = ulong(s_arr[k]) * ulong(p.inter_dim);
                y[ob + ulong(c0)] = bfloat(laminar_dm::swiglu_act(gv0, uv0, p.swiglu_limit));
                if (ok1) y[ob + ulong(c1)] = bfloat(laminar_dm::swiglu_act(gv1, uv1, p.swiglu_limit));
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_dn_csr_fast_u2(
    device const bfloat* h [[buffer(0)]],
    device const uint* dn_p [[buffer(1)]],
    device const bfloat* dn_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_dm::MoeInt4DnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint u = tgid.y;
    if (u >= num_u[0]) return;
    uint lo = offs[u], hi = offs[u + 1u];
    uint c0 = tgid.x * 8u + sg * 2u;
    if (lo >= hi || c0 >= p.hidden_dim) return;
    uint eid = uniq[u];
    if (eid >= p.num_experts) return;
    bool ok1 = (c0 + 1u) < p.hidden_dim;
    uint c1 = ok1 ? (c0 + 1u) : c0;
    uint kw2 = p.inter_dim >> 4u;
    ulong kw = ulong(p.inter_dim >> 3u);
    uint kg = (p.inter_dim + 127u) >> 7u;
    ulong dr0 = ulong(eid) * ulong(p.hidden_dim) + ulong(c0);
    ulong dr1 = ulong(eid) * ulong(p.hidden_dim) + ulong(c1);
    device const uint2* dw0 = (device const uint2*)(dn_p + dr0 * kw);
    device const uint2* dw1 = (device const uint2*)(dn_p + dr1 * kw);
    device const bfloat* ds0 = dn_s + dr0 * ulong(kg);
    device const bfloat* ds1 = dn_s + dr1 * ulong(kg);
    for (uint ti = lo; ti < hi; ti += 8u) {
        uint cnt = min(8u, hi - ti);
        uint s_arr[8];
        float a0[8], a1[8];
        for (uint k = 0u; k < cnt; ++k) {
            s_arr[k] = srt[ti + k];
            a0[k] = 0.0f;
            a1[k] = 0.0f;
        }
        for (uint wi = lane; wi < kw2; wi += 32u) {
            uint grp = wi >> 3u;
            uint2 d2a = dw0[wi];
            uint2 d2b = dw1[wi];
            float dsca = float(ds0[grp]);
            float dscb = float(ds1[grp]);
            for (uint k = 0u; k < cnt; ++k) {
                device const bfloat4* h4 = (device const bfloat4*)(h + ulong(s_arr[k]) * ulong(p.inter_dim));
                float4 x0 = float4(h4[wi * 4u + 0u]), x1 = float4(h4[wi * 4u + 1u]);
                float4 x2 = float4(h4[wi * 4u + 2u]), x3 = float4(h4[wi * 4u + 3u]);
                a0[k] = fma(laminar_dm::q4_sym_dot(d2a.x, x0, x1) + laminar_dm::q4_sym_dot(d2a.y, x2, x3), dsca, a0[k]);
                a1[k] = fma(laminar_dm::q4_sym_dot(d2b.x, x0, x1) + laminar_dm::q4_sym_dot(d2b.y, x2, x3), dscb, a1[k]);
            }
        }
        for (uint k = 0u; k < cnt; ++k) {
            float v0 = simd_sum(a0[k]);
            float v1 = simd_sum(a1[k]);
            if (lane == 0u) {
                ulong ob = ulong(s_arr[k]) * ulong(p.hidden_dim);
                y[ob + ulong(c0)] = bfloat(v0);
                if (ok1) y[ob + ulong(c1)] = bfloat(v1);
            }
        }
    }
}

// --- INT4-G128 MoE CSR 16-lane sub-SG + 128-bit uint4 (M=2..64 GU & DN, 540+ GB/s SLC-cold) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_gu_csr_fast_u4_16l(
    device const bfloat* x [[buffer(0)]],
    device const uint* gu_p [[buffer(1)]],
    device const bfloat* gu_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_dm::MoeInt4GuParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint u = tgid.y;
    if (u >= num_u[0]) return;
    uint lo = offs[u], hi = offs[u + 1u];
    uint sub = lane >> 4u, sl = lane & 15u;
    uint c = tgid.x * 8u + sg * 2u + sub;
    if (lo >= hi || c >= p.inter_dim) return;
    uint eid = uniq[u];
    if (eid >= p.num_experts) return;
    uint kw4 = p.hidden_dim >> 5u;
    ulong kw = ulong(p.hidden_dim >> 3u);
    uint kg = (p.hidden_dim + 127u) >> 7u;
    ulong two_i = ulong(p.inter_dim) * 2ul;
    ulong gr = ulong(eid) * two_i + ulong(c);
    ulong ur = gr + ulong(p.inter_dim);
    device const uint4* gw = (device const uint4*)(gu_p + gr * kw);
    device const uint4* uw = (device const uint4*)(gu_p + ur * kw);
    device const bfloat* gs = gu_s + gr * ulong(kg);
    device const bfloat* us = gu_s + ur * ulong(kg);
    if (hi - lo == 1u) {
        uint s = srt[lo];
        device const bfloat4* x4 = (device const bfloat4*)(x + ulong(s / p.topk) * ulong(p.hidden_dim));
        float ga = 0.0f, ua = 0.0f;
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            uint4 g4 = gw[wi], u4 = uw[wi];
            float4 f0 = float4(x4[wi * 8u + 0u]), f1 = float4(x4[wi * 8u + 1u]);
            float4 f2 = float4(x4[wi * 8u + 2u]), f3 = float4(x4[wi * 8u + 3u]);
            float4 f4 = float4(x4[wi * 8u + 4u]), f5 = float4(x4[wi * 8u + 5u]);
            float4 f6 = float4(x4[wi * 8u + 6u]), f7 = float4(x4[wi * 8u + 7u]);
            float gd = (laminar_dm::q4_sym_dot(g4.x, f0, f1) + laminar_dm::q4_sym_dot(g4.y, f2, f3))
                     + (laminar_dm::q4_sym_dot(g4.z, f4, f5) + laminar_dm::q4_sym_dot(g4.w, f6, f7));
            float ud = (laminar_dm::q4_sym_dot(u4.x, f0, f1) + laminar_dm::q4_sym_dot(u4.y, f2, f3))
                     + (laminar_dm::q4_sym_dot(u4.z, f4, f5) + laminar_dm::q4_sym_dot(u4.w, f6, f7));
            ga = fma(gd, float(gs[grp]), ga);
            ua = fma(ud, float(us[grp]), ua);
        }
        ga += simd_shuffle_xor(ga, 8); ua += simd_shuffle_xor(ua, 8);
        ga += simd_shuffle_xor(ga, 4); ua += simd_shuffle_xor(ua, 4);
        ga += simd_shuffle_xor(ga, 2); ua += simd_shuffle_xor(ua, 2);
        ga += simd_shuffle_xor(ga, 1); ua += simd_shuffle_xor(ua, 1);
        if (sl == 0u) y[ulong(s) * ulong(p.inter_dim) + ulong(c)] = bfloat(laminar_dm::swiglu_act(ga, ua, p.swiglu_limit));
        return;
    }
    if (hi - lo == 2u) {
        uint s0 = srt[lo], s1 = srt[lo + 1u];
        device const bfloat4* x4_0 = (device const bfloat4*)(x + ulong(s0 / p.topk) * ulong(p.hidden_dim));
        device const bfloat4* x4_1 = (device const bfloat4*)(x + ulong(s1 / p.topk) * ulong(p.hidden_dim));
        float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            uint4 g4 = gw[wi], u4 = uw[wi];
            float gsc = float(gs[grp]), usc = float(us[grp]);
            float4 f0 = float4(x4_0[wi * 8u + 0u]), f1 = float4(x4_0[wi * 8u + 1u]);
            float4 f2 = float4(x4_0[wi * 8u + 2u]), f3 = float4(x4_0[wi * 8u + 3u]);
            float4 f4 = float4(x4_0[wi * 8u + 4u]), f5 = float4(x4_0[wi * 8u + 5u]);
            float4 f6 = float4(x4_0[wi * 8u + 6u]), f7 = float4(x4_0[wi * 8u + 7u]);
            ga0 = fma((laminar_dm::q4_sym_dot(g4.x, f0, f1) + laminar_dm::q4_sym_dot(g4.y, f2, f3))
                    + (laminar_dm::q4_sym_dot(g4.z, f4, f5) + laminar_dm::q4_sym_dot(g4.w, f6, f7)), gsc, ga0);
            ua0 = fma((laminar_dm::q4_sym_dot(u4.x, f0, f1) + laminar_dm::q4_sym_dot(u4.y, f2, f3))
                    + (laminar_dm::q4_sym_dot(u4.z, f4, f5) + laminar_dm::q4_sym_dot(u4.w, f6, f7)), usc, ua0);
            f0 = float4(x4_1[wi * 8u + 0u]); f1 = float4(x4_1[wi * 8u + 1u]);
            f2 = float4(x4_1[wi * 8u + 2u]); f3 = float4(x4_1[wi * 8u + 3u]);
            f4 = float4(x4_1[wi * 8u + 4u]); f5 = float4(x4_1[wi * 8u + 5u]);
            f6 = float4(x4_1[wi * 8u + 6u]); f7 = float4(x4_1[wi * 8u + 7u]);
            ga1 = fma((laminar_dm::q4_sym_dot(g4.x, f0, f1) + laminar_dm::q4_sym_dot(g4.y, f2, f3))
                    + (laminar_dm::q4_sym_dot(g4.z, f4, f5) + laminar_dm::q4_sym_dot(g4.w, f6, f7)), gsc, ga1);
            ua1 = fma((laminar_dm::q4_sym_dot(u4.x, f0, f1) + laminar_dm::q4_sym_dot(u4.y, f2, f3))
                    + (laminar_dm::q4_sym_dot(u4.z, f4, f5) + laminar_dm::q4_sym_dot(u4.w, f6, f7)), usc, ua1);
        }
        ga0 += simd_shuffle_xor(ga0, 8); ua0 += simd_shuffle_xor(ua0, 8);
        ga0 += simd_shuffle_xor(ga0, 4); ua0 += simd_shuffle_xor(ua0, 4);
        ga0 += simd_shuffle_xor(ga0, 2); ua0 += simd_shuffle_xor(ua0, 2);
        ga0 += simd_shuffle_xor(ga0, 1); ua0 += simd_shuffle_xor(ua0, 1);
        ga1 += simd_shuffle_xor(ga1, 8); ua1 += simd_shuffle_xor(ua1, 8);
        ga1 += simd_shuffle_xor(ga1, 4); ua1 += simd_shuffle_xor(ua1, 4);
        ga1 += simd_shuffle_xor(ga1, 2); ua1 += simd_shuffle_xor(ua1, 2);
        ga1 += simd_shuffle_xor(ga1, 1); ua1 += simd_shuffle_xor(ua1, 1);
        if (sl == 0u) {
            y[ulong(s0) * ulong(p.inter_dim) + ulong(c)] = bfloat(laminar_dm::swiglu_act(ga0, ua0, p.swiglu_limit));
            y[ulong(s1) * ulong(p.inter_dim) + ulong(c)] = bfloat(laminar_dm::swiglu_act(ga1, ua1, p.swiglu_limit));
        }
        return;
    }
    for (uint ti = lo; ti < hi; ti += 4u) {
        uint cnt = min(4u, hi - ti);
        uint s_arr[4];
        ulong x_off[4];
        float ga[4] = {0, 0, 0, 0}, ua[4] = {0, 0, 0, 0};
        for (uint k = 0u; k < cnt; ++k) {
            uint s = srt[ti + k];
            s_arr[k] = s;
            x_off[k] = ulong(s / p.topk) * ulong(p.hidden_dim);
        }
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            uint4 g4 = gw[wi], u4 = uw[wi];
            float gsc = float(gs[grp]), usc = float(us[grp]);
            for (uint k = 0u; k < cnt; ++k) {
                device const bfloat4* x4 = (device const bfloat4*)(x + x_off[k]);
                float4 f0 = float4(x4[wi * 8u + 0u]), f1 = float4(x4[wi * 8u + 1u]);
                float4 f2 = float4(x4[wi * 8u + 2u]), f3 = float4(x4[wi * 8u + 3u]);
                float4 f4 = float4(x4[wi * 8u + 4u]), f5 = float4(x4[wi * 8u + 5u]);
                float4 f6 = float4(x4[wi * 8u + 6u]), f7 = float4(x4[wi * 8u + 7u]);
                float gd = (laminar_dm::q4_sym_dot(g4.x, f0, f1) + laminar_dm::q4_sym_dot(g4.y, f2, f3))
                         + (laminar_dm::q4_sym_dot(g4.z, f4, f5) + laminar_dm::q4_sym_dot(g4.w, f6, f7));
                float ud = (laminar_dm::q4_sym_dot(u4.x, f0, f1) + laminar_dm::q4_sym_dot(u4.y, f2, f3))
                         + (laminar_dm::q4_sym_dot(u4.z, f4, f5) + laminar_dm::q4_sym_dot(u4.w, f6, f7));
                ga[k] = fma(gd, gsc, ga[k]);
                ua[k] = fma(ud, usc, ua[k]);
            }
        }
        for (uint k = 0u; k < cnt; ++k) {
            float g = ga[k], uv = ua[k];
            g += simd_shuffle_xor(g, 8); uv += simd_shuffle_xor(uv, 8);
            g += simd_shuffle_xor(g, 4); uv += simd_shuffle_xor(uv, 4);
            g += simd_shuffle_xor(g, 2); uv += simd_shuffle_xor(uv, 2);
            g += simd_shuffle_xor(g, 1); uv += simd_shuffle_xor(uv, 1);
            if (sl == 0u) y[ulong(s_arr[k]) * ulong(p.inter_dim) + ulong(c)] = bfloat(laminar_dm::swiglu_act(g, uv, p.swiglu_limit));
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_dn_csr_fast_u4_16l(
    device const bfloat* h [[buffer(0)]],
    device const uint* dn_p [[buffer(1)]],
    device const bfloat* dn_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_dm::MoeInt4DnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint u = tgid.y;
    if (u >= num_u[0]) return;
    uint lo = offs[u], hi = offs[u + 1u];
    uint sub = lane >> 4u, sl = lane & 15u;
    uint c0 = tgid.x * 16u + sg * 4u + sub * 2u;
    if (lo >= hi || c0 >= p.hidden_dim) return;
    uint eid = uniq[u];
    if (eid >= p.num_experts) return;
    bool ok1 = (c0 + 1u) < p.hidden_dim;
    uint c1 = ok1 ? (c0 + 1u) : c0;
    uint kw4 = p.inter_dim >> 5u;
    ulong kw = ulong(p.inter_dim >> 3u);
    uint kg = (p.inter_dim + 127u) >> 7u;
    ulong dr0 = ulong(eid) * ulong(p.hidden_dim) + ulong(c0);
    ulong dr1 = ulong(eid) * ulong(p.hidden_dim) + ulong(c1);
    device const uint4* dw0 = (device const uint4*)(dn_p + dr0 * kw);
    device const uint4* dw1 = (device const uint4*)(dn_p + dr1 * kw);
    device const bfloat* ds0 = dn_s + dr0 * ulong(kg);
    device const bfloat* ds1 = dn_s + dr1 * ulong(kg);
    if (hi - lo == 1u) {
        uint s = srt[lo];
        device const bfloat4* h4 = (device const bfloat4*)(h + ulong(s) * ulong(p.inter_dim));
        float a0 = 0.0f, a1 = 0.0f;
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            uint4 d0 = dw0[wi], d1 = dw1[wi];
            float4 f0 = float4(h4[wi * 8u + 0u]), f1 = float4(h4[wi * 8u + 1u]);
            float4 f2 = float4(h4[wi * 8u + 2u]), f3 = float4(h4[wi * 8u + 3u]);
            float4 f4 = float4(h4[wi * 8u + 4u]), f5 = float4(h4[wi * 8u + 5u]);
            float4 f6 = float4(h4[wi * 8u + 6u]), f7 = float4(h4[wi * 8u + 7u]);
            a0 = fma((laminar_dm::q4_sym_dot(d0.x, f0, f1) + laminar_dm::q4_sym_dot(d0.y, f2, f3))
                   + (laminar_dm::q4_sym_dot(d0.z, f4, f5) + laminar_dm::q4_sym_dot(d0.w, f6, f7)), float(ds0[grp]), a0);
            a1 = fma((laminar_dm::q4_sym_dot(d1.x, f0, f1) + laminar_dm::q4_sym_dot(d1.y, f2, f3))
                   + (laminar_dm::q4_sym_dot(d1.z, f4, f5) + laminar_dm::q4_sym_dot(d1.w, f6, f7)), float(ds1[grp]), a1);
        }
        a0 += simd_shuffle_xor(a0, 8); a1 += simd_shuffle_xor(a1, 8);
        a0 += simd_shuffle_xor(a0, 4); a1 += simd_shuffle_xor(a1, 4);
        a0 += simd_shuffle_xor(a0, 2); a1 += simd_shuffle_xor(a1, 2);
        a0 += simd_shuffle_xor(a0, 1); a1 += simd_shuffle_xor(a1, 1);
        if (sl == 0u) {
            ulong ob = ulong(s) * ulong(p.hidden_dim);
            y[ob + ulong(c0)] = bfloat(a0);
            if (ok1) y[ob + ulong(c1)] = bfloat(a1);
        }
        return;
    }
    for (uint ti = lo; ti < hi; ti += 4u) {
        uint cnt = min(4u, hi - ti);
        uint s_arr[4];
        float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};
        for (uint k = 0u; k < cnt; ++k) s_arr[k] = srt[ti + k];
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            uint4 d0 = dw0[wi], d1 = dw1[wi];
            float sc0 = float(ds0[grp]), sc1 = float(ds1[grp]);
            for (uint k = 0u; k < cnt; ++k) {
                device const bfloat4* h4 = (device const bfloat4*)(h + ulong(s_arr[k]) * ulong(p.inter_dim));
                float4 f0 = float4(h4[wi * 8u + 0u]), f1 = float4(h4[wi * 8u + 1u]);
                float4 f2 = float4(h4[wi * 8u + 2u]), f3 = float4(h4[wi * 8u + 3u]);
                float4 f4 = float4(h4[wi * 8u + 4u]), f5 = float4(h4[wi * 8u + 5u]);
                float4 f6 = float4(h4[wi * 8u + 6u]), f7 = float4(h4[wi * 8u + 7u]);
                a0[k] = fma((laminar_dm::q4_sym_dot(d0.x, f0, f1) + laminar_dm::q4_sym_dot(d0.y, f2, f3))
                          + (laminar_dm::q4_sym_dot(d0.z, f4, f5) + laminar_dm::q4_sym_dot(d0.w, f6, f7)), sc0, a0[k]);
                a1[k] = fma((laminar_dm::q4_sym_dot(d1.x, f0, f1) + laminar_dm::q4_sym_dot(d1.y, f2, f3))
                          + (laminar_dm::q4_sym_dot(d1.z, f4, f5) + laminar_dm::q4_sym_dot(d1.w, f6, f7)), sc1, a1[k]);
            }
        }
        for (uint k = 0u; k < cnt; ++k) {
            float v0 = a0[k], v1 = a1[k];
            v0 += simd_shuffle_xor(v0, 8); v1 += simd_shuffle_xor(v1, 8);
            v0 += simd_shuffle_xor(v0, 4); v1 += simd_shuffle_xor(v1, 4);
            v0 += simd_shuffle_xor(v0, 2); v1 += simd_shuffle_xor(v1, 2);
            v0 += simd_shuffle_xor(v0, 1); v1 += simd_shuffle_xor(v1, 1);
            if (sl == 0u) {
                ulong ob = ulong(s_arr[k]) * ulong(p.hidden_dim);
                y[ob + ulong(c0)] = bfloat(v0);
                if (ok1) y[ob + ulong(c1)] = bfloat(v1);
            }
        }
    }
}

// --- Dense INT4-G128 M=1 128-bit uint4 + 16-lane sub-SG (k % 32 == 0, 16B aligned w, 540+ GB/s) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_int4_g128_fast_u4_16l(
    device const bfloat* x [[buffer(0)]],
    device const uint* w_packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint sub = lane >> 4u;
    uint sl = lane & 15u;
    uint row = tgid * 8u + sg * 2u + sub;
    if (row >= p.n) return;
    uint kw4 = p.k >> 5u;
    ulong kw = ulong(p.k >> 3u);
    uint kg = (p.k + 127u) >> 7u;
    device const uint4* wp = (device const uint4*)(w_packed + ulong(row) * kw);
    device const bfloat* sp = scales + ulong(row) * ulong(kg);
    device const bfloat4* x4 = (device const bfloat4*)x;
    float acc = 0.0f;
    for (uint wi = sl; wi < kw4; wi += 16u) {
        uint grp = wi >> 2u;
        uint4 w4 = wp[wi];
        float4 f0 = float4(x4[wi * 8u + 0u]), f1 = float4(x4[wi * 8u + 1u]);
        float4 f2 = float4(x4[wi * 8u + 2u]), f3 = float4(x4[wi * 8u + 3u]);
        float4 f4 = float4(x4[wi * 8u + 4u]), f5 = float4(x4[wi * 8u + 5u]);
        float4 f6 = float4(x4[wi * 8u + 6u]), f7 = float4(x4[wi * 8u + 7u]);
        float d = (laminar_dm::q4_sym_dot(w4.x, f0, f1) + laminar_dm::q4_sym_dot(w4.y, f2, f3))
                + (laminar_dm::q4_sym_dot(w4.z, f4, f5) + laminar_dm::q4_sym_dot(w4.w, f6, f7));
        acc = fma(d, float(sp[grp]), acc);
    }
    acc += simd_shuffle_xor(acc, 8);
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (sl == 0u) y[row] = bfloat(acc);
}

// --- Dense INT4-G128 M=1 4-lane sub-SG (32 rows/TG, 100% active lanes for K=128..256 -> 553 GB/s) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_int4_g128_fast_u4_4l(
    device const bfloat* x [[buffer(0)]],
    device const uint* w_packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint sub = tid >> 2u;
    uint sl = tid & 3u;
    uint row = tgid * 32u + sub;
    if (row >= p.n) return;
    uint kw4 = p.k >> 5u;
    ulong kw = ulong(p.k >> 3u);
    uint kg = (p.k + 127u) >> 7u;
    device const uint4* wp = (device const uint4*)(w_packed + ulong(row) * kw);
    device const bfloat* sp = scales + ulong(row) * ulong(kg);
    device const bfloat4* x4 = (device const bfloat4*)x;
    float acc = 0.0f;
    for (uint wi = sl; wi < kw4; wi += 4u) {
        uint grp = wi >> 2u;
        uint4 w4 = wp[wi];
        float4 f0 = float4(x4[wi * 8u + 0u]), f1 = float4(x4[wi * 8u + 1u]);
        float4 f2 = float4(x4[wi * 8u + 2u]), f3 = float4(x4[wi * 8u + 3u]);
        float4 f4 = float4(x4[wi * 8u + 4u]), f5 = float4(x4[wi * 8u + 5u]);
        float4 f6 = float4(x4[wi * 8u + 6u]), f7 = float4(x4[wi * 8u + 7u]);
        float d = (laminar_dm::q4_sym_dot(w4.x, f0, f1) + laminar_dm::q4_sym_dot(w4.y, f2, f3))
                + (laminar_dm::q4_sym_dot(w4.z, f4, f5) + laminar_dm::q4_sym_dot(w4.w, f6, f7));
        acc = fma(d, float(sp[grp]), acc);
    }
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (sl == 0u) y[row] = bfloat(acc);
}

// --- Dense INT4-G128 M=1 Cooperative 128-thread/row (small-N, large-K e.g. lc.down_proj 128x3072) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_int4_g128_fast_u4_coop(
    device const bfloat* x [[buffer(0)]],
    device const uint* w_packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid;
    if (row >= p.n) return;
    uint kw4 = p.k >> 5u;
    ulong kw = ulong(p.k >> 3u);
    uint kg = (p.k + 127u) >> 7u;
    device const uint4* wp = (device const uint4*)(w_packed + ulong(row) * kw);
    device const bfloat* sp = scales + ulong(row) * ulong(kg);
    device const bfloat4* x4 = (device const bfloat4*)x;
    float acc = 0.0f;
    for (uint wi = tid; wi < kw4; wi += 128u) {
        uint grp = wi >> 2u;
        uint4 w4 = wp[wi];
        float4 f0 = float4(x4[wi * 8u + 0u]), f1 = float4(x4[wi * 8u + 1u]);
        float4 f2 = float4(x4[wi * 8u + 2u]), f3 = float4(x4[wi * 8u + 3u]);
        float4 f4 = float4(x4[wi * 8u + 4u]), f5 = float4(x4[wi * 8u + 5u]);
        float4 f6 = float4(x4[wi * 8u + 6u]), f7 = float4(x4[wi * 8u + 7u]);
        float d = (laminar_dm::q4_sym_dot(w4.x, f0, f1) + laminar_dm::q4_sym_dot(w4.y, f2, f3))
                + (laminar_dm::q4_sym_dot(w4.z, f4, f5) + laminar_dm::q4_sym_dot(w4.w, f6, f7));
        acc = fma(d, float(sp[grp]), acc);
    }
    acc = simd_sum(acc);
    threadgroup float s_sg[4];
    if (lane == 0u) s_sg[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) y[row] = bfloat(s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3]);
}

// --- Dense INT4-G128 M=2..8 128-bit uint4 + 16-lane sub-SG (k % 32 == 0, 16B aligned w) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_int4_g128_fast_u4_m8(
    device const bfloat* x [[buffer(0)]],
    device const uint* w_packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint sub = lane >> 4u;
    uint sl = lane & 15u;
    uint row = tgid * 8u + sg * 2u + sub;
    if (row >= p.n) return;
    uint bm = min(8u, p.m);
    uint kw4 = p.k >> 5u;
    ulong kw = ulong(p.k >> 3u);
    uint kg = (p.k + 127u) >> 7u;
    device const uint4* wp = (device const uint4*)(w_packed + ulong(row) * kw);
    device const bfloat* sp = scales + ulong(row) * ulong(kg);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint wi = sl; wi < kw4; wi += 16u) {
        uint grp = wi >> 2u;
        uint4 w4 = wp[wi];
        float sc = float(sp[grp]);
        for (uint t = 0u; t < bm; ++t) {
            device const bfloat4* x4 = (device const bfloat4*)(x + ulong(t) * ulong(p.k));
            float4 f0 = float4(x4[wi * 8u + 0u]), f1 = float4(x4[wi * 8u + 1u]);
            float4 f2 = float4(x4[wi * 8u + 2u]), f3 = float4(x4[wi * 8u + 3u]);
            float4 f4 = float4(x4[wi * 8u + 4u]), f5 = float4(x4[wi * 8u + 5u]);
            float4 f6 = float4(x4[wi * 8u + 6u]), f7 = float4(x4[wi * 8u + 7u]);
            float d = (laminar_dm::q4_sym_dot(w4.x, f0, f1) + laminar_dm::q4_sym_dot(w4.y, f2, f3))
                    + (laminar_dm::q4_sym_dot(w4.z, f4, f5) + laminar_dm::q4_sym_dot(w4.w, f6, f7));
            acc[t] = fma(d, sc, acc[t]);
        }
    }
    for (uint t = 0u; t < bm; ++t) {
        float v = acc[t];
        v += simd_shuffle_xor(v, 8);
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        if (sl == 0u) y[ulong(t) * ulong(p.n) + ulong(row)] = bfloat(v);
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)

// --- Metal 4 Direct-Device BF16 matmul2d ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_bf16_m4_16x32x64(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    laminar_dm::bf16_m4_impl<16u, 32u, 64u>(x, w, y, p, tgid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_bf16_m4_64x32x64(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    laminar_dm::bf16_m4_impl<64u, 32u, 64u>(x, w, y, p, tgid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_bf16_m4_128x64x64(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    laminar_dm::bf16_m4_impl<128u, 64u, 64u>(x, w, y, p, tgid);
}

// --- Metal 4 Lossless FP8-B128 matmul2d ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_fp8_b128_m4_16x32x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_w[32 * 64];
    laminar_dm::fp8_b128_m4_impl<16u, 32u, 64u>(x, w, s, y, s_w, p, tgid, tid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_fp8_b128_m4_64x32x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_w[32 * 64];
    laminar_dm::fp8_b128_m4_impl<64u, 32u, 64u>(x, w, s, y, s_w, p, tgid, tid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_fp8_b128_m4_128x64x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_w[64 * 64];
    laminar_dm::fp8_b128_m4_impl<128u, 64u, 64u>(x, w, s, y, s_w, p, tgid, tid);
}

// --- Metal 4 Strided Batched BF16 BMM matmul2d ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_bmm_strided_bf16_m4_16x32x64(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::BmmStridedParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    laminar_dm::bmm_strided_m4_impl<16u, 32u, 64u>(x, w, y, p, tgid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_bmm_strided_bf16_m4_64x32x64(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::BmmStridedParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    laminar_dm::bmm_strided_m4_impl<64u, 32u, 64u>(x, w, y, p, tgid);
}

// --- Metal 4 CSR INT4-G128 MoE (BM=16 & BM=32 templated; zero s_g/s_u/s_c TGEMEM!) ---
template <uint BM>
static inline void moe_int4_gu_csr_m4_impl(
    device const bfloat* x,
    device const uint* gu_p,
    device const bfloat* gu_s,
    device const uint* uniq,
    device const uint* offs,
    device const uint* srt,
    device const uint* num_u,
    device bfloat* y,
    threadgroup bfloat* s_x,
    threadgroup bfloat* s_wg,
    threadgroup bfloat* s_wu,
    threadgroup uint* s_slot,
    laminar_dm::MoeInt4GuParams p,
    uint2 tgid,
    uint tid
) {
    uint u = tgid.y;
    if (u >= num_u[0]) return;
    uint lo = offs[u], hi = offs[u + 1u];
    uint cnt = hi - lo;
    uint n0 = tgid.x * 32u;
    if (cnt == 0u || n0 >= p.inter_dim) return;
    uint eid = uniq[u];
    if (eid >= p.num_experts) return;
    uint kw = p.hidden_dim >> 3u;
    uint kg = (p.hidden_dim + 127u) >> 7u;
    ulong two_i = ulong(p.inter_dim) * 2ul;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, 32u, 64u, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_x,  dextents<int, 2>(64, BM));
    auto tG = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_wg, dextents<int, 2>(64, 32));
    auto tU = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_wu, dextents<int, 2>(64, 32));

    uint wr_l = tid >> 2u;
    uint wc_l = (tid & 3u) * 16u;
    uint col_g = n0 + wr_l;
    bool col_ok = col_g < p.inter_dim;
    ulong gr = ulong(eid) * two_i + ulong(col_ok ? col_g : 0u);
    ulong ur = gr + ulong(p.inter_dim);
    constexpr uint REPS = BM / 16u;

    for (uint ti = 0u; ti < cnt; ti += BM) {
        uint bm = min(BM, cnt - ti);
        if (tid < BM) s_slot[tid] = (tid < bm) ? srt[lo + ti + tid] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto cg = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
        auto cu = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cg.get_capacity(); ++i) {
            if (cg.is_valid_element(i)) { cg[i] = 0.0f; cu[i] = 0.0f; }
        }
        for (uint k0 = 0u; k0 < p.hidden_dim; k0 += 64u) {
            #pragma unroll
            for (uint rep = 0u; rep < REPS; ++rep) {
                uint r = (tid >> 3u) + rep * 16u;
                uint c = (tid & 7u) * 8u;
                threadgroup bfloat4* sx4 = (threadgroup bfloat4*)(&s_x[r * 64u + c]);
                if (r < bm && k0 + c < p.hidden_dim) {
                    uint tok_id = s_slot[r] / p.topk;
                    device const bfloat4* xp = (device const bfloat4*)(x + ulong(tok_id) * ulong(p.hidden_dim) + ulong(k0 + c));
                    sx4[0] = xp[0]; sx4[1] = xp[1];
                } else {
                    sx4[0] = bfloat4(0.0bf); sx4[1] = bfloat4(0.0bf);
                }
            }
            threadgroup bfloat4* sg4 = (threadgroup bfloat4*)(&s_wg[wr_l * 64u + wc_l]);
            threadgroup bfloat4* su4 = (threadgroup bfloat4*)(&s_wu[wr_l * 64u + wc_l]);
            uint kc = k0 + wc_l;
            if (col_ok && kc < p.hidden_dim) {
                uint wi = kc >> 3u;
                uint grp = kc >> 7u;
                half gsc = half(float(gu_s[gr * ulong(kg) + ulong(grp)]));
                half usc = half(float(gu_s[ur * ulong(kg) + ulong(grp)]));
                uint2 gw2 = ((device const uint2*)(gu_p + gr * ulong(kw)))[wi >> 1u];
                uint2 uw2 = ((device const uint2*)(gu_p + ur * ulong(kw)))[wi >> 1u];
                uint gws[2] = {gw2.x, gw2.y};
                uint uws[2] = {uw2.x, uw2.y};
                #pragma unroll
                for (uint wj = 0u; wj < 2u; ++wj) {
                    uint gw = gws[wj];
                    uint uw = uws[wj];
                    ushort4 ga = ushort4((gw&0xfu)|0x6400u, ((gw>>4u)&0xfu)|0x6400u, ((gw>>8u)&0xfu)|0x6400u, ((gw>>12u)&0xfu)|0x6400u);
                    ushort4 gb = ushort4(((gw>>16u)&0xfu)|0x6400u, ((gw>>20u)&0xfu)|0x6400u, ((gw>>24u)&0xfu)|0x6400u, (gw>>28u)|0x6400u);
                    ushort4 ua = ushort4((uw&0xfu)|0x6400u, ((uw>>4u)&0xfu)|0x6400u, ((uw>>8u)&0xfu)|0x6400u, ((uw>>12u)&0xfu)|0x6400u);
                    ushort4 ub = ushort4(((uw>>16u)&0xfu)|0x6400u, ((uw>>20u)&0xfu)|0x6400u, ((uw>>24u)&0xfu)|0x6400u, (uw>>28u)|0x6400u);
                    sg4[wj * 2u]      = bfloat4((as_type<half4>(ga) - half4(1032.0h)) * gsc);
                    sg4[wj * 2u + 1u] = bfloat4((as_type<half4>(gb) - half4(1032.0h)) * gsc);
                    su4[wj * 2u]      = bfloat4((as_type<half4>(ua) - half4(1032.0h)) * usc);
                    su4[wj * 2u + 1u] = bfloat4((as_type<half4>(ub) - half4(1032.0h)) * usc);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { sg4[j] = bfloat4(0.0bf); su4[j] = bfloat4(0.0bf); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tG, cg);
            op.run(tA, tU, cu);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < cg.get_capacity(); ++i) {
            if (cg.is_valid_element(i)) {
                auto ix = cg.get_multidimensional_index(i);
                uint lm = uint(ix[1]);
                uint ln = uint(ix[0]);
                if (lm < bm && n0 + ln < p.inter_dim) {
                    y[ulong(s_slot[lm]) * ulong(p.inter_dim) + ulong(n0 + ln)] =
                        bfloat(laminar_dm::swiglu_act(cg[i], cu[i], p.swiglu_limit));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint BM>
static inline void moe_int4_dn_csr_m4_impl(
    device const bfloat* h,
    device const uint* dn_p,
    device const bfloat* dn_s,
    device const uint* uniq,
    device const uint* offs,
    device const uint* srt,
    device const uint* num_u,
    device bfloat* y,
    threadgroup bfloat* s_h,
    threadgroup bfloat* s_w,
    threadgroup uint* s_slot,
    laminar_dm::MoeInt4DnParams p,
    uint2 tgid,
    uint tid
) {
    uint u = tgid.y;
    if (u >= num_u[0]) return;
    uint lo = offs[u], hi = offs[u + 1u];
    uint cnt = hi - lo;
    uint n0 = tgid.x * 32u;
    if (cnt == 0u || n0 >= p.hidden_dim) return;
    uint eid = uniq[u];
    if (eid >= p.num_experts) return;
    uint kw = p.inter_dim >> 3u;
    uint kg = (p.inter_dim + 127u) >> 7u;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, 32u, 64u, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_h, dextents<int, 2>(64, BM));
    auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_w, dextents<int, 2>(64, 32));

    uint wr_l = tid >> 2u;
    uint wc_l = (tid & 3u) * 16u;
    uint col_g = n0 + wr_l;
    bool col_ok = col_g < p.hidden_dim;
    ulong dr = ulong(eid) * ulong(p.hidden_dim) + ulong(col_ok ? col_g : 0u);
    constexpr uint REPS = BM / 16u;

    for (uint ti = 0u; ti < cnt; ti += BM) {
        uint bm = min(BM, cnt - ti);
        if (tid < BM) s_slot[tid] = (tid < bm) ? srt[lo + ti + tid] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto cc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cc.get_capacity(); ++i) if (cc.is_valid_element(i)) cc[i] = 0.0f;
        for (uint k0 = 0u; k0 < p.inter_dim; k0 += 64u) {
            #pragma unroll
            for (uint rep = 0u; rep < REPS; ++rep) {
                uint r = (tid >> 3u) + rep * 16u;
                uint c = (tid & 7u) * 8u;
                threadgroup bfloat4* sh4 = (threadgroup bfloat4*)(&s_h[r * 64u + c]);
                if (r < bm && k0 + c < p.inter_dim) {
                    device const bfloat4* hp = (device const bfloat4*)(h + ulong(s_slot[r]) * ulong(p.inter_dim) + ulong(k0 + c));
                    sh4[0] = hp[0]; sh4[1] = hp[1];
                } else {
                    sh4[0] = bfloat4(0.0bf); sh4[1] = bfloat4(0.0bf);
                }
            }
            threadgroup bfloat4* sw4 = (threadgroup bfloat4*)(&s_w[wr_l * 64u + wc_l]);
            uint kc = k0 + wc_l;
            if (col_ok && kc < p.inter_dim) {
                uint wi = kc >> 3u;
                uint grp = kc >> 7u;
                half dsc = half(float(dn_s[dr * ulong(kg) + ulong(grp)]));
                uint2 dw2 = ((device const uint2*)(dn_p + dr * ulong(kw)))[wi >> 1u];
                uint dws[2] = {dw2.x, dw2.y};
                #pragma unroll
                for (uint wj = 0u; wj < 2u; ++wj) {
                    uint dw = dws[wj];
                    ushort4 da = ushort4((dw&0xfu)|0x6400u, ((dw>>4u)&0xfu)|0x6400u, ((dw>>8u)&0xfu)|0x6400u, ((dw>>12u)&0xfu)|0x6400u);
                    ushort4 db = ushort4(((dw>>16u)&0xfu)|0x6400u, ((dw>>20u)&0xfu)|0x6400u, ((dw>>24u)&0xfu)|0x6400u, (dw>>28u)|0x6400u);
                    sw4[wj * 2u]      = bfloat4((as_type<half4>(da) - half4(1032.0h)) * dsc);
                    sw4[wj * 2u + 1u] = bfloat4((as_type<half4>(db) - half4(1032.0h)) * dsc);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) sw4[j] = bfloat4(0.0bf);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < cc.get_capacity(); ++i) {
            if (cc.is_valid_element(i)) {
                auto ix = cc.get_multidimensional_index(i);
                uint lm = uint(ix[1]);
                uint ln = uint(ix[0]);
                if (lm < bm && n0 + ln < p.hidden_dim) {
                    y[ulong(s_slot[lm]) * ulong(p.hidden_dim) + ulong(n0 + ln)] = bfloat(cc[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_gu_csr_m4(
    device const bfloat* x [[buffer(0)]],
    device const uint* gu_p [[buffer(1)]],
    device const bfloat* gu_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_dm::MoeInt4GuParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_x[16 * 64], s_wg[32 * 64], s_wu[32 * 64];
    threadgroup uint s_slot[16];
    moe_int4_gu_csr_m4_impl<16u>(x, gu_p, gu_s, uniq, offs, srt, num_u, y, s_x, s_wg, s_wu, s_slot, p, tgid, tid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_gu_csr_m4_32(
    device const bfloat* x [[buffer(0)]],
    device const uint* gu_p [[buffer(1)]],
    device const bfloat* gu_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_dm::MoeInt4GuParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_x[32 * 64], s_wg[32 * 64], s_wu[32 * 64];
    threadgroup uint s_slot[32];
    moe_int4_gu_csr_m4_impl<32u>(x, gu_p, gu_s, uniq, offs, srt, num_u, y, s_x, s_wg, s_wu, s_slot, p, tgid, tid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_dn_csr_m4(
    device const bfloat* h [[buffer(0)]],
    device const uint* dn_p [[buffer(1)]],
    device const bfloat* dn_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_dm::MoeInt4DnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_h[16 * 64], s_w[32 * 64];
    threadgroup uint s_slot[16];
    moe_int4_dn_csr_m4_impl<16u>(h, dn_p, dn_s, uniq, offs, srt, num_u, y, s_h, s_w, s_slot, p, tgid, tid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_dn_csr_m4_32(
    device const bfloat* h [[buffer(0)]],
    device const uint* dn_p [[buffer(1)]],
    device const bfloat* dn_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_dm::MoeInt4DnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_h[32 * 64], s_w[32 * 64];
    threadgroup uint s_slot[32];
    moe_int4_dn_csr_m4_impl<32u>(h, dn_p, dn_s, uniq, offs, srt, num_u, y, s_h, s_w, s_slot, p, tgid, tid);
}
#endif
";

/// Emits all Dense BF16, FP8-B128, Strided BMM, and INT4-G128 MoE Metal 3.1+ & Metal 4 fast paths.
#[expect(
    clippy::too_many_lines,
    reason = "emits compile-time NT=2..=8 dense BF16, FP8-B128, INT4-G128, and BMM Metal entrypoints"
)]
pub(super) fn emit_metal4_dense_moe_kernels(out: &mut String) {
    out.push_str(DENSE_MOE_HELPERS_MSL);
    out.push_str(DENSE_MOE_ENTRYPOINTS_MSL);
    for nt in 2u32..=8u32 {
        let _ = write!(
            out,
            r"
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_bf16_fast_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    laminar_dm::bf16_gemm_tn_impl<{nt}u>(x, w, y, p, tgid, sg, lane);
}}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_bf16_fast_16l2r_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {{
    laminar_dm::bf16_gemm_16l2r_tn_impl<{nt}u>(x, w, y, p, tgid, tid);
}}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_fp8_b128_fast_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    laminar_dm::fp8_b128_gemm_tn_impl<{nt}u>(x, w, s, y, p, tgid, sg, lane);
}}

kernel void laminar_gemm_fp8_b128_fast_u4_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    laminar_dm::fp8_b128_gemm_tn_u4_impl<{nt}u>(x, w, s, y, p, tgid, sg, lane);
}}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_fp8_b128_fast_u4_8l2r_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {{
    laminar_dm::fp8_b128_gemm_tn_u4_8l2r_impl<{nt}u>(x, w, s, y, p, tgid, tid);
}}

[[max_total_threads_per_threadgroup(64)]]
kernel void laminar_gemm_fp8_b128_fast_u4_sn_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {{
    laminar_dm::fp8_b128_gemm_tn_u4_sn_impl<{nt}u>(x, w, s, y, p, tgid, tid);
}}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_fp8_b128_fast_u4_16l1r_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {{
    laminar_dm::fp8_b128_gemm_tn_u4_16l1r_impl<{nt}u>(x, w, s, y, p, tgid, tid);
}}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_fp8_b128_fast_u4_8l1r_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {{
    laminar_dm::fp8_b128_gemm_tn_u4_8l1r_impl<{nt}u>(x, w, s, y, p, tgid, tid);
}}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_int4_g128_fast_u4_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uint* w_packed [[buffer(1)]],
    device const bfloat* scales [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    laminar_dm::int4_g128_gemm_tn_u4_impl<{nt}u>(x, w_packed, scales, y, p, tgid, sg, lane);
}}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_bmm_strided_bf16_fast_128b_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::BmmStridedParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    laminar_dm::bmm_strided_bf16_128b_tn_impl<{nt}u>(x, w, y, p, tgid, sg, lane);
}}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_bmm_strided_bf16_fast_128b_2r_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::BmmStridedParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    laminar_dm::bmm_strided_bf16_128b_2r_tn_impl<{nt}u>(x, w, y, p, tgid, sg, lane);
}}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_bmm_strided_bf16_fast_128b_8l2r_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_dm::BmmStridedParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {{
    laminar_dm::bmm_strided_bf16_128b_8l2r_tn_impl<{nt}u>(x, w, y, p, tgid, tid);
}}
"
        );
    }
}
