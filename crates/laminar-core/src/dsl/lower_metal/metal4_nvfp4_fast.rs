//! High-throughput Apple Silicon Metal (MSL 3.1+ & Apple10 Metal 4.0) `NVFP4` (`E2M1` +
//! block-16 `FP8-E4M3` + scalar `gs2`) dense projection kernels:
//! - MSL 3.1+ `4r`/`2r` `threadgroup half lut[16]` decode/verify kernels (`T = 1..=8`):
//!   - `laminar_nvfp4_gemm_4r_h4_bf16_t1..t8` (4 rows/SG `t1..t7`, 2 rows/SG `t8`)
//!   - `laminar_nvfp4_gemm_4r_h4_f32_t1..t8` (FP32 output for LM head / logits)
//!   - `laminar_nvfp4_gemm_4r_h4_rope_bf16_t1..t8` (fused tail interleaved forward RoPE)
//!   - `laminar_grouped_nvfp4_4r_h4_bf16_t1..t8` (single-dispatch grouped projection)
//!   - `laminar_nvfp4_gate_up_swiglu_2r_h4_bf16_t1..t8` (fused dual Gate+Up+clamped SwiGLU)
//! - Apple10 Metal 4 (`__METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)`, `mpp::tensor_ops::matmul2d`)
//!   prefill kernels:
//!   - `laminar_nvfp4_gemm_m4_64x32x64`, `laminar_nvfp4_gemm_m4_128x64x64`,
//!     `laminar_nvfp4_gemm_m4_64x32x64_f32`
//!   - `laminar_nvfp4_gemm_m4_64x32x64_rope`
//!   - `laminar_grouped_nvfp4_m4_64x32x64`, `laminar_grouped_nvfp4_m4_128x64x64`
//!   - `laminar_nvfp4_gate_up_swiglu_m4_64x32x64`, `laminar_nvfp4_gate_up_swiglu_m4_128x64x64`

use std::fmt::Write as _;

const METAL4_NVFP4_FAST_HELPERS: &str = r"
// --- Laminar MSL 3.1+ & Apple10 Metal 4 High-Throughput NVFP4 Dense Kernels ---
struct LaminarNvfp4Gemm4rParams {
    uint n;
    uint k;
    float gs2;
    uint add_inplace;
};

struct LaminarNvfp4Gemm4rRopeParams {
    uint n;
    uint k;
    float gs2;
    uint head_dim;
    uint rope_dim;
};

struct LaminarGroupedNvfp44rParams {
    uint o_groups;
    uint o_rank;
    uint group_in;
    float gs2;
};

struct LaminarNvfp4GateUp2rParams {
    uint n;
    uint k;
    float gs1;
    float gs3;
    float limit;
};

namespace laminar_m4_nvfp4_fast {

static inline float e4m3_to_f32(uchar b) {
    uint exp = (uint(b) >> 3u) & 0x0Fu;
    uint man = uint(b) & 0x07u;
    ushort hbits = ushort(((exp + 8u) << 10u) | (man << 7u));
    half hv = (exp == 0u) ? (half(man) * 0.001953125h) : as_type<half>(hbits);
    return float(hv);
}

static inline void init_tg_lut(threadgroup half* lut, uint tid) {
    if (tid < 16u) {
        constexpr half kE2M1Q[16] = {
            0.0h, 0.125h, 0.25h, 0.375h, 0.5h, 0.75h, 1.0h, 1.5h,
            -0.0h, -0.125h, -0.25h, -0.375h, -0.5h, -0.75h, -1.0h, -1.5h,
        };
        lut[tid] = kE2M1Q[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline half4 decode4_tg(uint packed4, threadgroup const half* lut) {
    return half4(
        lut[packed4 & 0xFu],
        lut[(packed4 >> 4u) & 0xFu],
        lut[(packed4 >> 8u) & 0xFu],
        lut[(packed4 >> 12u) & 0xFu]
    );
}

static inline void decode8_tg(
    uint w_u32,
    threadgroup const half* lut,
    thread half4& w0,
    thread half4& w1
) {
    w0 = decode4_tg(w_u32, lut);
    w1 = decode4_tg(w_u32 >> 16u, lut);
}

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

template <uint N_TOK, bool OUT_F32>
static inline void nvfp4_gemm_4r_tg_run(
    device const bfloat* x,
    device const uchar* w,
    device const uchar* scale,
    device void* y_void,
    constant LaminarNvfp4Gemm4rParams& p,
    threadgroup half* lut,
    uint2 tgid,
    uint tid,
    uint sg,
    uint lane
) {
    init_tg_lut(lut, tid);

    uint n0 = tgid.x * 16u + sg * 4u;
    if (n0 >= p.n) return;
    uint m_base = tgid.y * N_TOK;
    uint ok1 = (n0 + 1u < p.n) ? 1u : 0u;
    uint ok2 = (n0 + 2u < p.n) ? 1u : 0u;
    uint ok3 = (n0 + 3u < p.n) ? 1u : 0u;

    ulong ku = ulong(p.k);
    ulong ws = ku >> 1u;
    ulong ss = ku >> 4u;
    device const uchar* wp0 = w + ulong(n0) * ws + ulong(lane * 4u);
    device const uchar* sp0 = scale + ulong(n0) * ss + ulong(lane >> 1u);
    ulong w1_off = ulong(ok1) * ws;
    ulong w2_off = ulong(ok2) * (2ul * ws);
    ulong w3_off = ulong(ok3) * (3ul * ws);
    ulong s1_off = ulong(ok1) * ss;
    ulong s2_off = ulong(ok2) * (2ul * ss);
    ulong s3_off = ulong(ok3) * (3ul * ss);

    float acc0[N_TOK], acc1[N_TOK], acc2[N_TOK], acc3[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        acc0[t] = 0.0f; acc1[t] = 0.0f; acc2[t] = 0.0f; acc3[t] = 0.0f;
    }

    uint n_steps = p.k >> 8u;
    for (uint st = 0u; st < n_steps; ++st) {
        uint k_off = st << 8u;
        ulong wo = ulong(st) << 7u;
        ulong so = ulong(st) << 4u;

        half4 x0[N_TOK], x1[N_TOK];
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            device const bfloat* xp = x + ulong(m_base + t) * ku + ulong(k_off + lane * 8u);
            x0[t] = half4(*(device const bfloat4*)(xp));
            x1[t] = half4(*(device const bfloat4*)(xp + 4u));
        }

        half4 w0, w1;
        decode8_tg(*(device const uint*)(wp0 + wo), lut, w0, w1);
        float sf0 = e4m3_to_f32(sp0[so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc0[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf0, acc0[t]);
        }
        decode8_tg(*(device const uint*)(wp0 + w1_off + wo), lut, w0, w1);
        float sf1 = e4m3_to_f32(sp0[s1_off + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc1[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf1, acc1[t]);
        }
        decode8_tg(*(device const uint*)(wp0 + w2_off + wo), lut, w0, w1);
        float sf2 = e4m3_to_f32(sp0[s2_off + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc2[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf2, acc2[t]);
        }
        decode8_tg(*(device const uint*)(wp0 + w3_off + wo), lut, w0, w1);
        float sf3 = e4m3_to_f32(sp0[s3_off + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc3[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf3, acc3[t]);
        }
    }

    float scale4 = 4.0f * p.gs2;
    ulong nu = ulong(p.n);
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        float v0 = simd_sum(acc0[t]) * scale4;
        float v1 = simd_sum(acc1[t]) * scale4;
        float v2 = simd_sum(acc2[t]) * scale4;
        float v3 = simd_sum(acc3[t]) * scale4;
        if (lane == 0u) {
            ulong base = ulong(m_base + t) * nu + ulong(n0);
            if (OUT_F32) {
                device float* yf = (device float*)y_void;
                yf[base] = v0;
                if (ok1 != 0u) yf[base + 1ul] = v1;
                if (ok2 != 0u) yf[base + 2ul] = v2;
                if (ok3 != 0u) yf[base + 3ul] = v3;
            } else {
                device bfloat* yb = (device bfloat*)y_void;
                if (p.add_inplace != 0u) {
                    yb[base] = bfloat(float(yb[base]) + v0);
                    if (ok1 != 0u) yb[base + 1ul] = bfloat(float(yb[base + 1ul]) + v1);
                    if (ok2 != 0u) yb[base + 2ul] = bfloat(float(yb[base + 2ul]) + v2);
                    if (ok3 != 0u) yb[base + 3ul] = bfloat(float(yb[base + 3ul]) + v3);
                } else {
                    yb[base] = bfloat(v0);
                    if (ok1 != 0u) yb[base + 1ul] = bfloat(v1);
                    if (ok2 != 0u) yb[base + 2ul] = bfloat(v2);
                    if (ok3 != 0u) yb[base + 3ul] = bfloat(v3);
                }
            }
        }
    }
}

template <uint N_TOK, bool OUT_F32>
static inline void nvfp4_gemm_2r_tg_run(
    device const bfloat* x,
    device const uchar* w,
    device const uchar* scale,
    device void* y_void,
    constant LaminarNvfp4Gemm4rParams& p,
    threadgroup half* lut,
    uint2 tgid,
    uint tid,
    uint sg,
    uint lane
) {
    init_tg_lut(lut, tid);

    uint n0 = tgid.x * 8u + sg * 2u;
    if (n0 >= p.n) return;
    uint m_base = tgid.y * N_TOK;
    uint ok1 = (n0 + 1u < p.n) ? 1u : 0u;

    ulong ku = ulong(p.k);
    ulong ws = ku >> 1u;
    ulong ss = ku >> 4u;
    device const uchar* wp0 = w + ulong(n0) * ws + ulong(lane * 4u);
    device const uchar* sp0 = scale + ulong(n0) * ss + ulong(lane >> 1u);
    ulong w1_off = ulong(ok1) * ws;
    ulong s1_off = ulong(ok1) * ss;

    float acc0[N_TOK], acc1[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        acc0[t] = 0.0f; acc1[t] = 0.0f;
    }

    uint n_steps = p.k >> 8u;
    for (uint st = 0u; st < n_steps; ++st) {
        uint k_off = st << 8u;
        ulong wo = ulong(st) << 7u;
        ulong so = ulong(st) << 4u;

        half4 x0[N_TOK], x1[N_TOK];
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            device const bfloat* xp = x + ulong(m_base + t) * ku + ulong(k_off + lane * 8u);
            x0[t] = half4(*(device const bfloat4*)(xp));
            x1[t] = half4(*(device const bfloat4*)(xp + 4u));
        }

        half4 w0, w1;
        decode8_tg(*(device const uint*)(wp0 + wo), lut, w0, w1);
        float sf0 = e4m3_to_f32(sp0[so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc0[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf0, acc0[t]);
        }
        decode8_tg(*(device const uint*)(wp0 + w1_off + wo), lut, w0, w1);
        float sf1 = e4m3_to_f32(sp0[s1_off + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc1[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf1, acc1[t]);
        }
    }

    float scale4 = 4.0f * p.gs2;
    ulong nu = ulong(p.n);
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        float v0 = simd_sum(acc0[t]) * scale4;
        float v1 = simd_sum(acc1[t]) * scale4;
        if (lane == 0u) {
            ulong base = ulong(m_base + t) * nu + ulong(n0);
            if (OUT_F32) {
                device float* yf = (device float*)y_void;
                yf[base] = v0;
                if (ok1 != 0u) yf[base + 1ul] = v1;
            } else {
                device bfloat* yb = (device bfloat*)y_void;
                if (p.add_inplace != 0u) {
                    yb[base] = bfloat(float(yb[base]) + v0);
                    if (ok1 != 0u) yb[base + 1ul] = bfloat(float(yb[base + 1ul]) + v1);
                } else {
                    yb[base] = bfloat(v0);
                    if (ok1 != 0u) yb[base + 1ul] = bfloat(v1);
                }
            }
        }
    }
}

template <uint N_TOK>
static inline void nvfp4_gemm_4r_rope_tg_run(
    device const bfloat* x,
    device const uchar* w,
    device const uchar* scale,
    device bfloat* y,
    device const float* cos_tbl,
    device const float* sin_tbl,
    device const uint* pos_ids,
    constant LaminarNvfp4Gemm4rRopeParams& p,
    threadgroup half* lut,
    uint2 tgid,
    uint tid,
    uint sg,
    uint lane
) {
    init_tg_lut(lut, tid);

    uint n0 = tgid.x * 16u + sg * 4u;
    if (n0 >= p.n) return;
    uint m_base = tgid.y * N_TOK;

    ulong ku = ulong(p.k);
    ulong ws = ku >> 1u;
    ulong ss = ku >> 4u;
    device const uchar* wp0 = w + ulong(n0) * ws + ulong(lane * 4u);
    device const uchar* sp0 = scale + ulong(n0) * ss + ulong(lane >> 1u);

    float acc0[N_TOK], acc1[N_TOK], acc2[N_TOK], acc3[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        acc0[t] = 0.0f; acc1[t] = 0.0f; acc2[t] = 0.0f; acc3[t] = 0.0f;
    }

    uint n_steps = p.k >> 8u;
    for (uint st = 0u; st < n_steps; ++st) {
        uint k_off = st << 8u;
        ulong wo = ulong(st) << 7u;
        ulong so = ulong(st) << 4u;

        half4 x0[N_TOK], x1[N_TOK];
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            device const bfloat* xp = x + ulong(m_base + t) * ku + ulong(k_off + lane * 8u);
            x0[t] = half4(*(device const bfloat4*)(xp));
            x1[t] = half4(*(device const bfloat4*)(xp + 4u));
        }

        half4 w0, w1;
        decode8_tg(*(device const uint*)(wp0 + wo), lut, w0, w1);
        float sf0 = e4m3_to_f32(sp0[so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc0[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf0, acc0[t]);
        }
        decode8_tg(*(device const uint*)(wp0 + ws + wo), lut, w0, w1);
        float sf1 = e4m3_to_f32(sp0[ss + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc1[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf1, acc1[t]);
        }
        decode8_tg(*(device const uint*)(wp0 + 2ul * ws + wo), lut, w0, w1);
        float sf2 = e4m3_to_f32(sp0[2ul * ss + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc2[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf2, acc2[t]);
        }
        decode8_tg(*(device const uint*)(wp0 + 3ul * ws + wo), lut, w0, w1);
        float sf3 = e4m3_to_f32(sp0[3ul * ss + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc3[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf3, acc3[t]);
        }
    }

    uint d_in_head = n0 % p.head_dim;
    uint rope_start = p.head_dim - p.rope_dim;
    bool apply_rope = (p.rope_dim > 0u) && (d_in_head >= rope_start);
    uint half_rope = p.rope_dim >> 1u;
    uint pair0 = (d_in_head - rope_start) >> 1u;
    uint pair1 = pair0 + 1u;
    float scale4 = 4.0f * p.gs2;
    ulong nu = ulong(p.n);

    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        float v0 = simd_sum(acc0[t]) * scale4;
        float v1 = simd_sum(acc1[t]) * scale4;
        float v2 = simd_sum(acc2[t]) * scale4;
        float v3 = simd_sum(acc3[t]) * scale4;
        if (lane == 0u) {
            ulong base = ulong(m_base + t) * nu + ulong(n0);
            if (apply_rope) {
                uint pos = pos_ids[m_base + t];
                ulong ro0 = ulong(pos) * ulong(half_rope) + ulong(pair0);
                ulong ro1 = ulong(pos) * ulong(half_rope) + ulong(pair1);
                float c0 = cos_tbl[ro0], s0 = sin_tbl[ro0];
                float c1 = cos_tbl[ro1], s1 = sin_tbl[ro1];
                y[base]       = bfloat(v0 * c0 - v1 * s0);
                y[base + 1ul] = bfloat(v0 * s0 + v1 * c0);
                y[base + 2ul] = bfloat(v2 * c1 - v3 * s1);
                y[base + 3ul] = bfloat(v2 * s1 + v3 * c1);
            } else {
                y[base]       = bfloat(v0);
                y[base + 1ul] = bfloat(v1);
                y[base + 2ul] = bfloat(v2);
                y[base + 3ul] = bfloat(v3);
            }
        }
    }
}

template <uint N_TOK>
static inline void nvfp4_gemm_2r_rope_tg_run(
    device const bfloat* x,
    device const uchar* w,
    device const uchar* scale,
    device bfloat* y,
    device const float* cos_tbl,
    device const float* sin_tbl,
    device const uint* pos_ids,
    constant LaminarNvfp4Gemm4rRopeParams& p,
    threadgroup half* lut,
    uint2 tgid,
    uint tid,
    uint sg,
    uint lane
) {
    init_tg_lut(lut, tid);

    uint n0 = tgid.x * 8u + sg * 2u;
    if (n0 >= p.n) return;
    uint m_base = tgid.y * N_TOK;

    ulong ku = ulong(p.k);
    ulong ws = ku >> 1u;
    ulong ss = ku >> 4u;
    device const uchar* wp0 = w + ulong(n0) * ws + ulong(lane * 4u);
    device const uchar* sp0 = scale + ulong(n0) * ss + ulong(lane >> 1u);

    float acc0[N_TOK], acc1[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        acc0[t] = 0.0f; acc1[t] = 0.0f;
    }

    uint n_steps = p.k >> 8u;
    for (uint st = 0u; st < n_steps; ++st) {
        uint k_off = st << 8u;
        ulong wo = ulong(st) << 7u;
        ulong so = ulong(st) << 4u;

        half4 x0[N_TOK], x1[N_TOK];
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            device const bfloat* xp = x + ulong(m_base + t) * ku + ulong(k_off + lane * 8u);
            x0[t] = half4(*(device const bfloat4*)(xp));
            x1[t] = half4(*(device const bfloat4*)(xp + 4u));
        }

        half4 w0, w1;
        decode8_tg(*(device const uint*)(wp0 + wo), lut, w0, w1);
        float sf0 = e4m3_to_f32(sp0[so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc0[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf0, acc0[t]);
        }
        decode8_tg(*(device const uint*)(wp0 + ws + wo), lut, w0, w1);
        float sf1 = e4m3_to_f32(sp0[ss + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc1[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf1, acc1[t]);
        }
    }

    uint d_in_head = n0 % p.head_dim;
    uint rope_start = p.head_dim - p.rope_dim;
    bool apply_rope = (p.rope_dim > 0u) && (d_in_head >= rope_start);
    uint half_rope = p.rope_dim >> 1u;
    uint pair0 = (d_in_head - rope_start) >> 1u;
    float scale4 = 4.0f * p.gs2;
    ulong nu = ulong(p.n);

    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        float v0 = simd_sum(acc0[t]) * scale4;
        float v1 = simd_sum(acc1[t]) * scale4;
        if (lane == 0u) {
            ulong base = ulong(m_base + t) * nu + ulong(n0);
            if (apply_rope) {
                uint pos = pos_ids[m_base + t];
                ulong ro0 = ulong(pos) * ulong(half_rope) + ulong(pair0);
                float c0 = cos_tbl[ro0], s0 = sin_tbl[ro0];
                y[base]       = bfloat(v0 * c0 - v1 * s0);
                y[base + 1ul] = bfloat(v0 * s0 + v1 * c0);
            } else {
                y[base]       = bfloat(v0);
                y[base + 1ul] = bfloat(v1);
            }
        }
    }
}

template <uint N_TOK>
static inline void grouped_nvfp4_4r_tg_run(
    device const bfloat* x,
    device const uchar* w,
    device const uchar* scale,
    device bfloat* y,
    constant LaminarGroupedNvfp44rParams& p,
    threadgroup half* lut,
    uint3 tgid,
    uint tid,
    uint sg,
    uint lane
) {
    init_tg_lut(lut, tid);

    uint g = tgid.z;
    uint local_n0 = tgid.x * 16u + sg * 4u;
    if (g >= p.o_groups || local_n0 >= p.o_rank) return;
    uint m_base = tgid.y * N_TOK;
    uint ok1 = (local_n0 + 1u < p.o_rank) ? 1u : 0u;
    uint ok2 = (local_n0 + 2u < p.o_rank) ? 1u : 0u;
    uint ok3 = (local_n0 + 3u < p.o_rank) ? 1u : 0u;

    uint out_n0 = g * p.o_rank + local_n0;
    ulong ku = ulong(p.group_in);
    ulong ws = ku >> 1u;
    ulong ss = ku >> 4u;
    ulong x_stride = ulong(p.o_groups) * ku;
    ulong g_x_off = ulong(g) * ku;

    device const uchar* wp0 = w + ulong(out_n0) * ws + ulong(lane * 4u);
    device const uchar* sp0 = scale + ulong(out_n0) * ss + ulong(lane >> 1u);
    ulong w1_off = ulong(ok1) * ws;
    ulong w2_off = ulong(ok2) * (2ul * ws);
    ulong w3_off = ulong(ok3) * (3ul * ws);
    ulong s1_off = ulong(ok1) * ss;
    ulong s2_off = ulong(ok2) * (2ul * ss);
    ulong s3_off = ulong(ok3) * (3ul * ss);

    float acc0[N_TOK], acc1[N_TOK], acc2[N_TOK], acc3[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        acc0[t] = 0.0f; acc1[t] = 0.0f; acc2[t] = 0.0f; acc3[t] = 0.0f;
    }

    uint n_steps = p.group_in >> 8u;
    for (uint st = 0u; st < n_steps; ++st) {
        uint k_off = st << 8u;
        ulong wo = ulong(st) << 7u;
        ulong so = ulong(st) << 4u;

        half4 x0[N_TOK], x1[N_TOK];
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            device const bfloat* xp = x + ulong(m_base + t) * x_stride + g_x_off + ulong(k_off + lane * 8u);
            x0[t] = half4(*(device const bfloat4*)(xp));
            x1[t] = half4(*(device const bfloat4*)(xp + 4u));
        }

        half4 w0, w1;
        decode8_tg(*(device const uint*)(wp0 + wo), lut, w0, w1);
        float sf0 = e4m3_to_f32(sp0[so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc0[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf0, acc0[t]);
        }
        decode8_tg(*(device const uint*)(wp0 + w1_off + wo), lut, w0, w1);
        float sf1 = e4m3_to_f32(sp0[s1_off + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc1[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf1, acc1[t]);
        }
        decode8_tg(*(device const uint*)(wp0 + w2_off + wo), lut, w0, w1);
        float sf2 = e4m3_to_f32(sp0[s2_off + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc2[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf2, acc2[t]);
        }
        decode8_tg(*(device const uint*)(wp0 + w3_off + wo), lut, w0, w1);
        float sf3 = e4m3_to_f32(sp0[s3_off + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc3[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf3, acc3[t]);
        }
    }

    float scale4 = 4.0f * p.gs2;
    ulong y_stride = ulong(p.o_groups) * ulong(p.o_rank);
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        float v0 = simd_sum(acc0[t]) * scale4;
        float v1 = simd_sum(acc1[t]) * scale4;
        float v2 = simd_sum(acc2[t]) * scale4;
        float v3 = simd_sum(acc3[t]) * scale4;
        if (lane == 0u) {
            ulong base = ulong(m_base + t) * y_stride + ulong(out_n0);
            y[base] = bfloat(v0);
            if (ok1 != 0u) y[base + 1ul] = bfloat(v1);
            if (ok2 != 0u) y[base + 2ul] = bfloat(v2);
            if (ok3 != 0u) y[base + 3ul] = bfloat(v3);
        }
    }
}

template <uint N_TOK>
static inline void grouped_nvfp4_2r_tg_run(
    device const bfloat* x,
    device const uchar* w,
    device const uchar* scale,
    device bfloat* y,
    constant LaminarGroupedNvfp44rParams& p,
    threadgroup half* lut,
    uint3 tgid,
    uint tid,
    uint sg,
    uint lane
) {
    init_tg_lut(lut, tid);

    uint g = tgid.z;
    uint local_n0 = tgid.x * 8u + sg * 2u;
    if (g >= p.o_groups || local_n0 >= p.o_rank) return;
    uint m_base = tgid.y * N_TOK;
    uint ok1 = (local_n0 + 1u < p.o_rank) ? 1u : 0u;

    uint out_n0 = g * p.o_rank + local_n0;
    ulong ku = ulong(p.group_in);
    ulong ws = ku >> 1u;
    ulong ss = ku >> 4u;
    ulong x_stride = ulong(p.o_groups) * ku;
    ulong g_x_off = ulong(g) * ku;

    device const uchar* wp0 = w + ulong(out_n0) * ws + ulong(lane * 4u);
    device const uchar* sp0 = scale + ulong(out_n0) * ss + ulong(lane >> 1u);
    ulong w1_off = ulong(ok1) * ws;
    ulong s1_off = ulong(ok1) * ss;

    float acc0[N_TOK], acc1[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        acc0[t] = 0.0f; acc1[t] = 0.0f;
    }

    uint n_steps = p.group_in >> 8u;
    for (uint st = 0u; st < n_steps; ++st) {
        uint k_off = st << 8u;
        ulong wo = ulong(st) << 7u;
        ulong so = ulong(st) << 4u;

        half4 x0[N_TOK], x1[N_TOK];
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            device const bfloat* xp = x + ulong(m_base + t) * x_stride + g_x_off + ulong(k_off + lane * 8u);
            x0[t] = half4(*(device const bfloat4*)(xp));
            x1[t] = half4(*(device const bfloat4*)(xp + 4u));
        }

        half4 w0, w1;
        decode8_tg(*(device const uint*)(wp0 + wo), lut, w0, w1);
        float sf0 = e4m3_to_f32(sp0[so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc0[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf0, acc0[t]);
        }
        decode8_tg(*(device const uint*)(wp0 + w1_off + wo), lut, w0, w1);
        float sf1 = e4m3_to_f32(sp0[s1_off + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc1[t] = fma(float(dot(w0, x0[t]) + dot(w1, x1[t])), sf1, acc1[t]);
        }
    }

    float scale4 = 4.0f * p.gs2;
    ulong y_stride = ulong(p.o_groups) * ulong(p.o_rank);
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        float v0 = simd_sum(acc0[t]) * scale4;
        float v1 = simd_sum(acc1[t]) * scale4;
        if (lane == 0u) {
            ulong base = ulong(m_base + t) * y_stride + ulong(out_n0);
            y[base] = bfloat(v0);
            if (ok1 != 0u) y[base + 1ul] = bfloat(v1);
        }
    }
}

template <uint N_TOK>
static inline void nvfp4_gate_up_swiglu_2r_tg_run(
    device const bfloat* x,
    device const uchar* w1,
    device const uchar* s1,
    device const uchar* w3,
    device const uchar* s3,
    device bfloat* y,
    constant LaminarNvfp4GateUp2rParams& p,
    threadgroup half* lut,
    uint2 tgid,
    uint tid,
    uint sg,
    uint lane
) {
    init_tg_lut(lut, tid);

    uint n0 = tgid.x * 8u + sg * 2u;
    if (n0 >= p.n) return;
    uint m_base = tgid.y * N_TOK;
    uint ok1 = (n0 + 1u < p.n) ? 1u : 0u;

    ulong ku = ulong(p.k);
    ulong ws = ku >> 1u;
    ulong ss = ku >> 4u;
    device const uchar* g0p = w1 + ulong(n0) * ws + ulong(lane * 4u);
    device const uchar* u0p = w3 + ulong(n0) * ws + ulong(lane * 4u);
    device const uchar* sg0p = s1 + ulong(n0) * ss + ulong(lane >> 1u);
    device const uchar* su0p = s3 + ulong(n0) * ss + ulong(lane >> 1u);
    ulong w1_off = ulong(ok1) * ws;
    ulong s1_off = ulong(ok1) * ss;

    float ag0[N_TOK], ag1[N_TOK], au0[N_TOK], au1[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        ag0[t] = 0.0f; ag1[t] = 0.0f; au0[t] = 0.0f; au1[t] = 0.0f;
    }

    uint n_steps = p.k >> 8u;
    for (uint st = 0u; st < n_steps; ++st) {
        uint k_off = st << 8u;
        ulong wo = ulong(st) << 7u;
        ulong so = ulong(st) << 4u;

        half4 x0[N_TOK], x1[N_TOK];
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            device const bfloat* xp = x + ulong(m_base + t) * ku + ulong(k_off + lane * 8u);
            x0[t] = half4(*(device const bfloat4*)(xp));
            x1[t] = half4(*(device const bfloat4*)(xp + 4u));
        }

        half4 w0, w1v;
        decode8_tg(*(device const uint*)(g0p + wo), lut, w0, w1v);
        float sfg0 = e4m3_to_f32(sg0p[so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            ag0[t] = fma(float(dot(w0, x0[t]) + dot(w1v, x1[t])), sfg0, ag0[t]);
        }
        decode8_tg(*(device const uint*)(u0p + wo), lut, w0, w1v);
        float sfu0 = e4m3_to_f32(su0p[so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            au0[t] = fma(float(dot(w0, x0[t]) + dot(w1v, x1[t])), sfu0, au0[t]);
        }
        decode8_tg(*(device const uint*)(g0p + w1_off + wo), lut, w0, w1v);
        float sfg1 = e4m3_to_f32(sg0p[s1_off + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            ag1[t] = fma(float(dot(w0, x0[t]) + dot(w1v, x1[t])), sfg1, ag1[t]);
        }
        decode8_tg(*(device const uint*)(u0p + w1_off + wo), lut, w0, w1v);
        float sfu1 = e4m3_to_f32(su0p[s1_off + so]);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            au1[t] = fma(float(dot(w0, x0[t]) + dot(w1v, x1[t])), sfu1, au1[t]);
        }
    }

    float g_scale = 4.0f * p.gs1;
    float u_scale = 4.0f * p.gs3;
    ulong nu = ulong(p.n);
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        float g0_raw = simd_sum(ag0[t]) * g_scale;
        float u0_raw = simd_sum(au0[t]) * u_scale;
        float g1_raw = simd_sum(ag1[t]) * g_scale;
        float u1_raw = simd_sum(au1[t]) * u_scale;
        float gv0 = (p.limit > 0.0f) ? min(g0_raw, p.limit) : g0_raw;
        float uv0 = (p.limit > 0.0f) ? clamp(u0_raw, -p.limit, p.limit) : u0_raw;
        float gv1 = (p.limit > 0.0f) ? min(g1_raw, p.limit) : g1_raw;
        float uv1 = (p.limit > 0.0f) ? clamp(u1_raw, -p.limit, p.limit) : u1_raw;
        if (lane == 0u) {
            ulong base = ulong(m_base + t) * nu + ulong(n0);
            y[base] = bfloat((gv0 * sigmoid_f32(gv0)) * uv0);
            if (ok1 != 0u) {
                y[base + 1ul] = bfloat((gv1 * sigmoid_f32(gv1)) * uv1);
            }
        }
    }
}

} // namespace laminar_m4_nvfp4_fast
";

const METAL4_NVFP4_M4_KERNELS: &str = r"
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)

struct LaminarNvfp4GemmM4Params {
    uint m;
    uint n;
    uint k;
    float gs2;
    uint add_inplace;
};

struct LaminarNvfp4GemmM4RopeParams {
    uint m;
    uint n;
    uint k;
    float gs2;
    uint head_dim;
    uint rope_dim;
};

struct LaminarGroupedNvfp4M4Params {
    uint m;
    uint o_groups;
    uint o_rank;
    uint group_in;
    float gs2;
};

struct LaminarNvfp4GateUpM4Params {
    uint m;
    uint n;
    uint k;
    float gs1;
    float gs3;
    float limit;
};

namespace laminar_m4_nvfp4_fast {

static inline void unpack16_to_bf4(
    device const uchar* w_ptr,
    float sf_gs2,
    threadgroup const half* lut,
    threadgroup bfloat4* dst
) {
    uint v0 = *(device const uint*)(w_ptr);
    uint v1 = *(device const uint*)(w_ptr + 4u);
    float s4 = 4.0f * sf_gs2;
    half4 h0, h1, h2, h3;
    decode8_tg(v0, lut, h0, h1);
    decode8_tg(v1, lut, h2, h3);
    dst[0] = bfloat4(float4(h0) * s4);
    dst[1] = bfloat4(float4(h1) * s4);
    dst[2] = bfloat4(float4(h2) * s4);
    dst[3] = bfloat4(float4(h3) * s4);
}

template <uint BM, uint BN, uint BK, bool OUT_F32>
static inline void nvfp4_gemm_m4_run(
    device const bfloat* x,
    device const uchar* w,
    device const uchar* sc,
    device void* y_void,
    constant LaminarNvfp4GemmM4Params& p,
    threadgroup half* lut,
    threadgroup bfloat* s_w_all,
    uint2 tgid,
    uint tid
) {
    init_tg_lut(lut, tid);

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
    auto tB0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        s_w_all, dextents<int, 2>(BK, BN)
    );
    auto tB1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        s_w_all + BN * BK, dextents<int, 2>(BK, BN)
    );
    auto c_coop = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;
    }

    constexpr uint kThreadsPerRow = 128u / BN;
    constexpr uint kColsPerThread = BK / kThreadsPerRow;
    constexpr uint kBlksPerThread = kColsPerThread / 16u;
    uint w_row_l = tid / kThreadsPerRow;
    uint w_col_l = (tid % kThreadsPerRow) * kColsPerThread;
    uint w_row_g = n0 + w_row_l;
    ulong w_stride = ulong(p.k) >> 1u;
    ulong s_stride = ulong(p.k) >> 4u;
    ulong w_row_base = ulong(w_row_g) * w_stride;
    ulong s_row_base = ulong(w_row_g) * s_stride;
    uint buf = 0u;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        threadgroup bfloat* s_w = s_w_all + buf * (BN * BK);
        uint k_col = k0 + w_col_l;
        threadgroup bfloat4* sw4 = (threadgroup bfloat4*)(&s_w[w_row_l * BK + w_col_l]);
        if (w_row_g < p.n && k_col < p.k) {
            #pragma unroll
            for (uint b = 0u; b < kBlksPerThread; ++b) {
                uint kc = k_col + b * 16u;
                float sf = e4m3_to_f32(sc[s_row_base + ulong(kc >> 4u)]) * p.gs2;
                unpack16_to_bf4(w + w_row_base + ulong(kc >> 1u), sf, lut, sw4 + b * 4u);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < kColsPerThread / 4u; ++j) sw4[j] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tA0.slice(int(k0), 0);
        if (buf == 0u) op.run(tA, tB0, c_coop);
        else           op.run(tA, tB1, c_coop);
        buf ^= 1u;
    }

    ulong nu = ulong(p.n);
    #pragma clang loop unroll(full)
    for (int i = 0; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) {
            auto idx = c_coop.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < p.m && gn < p.n) {
                ulong di = ulong(gm) * nu + ulong(gn);
                float v = c_coop[i];
                if (OUT_F32) {
                    ((device float*)y_void)[di] = v;
                } else {
                    device bfloat* yb = (device bfloat*)y_void;
                    yb[di] = (p.add_inplace != 0u) ? bfloat(float(yb[di]) + v) : bfloat(v);
                }
            }
        }
    }
}

template <uint BM, uint BN, uint BK>
static inline void grouped_nvfp4_m4_run(
    device const bfloat* x,
    device const uchar* w,
    device const uchar* sc,
    device bfloat* y,
    constant LaminarGroupedNvfp4M4Params& p,
    threadgroup half* lut,
    threadgroup bfloat* s_w_all,
    uint3 tgid,
    uint tid
) {
    init_tg_lut(lut, tid);

    uint g = tgid.z;
    uint m0 = tgid.y * BM;
    uint local_n0 = tgid.x * BN;
    if (g >= p.o_groups || m0 >= p.m || local_n0 >= p.o_rank) return;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    uint x_stride = p.o_groups * p.group_in;
    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(x_stride),
        dextents<int, 2>(int(x_stride), int(p.m - m0))
    );
    auto tB0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        s_w_all, dextents<int, 2>(BK, BN)
    );
    auto tB1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        s_w_all + BN * BK, dextents<int, 2>(BK, BN)
    );
    auto c_coop = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;
    }

    constexpr uint kThreadsPerRow = 128u / BN;
    constexpr uint kColsPerThread = BK / kThreadsPerRow;
    constexpr uint kBlksPerThread = kColsPerThread / 16u;
    uint w_row_l = tid / kThreadsPerRow;
    uint w_col_l = (tid % kThreadsPerRow) * kColsPerThread;
    uint local_row = local_n0 + w_row_l;
    uint out_row = g * p.o_rank + local_row;
    ulong w_stride = ulong(p.group_in) >> 1u;
    ulong s_stride = ulong(p.group_in) >> 4u;
    ulong w_row_base = ulong(out_row) * w_stride;
    ulong s_row_base = ulong(out_row) * s_stride;
    uint g_x_off = g * p.group_in;
    uint buf = 0u;

    for (uint k0 = 0u; k0 < p.group_in; k0 += BK) {
        threadgroup bfloat* s_w = s_w_all + buf * (BN * BK);
        uint k_col = k0 + w_col_l;
        threadgroup bfloat4* sw4 = (threadgroup bfloat4*)(&s_w[w_row_l * BK + w_col_l]);
        if (local_row < p.o_rank && k_col < p.group_in) {
            #pragma unroll
            for (uint b = 0u; b < kBlksPerThread; ++b) {
                uint kc = k_col + b * 16u;
                float sf = e4m3_to_f32(sc[s_row_base + ulong(kc >> 4u)]) * p.gs2;
                unpack16_to_bf4(w + w_row_base + ulong(kc >> 1u), sf, lut, sw4 + b * 4u);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < kColsPerThread / 4u; ++j) sw4[j] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tA0.slice(int(g_x_off + k0), 0);
        if (buf == 0u) op.run(tA, tB0, c_coop);
        else           op.run(tA, tB1, c_coop);
        buf ^= 1u;
    }

    ulong y_stride = ulong(p.o_groups) * ulong(p.o_rank);
    uint g_y_off = g * p.o_rank;
    #pragma clang loop unroll(full)
    for (int i = 0; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) {
            auto idx = c_coop.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint ln = local_n0 + uint(idx[0]);
            if (gm < p.m && ln < p.o_rank) {
                y[ulong(gm) * y_stride + ulong(g_y_off + ln)] = bfloat(c_coop[i]);
            }
        }
    }
}

template <uint BM, uint BN, uint BK>
static inline void nvfp4_gate_up_swiglu_m4_run(
    device const bfloat* x,
    device const uchar* w1,
    device const uchar* s1,
    device const uchar* w3,
    device const uchar* s3,
    device bfloat* y,
    constant LaminarNvfp4GateUpM4Params& p,
    threadgroup half* lut,
    threadgroup bfloat* s_wg,
    threadgroup bfloat* s_wu,
    uint2 tgid,
    uint tid
) {
    init_tg_lut(lut, tid);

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
    auto tBg = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        s_wg, dextents<int, 2>(BK, BN)
    );
    auto tBu = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        s_wu, dextents<int, 2>(BK, BN)
    );
    auto cg = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tBg), float>();
    auto cu = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tBu), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cg.get_capacity(); ++i) {
        if (cg.is_valid_element(i)) { cg[i] = 0.0f; cu[i] = 0.0f; }
    }

    constexpr uint kThreadsPerRow = 128u / BN;
    constexpr uint kColsPerThread = BK / kThreadsPerRow;
    constexpr uint kBlksPerThread = kColsPerThread / 16u;
    uint w_row_l = tid / kThreadsPerRow;
    uint w_col_l = (tid % kThreadsPerRow) * kColsPerThread;
    uint w_row_g = n0 + w_row_l;
    ulong w_stride = ulong(p.k) >> 1u;
    ulong s_stride = ulong(p.k) >> 4u;
    ulong w_row_base = ulong(w_row_g) * w_stride;
    ulong s_row_base = ulong(w_row_g) * s_stride;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        uint k_col = k0 + w_col_l;
        threadgroup bfloat4* dg4 = (threadgroup bfloat4*)(&s_wg[w_row_l * BK + w_col_l]);
        threadgroup bfloat4* du4 = (threadgroup bfloat4*)(&s_wu[w_row_l * BK + w_col_l]);
        if (w_row_g < p.n && k_col < p.k) {
            #pragma unroll
            for (uint b = 0u; b < kBlksPerThread; ++b) {
                uint kc = k_col + b * 16u;
                ulong si = s_row_base + ulong(kc >> 4u);
                ulong wi = w_row_base + ulong(kc >> 1u);
                float sf1 = e4m3_to_f32(s1[si]) * p.gs1;
                float sf3 = e4m3_to_f32(s3[si]) * p.gs3;
                unpack16_to_bf4(w1 + wi, sf1, lut, dg4 + b * 4u);
                unpack16_to_bf4(w3 + wi, sf3, lut, du4 + b * 4u);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < kColsPerThread / 4u; ++j) {
                dg4[j] = bfloat4(0.0bf);
                du4[j] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tA0.slice(int(k0), 0);
        op.run(tA, tBg, cg);
        op.run(tA, tBu, cu);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ulong nu = ulong(p.n);
    #pragma clang loop unroll(full)
    for (int i = 0; i < cg.get_capacity(); ++i) {
        if (cg.is_valid_element(i)) {
            auto idx = cg.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < p.m && gn < p.n) {
                float gc = (p.limit > 0.0f) ? min(cg[i], p.limit) : cg[i];
                float uc = (p.limit > 0.0f) ? clamp(cu[i], -p.limit, p.limit) : cu[i];
                y[ulong(gm) * nu + ulong(gn)] = bfloat((gc * sigmoid_f32(gc)) * uc);
            }
        }
    }
}

} // namespace laminar_m4_nvfp4_fast

kernel void laminar_nvfp4_gemm_m4_64x32x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* sc [[buffer(2)]],
    device void* y_void [[buffer(3)]],
    constant LaminarNvfp4GemmM4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half lut[16];
    threadgroup bfloat s_w_all[2 * 32 * 64];
    laminar_m4_nvfp4_fast::nvfp4_gemm_m4_run<64u, 32u, 64u, false>(
        x, w, sc, y_void, p, lut, s_w_all, tgid, tid
    );
}

kernel void laminar_nvfp4_gemm_m4_128x64x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* sc [[buffer(2)]],
    device void* y_void [[buffer(3)]],
    constant LaminarNvfp4GemmM4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half lut[16];
    threadgroup bfloat s_w_all[2 * 64 * 64];
    laminar_m4_nvfp4_fast::nvfp4_gemm_m4_run<128u, 64u, 64u, false>(
        x, w, sc, y_void, p, lut, s_w_all, tgid, tid
    );
}

kernel void laminar_nvfp4_gemm_m4_64x32x64_f32(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* sc [[buffer(2)]],
    device void* y_void [[buffer(3)]],
    constant LaminarNvfp4GemmM4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half lut[16];
    threadgroup bfloat s_w_all[2 * 32 * 64];
    laminar_m4_nvfp4_fast::nvfp4_gemm_m4_run<64u, 32u, 64u, true>(
        x, w, sc, y_void, p, lut, s_w_all, tgid, tid
    );
}

kernel void laminar_nvfp4_gemm_m4_64x32x64_rope(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* sc [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    device const float* cos_tbl [[buffer(4)]],
    device const float* sin_tbl [[buffer(5)]],
    device const uint* pos_ids [[buffer(6)]],
    constant LaminarNvfp4GemmM4RopeParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half lut[16];
    laminar_m4_nvfp4_fast::init_tg_lut(lut, tid);

    constexpr uint BM = 64u;
    constexpr uint BN = 32u;
    constexpr uint BK = 64u;
    uint m0 = tgid.y * BM;
    uint n0 = tgid.x * BN;
    if (m0 >= p.m || n0 >= p.n) return;

    threadgroup bfloat s_w_all[2 * BN * BK];
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(p.m - m0))
    );
    auto tB0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        s_w_all, dextents<int, 2>(BK, BN)
    );
    auto tB1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(
        s_w_all + BN * BK, dextents<int, 2>(BK, BN)
    );
    auto c_coop = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) c_coop[i] = 0.0f;
    }

    uint w_row_l = tid >> 2u;
    uint w_col_l = (tid & 3u) * 16u;
    uint w_row_g = n0 + w_row_l;
    ulong w_stride = ulong(p.k) >> 1u;
    ulong s_stride = ulong(p.k) >> 4u;
    ulong w_row_base = ulong(w_row_g) * w_stride;
    ulong s_row_base = ulong(w_row_g) * s_stride;
    uint buf = 0u;

    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        threadgroup bfloat* s_w = s_w_all + buf * (BN * BK);
        uint k_col = k0 + w_col_l;
        threadgroup bfloat4* sw4 = (threadgroup bfloat4*)(&s_w[w_row_l * BK + w_col_l]);
        if (w_row_g < p.n && k_col < p.k) {
            float sf = laminar_m4_nvfp4_fast::e4m3_to_f32(sc[s_row_base + ulong(k_col >> 4u)]) * p.gs2;
            laminar_m4_nvfp4_fast::unpack16_to_bf4(w + w_row_base + ulong(k_col >> 1u), sf, lut, sw4);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) sw4[j] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tA0.slice(int(k0), 0);
        if (buf == 0u) op.run(tA, tB0, c_coop);
        else           op.run(tA, tB1, c_coop);
        buf ^= 1u;
    }

    uint d_in_head = n0 % p.head_dim;
    uint rope_start = p.head_dim - p.rope_dim;
    ulong nu = ulong(p.n);
    if (p.rope_dim > 0u && d_in_head >= rope_start) {
        threadgroup float* s_out = (threadgroup float*)(s_w_all);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (int i = 0; i < c_coop.get_capacity(); ++i) {
            if (c_coop.is_valid_element(i)) {
                auto idx = c_coop.get_multidimensional_index(i);
                s_out[uint(idx[1]) * BN + uint(idx[0])] = c_coop[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint half_rope = p.rope_dim >> 1u;
        uint pair_base = (d_in_head - rope_start) >> 1u;
        for (uint p_idx = tid; p_idx < BM * (BN >> 1u); p_idx += 128u) {
            uint lm = p_idx >> 4u;
            uint lp = p_idx & 15u;
            uint gm = m0 + lm;
            uint gn = n0 + lp * 2u;
            if (gm < p.m && gn + 1u < p.n) {
                uint pos = pos_ids[gm];
                ulong ro = ulong(pos) * ulong(half_rope) + ulong(pair_base + lp);
                float cv = cos_tbl[ro];
                float sv = sin_tbl[ro];
                float x0 = s_out[lm * BN + lp * 2u];
                float x1 = s_out[lm * BN + lp * 2u + 1u];
                ulong di = ulong(gm) * nu + ulong(gn);
                y[di]       = bfloat(x0 * cv - x1 * sv);
                y[di + 1ul] = bfloat(x0 * sv + x1 * cv);
            }
        }
    } else {
        #pragma clang loop unroll(full)
        for (int i = 0; i < c_coop.get_capacity(); ++i) {
            if (c_coop.is_valid_element(i)) {
                auto idx = c_coop.get_multidimensional_index(i);
                uint gm = m0 + uint(idx[1]);
                uint gn = n0 + uint(idx[0]);
                if (gm < p.m && gn < p.n) {
                    y[ulong(gm) * nu + ulong(gn)] = bfloat(c_coop[i]);
                }
            }
        }
    }
}

kernel void laminar_grouped_nvfp4_m4_64x32x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* sc [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant LaminarGroupedNvfp4M4Params& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half lut[16];
    threadgroup bfloat s_w_all[2 * 32 * 64];
    laminar_m4_nvfp4_fast::grouped_nvfp4_m4_run<64u, 32u, 64u>(
        x, w, sc, y, p, lut, s_w_all, tgid, tid
    );
}

kernel void laminar_grouped_nvfp4_m4_128x64x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* sc [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant LaminarGroupedNvfp4M4Params& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half lut[16];
    threadgroup bfloat s_w_all[2 * 64 * 64];
    laminar_m4_nvfp4_fast::grouped_nvfp4_m4_run<128u, 64u, 64u>(
        x, w, sc, y, p, lut, s_w_all, tgid, tid
    );
}

kernel void laminar_nvfp4_gate_up_swiglu_m4_64x32x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w1 [[buffer(1)]],
    device const uchar* s1 [[buffer(2)]],
    device const uchar* w3 [[buffer(3)]],
    device const uchar* s3 [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant LaminarNvfp4GateUpM4Params& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half lut[16];
    threadgroup bfloat s_wg[32 * 64];
    threadgroup bfloat s_wu[32 * 64];
    laminar_m4_nvfp4_fast::nvfp4_gate_up_swiglu_m4_run<64u, 32u, 64u>(
        x, w1, s1, w3, s3, y, p, lut, s_wg, s_wu, tgid, tid
    );
}

kernel void laminar_nvfp4_gate_up_swiglu_m4_128x64x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w1 [[buffer(1)]],
    device const uchar* s1 [[buffer(2)]],
    device const uchar* w3 [[buffer(3)]],
    device const uchar* s3 [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant LaminarNvfp4GateUpM4Params& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half lut[16];
    threadgroup bfloat s_wg[64 * 64];
    threadgroup bfloat s_wu[64 * 64];
    laminar_m4_nvfp4_fast::nvfp4_gate_up_swiglu_m4_run<128u, 64u, 64u>(
        x, w1, s1, w3, s3, y, p, lut, s_wg, s_wu, tgid, tid
    );
}

#endif
";

/// Emits all canonical MSL 3.1+ `4r`/`2r` `threadgroup` LUT NVFP4 kernels (`t1..t8`) and
/// guarded Apple10 Metal 4 (`mpp::tensor_ops::matmul2d`) NVFP4 prefill kernels into `out`.
#[expect(
    clippy::too_many_lines,
    reason = "Stamps t1..t8 MSL entry wrappers for BF16/F32/RoPE/grouped/Gate+Up NVFP4 fast paths."
)]
pub(super) fn emit_metal4_nvfp4_fast_kernels(out: &mut String) {
    out.push_str(METAL4_NVFP4_FAST_HELPERS);
    for (suffix, out_f32) in [("bf16", "false"), ("f32", "true")] {
        for nt in 1u32..=8u32 {
            let fn_name = if nt < 8 {
                "nvfp4_gemm_4r_tg_run"
            } else {
                "nvfp4_gemm_2r_tg_run"
            };
            let _ = write!(
                out,
                r"
kernel void laminar_nvfp4_gemm_4r_h4_{suffix}_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device void* y_void [[buffer(3)]],
    constant LaminarNvfp4Gemm4rParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup half lut[16];
    laminar_m4_nvfp4_fast::{fn_name}<{nt}u, {out_f32}>(
        x, w, scale, y_void, p, lut, tgid, tid, sg, lane
    );
}}
"
            );
        }
    }
    for nt in 1u32..=8u32 {
        let fn_name = if nt < 8 {
            "nvfp4_gemm_4r_rope_tg_run"
        } else {
            "nvfp4_gemm_2r_rope_tg_run"
        };
        let _ = write!(
            out,
            r"
kernel void laminar_nvfp4_gemm_4r_h4_rope_bf16_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    device const float* cos_tbl [[buffer(4)]],
    device const float* sin_tbl [[buffer(5)]],
    device const uint* pos_ids [[buffer(6)]],
    constant LaminarNvfp4Gemm4rRopeParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup half lut[16];
    laminar_m4_nvfp4_fast::{fn_name}<{nt}u>(
        x, w, scale, y, cos_tbl, sin_tbl, pos_ids, p, lut, tgid, tid, sg, lane
    );
}}
"
        );
    }
    for nt in 1u32..=8u32 {
        let fn_name = if nt < 8 {
            "grouped_nvfp4_4r_tg_run"
        } else {
            "grouped_nvfp4_2r_tg_run"
        };
        let _ = write!(
            out,
            r"
kernel void laminar_grouped_nvfp4_4r_h4_bf16_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant LaminarGroupedNvfp44rParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup half lut[16];
    laminar_m4_nvfp4_fast::{fn_name}<{nt}u>(
        x, w, scale, y, p, lut, tgid, tid, sg, lane
    );
}}
"
        );
    }
    for nt in 1u32..=8u32 {
        let _ = write!(
            out,
            r"
kernel void laminar_nvfp4_gate_up_swiglu_2r_h4_bf16_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w1 [[buffer(1)]],
    device const uchar* s1 [[buffer(2)]],
    device const uchar* w3 [[buffer(3)]],
    device const uchar* s3 [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant LaminarNvfp4GateUp2rParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup half lut[16];
    laminar_m4_nvfp4_fast::nvfp4_gate_up_swiglu_2r_tg_run<{nt}u>(
        x, w1, s1, w3, s3, y, p, lut, tgid, tid, sg, lane
    );
}}
"
        );
    }
    out.push_str(METAL4_NVFP4_M4_KERNELS);
}
