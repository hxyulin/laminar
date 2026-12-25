//! Apple10 Metal 4 (`__METAL_VERSION__ >= 400`, `mpp::tensor_ops::matmul2d`) & MSL 3.1+
//! high-bandwidth kernels for:
//!
//! 1. **Single-Stream & Batched NVFP4 LM Head (`FP32` logits + `out_mul` + `softcap`)**:
//!    - `laminar_lm_head_nvfp4_f32_fast_m1`: Zero-FP4-LUT bitwise ALU E2M1 × `kE4m3PosH32[128]`
//!      (`32l2r_256`, `tg=256`, `grid=[ceil(vocab/16), 1, 1]`, zero TGEMEM, ~569 GB/s on M5 Max).
//!    - `laminar_lm_head_nvfp4_f32_fast_m2_8`: Metal 4 Neural Accelerator `8x16x64` Split-K
//!      (`NSG=6`, `tg=192`, `grid=[ceil(vocab/16), ceil(m/8), 1]`, bank-conflict-free `LD=72`,
//!      ~463–475 GB/s across `M=2..8` on M5 Max).
//! 2. **Vectorized Single-TG FP32 Greedy Argmax**:
//!    - `laminar_argmax_f32_fast_f4`: `tg=1024`, `grid=[n_rows, 1, 1]`, 16B `float4` loads +
//!      hardware `simd_max` / `simd_min` deterministic lowest-index tie-breaking (~9 µs on 120K vocab).
//! 3. **High-Bandwidth Prefill Routed INT4-G128 MoE CSR (`Metal 4`)**:
//!    - `laminar_moe_int4_g128_gu_csr_m4_fast`: 4-SG Split-K `BMx16x64` (`grid=[ceil(I/16), num_u, 1]`,
//!      `tg=128`), adaptive `BM=8` (`cnt <= 8`) / `BM=16` (`cnt > 8`), bank-conflict-free
//!      `LD_X=72` & `LD_W=72`, `half` weight staging, hoisted per-row activation pointers,
//!      16B `uint4` loads with safe 8B `uint2` & non-64 tail fallback (~450–491 GB/s on M5 Max).
//!    - `laminar_moe_int4_g128_dn_csr_m4_fast`: 4-SG Split-K `BMx16x64` × `R=2` (`BN=32`,
//!      `grid=[ceil(H/32), num_u, 1]`, `tg=128`), 2× `s_h` reuse with zero extra TGEMEM, adaptive
//!      `BM=8/16`, `LD_X=72` & `LD_W=72`, `uint4` fast path + safe `uint2` fallback (~428–450 GB/s).

const PREFILL_LM_NVFP4_HELPERS_MSL: &str = r"
// --- Laminar Apple10 Fast NVFP4 LM Head (Zero-FP4-LUT ALU + Metal 4 8x16x64 Split-K) ---
namespace laminar_m4_prefill_lm {

struct LmHeadNvfp4Params {
    float gs2;
    float out_mul;
    float softcap;
    uint m;
    uint vocab;
    uint k;
};

// Pre-scaled positive E4M3FN LUT (32 * sf <= 14336.0h -> safe under MTLMathModeFast).
constant half kE4m3PosH32[128] = {
    0.0h, 0.0625h, 0.125h, 0.1875h, 0.25h, 0.3125h, 0.375h, 0.4375h,
    0.5h, 0.5625h, 0.625h, 0.6875h, 0.75h, 0.8125h, 0.875h, 0.9375h,
    1.0h, 1.125h, 1.25h, 1.375h, 1.5h, 1.625h, 1.75h, 1.875h,
    2.0h, 2.25h, 2.5h, 2.75h, 3.0h, 3.25h, 3.5h, 3.75h,
    4.0h, 4.5h, 5.0h, 5.5h, 6.0h, 6.5h, 7.0h, 7.5h,
    8.0h, 9.0h, 10.0h, 11.0h, 12.0h, 13.0h, 14.0h, 15.0h,
    16.0h, 18.0h, 20.0h, 22.0h, 24.0h, 26.0h, 28.0h, 30.0h,
    32.0h, 36.0h, 40.0h, 44.0h, 48.0h, 52.0h, 56.0h, 60.0h,
    64.0h, 72.0h, 80.0h, 88.0h, 96.0h, 104.0h, 112.0h, 120.0h,
    128.0h, 144.0h, 160.0h, 176.0h, 192.0h, 208.0h, 224.0h, 240.0h,
    256.0h, 288.0h, 320.0h, 352.0h, 384.0h, 416.0h, 448.0h, 480.0h,
    512.0h, 576.0h, 640.0h, 704.0h, 768.0h, 832.0h, 896.0h, 960.0h,
    1024.0h, 1152.0h, 1280.0h, 1408.0h, 1536.0h, 1664.0h, 1792.0h, 1920.0h,
    2048.0h, 2304.0h, 2560.0h, 2816.0h, 3072.0h, 3328.0h, 3584.0h, 3840.0h,
    4096.0h, 4608.0h, 5120.0h, 5632.0h, 6144.0h, 6656.0h, 7168.0h, 7680.0h,
    8192.0h, 9216.0h, 10240.0h, 11264.0h, 12288.0h, 13312.0h, 14336.0h, 0.0h,
};

static inline half e4m3_h128(uchar u) {
    half v = kE4m3PosH32[u & 0x7fu];
    return (u & 0x80u) ? -v : v;
}

static inline half4 decode_e2m1_raw(uint w16) {
    ushort4 u = ushort4(
        ushort(((w16 & 0x0008u) << 12u) | ((w16 & 0x0007u) << 9u)),
        ushort(((w16 & 0x0080u) << 8u)  | ((w16 & 0x0070u) << 5u)),
        ushort(((w16 & 0x0800u) << 4u)  | ((w16 & 0x0700u) << 1u)),
        ushort((w16 & 0x8000u)          | ((w16 & 0x7000u) >> 3u))
    );
    return as_type<half4>(u);
}

static inline float apply_lm_epilogue(float s, float scale, float softcap) {
    float v = s * scale;
    if (softcap > 0.0f) {
        v = softcap * tanh(v / softcap);
    }
    return v;
}

} // namespace laminar_m4_prefill_lm

// === Zero-FP4-LUT M=1 NVFP4 LM Head (32l2r, tg=256, grid=[ceil(vocab/16), 1, 1]) ===
[[max_total_threads_per_threadgroup(256)]]
kernel void laminar_lm_head_nvfp4_f32_fast_m1(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w_u8 [[buffer(1)]],
    device const uchar* sc_u8 [[buffer(2)]],
    device float* logits_f32 [[buffer(3)]],
    constant laminar_m4_prefill_lm::LmHeadNvfp4Params& p [[buffer(4)]],
    uint tid_g [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint r0 = (tid_g * 8u + sg) * 2u;
    if (r0 >= p.vocab || p.m == 0u) return;
    bool ok1 = (r0 + 1u) < p.vocab;
    uint r1 = ok1 ? (r0 + 1u) : r0;

    ulong k_packed = ulong(p.k) >> 1u;
    ulong k_sc = ulong(p.k) >> 4u;
    device const uchar* wp0 = w_u8 + ulong(r0) * k_packed;
    device const uchar* wp1 = w_u8 + ulong(r1) * k_packed;
    device const uchar* sp0 = sc_u8 + ulong(r0) * k_sc;
    device const uchar* sp1 = sc_u8 + ulong(r1) * k_sc;

    float a0 = 0.0f, a1 = 0.0f;
    bool align16 = ((p.k & 31u) == 0u)
                && (((ulong(w_u8) | k_packed) & 15ul) == 0ul)
                && (((ulong(sc_u8) | k_sc) & 1ul) == 0ul);
    if (align16) {
        device const uint4* w0 = reinterpret_cast<device const uint4*>(wp0);
        device const uint4* w1 = reinterpret_cast<device const uint4*>(wp1);
        device const uchar2* s0 = reinterpret_cast<device const uchar2*>(sp0);
        device const uchar2* s1 = reinterpret_cast<device const uchar2*>(sp1);
        uint k32 = p.k >> 5u;
        for (uint i = lane; i < k32; i += 32u) {
            device const bfloat4* xp = reinterpret_cast<device const bfloat4*>(x + ulong(i) * 32ul);
            float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            float4 x4 = float4(xp[4]), x5 = float4(xp[5]), x6 = float4(xp[6]), x7 = float4(xp[7]);
            uint4 v0 = w0[i];
            uchar2 sc0 = s0[i];
            half h0a = laminar_m4_prefill_lm::e4m3_h128(sc0.x);
            half h0b = laminar_m4_prefill_lm::e4m3_h128(sc0.y);
            a0 += (dot(x0, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v0.x) * h0a))
                 + dot(x1, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v0.x >> 16u) * h0a)))
                + (dot(x2, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v0.y) * h0a))
                 + dot(x3, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v0.y >> 16u) * h0a)))
                + (dot(x4, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v0.z) * h0b))
                 + dot(x5, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v0.z >> 16u) * h0b)))
                + (dot(x6, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v0.w) * h0b))
                 + dot(x7, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v0.w >> 16u) * h0b)));

            uint4 v1 = w1[i];
            uchar2 sc1 = s1[i];
            half h1a = laminar_m4_prefill_lm::e4m3_h128(sc1.x);
            half h1b = laminar_m4_prefill_lm::e4m3_h128(sc1.y);
            a1 += (dot(x0, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v1.x) * h1a))
                 + dot(x1, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v1.x >> 16u) * h1a)))
                + (dot(x2, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v1.y) * h1a))
                 + dot(x3, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v1.y >> 16u) * h1a)))
                + (dot(x4, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v1.z) * h1b))
                 + dot(x5, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v1.z >> 16u) * h1b)))
                + (dot(x6, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v1.w) * h1b))
                 + dot(x7, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v1.w >> 16u) * h1b)));
        }
    } else {
        device const uint2* w0 = reinterpret_cast<device const uint2*>(wp0);
        device const uint2* w1 = reinterpret_cast<device const uint2*>(wp1);
        uint k16 = p.k >> 4u;
        for (uint i = lane; i < k16; i += 32u) {
            device const bfloat4* xp = reinterpret_cast<device const bfloat4*>(x + ulong(i) * 16ul);
            float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            uint2 v0 = w0[i];
            half h0 = laminar_m4_prefill_lm::e4m3_h128(sp0[i]);
            a0 += (dot(x0, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v0.x) * h0))
                 + dot(x1, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v0.x >> 16u) * h0)))
                + (dot(x2, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v0.y) * h0))
                 + dot(x3, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v0.y >> 16u) * h0)));

            uint2 v1 = w1[i];
            half h1 = laminar_m4_prefill_lm::e4m3_h128(sp1[i]);
            a1 += (dot(x0, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v1.x) * h1))
                 + dot(x1, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v1.x >> 16u) * h1)))
                + (dot(x2, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v1.y) * h1))
                 + dot(x3, float4(laminar_m4_prefill_lm::decode_e2m1_raw(v1.y >> 16u) * h1)));
        }
    }

    float v0 = simd_sum(a0);
    float v1 = simd_sum(a1);
    float scale = 512.0f * p.gs2 * p.out_mul;
    if (lane == 0u) {
        logits_f32[r0] = laminar_m4_prefill_lm::apply_lm_epilogue(v0, scale, p.softcap);
        if (ok1) logits_f32[r1] = laminar_m4_prefill_lm::apply_lm_epilogue(v1, scale, p.softcap);
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// === Metal 4 ALU 8x16x64 Split-K NVFP4 LM Head (M=2..8+, NSG=6, tg=192, grid=[ceil(V/16), ceil(M/8), 1]) ===
[[max_total_threads_per_threadgroup(192)]]
kernel void laminar_lm_head_nvfp4_f32_fast_m2_8(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w_u8 [[buffer(1)]],
    device const uchar* sc_u8 [[buffer(2)]],
    device float* logits_f32 [[buffer(3)]],
    constant laminar_m4_prefill_lm::LmHeadNvfp4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint NSG = 6u;
    constexpr uint LD = 72u;
    uint n0 = tgid.x * 16u;
    uint m0 = tgid.y * 8u;
    if (n0 >= p.vocab || m0 >= p.m) return;
    uint m_rem = min(8u, p.m - m0);

    ulong k_u64 = ulong(p.k);
    ulong k_packed = k_u64 >> 1u;
    ulong k_sc = k_u64 >> 4u;
    uint k_tiles = (p.k + 63u) >> 6u;

    threadgroup half s_w[NSG * 16u * LD];
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        8, 16, 64, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * k_u64,
        dextents<int, 2>(int(p.k), int(m_rem))
    );
    threadgroup half* my_w = s_w + sgitg * (16u * LD);
    auto tB = tensor<threadgroup half, extents<int, LD, 16>, tensor_inline>(
        my_w, extents<int, LD, 16>()
    );
    auto acc = op.template get_destination_cooperative_tensor<
        decltype(tA0.slice(0, 0)), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) acc[i] = 0.0f;
    }

    uint r_off = lane >> 1u;
    uint g_half = lane & 1u;
    uint row = n0 + r_off;
    bool row_ok = (row < p.vocab);
    device const uchar* w_row = w_u8 + ulong(row_ok ? row : 0u) * k_packed;
    device const uchar* s_row = sc_u8 + ulong(row_ok ? row : 0u) * k_sc;
    threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(my_w + r_off * LD + g_half * 32u);

    bool fast_u4 = ((p.k & 63u) == 0u)
                && (((ulong(w_u8) | k_packed) & 15ul) == 0ul)
                && (((ulong(sc_u8) | k_sc) & 1ul) == 0ul);
    if (fast_u4) {
        for (uint kt = sgitg; kt < k_tiles; kt += NSG) {
            uint k0 = kt << 6u;
            if (row_ok) {
                uint kc = k0 + g_half * 32u;
                uint4 wv = *reinterpret_cast<device const uint4*>(w_row + ulong(kc >> 1u));
                uchar2 sc2 = *reinterpret_cast<device const uchar2*>(s_row + ulong(kc >> 4u));
                half s0 = laminar_m4_prefill_lm::e4m3_h128(sc2.x);
                half s1 = laminar_m4_prefill_lm::e4m3_h128(sc2.y);
                dst4[0] = laminar_m4_prefill_lm::decode_e2m1_raw(wv.x) * s0;
                dst4[1] = laminar_m4_prefill_lm::decode_e2m1_raw(wv.x >> 16u) * s0;
                dst4[2] = laminar_m4_prefill_lm::decode_e2m1_raw(wv.y) * s0;
                dst4[3] = laminar_m4_prefill_lm::decode_e2m1_raw(wv.y >> 16u) * s0;
                dst4[4] = laminar_m4_prefill_lm::decode_e2m1_raw(wv.z) * s1;
                dst4[5] = laminar_m4_prefill_lm::decode_e2m1_raw(wv.z >> 16u) * s1;
                dst4[6] = laminar_m4_prefill_lm::decode_e2m1_raw(wv.w) * s1;
                dst4[7] = laminar_m4_prefill_lm::decode_e2m1_raw(wv.w >> 16u) * s1;
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) dst4[j] = half4(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto tA = tA0.slice(int(k0), 0);
            op.run(tA, tB, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint kt = sgitg; kt < k_tiles; kt += NSG) {
            uint k0 = kt << 6u;
            uint k_base = k0 + g_half * 32u;
            #pragma unroll
            for (uint blk = 0u; blk < 2u; ++blk) {
                uint kb = k_base + blk * 16u;
                threadgroup half4* bdst = dst4 + blk * 4u;
                if (row_ok && kb < p.k) {
                    uint2 wv = *reinterpret_cast<device const uint2*>(w_row + ulong(kb >> 1u));
                    half s0 = laminar_m4_prefill_lm::e4m3_h128(s_row[kb >> 4u]);
                    bdst[0] = laminar_m4_prefill_lm::decode_e2m1_raw(wv.x) * s0;
                    bdst[1] = laminar_m4_prefill_lm::decode_e2m1_raw(wv.x >> 16u) * s0;
                    bdst[2] = laminar_m4_prefill_lm::decode_e2m1_raw(wv.y) * s0;
                    bdst[3] = laminar_m4_prefill_lm::decode_e2m1_raw(wv.y >> 16u) * s0;
                } else {
                    bdst[0] = half4(0.0h);
                    bdst[1] = half4(0.0h);
                    bdst[2] = half4(0.0h);
                    bdst[3] = half4(0.0h);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto tA = tA0.slice(int(k0), 0);
            op.run(tA, tB, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* s_red = reinterpret_cast<threadgroup float*>(s_w);
    auto tC = tensor<threadgroup float, extents<int, 16, 8>, tensor_inline>(
        s_red + sgitg * 128u, extents<int, 16, 8>()
    );
    acc.store(tC);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lid = sgitg * 32u + lane;
    if (lid < 128u) {
        uint tm = lid >> 4u;
        uint tn = lid & 15u;
        uint out_row = n0 + tn;
        if (tm < m_rem && out_row < p.vocab) {
            float sum = 0.0f;
            #pragma unroll
            for (uint sg = 0u; sg < NSG; ++sg) sum += s_red[sg * 128u + lid];
            logits_f32[ulong(m0 + tm) * ulong(p.vocab) + ulong(out_row)] =
                laminar_m4_prefill_lm::apply_lm_epilogue(sum, 512.0f * p.gs2 * p.out_mul, p.softcap);
        }
    }
}
#endif
";

const PREFILL_MOE_ARGMAX_FAST_MSL: &str = r"
// --- Laminar Apple10 Fast Vectorized ArgmaxF32 & Split-K INT4-G128 MoE CSR Prefill ---
namespace laminar_m4_prefill_moe {

struct ArgmaxF32Params {
    uint n_rows;
    uint vocab;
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

static inline float swiglu_act(float g, float u, float lim) {
    if (lim > 0.0f) {
        g = min(g, lim);
        u = clamp(u, -lim, lim);
    }
    return (g / (1.0f + exp(-g))) * u;
}

static inline void unpack_q4_u1_h4(uint w, half sc, threadgroup half4* dst) {
    ushort4 a = ushort4((w & 0xfu) | 0x6400u, ((w >> 4u) & 0xfu) | 0x6400u,
                        ((w >> 8u) & 0xfu) | 0x6400u, ((w >> 12u) & 0xfu) | 0x6400u);
    ushort4 b = ushort4(((w >> 16u) & 0xfu) | 0x6400u, ((w >> 20u) & 0xfu) | 0x6400u,
                        ((w >> 24u) & 0xfu) | 0x6400u, (w >> 28u) | 0x6400u);
    dst[0] = (as_type<half4>(a) - half4(1032.0h)) * sc;
    dst[1] = (as_type<half4>(b) - half4(1032.0h)) * sc;
}

static inline void unpack_q4_u4_h4(uint4 w, half sc, threadgroup half4* dst) {
    unpack_q4_u1_h4(w.x, sc, dst + 0u);
    unpack_q4_u1_h4(w.y, sc, dst + 2u);
    unpack_q4_u1_h4(w.z, sc, dst + 4u);
    unpack_q4_u1_h4(w.w, sc, dst + 6u);
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
template <uint BM>
static inline void moe_int4_gu_csr_m4_fast_body(
    device const bfloat* x,
    device const uint* gu_p,
    device const bfloat* gu_s,
    device const uint* srt,
    device bfloat* y,
    threadgroup bfloat* s_x,
    threadgroup half* s_w,
    threadgroup uint* s_slot,
    MoeInt4GuParams p,
    uint lo,
    uint cnt,
    uint eid,
    uint n0,
    uint tid,
    uint sgitg,
    uint lane
) {
    constexpr uint LD_X = 72u;
    constexpr uint LD_W = 72u;
    uint kw = p.hidden_dim >> 3u;
    uint kg = (p.hidden_dim + 127u) >> 7u;
    ulong two_i = ulong(p.inter_dim) * 2ul;
    uint k_tiles = (p.hidden_dim + 63u) >> 6u;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, 16u, 64u, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    threadgroup bfloat* my_x = s_x + sgitg * (BM * LD_X);
    threadgroup half* my_w = s_w + sgitg * (16u * LD_W);
    auto tA = tensor<threadgroup bfloat, extents<int, LD_X, BM>, tensor_inline>(
        my_x, extents<int, LD_X, BM>()
    );
    auto tB = tensor<threadgroup half, extents<int, LD_W, 16>, tensor_inline>(
        my_w, extents<int, LD_W, 16>()
    );

    uint r_off = lane >> 1u;
    uint g_half = lane & 1u;
    uint col = n0 + r_off;
    bool col_ok = (col < p.inter_dim);
    ulong gr = ulong(eid) * two_i + ulong(col_ok ? col : 0u);
    ulong ur = gr + ulong(p.inter_dim);
    device const uint* gw_base = gu_p + gr * ulong(kw);
    device const uint* uw_base = gu_p + ur * ulong(kw);
    device const bfloat* gs = gu_s + gr * ulong(kg);
    device const bfloat* us = gu_s + ur * ulong(kg);
    threadgroup half4* dstw = reinterpret_cast<threadgroup half4*>(my_w + r_off * LD_W + g_half * 32u);

    constexpr uint X_REPS = BM / 8u;
    uint xr0 = lane >> 2u;
    uint xc = (lane & 3u) * 16u;

    bool fast_u4 = ((p.hidden_dim & 63u) == 0u)
                && (((ulong(gu_p) | (ulong(kw) << 2u)) & 15ul) == 0ul)
                && (((ulong(x) | (ulong(p.hidden_dim) << 1u)) & 15ul) == 0ul);

    for (uint ti = 0u; ti < cnt; ti += BM) {
        uint bm = min(BM, cnt - ti);
        if (tid < BM) s_slot[tid] = (tid < bm) ? srt[lo + ti + tid] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const bfloat* x_ptr[X_REPS];
        bool x_ok[X_REPS];
        #pragma unroll
        for (uint rep = 0u; rep < X_REPS; ++rep) {
            uint r = xr0 + rep * 8u;
            x_ok[rep] = (r < bm);
            if (x_ok[rep]) {
                x_ptr[rep] = x + ulong(s_slot[r] / p.topk) * ulong(p.hidden_dim) + ulong(xc);
            } else {
                x_ptr[rep] = x;
                threadgroup uint4* dx = reinterpret_cast<threadgroup uint4*>(my_x + r * LD_X + xc);
                dx[0] = uint4(0u);
                dx[1] = uint4(0u);
            }
        }
        if (!col_ok) {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) dstw[j] = half4(0.0h);
        }

        auto cg = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        auto cu = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cg.get_capacity(); ++i) {
            if (cg.is_valid_element(i)) { cg[i] = 0.0f; cu[i] = 0.0f; }
        }

        if (fast_u4) {
            device const uint4* gw4 = reinterpret_cast<device const uint4*>(gw_base);
            device const uint4* uw4 = reinterpret_cast<device const uint4*>(uw_base);
            for (uint kt = sgitg; kt < k_tiles; kt += 4u) {
                uint k0 = kt << 6u;
                #pragma unroll
                for (uint rep = 0u; rep < X_REPS; ++rep) {
                    if (x_ok[rep]) {
                        uint r = xr0 + rep * 8u;
                        threadgroup uint4* dx = reinterpret_cast<threadgroup uint4*>(my_x + r * LD_X + xc);
                        device const uint4* xp = reinterpret_cast<device const uint4*>(x_ptr[rep] + ulong(k0));
                        dx[0] = xp[0];
                        dx[1] = xp[1];
                    }
                }
                uint wi4 = (k0 >> 5u) + g_half;
                uint grp = k0 >> 7u;
                uint4 uw_v = uint4(0u);
                half usc = half(0.0h);
                if (col_ok) {
                    uint4 gw_v = gw4[wi4];
                    uw_v = uw4[wi4];
                    half gsc = half(float(gs[grp]));
                    usc = half(float(us[grp]));
                    unpack_q4_u4_h4(gw_v, gsc, dstw);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA, tB, cg);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (col_ok) {
                    unpack_q4_u4_h4(uw_v, usc, dstw);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA, tB, cu);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            for (uint kt = sgitg; kt < k_tiles; kt += 4u) {
                uint k0 = kt << 6u;
                #pragma unroll
                for (uint rep = 0u; rep < X_REPS; ++rep) {
                    if (x_ok[rep]) {
                        uint r = xr0 + rep * 8u;
                        threadgroup bfloat* dx = my_x + r * LD_X + xc;
                        #pragma unroll
                        for (uint j = 0u; j < 16u; ++j) {
                            uint gk = k0 + xc + j;
                            dx[j] = (gk < p.hidden_dim) ? x_ptr[rep][ulong(k0 + j)] : bfloat(0.0bf);
                        }
                    }
                }
                uint k_base = k0 + g_half * 32u;
                uint uw_s[4] = { 0u, 0u, 0u, 0u };
                half usc_s[4] = { half(0.0h), half(0.0h), half(0.0h), half(0.0h) };
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    uint kb = k_base + j * 8u;
                    threadgroup half4* bdst = dstw + j * 2u;
                    if (col_ok && kb + 8u <= p.hidden_dim) {
                        uint wi = kb >> 3u;
                        uint grp = kb >> 7u;
                        uint gv = gw_base[wi];
                        half gsc = half(float(gs[grp]));
                        uw_s[j] = uw_base[wi];
                        usc_s[j] = half(float(us[grp]));
                        unpack_q4_u1_h4(gv, gsc, bdst);
                    } else {
                        bdst[0] = half4(0.0h);
                        bdst[1] = half4(0.0h);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA, tB, cg);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (col_ok) {
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        uint kb = k_base + j * 8u;
                        threadgroup half4* bdst = dstw + j * 2u;
                        if (kb + 8u <= p.hidden_dim) {
                            unpack_q4_u1_h4(uw_s[j], usc_s[j], bdst);
                        } else {
                            bdst[0] = half4(0.0h);
                            bdst[1] = half4(0.0h);
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA, tB, cu);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        constexpr uint TILE_E = BM * 16u;
        threadgroup float* s_red_g = reinterpret_cast<threadgroup float*>(s_w);
        threadgroup float* s_red_u = s_red_g + 4u * TILE_E;
        auto tCg = tensor<threadgroup float, extents<int, 16, BM>, tensor_inline>(
            s_red_g + sgitg * TILE_E, extents<int, 16, BM>()
        );
        auto tCu = tensor<threadgroup float, extents<int, 16, BM>, tensor_inline>(
            s_red_u + sgitg * TILE_E, extents<int, 16, BM>()
        );
        threadgroup_barrier(mem_flags::mem_threadgroup);
        cg.store(tCg);
        cu.store(tCu);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint lid = tid; lid < TILE_E; lid += 128u) {
            uint lm = lid >> 4u;
            uint ln = lid & 15u;
            if (lm < bm && n0 + ln < p.inter_dim) {
                float sg = s_red_g[lid] + s_red_g[TILE_E + lid] + s_red_g[2u * TILE_E + lid] + s_red_g[3u * TILE_E + lid];
                float su = s_red_u[lid] + s_red_u[TILE_E + lid] + s_red_u[2u * TILE_E + lid] + s_red_u[3u * TILE_E + lid];
                y[ulong(s_slot[lm]) * ulong(p.inter_dim) + ulong(n0 + ln)] =
                    bfloat(swiglu_act(sg, su, p.swiglu_limit));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint BM>
static inline void moe_int4_dn_csr_m4_fast_body(
    device const bfloat* h,
    device const uint* dn_p,
    device const bfloat* dn_s,
    device const uint* srt,
    device bfloat* y,
    threadgroup bfloat* s_h,
    threadgroup half* s_w,
    threadgroup uint* s_slot,
    MoeInt4DnParams p,
    uint lo,
    uint cnt,
    uint eid,
    uint n0,
    uint tid,
    uint sgitg,
    uint lane
) {
    constexpr uint LD_X = 72u;
    constexpr uint LD_W = 72u;
    uint kw = p.inter_dim >> 3u;
    uint kg = (p.inter_dim + 127u) >> 7u;
    uint k_tiles = (p.inter_dim + 63u) >> 6u;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, 16u, 64u, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    threadgroup bfloat* my_h = s_h + sgitg * (BM * LD_X);
    threadgroup half* my_w = s_w + sgitg * (16u * LD_W);
    auto tA = tensor<threadgroup bfloat, extents<int, LD_X, BM>, tensor_inline>(
        my_h, extents<int, LD_X, BM>()
    );
    auto tB = tensor<threadgroup half, extents<int, LD_W, 16>, tensor_inline>(
        my_w, extents<int, LD_W, 16>()
    );

    uint r_off = lane >> 1u;
    uint g_half = lane & 1u;
    uint col0 = n0 + r_off;
    uint col1 = n0 + 16u + r_off;
    bool ok0 = (col0 < p.hidden_dim);
    bool ok1 = (col1 < p.hidden_dim);
    ulong dr0 = ulong(eid) * ulong(p.hidden_dim) + ulong(ok0 ? col0 : 0u);
    ulong dr1 = ulong(eid) * ulong(p.hidden_dim) + ulong(ok1 ? col1 : 0u);
    device const uint* dw0_base = dn_p + dr0 * ulong(kw);
    device const uint* dw1_base = dn_p + dr1 * ulong(kw);
    device const bfloat* ds0 = dn_s + dr0 * ulong(kg);
    device const bfloat* ds1 = dn_s + dr1 * ulong(kg);
    threadgroup half4* dstw = reinterpret_cast<threadgroup half4*>(my_w + r_off * LD_W + g_half * 32u);

    constexpr uint X_REPS = BM / 8u;
    uint xr0 = lane >> 2u;
    uint xc = (lane & 3u) * 16u;

    bool fast_u4 = ((p.inter_dim & 63u) == 0u)
                && (((ulong(dn_p) | (ulong(kw) << 2u)) & 15ul) == 0ul)
                && (((ulong(h) | (ulong(p.inter_dim) << 1u)) & 15ul) == 0ul);

    for (uint ti = 0u; ti < cnt; ti += BM) {
        uint bm = min(BM, cnt - ti);
        if (tid < BM) s_slot[tid] = (tid < bm) ? srt[lo + ti + tid] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const bfloat* h_ptr[X_REPS];
        bool h_ok[X_REPS];
        #pragma unroll
        for (uint rep = 0u; rep < X_REPS; ++rep) {
            uint r = xr0 + rep * 8u;
            h_ok[rep] = (r < bm);
            if (h_ok[rep]) {
                h_ptr[rep] = h + ulong(s_slot[r]) * ulong(p.inter_dim) + ulong(xc);
            } else {
                h_ptr[rep] = h;
                threadgroup uint4* dh = reinterpret_cast<threadgroup uint4*>(my_h + r * LD_X + xc);
                dh[0] = uint4(0u);
                dh[1] = uint4(0u);
            }
        }

        auto c0 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        auto c1 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < c0.get_capacity(); ++i) {
            if (c0.is_valid_element(i)) { c0[i] = 0.0f; c1[i] = 0.0f; }
        }

        if (fast_u4) {
            device const uint4* dw0 = reinterpret_cast<device const uint4*>(dw0_base);
            device const uint4* dw1 = reinterpret_cast<device const uint4*>(dw1_base);
            for (uint kt = sgitg; kt < k_tiles; kt += 4u) {
                uint k0 = kt << 6u;
                #pragma unroll
                for (uint rep = 0u; rep < X_REPS; ++rep) {
                    if (h_ok[rep]) {
                        uint r = xr0 + rep * 8u;
                        threadgroup uint4* dh = reinterpret_cast<threadgroup uint4*>(my_h + r * LD_X + xc);
                        device const uint4* hp = reinterpret_cast<device const uint4*>(h_ptr[rep] + ulong(k0));
                        dh[0] = hp[0];
                        dh[1] = hp[1];
                    }
                }
                uint wi4 = (k0 >> 5u) + g_half;
                uint grp = k0 >> 7u;
                uint4 w0 = ok0 ? dw0[wi4] : uint4(0u);
                half s0 = ok0 ? half(float(ds0[grp])) : half(0.0h);
                uint4 w1 = ok1 ? dw1[wi4] : uint4(0u);
                half s1 = ok1 ? half(float(ds1[grp])) : half(0.0h);
                if (ok0) {
                    unpack_q4_u4_h4(w0, s0, dstw);
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) dstw[j] = half4(0.0h);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA, tB, c0);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (ok1) {
                    unpack_q4_u4_h4(w1, s1, dstw);
                } else {
                    #pragma unroll
                    for (uint j = 0u; j < 8u; ++j) dstw[j] = half4(0.0h);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA, tB, c1);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            for (uint kt = sgitg; kt < k_tiles; kt += 4u) {
                uint k0 = kt << 6u;
                #pragma unroll
                for (uint rep = 0u; rep < X_REPS; ++rep) {
                    if (h_ok[rep]) {
                        uint r = xr0 + rep * 8u;
                        threadgroup bfloat* dh = my_h + r * LD_X + xc;
                        #pragma unroll
                        for (uint j = 0u; j < 16u; ++j) {
                            uint gk = k0 + xc + j;
                            dh[j] = (gk < p.inter_dim) ? h_ptr[rep][ulong(k0 + j)] : bfloat(0.0bf);
                        }
                    }
                }
                uint k_base = k0 + g_half * 32u;
                uint w1_s[4] = { 0u, 0u, 0u, 0u };
                half s1_s[4] = { half(0.0h), half(0.0h), half(0.0h), half(0.0h) };
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    uint kb = k_base + j * 8u;
                    threadgroup half4* bdst = dstw + j * 2u;
                    if (kb + 8u <= p.inter_dim) {
                        uint wi = kb >> 3u;
                        uint grp = kb >> 7u;
                        if (ok1) {
                            w1_s[j] = dw1_base[wi];
                            s1_s[j] = half(float(ds1[grp]));
                        }
                        if (ok0) {
                            uint d0 = dw0_base[wi];
                            half s0 = half(float(ds0[grp]));
                            unpack_q4_u1_h4(d0, s0, bdst);
                        } else {
                            bdst[0] = half4(0.0h);
                            bdst[1] = half4(0.0h);
                        }
                    } else {
                        bdst[0] = half4(0.0h);
                        bdst[1] = half4(0.0h);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA, tB, c0);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    uint kb = k_base + j * 8u;
                    threadgroup half4* bdst = dstw + j * 2u;
                    if (ok1 && kb + 8u <= p.inter_dim) {
                        unpack_q4_u1_h4(w1_s[j], s1_s[j], bdst);
                    } else {
                        bdst[0] = half4(0.0h);
                        bdst[1] = half4(0.0h);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                op.run(tA, tB, c1);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        constexpr uint TILE_E = BM * 16u;
        threadgroup float* s_red = reinterpret_cast<threadgroup float*>(s_w);
        auto tC = tensor<threadgroup float, extents<int, 16, BM>, tensor_inline>(
            s_red + sgitg * TILE_E, extents<int, 16, BM>()
        );

        threadgroup_barrier(mem_flags::mem_threadgroup);
        c0.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint lid = tid; lid < TILE_E; lid += 128u) {
            uint lm = lid >> 4u;
            uint ln = lid & 15u;
            if (lm < bm && n0 + ln < p.hidden_dim) {
                float sum = s_red[lid] + s_red[TILE_E + lid] + s_red[2u * TILE_E + lid] + s_red[3u * TILE_E + lid];
                y[ulong(s_slot[lm]) * ulong(p.hidden_dim) + ulong(n0 + ln)] = bfloat(sum);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        c1.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint lid = tid; lid < TILE_E; lid += 128u) {
            uint lm = lid >> 4u;
            uint ln = lid & 15u;
            if (lm < bm && n0 + 16u + ln < p.hidden_dim) {
                float sum = s_red[lid] + s_red[TILE_E + lid] + s_red[2u * TILE_E + lid] + s_red[3u * TILE_E + lid];
                y[ulong(s_slot[lm]) * ulong(p.hidden_dim) + ulong(n0 + 16u + ln)] = bfloat(sum);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#endif

} // namespace laminar_m4_prefill_moe

// === Vectorized Single-TG FP32 Greedy Argmax (float4 + simd_max/simd_min, tg=1024, grid=[n_rows, 1, 1]) ===
[[max_total_threads_per_threadgroup(1024)]]
kernel void laminar_argmax_f32_fast_f4(
    device const float* logits [[buffer(0)]],
    device uint* out_ids [[buffer(1)]],
    constant laminar_m4_prefill_moe::ArgmaxF32Params& p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.n_rows) return;
    if (p.vocab == 0u) {
        if (tid == 0u) out_ids[row] = 0u;
        return;
    }

    device const float* row_ptr = logits + ulong(row) * ulong(p.vocab);
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;

    uint n4 = p.vocab >> 2u;
    if ((ulong(row_ptr) & 15ul) == 0ul) {
        device const float4* p4 = reinterpret_cast<device const float4*>(row_ptr);
        for (uint i = tid; i < n4; i += 1024u) {
            float4 v = p4[i];
            uint base = i << 2u;
            float m01 = (v.y > v.x) ? v.y : v.x;
            uint i01 = (v.y > v.x) ? (base + 1u) : base;
            float m23 = (v.w > v.z) ? v.w : v.z;
            uint i23 = (v.w > v.z) ? (base + 3u) : (base + 2u);
            float mv = (m23 > m01) ? m23 : m01;
            uint mi = (m23 > m01) ? i23 : i01;
            if (best_i == 0xFFFFFFFFu || mv > best_v || (mv == best_v && mi < best_i)) {
                best_v = mv;
                best_i = mi;
            }
        }
        uint tail = n4 << 2u;
        for (uint i = tail + tid; i < p.vocab; i += 1024u) {
            float v = row_ptr[i];
            if (best_i == 0xFFFFFFFFu || v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    } else {
        for (uint i = tid; i < p.vocab; i += 1024u) {
            float v = row_ptr[i];
            if (best_i == 0xFFFFFFFFu || v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    }

    float sg_max = simd_max(best_v);
    uint cand = (best_i != 0xFFFFFFFFu && best_v == sg_max) ? best_i : 0xFFFFFFFFu;
    uint sg_idx = simd_min(cand);

    threadgroup float s_v[32];
    threadgroup uint s_i[32];
    if (lane == 0u) {
        s_v[sg] = sg_max;
        s_i[sg] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float lv = (s_i[lane] != 0xFFFFFFFFu) ? s_v[lane] : -INFINITY;
        uint li = s_i[lane];
        float fm = simd_max(lv);
        uint fc = (li != 0xFFFFFFFFu && lv == fm) ? li : 0xFFFFFFFFu;
        uint win = simd_min(fc);
        if (lane == 0u) out_ids[row] = (win == 0xFFFFFFFFu) ? 0u : win;
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// === Metal 4 High-Bandwidth Prefill INT4-G128 MoE CSR Gate+Up+SwiGLU (grid=[ceil(I/16), num_u, 1], tg=128) ===
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_gu_csr_m4_fast(
    device const bfloat* x [[buffer(0)]],
    device const uint* gu_p [[buffer(1)]],
    device const bfloat* gu_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_m4_prefill_moe::MoeInt4GuParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint u = tgid.y;
    if (u >= num_u[0]) return;
    uint lo = offs[u], hi = offs[u + 1u];
    uint cnt = hi - lo;
    uint n0 = tgid.x * 16u;
    if (cnt == 0u || n0 >= p.inter_dim) return;
    uint eid = uniq[u];
    if (eid >= p.num_experts) return;

    threadgroup bfloat s_x[4u * 16u * 72u];
    threadgroup half s_w[4u * 16u * 72u];
    threadgroup uint s_slot[16u];
    if (cnt <= 8u) {
        laminar_m4_prefill_moe::moe_int4_gu_csr_m4_fast_body<8u>(
            x, gu_p, gu_s, srt, y, s_x, s_w, s_slot, p, lo, cnt, eid, n0, tid, sgitg, lane
        );
    } else {
        laminar_m4_prefill_moe::moe_int4_gu_csr_m4_fast_body<16u>(
            x, gu_p, gu_s, srt, y, s_x, s_w, s_slot, p, lo, cnt, eid, n0, tid, sgitg, lane
        );
    }
}

// === Metal 4 High-Bandwidth Prefill INT4-G128 MoE CSR Down-Proj (grid=[ceil(H/32), num_u, 1], tg=128) ===
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_dn_csr_m4_fast(
    device const bfloat* h [[buffer(0)]],
    device const uint* dn_p [[buffer(1)]],
    device const bfloat* dn_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_m4_prefill_moe::MoeInt4DnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint u = tgid.y;
    if (u >= num_u[0]) return;
    uint lo = offs[u], hi = offs[u + 1u];
    uint cnt = hi - lo;
    uint n0 = tgid.x * 32u;
    if (cnt == 0u || n0 >= p.hidden_dim) return;
    uint eid = uniq[u];
    if (eid >= p.num_experts) return;

    threadgroup bfloat s_h[4u * 16u * 72u];
    threadgroup half s_w[4u * 16u * 72u];
    threadgroup uint s_slot[16u];
    if (cnt <= 8u) {
        laminar_m4_prefill_moe::moe_int4_dn_csr_m4_fast_body<8u>(
            h, dn_p, dn_s, srt, y, s_h, s_w, s_slot, p, lo, cnt, eid, n0, tid, sgitg, lane
        );
    } else {
        laminar_m4_prefill_moe::moe_int4_dn_csr_m4_fast_body<16u>(
            h, dn_p, dn_s, srt, y, s_h, s_w, s_slot, p, lo, cnt, eid, n0, tid, sgitg, lane
        );
    }
}
#endif
";

/// Emits the Apple10 Metal 4 & MSL 3.1+ fast NVFP4 LM Head (`M=1` & `M=2..8`), vectorized
/// `ArgmaxF32`, and Split-K INT4-G128 MoE CSR prefill kernels according to active feature flags.
pub(crate) fn emit_metal4_prefill_lm_fast_kernels(
    out: &mut String,
    emit_dense_moe: bool,
    emit_nvfp4: bool,
) {
    if emit_nvfp4 {
        out.push_str(PREFILL_LM_NVFP4_HELPERS_MSL);
    }
    if emit_dense_moe {
        out.push_str(PREFILL_MOE_ARGMAX_FAST_MSL);
    }
}
