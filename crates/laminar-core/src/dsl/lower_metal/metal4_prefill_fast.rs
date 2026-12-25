//! Apple10 Metal 4 (`__METAL_VERSION__ >= 400`, `mpp::tensor_ops::matmul2d`) high-throughput
//! prefill (`M = 64..512+`) kernels for both **FP8-B128** (`E4M3fn` + 128x128 F32 block scales)
//! and **NVFP4** (`ModelOpt FP4 E2M1` + group-16 `E4M3fn` + scalar F32 `gs2`).
//!
//! All kernels use `execution_simdgroups<4>` (`tg = [128, 1, 1]`) with `BN = 32` (`128 / 32 = 4`
//! contiguous threads per weight row, coalesced 128-bit `uint4` weight loads), `BM = 64/128/256`
//! to amortize weight dequantization 2x–4x across `M`, larger `BK = 64/128/256` to minimize
//! `matmul2d` pipeline flushes, double-buffered single-barrier `threadgroup` staging (`db`),
//! branchless interior `stage_fast` + compile-time `slice<BK, BM>` on `tA` (with full byte/block
//! boundary-safe tail fallback), and exact ABI compatibility with Laminar's canonical kernels:
//!
//! - **FP8-B128** (`GemmDimsParams { uint m; uint n; uint k; }`, `x, w, s, y, p`):
//!   - `laminar_gemm_fp8_b128_m4_64x32x64_db` (`grid = [ceil(N/32), ceil(M/64), 1]`, `8 KiB` TGEMEM)
//!   - `laminar_gemm_fp8_b128_m4_128x32x64_db` (`grid = [ceil(N/32), ceil(M/128), 1]`, `8 KiB` TGEMEM)
//!   - `laminar_gemm_fp8_b128_m4_256x32x128_db` (`grid = [ceil(N/32), ceil(M/256), 1]`, `16 KiB` TGEMEM)
//!   - `laminar_gemm_fp8_b128_m4_256x32x256_db` (`grid = [ceil(N/32), ceil(M/256), 1]`, `32 KiB` TGEMEM)
//!
//!   Uses `threadgroup bfloat` staging (same 8-bit exponent as F32 -> zero overflow/underflow for
//!   arbitrary block scales).
//!
//! - **NVFP4** (`LaminarNvfp4GemmM4Params { uint m; uint n; uint k; float gs2; uint add_inplace; }`,
//!   `x, w_u8, sc_u8, y, p`):
//!   - `laminar_nvfp4_gemm_m4_64x32x128_db` (`grid = [ceil(N/32), ceil(M/64), 1]`, `16 KiB` TGEMEM)
//!   - `laminar_nvfp4_gemm_m4_128x32x128_db` (`grid = [ceil(N/32), ceil(M/128), 1]`, `16 KiB` TGEMEM)
//!   - `laminar_nvfp4_gemm_m4_256x32x256_sb` (`grid = [ceil(N/32), ceil(M/256), 1]`, `16 KiB` TGEMEM)
//!   - `laminar_nvfp4_gemm_m4_256x32x256_db` (`grid = [ceil(N/32), ceil(M/256), 1]`, `32 KiB` TGEMEM)
//!
//!   Uses 0-ULP bit-exact `threadgroup half` staging (`kPrefillE2m1Q16` in `[-1.5h, +1.5h]` times
//!   `E4M3fn` scale in `[0, 448]` lies strictly in normal `half` range `[2^-12, 672]` with <= 5
//!   mantissa bits), hoists `4.0f * p.gs2` once into the epilogue, and uses vectorized
//!   `cooperative_tensor::store` when `add_inplace == 0`.

const METAL4_PREFILL_FAST_MSL: &str = r"
// --- Laminar Apple10 Metal 4 High-Throughput Prefill Kernels (FP8-B128 & NVFP4) ---
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)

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

namespace laminar_m4_prefill_fast {

// Exact ABI match for `laminar_dm::GemmDimsParams` (12 bytes).
struct Fp8DimsParams {
    uint m;
    uint n;
    uint k;
};

// Exact ABI match for `LaminarNvfp4GemmM4Params` (20 bytes).
struct Nvfp4M4Params {
    uint m;
    uint n;
    uint k;
    float gs2;
    uint add_inplace;
};

// 32-byte quarter-scaled E2M1 LUT in constant memory (zero TGEMEM overhead, 0-ULP exact in half).
constant half kPrefillE2m1Q16[16] = {
    0.0h, 0.125h, 0.25h, 0.375h, 0.5h, 0.75h, 1.0h, 1.5h,
    -0.0h, -0.125h, -0.25h, -0.375h, -0.5h, -0.75h, -1.0h, -1.5h,
};

static inline bfloat4 fp8x4_bf4_s(uint w, float sc) {
    return bfloat4(float4(
        float(kLaminarE4m3H256[w & 0xffu]),
        float(kLaminarE4m3H256[(w >> 8u) & 0xffu]),
        float(kLaminarE4m3H256[(w >> 16u) & 0xffu]),
        float(kLaminarE4m3H256[w >> 24u])
    ) * sc);
}

static inline half4 decode4_e2m1_q(uint pk) {
    return half4(
        kPrefillE2m1Q16[pk & 0xfu],
        kPrefillE2m1Q16[(pk >> 4u) & 0xfu],
        kPrefillE2m1Q16[(pk >> 8u) & 0xfu],
        kPrefillE2m1Q16[(pk >> 12u) & 0xfu]
    );
}

// ---------------------------------------------------------------------------
// FP8-B128 High-Throughput Prefill (`BM x 32 x BK`, 128 threads, bfloat s_w)
// ---------------------------------------------------------------------------
template <uint BM, uint BN, uint BK, bool DB>
static inline void fp8_b128_prefill_impl(
    device const bfloat* x,
    device const uchar* w,
    device const float* s,
    device bfloat* y,
    threadgroup bfloat* s_w_all,
    Fp8DimsParams p,
    uint2 tgid,
    uint tid
) {
    uint m0 = tgid.y * BM;
    uint n0 = tgid.x * BN;
    if (m0 >= p.m || n0 >= p.n) return;

    constexpr uint BUF_STRIDE = BN * BK;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(p.m - m0))
    );
    auto tB0 = tensor<threadgroup bfloat, extents<int, int(BK), int(BN)>, tensor_inline>(
        s_w_all, extents<int, int(BK), int(BN)>()
    );
    auto tB1 = tensor<threadgroup bfloat, extents<int, int(BK), int(BN)>, tensor_inline>(
        s_w_all + (DB ? BUF_STRIDE : 0u), extents<int, int(BK), int(BN)>()
    );
    auto cc = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) {
        if (cc.is_valid_element(i)) cc[i] = 0.0f;
    }

    uint kb = (p.k + 127u) >> 7u;
    // BN == 32 divides 128, so all BN rows in this tile share one 128x128 scale row.
    device const float* s_row = s + ulong(n0 >> 7u) * ulong(kb);

    constexpr uint TPR = 128u / BN;
    constexpr uint CPT = BK / TPR;
    uint r = tid / TPR;
    uint col = (tid - r * TPR) * CPT;
    uint gr = n0 + r;
    bool r_ok = (gr < p.n);
    ulong w_row_off = ulong(min(gr, p.n - 1u)) * ulong(p.k);
    uint col_blk = col >> 7u;

    if (m0 + BM <= p.m && n0 + BN <= p.n && (p.k % BK) == 0u) {
        uint buf = 0u;
        for (uint k0 = 0u; k0 < p.k; k0 += BK) {
            threadgroup bfloat* s_w = s_w_all + (DB ? (buf * BUF_STRIDE) : 0u);
            threadgroup bfloat4* d4 = reinterpret_cast<threadgroup bfloat4*>(&s_w[r * BK + col]);
            float sc = s_row[(k0 >> 7u) + col_blk];
            device const uint4* wp4 = reinterpret_cast<device const uint4*>(w + w_row_off + ulong(k0 + col));
            #pragma unroll
            for (uint j = 0u; j < CPT / 16u; ++j) {
                uint4 wv = wp4[j];
                d4[j * 4u + 0u] = fp8x4_bf4_s(wv.x, sc);
                d4[j * 4u + 1u] = fp8x4_bf4_s(wv.y, sc);
                d4[j * 4u + 2u] = fp8x4_bf4_s(wv.z, sc);
                d4[j * 4u + 3u] = fp8x4_bf4_s(wv.w, sc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tA = tA0.template slice<int(BK), int(BM)>(int(k0), 0);
            if constexpr (DB) {
                if (buf == 0u) op.run(tA, tB0, cc);
                else           op.run(tA, tB1, cc);
                buf ^= 1u;
            } else {
                op.run(tA, tB0, cc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        uint buf = 0u;
        for (uint k0 = 0u; k0 < p.k; k0 += BK) {
            threadgroup bfloat* s_w = s_w_all + (DB ? (buf * BUF_STRIDE) : 0u);
            uint gk = k0 + col;
            uint blk = gk >> 7u;
            float sc = (blk < kb) ? s_row[blk] : 0.0f;
            if (r_ok && gk + CPT <= p.k && ((p.k & 15u) == 0u)) {
                threadgroup bfloat4* d4 = reinterpret_cast<threadgroup bfloat4*>(&s_w[r * BK + col]);
                device const uint4* wp4 = reinterpret_cast<device const uint4*>(w + w_row_off + ulong(gk));
                #pragma unroll
                for (uint j = 0u; j < CPT / 16u; ++j) {
                    uint4 wv = wp4[j];
                    d4[j * 4u + 0u] = fp8x4_bf4_s(wv.x, sc);
                    d4[j * 4u + 1u] = fp8x4_bf4_s(wv.y, sc);
                    d4[j * 4u + 2u] = fp8x4_bf4_s(wv.z, sc);
                    d4[j * 4u + 3u] = fp8x4_bf4_s(wv.w, sc);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < CPT; ++j) {
                    uint gkj = gk + j;
                    s_w[r * BK + col + j] = (r_ok && gkj < p.k)
                        ? bfloat(float(kLaminarE4m3H256[w[w_row_off + ulong(gkj)]]) * sc)
                        : bfloat(0.0bf);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tA = tA0.slice(int(k0), 0);
            if constexpr (DB) {
                if (buf == 0u) op.run(tA, tB0, cc);
                else           op.run(tA, tB1, cc);
                buf ^= 1u;
            } else {
                op.run(tA, tB0, cc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) {
        if (cc.is_valid_element(i)) {
            auto idx = cc.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < p.m && gn < p.n) {
                y[ulong(gm) * ulong(p.n) + ulong(gn)] = bfloat(cc[i]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// NVFP4 High-Throughput Prefill (`BM x 32 x BK`, 128 threads, 0-ULP half s_w)
// ---------------------------------------------------------------------------
template <uint BM, uint BN, uint BK, bool DB>
static inline void nvfp4_prefill_impl(
    device const bfloat* x,
    device const uchar* w_u8,
    device const uchar* sc_u8,
    device bfloat* y,
    threadgroup half* s_w_all,
    Nvfp4M4Params p,
    uint2 tgid,
    uint tid
) {
    uint m0 = tgid.y * BM;
    uint n0 = tgid.x * BN;
    if (m0 >= p.m || n0 >= p.n) return;

    constexpr uint BUF_STRIDE = BN * BK;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(p.m - m0))
    );
    auto tB0 = tensor<threadgroup half, extents<int, int(BK), int(BN)>, tensor_inline>(
        s_w_all, extents<int, int(BK), int(BN)>()
    );
    auto tB1 = tensor<threadgroup half, extents<int, int(BK), int(BN)>, tensor_inline>(
        s_w_all + (DB ? BUF_STRIDE : 0u), extents<int, int(BK), int(BN)>()
    );
    auto cc = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) {
        if (cc.is_valid_element(i)) cc[i] = 0.0f;
    }

    ulong k_packed = ulong(p.k) >> 1u;
    ulong k_sc = ulong(p.k) >> 4u;

    constexpr uint TPR = 128u / BN;
    constexpr uint CPT = BK / TPR;
    uint r = tid / TPR;
    uint col = (tid - r * TPR) * CPT;
    uint gr = n0 + r;
    bool r_ok = (gr < p.n);
    ulong w_row_off = ulong(min(gr, p.n - 1u)) * k_packed;
    ulong s_row_off = ulong(min(gr, p.n - 1u)) * k_sc;

    if (m0 + BM <= p.m && n0 + BN <= p.n && (p.k % BK) == 0u) {
        uint buf = 0u;
        for (uint k0 = 0u; k0 < p.k; k0 += BK) {
            threadgroup half* dst = &s_w_all[(DB ? (buf * BUF_STRIDE) : 0u) + r * BK + col];
            uint gk = k0 + col;
            #pragma unroll
            for (uint j = 0u; j < CPT / 32u; ++j) {
                uint gkj = gk + j * 32u;
                uint4 wv = *reinterpret_cast<device const uint4*>(w_u8 + w_row_off + ulong(gkj >> 1u));
                uchar2 sc2 = *reinterpret_cast<device const uchar2*>(sc_u8 + s_row_off + ulong(gkj >> 4u));
                half s0 = kLaminarE4m3H256[sc2.x];
                half s1 = kLaminarE4m3H256[sc2.y];
                threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst + j * 32u);
                d4[0] = decode4_e2m1_q(wv.x) * s0;
                d4[1] = decode4_e2m1_q(wv.x >> 16u) * s0;
                d4[2] = decode4_e2m1_q(wv.y) * s0;
                d4[3] = decode4_e2m1_q(wv.y >> 16u) * s0;
                d4[4] = decode4_e2m1_q(wv.z) * s1;
                d4[5] = decode4_e2m1_q(wv.z >> 16u) * s1;
                d4[6] = decode4_e2m1_q(wv.w) * s1;
                d4[7] = decode4_e2m1_q(wv.w >> 16u) * s1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tA = tA0.template slice<int(BK), int(BM)>(int(k0), 0);
            if constexpr (DB) {
                if (buf == 0u) op.run(tA, tB0, cc);
                else           op.run(tA, tB1, cc);
                buf ^= 1u;
            } else {
                op.run(tA, tB0, cc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        uint buf = 0u;
        for (uint k0 = 0u; k0 < p.k; k0 += BK) {
            threadgroup half* dst = &s_w_all[(DB ? (buf * BUF_STRIDE) : 0u) + r * BK + col];
            uint gk = k0 + col;
            #pragma unroll
            for (uint j = 0u; j < CPT / 16u; ++j) {
                uint gkj = gk + j * 16u;
                threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst + j * 16u);
                if (r_ok && gkj + 16u <= p.k) {
                    uint2 wv = *reinterpret_cast<device const uint2*>(w_u8 + w_row_off + ulong(gkj >> 1u));
                    half s0 = kLaminarE4m3H256[sc_u8[s_row_off + ulong(gkj >> 4u)]];
                    d4[0] = decode4_e2m1_q(wv.x) * s0;
                    d4[1] = decode4_e2m1_q(wv.x >> 16u) * s0;
                    d4[2] = decode4_e2m1_q(wv.y) * s0;
                    d4[3] = decode4_e2m1_q(wv.y >> 16u) * s0;
                } else {
                    d4[0] = half4(0.0h);
                    d4[1] = half4(0.0h);
                    d4[2] = half4(0.0h);
                    d4[3] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tA = tA0.slice(int(k0), 0);
            if constexpr (DB) {
                if (buf == 0u) op.run(tA, tB0, cc);
                else           op.run(tA, tB1, cc);
                buf ^= 1u;
            } else {
                op.run(tA, tB0, cc);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    float gscale = 4.0f * p.gs2;
    if (p.add_inplace == 0u) {
        auto tC = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            y, dextents<int, 2>(int(p.n), int(p.m))
        ).slice(int(n0), int(m0));
        auto cOut = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB0), bfloat>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cc.get_capacity(); ++i) {
            if (cc.is_valid_element(i)) cOut[i] = bfloat(cc[i] * gscale);
        }
        cOut.store(tC);
        return;
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) {
        if (cc.is_valid_element(i)) {
            auto idx = cc.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < p.m && gn < p.n) {
                ulong di = ulong(gm) * ulong(p.n) + ulong(gn);
                y[di] = bfloat(float(y[di]) + cc[i] * gscale);
            }
        }
    }
}

} // namespace laminar_m4_prefill_fast
#endif
";

const METAL4_PREFILL_FAST_FP8_MSL: &str = r"
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// --- FP8-B128 High-Throughput Prefill Entrypoints ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_fp8_b128_m4_64x32x64_db(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_m4_prefill_fast::Fp8DimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_w[2 * 32 * 64];
    laminar_m4_prefill_fast::fp8_b128_prefill_impl<64u, 32u, 64u, true>(x, w, s, y, s_w, p, tgid, tid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_fp8_b128_m4_128x32x64_db(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_m4_prefill_fast::Fp8DimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_w[2 * 32 * 64];
    laminar_m4_prefill_fast::fp8_b128_prefill_impl<128u, 32u, 64u, true>(x, w, s, y, s_w, p, tgid, tid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_fp8_b128_m4_256x32x128_db(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_m4_prefill_fast::Fp8DimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_w[2 * 32 * 128];
    laminar_m4_prefill_fast::fp8_b128_prefill_impl<256u, 32u, 128u, true>(x, w, s, y, s_w, p, tgid, tid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_fp8_b128_m4_256x32x256_db(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_m4_prefill_fast::Fp8DimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_w[2 * 32 * 256];
    laminar_m4_prefill_fast::fp8_b128_prefill_impl<256u, 32u, 256u, true>(x, w, s, y, s_w, p, tgid, tid);
}
#endif
";

const METAL4_PREFILL_FAST_NVFP4_MSL: &str = r"
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// --- NVFP4 High-Throughput Prefill Entrypoints ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_nvfp4_gemm_m4_64x32x128_db(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w_u8 [[buffer(1)]],
    device const uchar* sc_u8 [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_m4_prefill_fast::Nvfp4M4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half s_w[2 * 32 * 128];
    laminar_m4_prefill_fast::nvfp4_prefill_impl<64u, 32u, 128u, true>(x, w_u8, sc_u8, y, s_w, p, tgid, tid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_nvfp4_gemm_m4_128x32x128_db(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w_u8 [[buffer(1)]],
    device const uchar* sc_u8 [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_m4_prefill_fast::Nvfp4M4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half s_w[2 * 32 * 128];
    laminar_m4_prefill_fast::nvfp4_prefill_impl<128u, 32u, 128u, true>(x, w_u8, sc_u8, y, s_w, p, tgid, tid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_nvfp4_gemm_m4_256x32x256_sb(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w_u8 [[buffer(1)]],
    device const uchar* sc_u8 [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_m4_prefill_fast::Nvfp4M4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half s_w[32 * 256];
    laminar_m4_prefill_fast::nvfp4_prefill_impl<256u, 32u, 256u, false>(x, w_u8, sc_u8, y, s_w, p, tgid, tid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_nvfp4_gemm_m4_256x32x256_db(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w_u8 [[buffer(1)]],
    device const uchar* sc_u8 [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_m4_prefill_fast::Nvfp4M4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half s_w[2 * 32 * 256];
    laminar_m4_prefill_fast::nvfp4_prefill_impl<256u, 32u, 256u, true>(x, w_u8, sc_u8, y, s_w, p, tgid, tid);
}
#endif
";

/// Emits Apple10 Metal 4 high-throughput FP8-B128 and/or NVFP4 prefill kernels (`M >= 64`).
pub(super) fn emit_metal4_prefill_fast_kernels(out: &mut String, emit_fp8: bool, emit_nvfp4: bool) {
    if !emit_fp8 && !emit_nvfp4 {
        return;
    }
    out.push_str(METAL4_PREFILL_FAST_MSL);
    if emit_fp8 {
        out.push_str(METAL4_PREFILL_FAST_FP8_MSL);
    }
    if emit_nvfp4 {
        out.push_str(METAL4_PREFILL_FAST_NVFP4_MSL);
    }
}
