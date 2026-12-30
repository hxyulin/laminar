//! Apple10 Metal 4 & MSL 3.1+ high-bandwidth decode (`M = 1`) and speculative verify (`M = 2..8`)
//! fast-path kernels for **FP8-B128** (`GemmDimsParams`) and **NVFP4** (`LaminarNvfp4Gemm4rParams`
//! / `LaminarNvfp4GemmM4Params`).
//!
//! Two hardware-aligned breakthroughs push sustained SLC-cold bandwidth on Apple M5 Max (40 cores,
//! ~575–595 GB/s DRAM ceiling) dramatically higher across both weight formats:
//!
//! 1. **FP8-B128 Zero-LUT Bitwise ALU E4M3FN Unpack (`fp8x4_alu_h4`)**:
//!    Replaces random constant-cache `kLaminarE4m3H256[256]` lookups with 2 vector bit-ops per
//!    byte (`((b & 0x80) << 8) | ((b & 0x7f) << 7)` -> exact `E4M3 * 2^-8` in FP16, preserving
//!    FP16 subnormals on Apple10 with 0 ULP error for finite weights and post-scaled by `256.0f`
//!    once at the epilogue or fused into `half(sc * 256.0f)` for Metal 4 `matmul2d`).
//!    - Zero-TGEMEM `uint4` sub-SG kernels (`alu_32l2r_256_t1`, `alu_32l1r_32_t1`,
//!      `alu_16l1r_t{2..8}`, `alu_8l1r_t{4..8}`, `alu_coop64_t{2..6}`).
//!    - Metal 4 Neural Accelerator Split-K kernels (`m4_sk8_8x16x32`, `m4_sk12_8x16x32`,
//!      `m4_sk8_ld64_8x16x64`, `m4_sk12_8x16x64`) for `M = 7..8` (and small-`N` `M = 6..8`).
//!
//! 2. **NVFP4 Zero-FP4-LUT Bitwise ALU E2M1 × Pre-Scaled `kE4m3PosH32[128]`**:
//!    Replaces random 256-entry `kE2m1QPairH2` constant-cache lookups with exact bitwise E2M1
//!    (`((w & 8) << 12) | ((w & 7) << 9)` -> `val * 2^-14`) multiplied by `kE4m3PosH32[sc & 0x7f]`
//!    (`32 * sf <= 14336.0h < 16384.0h`, zero FP16 overflow/fast-math reassociation hazard,
//!    post-scaled once by `512.0f * p.gs2` at epilogue).
//!    - `M = 1` zero-TGEMEM `uint4`/`uint2` 1-row/TG (`alu_32l1r_32_t1`, `tg = 32`) saturating
//!      small-`N` and wide-`K` shapes.
//!    - `M = 2..6` small-`N` 2-row/TG cooperative Split-K (`alu_coop64_2r_t{2..6}`, `tg = 64`).
//!    - `M = 5..8` Metal 4 Neural Accelerator `8x16x64` Split-K (`m4_alu_sk{4,7,14}_8x16x64`).

use std::fmt::Write as _;

const DECODE_FAST_HELPERS_MSL: &str = r"
// --- Laminar Apple10 Metal 4 & MSL 3.1+ Zero-LUT ALU FP8-B128 & NVFP4 Decode/Verify Fast Paths ---
namespace laminar_m4_dec {

// ABI-identical local param structs (zero redefinition risk regardless of bundle composition).
struct GemmDimsParams {
    uint m;
    uint n;
    uint k;
};

struct Nvfp4Gemm4rParams {
    uint n;
    uint k;
    float gs2;
    uint add_inplace;
};

struct Nvfp4GemmM4Params {
    uint m;
    uint n;
    uint k;
    float gs2;
    uint add_inplace;
};

// ---------------------------------------------------------------------------
// FP8-B128 Zero-LUT Bitwise ALU E4M3FN -> half4 (exact E4M3 * 2^-8 for finite weights)
// ---------------------------------------------------------------------------
static inline half4 fp8x4_alu_h4(uint w) {
    uchar4 b = as_type<uchar4>(w);
    ushort4 u = (ushort4(b & uchar4(0x80u)) << ushort4(8u))
              | (ushort4(b & uchar4(0x7fu)) << ushort4(7u));
    return as_type<half4>(u);
}

static inline float4 fp8x4_alu_f4(uint w) {
    return float4(fp8x4_alu_h4(w));
}

// ---------------------------------------------------------------------------
// NVFP4 Zero-FP4-LUT Bitwise ALU E2M1 (val * 2^-14) x kE4m3PosH32 (32 * sf <= 14336.0h)
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// FP8-B128 Family 1: Zero-TGEMEM uint4 ALU sub-SG decode & verify (M = 1..8)
// ---------------------------------------------------------------------------
template <uint NT, uint LANES, uint R, uint TG, bool SPLIT2>
static inline void run_fp8_alu_sub(
    device const bfloat* x,
    device const uchar* w,
    device const float* s,
    device bfloat* y,
    GemmDimsParams p,
    uint2 tgid,
    uint tid
) {
    constexpr uint NSUB = TG / LANES;
    uint sub = tid / LANES;
    uint sl = tid & (LANES - 1u);
    uint r0 = (tgid.x * NSUB + sub) * R;
    if (r0 >= p.n) return;
    uint k16 = p.k >> 4u;
    uint kb = (p.k + 127u) >> 7u;

    device const uint4* wu[R];
    device const float* sr[R];
    float acc[R][NT];
    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        uint rr = min(r0 + r, p.n - 1u);
        wu[r] = (device const uint4*)(w + ulong(rr) * ulong(p.k));
        sr[r] = s + ulong(rr >> 7u) * ulong(kb);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) acc[r][t] = 0.0f;
    }

    for (uint i = sl; i < k16; i += LANES) {
        uint bi = i >> 3u;
        float sc[R];
        if constexpr (!SPLIT2) {
            float4 a0[R], a1[R], a2[R], a3[R];
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                sc[r] = sr[r][bi];
                uint4 v = wu[r][i];
                a0[r] = fp8x4_alu_f4(v.x);
                a1[r] = fp8x4_alu_f4(v.y);
                a2[r] = fp8x4_alu_f4(v.z);
                a3[r] = fp8x4_alu_f4(v.w);
            }
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                device const bfloat4* xp = (device const bfloat4*)(x + ulong(t) * ulong(p.k) + ulong(i) * 16ul);
                float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
                #pragma unroll
                for (uint r = 0u; r < R; ++r) {
                    float d = (dot(x0, a0[r]) + dot(x1, a1[r])) + (dot(x2, a2[r]) + dot(x3, a3[r]));
                    acc[r][t] = fma(d, sc[r], acc[r][t]);
                }
            }
        } else {
            // 2-phase low-register split for NT >= 7 (keeps only half4 a0, a1 live per phase).
            uint4 v[R];
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                sc[r] = sr[r][bi];
                v[r] = wu[r][i];
            }
            half4 a0[R], a1[R];
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                a0[r] = fp8x4_alu_h4(v[r].x);
                a1[r] = fp8x4_alu_h4(v[r].y);
            }
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                device const bfloat4* xp = (device const bfloat4*)(x + ulong(t) * ulong(p.k) + ulong(i) * 16ul);
                float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
                #pragma unroll
                for (uint r = 0u; r < R; ++r) {
                    acc[r][t] = fma(dot(x0, float4(a0[r])) + dot(x1, float4(a1[r])), sc[r], acc[r][t]);
                }
            }
            #pragma unroll
            for (uint r = 0u; r < R; ++r) {
                a0[r] = fp8x4_alu_h4(v[r].z);
                a1[r] = fp8x4_alu_h4(v[r].w);
            }
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                device const bfloat4* xp = (device const bfloat4*)(x + ulong(t) * ulong(p.k) + ulong(i) * 16ul + 8ul);
                float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
                #pragma unroll
                for (uint r = 0u; r < R; ++r) {
                    acc[r][t] = fma(dot(x0, float4(a0[r])) + dot(x1, float4(a1[r])), sc[r], acc[r][t]);
                }
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < R; ++r) {
        uint rr = r0 + r;
        if (rr < p.n) {
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                float v = acc[r][t];
                if constexpr (LANES >= 32u) v += simd_shuffle_xor(v, 16);
                if constexpr (LANES >= 16u) v += simd_shuffle_xor(v, 8);
                if constexpr (LANES >= 8u)  v += simd_shuffle_xor(v, 4);
                if constexpr (LANES >= 4u)  v += simd_shuffle_xor(v, 2);
                if constexpr (LANES >= 2u)  v += simd_shuffle_xor(v, 1);
                if (sl == 0u) y[ulong(t) * ulong(p.n) + ulong(rr)] = bfloat(v * 256.0f);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// FP8-B128 Family 2: Cooperative 2-SG 1-row/TG Split-K for small-N (M = 2..6)
// ---------------------------------------------------------------------------
template <uint NT>
static inline void run_fp8_alu_coop64(
    device const bfloat* x,
    device const uchar* w,
    device const float* s,
    device bfloat* y,
    GemmDimsParams p,
    threadgroup float* red,
    uint2 tgid,
    uint sgitg,
    uint lane
) {
    uint r = tgid.x;
    if (r >= p.n) return;
    uint k16 = p.k >> 4u;
    uint kb = (p.k + 127u) >> 7u;
    device const uint4* wu = (device const uint4*)(w + ulong(r) * ulong(p.k));
    device const float* sr = s + ulong(r >> 7u) * ulong(kb);
    float acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) acc[t] = 0.0f;

    uint tid = sgitg * 32u + lane;
    for (uint i = tid; i < k16; i += 64u) {
        float sc = sr[i >> 3u];
        uint4 v = wu[i];
        half4 a0 = fp8x4_alu_h4(v.x), a1 = fp8x4_alu_h4(v.y), a2 = fp8x4_alu_h4(v.z), a3 = fp8x4_alu_h4(v.w);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            device const bfloat4* xp = (device const bfloat4*)(x + ulong(t) * ulong(p.k) + ulong(i) * 16ul);
            float d = (dot(float4(xp[0]), float4(a0)) + dot(float4(xp[1]), float4(a1)))
                    + (dot(float4(xp[2]), float4(a2)) + dot(float4(xp[3]), float4(a3)));
            acc[t] = fma(d, sc, acc[t]);
        }
    }

    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v = simd_sum(acc[t]);
        if (lane == 0u) red[sgitg * NT + t] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u && lane < NT) {
        float sum = red[lane] + red[NT + lane];
        y[ulong(lane) * ulong(p.n) + ulong(r)] = bfloat(sum * 256.0f);
    }
}

// ---------------------------------------------------------------------------
// NVFP4 Family 1: Zero-TGEMEM M = 1 1-row/TG ALU E2M1 (tg = 32, grid = N)
// ---------------------------------------------------------------------------
static inline void run_nvfp4_alu_32l1r_32_t1(
    device const bfloat* x,
    device const uchar* w_u8,
    device const uchar* sc_u8,
    device bfloat* y,
    constant Nvfp4Gemm4rParams& p,
    uint tid_g,
    uint lane
) {
    uint row = tid_g;
    if (row >= p.n) return;

    ulong w_row = ulong(row) * ulong(p.k >> 1u);
    ulong s_row = ulong(row) * ulong(p.k >> 4u);
    float acc = 0.0f;

    if ((p.k & 31u) == 0u) {
        device const uint4* wu = (device const uint4*)(w_u8 + w_row);
        device const uchar2* su = (device const uchar2*)(sc_u8 + s_row);
        uint k32 = p.k >> 5u;
        for (uint i = lane; i < k32; i += 32u) {
            uint4 wv = wu[i];
            uchar2 sc2 = su[i];
            half s0 = e4m3_h128(sc2.x);
            half s1 = e4m3_h128(sc2.y);
            device const bfloat4* xp = (device const bfloat4*)(x + ulong(i) * 32ul);
            acc += dot(float4(xp[0]), float4(decode_e2m1_raw(wv.x) * s0));
            acc += dot(float4(xp[1]), float4(decode_e2m1_raw(wv.x >> 16u) * s0));
            acc += dot(float4(xp[2]), float4(decode_e2m1_raw(wv.y) * s0));
            acc += dot(float4(xp[3]), float4(decode_e2m1_raw(wv.y >> 16u) * s0));
            acc += dot(float4(xp[4]), float4(decode_e2m1_raw(wv.z) * s1));
            acc += dot(float4(xp[5]), float4(decode_e2m1_raw(wv.z >> 16u) * s1));
            acc += dot(float4(xp[6]), float4(decode_e2m1_raw(wv.w) * s1));
            acc += dot(float4(xp[7]), float4(decode_e2m1_raw(wv.w >> 16u) * s1));
        }
    } else {
        device const uint2* wu = (device const uint2*)(w_u8 + w_row);
        device const uchar* su = sc_u8 + s_row;
        uint k16 = p.k >> 4u;
        for (uint i = lane; i < k16; i += 32u) {
            uint2 wv = wu[i];
            half s0 = e4m3_h128(su[i]);
            device const bfloat4* xp = (device const bfloat4*)(x + ulong(i) * 16ul);
            acc += dot(float4(xp[0]), float4(decode_e2m1_raw(wv.x) * s0));
            acc += dot(float4(xp[1]), float4(decode_e2m1_raw(wv.x >> 16u) * s0));
            acc += dot(float4(xp[2]), float4(decode_e2m1_raw(wv.y) * s0));
            acc += dot(float4(xp[3]), float4(decode_e2m1_raw(wv.y >> 16u) * s0));
        }
    }

    float s = simd_sum(acc);
    if (lane == 0u) {
        float val = s * (512.0f * p.gs2);
        y[row] = (p.add_inplace != 0u) ? bfloat(float(y[row]) + val) : bfloat(val);
    }
}

// ---------------------------------------------------------------------------
// NVFP4 Family 2: Cooperative 2-SG 2-row/TG Split-K for small-N (M = 2..6)
// ---------------------------------------------------------------------------
template <uint NT>
static inline void run_nvfp4_alu_coop64_2r(
    device const bfloat* x,
    device const uchar* w_u8,
    device const uchar* sc_u8,
    device bfloat* y,
    constant Nvfp4Gemm4rParams& p,
    threadgroup float* red,
    uint tid_g,
    uint sgitg,
    uint lane
) {
    uint r0 = tid_g * 2u;
    if (r0 >= p.n) return;
    bool ok1 = (r0 + 1u) < p.n;
    uint r1 = ok1 ? (r0 + 1u) : r0;

    device const uint* w0 = (device const uint*)(w_u8 + ulong(r0) * ulong(p.k >> 1u));
    device const uint* w1 = (device const uint*)(w_u8 + ulong(r1) * ulong(p.k >> 1u));
    device const uchar* s0 = sc_u8 + ulong(r0) * ulong(p.k >> 4u);
    device const uchar* s1 = sc_u8 + ulong(r1) * ulong(p.k >> 4u);

    float a0[NT], a1[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    uint k8 = p.k >> 3u;
    uint tid = sgitg * 32u + lane;
    for (uint i = tid; i < k8; i += 64u) {
        uint v0 = w0[i];
        uint v1 = w1[i];
        half sc0 = e4m3_h128(s0[i >> 1u]);
        half sc1 = e4m3_h128(s1[i >> 1u]);
        half4 u0a = decode_e2m1_raw(v0) * sc0;
        half4 u0b = decode_e2m1_raw(v0 >> 16u) * sc0;
        half4 u1a = decode_e2m1_raw(v1) * sc1;
        half4 u1b = decode_e2m1_raw(v1 >> 16u) * sc1;
        ulong kk = ulong(i) * 8ul;
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            device const bfloat4* xp = (device const bfloat4*)(x + ulong(t) * ulong(p.k) + kk);
            float4 xa = float4(xp[0]);
            float4 xb = float4(xp[1]);
            a0[t] += dot(xa, float4(u0a)) + dot(xb, float4(u0b));
            a1[t] += dot(xa, float4(u1a)) + dot(xb, float4(u1b));
        }
    }

    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v0 = simd_sum(a0[t]);
        float v1 = simd_sum(a1[t]);
        if (lane == 0u) {
            red[(sgitg * 2u + 0u) * NT + t] = v0;
            red[(sgitg * 2u + 1u) * NT + t] = v1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint lid = sgitg * 32u + lane;
    if (lid < 2u * NT) {
        uint rr = lid / NT;
        uint tt = lid % NT;
        uint row = r0 + rr;
        if (row < p.n) {
            float sum = red[rr * NT + tt] + red[(2u + rr) * NT + tt];
            float val = sum * (512.0f * p.gs2);
            ulong idx = ulong(tt) * ulong(p.n) + ulong(row);
            y[idx] = (p.add_inplace != 0u) ? bfloat(float(y[idx]) + val) : bfloat(val);
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// ---------------------------------------------------------------------------
// FP8-B128 Family 3: Apple10 Metal 4 Neural Accelerator 8x16xBK Split-K (ALU FP8)
// ---------------------------------------------------------------------------
template <uint NSG, uint BK, uint LD>
static inline void run_fp8_m4_sk_8x16(
    device const bfloat* x,
    device const uchar* w,
    device const float* s,
    device bfloat* y,
    GemmDimsParams p,
    threadgroup half* s_w,
    uint2 tgid,
    uint sgitg,
    uint lane
) {
    uint n0 = tgid.x * 16u;
    uint m0 = tgid.y * 8u;
    if (n0 >= p.n || m0 >= p.m) return;
    uint m_rem = min(8u, p.m - m0);
    uint kb = (p.k + 127u) >> 7u;
    // MPP can read a full BK even from a shorter slice. Zero weights
    // cannot mask NaNs fetched past the last activation row.
    uint k_tiles = p.k / BK;
    device const float* s_row = s + ulong(n0 >> 7u) * ulong(kb);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        8, 16, BK, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;

    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(p.k),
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

    // 16 rows / 32 lanes = 2 lanes/row: C_PER_LANE = 16 (BK=32) or 32 (BK=64).
    constexpr uint C_PER_LANE = BK / 2u;
    constexpr uint U4_PER_LANE = C_PER_LANE / 16u;
    uint r_off = lane >> 1u;
    uint c_off = (lane & 1u) * C_PER_LANE;
    uint row = n0 + r_off;
    bool row_ok = (row < p.n);
    device const uchar* w_row = w + ulong(row) * ulong(p.k);
    threadgroup half4* dst4 = (threadgroup half4*)(my_w + r_off * LD + c_off);

    for (uint kt = sgitg; kt < k_tiles; kt += NSG) {
        uint k0 = kt * BK;
        half hsc256 = half(s_row[k0 >> 7u] * 256.0f);
        #pragma unroll
        for (uint u = 0u; u < U4_PER_LANE; ++u) {
            uint kc = k0 + c_off + u * 16u;
            if (row_ok) {
                uint4 wv = *reinterpret_cast<device const uint4*>(w_row + ulong(kc));
                dst4[u * 4u + 0u] = fp8x4_alu_h4(wv.x) * hsc256;
                dst4[u * 4u + 1u] = fp8x4_alu_h4(wv.y) * hsc256;
                dst4[u * 4u + 2u] = fp8x4_alu_h4(wv.z) * hsc256;
                dst4[u * 4u + 3u] = fp8x4_alu_h4(wv.w) * hsc256;
            } else {
                dst4[u * 4u + 0u] = half4(0.0h);
                dst4[u * 4u + 1u] = half4(0.0h);
                dst4[u * 4u + 2u] = half4(0.0h);
                dst4[u * 4u + 3u] = half4(0.0h);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tA0.slice(int(k0), 0);
        op.run(tA, tB, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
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
        if (tm < m_rem && out_row < p.n) {
            float sum = 0.0f;
            #pragma unroll
            for (uint sg = 0u; sg < NSG; ++sg) sum += s_red[sg * 128u + lid];
            // The FP8 ABI packs 16 elements per weight load. Finish the
            // remaining groups without crossing a row or a scale block.
            for (uint k = k_tiles * BK; k < p.k; k += 4u) {
                bfloat4 a = *reinterpret_cast<device const bfloat4*>(x + ulong(m0 + tm) * p.k + k);
                uint b = *reinterpret_cast<device const uint*>(w + ulong(out_row) * p.k + k);
                half scale = half(s_row[k >> 7u] * 256.0f);
                sum += dot(float4(a), float4(fp8x4_alu_h4(b) * scale));
            }
            y[ulong(m0 + tm) * ulong(p.n) + ulong(out_row)] = bfloat(sum);
        }
    }
}

// ---------------------------------------------------------------------------
// NVFP4 Family 3: Apple10 Metal 4 Neural Accelerator 8x16x64 Split-K (ALU E2M1)
// ---------------------------------------------------------------------------
template <uint NSG>
static inline void run_nvfp4_m4_alu_sk_8x16x64(
    device const bfloat* x,
    device const uchar* w_u8,
    device const uchar* sc_u8,
    device bfloat* y,
    constant Nvfp4GemmM4Params& p,
    threadgroup half* s_w,
    uint2 tgid,
    uint sgitg,
    uint lane
) {
    constexpr uint LD = 72u;
    uint n0 = tgid.x * 16u;
    uint m0 = tgid.y * 8u;
    if (n0 >= p.n || m0 >= p.m) return;
    uint m_rem = min(8u, p.m - m0);

    ulong k_u64 = ulong(p.k);
    ulong k_packed = k_u64 >> 1u;
    ulong k_sc = k_u64 >> 4u;
    // Only complete activation tiles are safe for a 64-wide MPP read.
    uint k_tiles = p.k >> 6u;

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
    bool row_ok = (row < p.n);
    device const uchar* w_row = w_u8 + ulong(row) * k_packed;
    device const uchar* s_row = sc_u8 + ulong(row) * k_sc;
    threadgroup half4* dst4 = (threadgroup half4*)(my_w + r_off * LD + g_half * 32u);

    if ((p.k & 63u) == 0u) {
        for (uint kt = sgitg; kt < k_tiles; kt += NSG) {
            uint k0 = kt << 6u;
            if (row_ok) {
                uint kc = k0 + g_half * 32u;
                uint4 wv = *reinterpret_cast<device const uint4*>(w_row + ulong(kc >> 1u));
                uchar2 sc2 = *reinterpret_cast<device const uchar2*>(s_row + ulong(kc >> 4u));
                half s0 = e4m3_h128(sc2.x);
                half s1 = e4m3_h128(sc2.y);
                dst4[0] = decode_e2m1_raw(wv.x) * s0;
                dst4[1] = decode_e2m1_raw(wv.x >> 16u) * s0;
                dst4[2] = decode_e2m1_raw(wv.y) * s0;
                dst4[3] = decode_e2m1_raw(wv.y >> 16u) * s0;
                dst4[4] = decode_e2m1_raw(wv.z) * s1;
                dst4[5] = decode_e2m1_raw(wv.z >> 16u) * s1;
                dst4[6] = decode_e2m1_raw(wv.w) * s1;
                dst4[7] = decode_e2m1_raw(wv.w >> 16u) * s1;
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
                if (row_ok) {
                    uint2 wv = *reinterpret_cast<device const uint2*>(w_row + ulong(kb >> 1u));
                    half s0 = e4m3_h128(s_row[kb >> 4u]);
                    bdst[0] = decode_e2m1_raw(wv.x) * s0;
                    bdst[1] = decode_e2m1_raw(wv.x >> 16u) * s0;
                    bdst[2] = decode_e2m1_raw(wv.y) * s0;
                    bdst[3] = decode_e2m1_raw(wv.y >> 16u) * s0;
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
        if (tm < m_rem && out_row < p.n) {
            float sum = 0.0f;
            #pragma unroll
            for (uint sg = 0u; sg < NSG; ++sg) sum += s_red[sg * 128u + lid];
            // Finish partial tiles in complete NVFP4 groups of 16.
            for (uint k = k_tiles * 64u; k < p.k; k += 16u) {
                half scale = e4m3_h128(sc_u8[ulong(out_row) * k_sc + (k >> 4u)]);
                device const bfloat4* a = reinterpret_cast<device const bfloat4*>(x + ulong(m0 + tm) * k_u64 + k);
                device const ushort* b = reinterpret_cast<device const ushort*>(w_u8 + ulong(out_row) * k_packed + (k >> 1u));
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    sum += dot(float4(a[j]), float4(decode_e2m1_raw(b[j]) * scale));
                }
            }
            float val = sum * (512.0f * p.gs2);
            ulong idx = ulong(m0 + tm) * ulong(p.n) + ulong(out_row);
            y[idx] = (p.add_inplace != 0u) ? bfloat(float(y[idx]) + val) : bfloat(val);
        }
    }
}
#endif

} // namespace laminar_m4_dec
";

const DECODE_FAST_FP8_T1_MSL: &str = r"
// === Static FP8-B128 M = 1 Entrypoints ===
[[max_total_threads_per_threadgroup(256)]]
kernel void laminar_gemm_fp8_b128_alu_32l2r_256_t1(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_m4_dec::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    laminar_m4_dec::run_fp8_alu_sub<1u, 32u, 2u, 256u, false>(x, w, s, y, p, tgid, tid);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void laminar_gemm_fp8_b128_alu_32l1r_32_t1(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_m4_dec::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    laminar_m4_dec::run_fp8_alu_sub<1u, 32u, 1u, 32u, false>(x, w, s, y, p, tgid, tid);
}
";

const DECODE_FAST_NVFP4_T1_MSL: &str = r"
// === Static NVFP4 M = 1 Entrypoint ===
[[max_total_threads_per_threadgroup(32)]]
kernel void laminar_nvfp4_gemm_alu_32l1r_32_t1(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w_u8 [[buffer(1)]],
    device const uchar* sc_u8 [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_m4_dec::Nvfp4Gemm4rParams& p [[buffer(4)]],
    uint tid_g [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    laminar_m4_dec::run_nvfp4_alu_32l1r_32_t1(x, w_u8, sc_u8, y, p, tid_g, lane);
}
";

const DECODE_FAST_FP8_M4_SK_MSL: &str = r"
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// === FP8-B128 Metal 4 Split-K Entrypoints (ALU E4M3FN) ===
[[max_total_threads_per_threadgroup(256)]]
kernel void laminar_gemm_fp8_b128_m4_sk8_8x16x32(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_m4_dec::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half s_w[8 * 16 * 40];
    laminar_m4_dec::run_fp8_m4_sk_8x16<8u, 32u, 40u>(x, w, s, y, p, s_w, tgid, sgitg, lane);
}

[[max_total_threads_per_threadgroup(384)]]
kernel void laminar_gemm_fp8_b128_m4_sk12_8x16x32(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_m4_dec::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half s_w[12 * 16 * 40];
    laminar_m4_dec::run_fp8_m4_sk_8x16<12u, 32u, 40u>(x, w, s, y, p, s_w, tgid, sgitg, lane);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void laminar_gemm_fp8_b128_m4_sk8_ld64_8x16x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_m4_dec::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half s_w[8 * 16 * 64];
    laminar_m4_dec::run_fp8_m4_sk_8x16<8u, 64u, 64u>(x, w, s, y, p, s_w, tgid, sgitg, lane);
}

[[max_total_threads_per_threadgroup(384)]]
kernel void laminar_gemm_fp8_b128_m4_sk12_8x16x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_m4_dec::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half s_w[12 * 16 * 72];
    laminar_m4_dec::run_fp8_m4_sk_8x16<12u, 64u, 72u>(x, w, s, y, p, s_w, tgid, sgitg, lane);
}
#endif
";

const DECODE_FAST_NVFP4_M4_SK_MSL: &str = r"
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// === NVFP4 Metal 4 Split-K Entrypoints (Zero-FP4-LUT ALU E2M1) ===
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_nvfp4_gemm_m4_alu_sk4_8x16x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w_u8 [[buffer(1)]],
    device const uchar* sc_u8 [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_m4_dec::Nvfp4GemmM4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half s_w[4 * 16 * 72];
    laminar_m4_dec::run_nvfp4_m4_alu_sk_8x16x64<4u>(x, w_u8, sc_u8, y, p, s_w, tgid, sgitg, lane);
}

[[max_total_threads_per_threadgroup(224)]]
kernel void laminar_nvfp4_gemm_m4_alu_sk7_8x16x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w_u8 [[buffer(1)]],
    device const uchar* sc_u8 [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_m4_dec::Nvfp4GemmM4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half s_w[7 * 16 * 72];
    laminar_m4_dec::run_nvfp4_m4_alu_sk_8x16x64<7u>(x, w_u8, sc_u8, y, p, s_w, tgid, sgitg, lane);
}

[[max_total_threads_per_threadgroup(448)]]
kernel void laminar_nvfp4_gemm_m4_alu_sk14_8x16x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w_u8 [[buffer(1)]],
    device const uchar* sc_u8 [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_m4_dec::Nvfp4GemmM4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half s_w[14 * 16 * 72];
    laminar_m4_dec::run_nvfp4_m4_alu_sk_8x16x64<14u>(x, w_u8, sc_u8, y, p, s_w, tgid, sgitg, lane);
}
#endif
";

/// Emits the Apple10 Metal 4 & MSL 3.1+ FP8-B128 and/or NVFP4 `M = 1..8` decode/verify fast-path
/// kernels into `out` with self-contained ABI-identical param structs.
pub(super) fn emit_metal4_decode_fast_kernels(out: &mut String, emit_fp8: bool, emit_nvfp4: bool) {
    if !emit_fp8 && !emit_nvfp4 {
        return;
    }
    out.push_str(DECODE_FAST_HELPERS_MSL);

    if emit_fp8 {
        out.push_str(DECODE_FAST_FP8_T1_MSL);
        for nt in 2u32..=8u32 {
            let split2 = if nt >= 7 { "true" } else { "false" };
            let _ = write!(
                out,
                r"
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_fp8_b128_alu_16l1r_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_m4_dec::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {{
    laminar_m4_dec::run_fp8_alu_sub<{nt}u, 16u, 1u, 128u, {split2}>(x, w, s, y, p, tgid, tid);
}}
"
            );
        }

        for nt in 4u32..=8u32 {
            let split2 = if nt >= 7 { "true" } else { "false" };
            let _ = write!(
                out,
                r"
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_fp8_b128_alu_8l1r_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_m4_dec::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {{
    laminar_m4_dec::run_fp8_alu_sub<{nt}u, 8u, 1u, 128u, {split2}>(x, w, s, y, p, tgid, tid);
}}
"
            );
        }

        for nt in 2u32..=6u32 {
            let _ = write!(
                out,
                r"
[[max_total_threads_per_threadgroup(64)]]
kernel void laminar_gemm_fp8_b128_alu_coop64_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* s [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_m4_dec::GemmDimsParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float red[2 * {nt}];
    laminar_m4_dec::run_fp8_alu_coop64<{nt}u>(x, w, s, y, p, red, tgid, sgitg, lane);
}}
"
            );
        }
        out.push_str(DECODE_FAST_FP8_M4_SK_MSL);
    }

    if emit_nvfp4 {
        out.push_str(DECODE_FAST_NVFP4_T1_MSL);
        for nt in 2u32..=6u32 {
            let _ = write!(
                out,
                r"
[[max_total_threads_per_threadgroup(64)]]
kernel void laminar_nvfp4_gemm_alu_coop64_2r_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w_u8 [[buffer(1)]],
    device const uchar* sc_u8 [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_m4_dec::Nvfp4Gemm4rParams& p [[buffer(4)]],
    uint tid_g [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    threadgroup float red[4 * {nt}];
    laminar_m4_dec::run_nvfp4_alu_coop64_2r<{nt}u>(x, w_u8, sc_u8, y, p, red, tid_g, sgitg, lane);
}}
"
            );
        }
        out.push_str(DECODE_FAST_NVFP4_M4_SK_MSL);
    }
}
