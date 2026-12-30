//! Apple10 Metal 4 & MSL 3.1+ high-throughput NVFP4 (ModelOpt FP4 E2M1 + group-16 FP8 E4M3FN +
//! scalar F32 `gs2`) GEMV/GEMM fast paths for `M = 1` decode and `M = 2..8` speculative verify
//! (e.g. `Hy4.1` `DFly2.1` verify shapes).
//!
//! Three complementary kernel families sharing the exact `LaminarNvfp4Gemm4rParams` and
//! `LaminarNvfp4GemmM4Params` ABIs:
//!
//! 1. **Zero-TGEMEM `M = 1` 16-lane sub-SG decode** (`laminar_nvfp4_gemm_fast_{u4,u2}_16l1r_t1`):
//!    16 lanes/row (`8` rows/TG, `tg=128`), `uint4`/`uint2` coalesced loads + constant-cache
//!    quarter-scaled `kE2m1QPairH2[256]` + `kE4m3PosF[128]`, zero TGEMEM, zero barriers.
//! 2. **Zero-TGEMEM 2-phase split-X register-tiled verify** (`laminar_nvfp4_gemm_fast_32l4r_t{2..6}`,
//!    `laminar_nvfp4_gemm_fast_32l2r_t{2..8}`):
//!    Reuses a single `half4 xv[NT]` register bank across low-4 and high-4 phases of each `uint`
//!    (8 FP4 weights/lane) to eliminate the Apple10 register-spill cliff at `M = 5..8`.
//! 3. **Apple10 Metal 4 Neural Accelerator `8x16x64` Split-K** (`laminar_nvfp4_gemm_m4_sk{4,7,14}_8x16x64`):
//!    Bank-conflict-free `LD = 72` staging with aliased `s_red` reduction buffer (`9.0 / 15.75 / 31.5 KiB`),
//!    excelling on short-`K` (`q_b_proj`), small-`N` (`shared_gate/up`), and `M = 7..8` verify.

use std::fmt::Write as _;

const NVFP4_FAST_HELPERS_MSL: &str = r"
// --- Laminar Apple10 NVFP4 Fast Paths (Zero-TGEMEM Split-X + Metal 4 8x16x64 Split-K) ---
namespace laminar_nvfp4_fast {

// Quarter-scaled E2M1 pair LUT: [-1.5h, +1.5h] (4x overflow headroom in half4 dot;
// post-scaled by 4.0f * gs2 once per output element).
constant half2 kE2m1QPairH2[256] = {
    half2(0.0h, 0.0h), half2(0.125h, 0.0h), half2(0.25h, 0.0h), half2(0.375h, 0.0h),
    half2(0.5h, 0.0h), half2(0.75h, 0.0h), half2(1.0h, 0.0h), half2(1.5h, 0.0h),
    half2(-0.0h, 0.0h), half2(-0.125h, 0.0h), half2(-0.25h, 0.0h), half2(-0.375h, 0.0h),
    half2(-0.5h, 0.0h), half2(-0.75h, 0.0h), half2(-1.0h, 0.0h), half2(-1.5h, 0.0h),
    half2(0.0h, 0.125h), half2(0.125h, 0.125h), half2(0.25h, 0.125h), half2(0.375h, 0.125h),
    half2(0.5h, 0.125h), half2(0.75h, 0.125h), half2(1.0h, 0.125h), half2(1.5h, 0.125h),
    half2(-0.0h, 0.125h), half2(-0.125h, 0.125h), half2(-0.25h, 0.125h), half2(-0.375h, 0.125h),
    half2(-0.5h, 0.125h), half2(-0.75h, 0.125h), half2(-1.0h, 0.125h), half2(-1.5h, 0.125h),
    half2(0.0h, 0.25h), half2(0.125h, 0.25h), half2(0.25h, 0.25h), half2(0.375h, 0.25h),
    half2(0.5h, 0.25h), half2(0.75h, 0.25h), half2(1.0h, 0.25h), half2(1.5h, 0.25h),
    half2(-0.0h, 0.25h), half2(-0.125h, 0.25h), half2(-0.25h, 0.25h), half2(-0.375h, 0.25h),
    half2(-0.5h, 0.25h), half2(-0.75h, 0.25h), half2(-1.0h, 0.25h), half2(-1.5h, 0.25h),
    half2(0.0h, 0.375h), half2(0.125h, 0.375h), half2(0.25h, 0.375h), half2(0.375h, 0.375h),
    half2(0.5h, 0.375h), half2(0.75h, 0.375h), half2(1.0h, 0.375h), half2(1.5h, 0.375h),
    half2(-0.0h, 0.375h), half2(-0.125h, 0.375h), half2(-0.25h, 0.375h), half2(-0.375h, 0.375h),
    half2(-0.5h, 0.375h), half2(-0.75h, 0.375h), half2(-1.0h, 0.375h), half2(-1.5h, 0.375h),
    half2(0.0h, 0.5h), half2(0.125h, 0.5h), half2(0.25h, 0.5h), half2(0.375h, 0.5h),
    half2(0.5h, 0.5h), half2(0.75h, 0.5h), half2(1.0h, 0.5h), half2(1.5h, 0.5h),
    half2(-0.0h, 0.5h), half2(-0.125h, 0.5h), half2(-0.25h, 0.5h), half2(-0.375h, 0.5h),
    half2(-0.5h, 0.5h), half2(-0.75h, 0.5h), half2(-1.0h, 0.5h), half2(-1.5h, 0.5h),
    half2(0.0h, 0.75h), half2(0.125h, 0.75h), half2(0.25h, 0.75h), half2(0.375h, 0.75h),
    half2(0.5h, 0.75h), half2(0.75h, 0.75h), half2(1.0h, 0.75h), half2(1.5h, 0.75h),
    half2(-0.0h, 0.75h), half2(-0.125h, 0.75h), half2(-0.25h, 0.75h), half2(-0.375h, 0.75h),
    half2(-0.5h, 0.75h), half2(-0.75h, 0.75h), half2(-1.0h, 0.75h), half2(-1.5h, 0.75h),
    half2(0.0h, 1.0h), half2(0.125h, 1.0h), half2(0.25h, 1.0h), half2(0.375h, 1.0h),
    half2(0.5h, 1.0h), half2(0.75h, 1.0h), half2(1.0h, 1.0h), half2(1.5h, 1.0h),
    half2(-0.0h, 1.0h), half2(-0.125h, 1.0h), half2(-0.25h, 1.0h), half2(-0.375h, 1.0h),
    half2(-0.5h, 1.0h), half2(-0.75h, 1.0h), half2(-1.0h, 1.0h), half2(-1.5h, 1.0h),
    half2(0.0h, 1.5h), half2(0.125h, 1.5h), half2(0.25h, 1.5h), half2(0.375h, 1.5h),
    half2(0.5h, 1.5h), half2(0.75h, 1.5h), half2(1.0h, 1.5h), half2(1.5h, 1.5h),
    half2(-0.0h, 1.5h), half2(-0.125h, 1.5h), half2(-0.25h, 1.5h), half2(-0.375h, 1.5h),
    half2(-0.5h, 1.5h), half2(-0.75h, 1.5h), half2(-1.0h, 1.5h), half2(-1.5h, 1.5h),
    half2(0.0h, -0.0h), half2(0.125h, -0.0h), half2(0.25h, -0.0h), half2(0.375h, -0.0h),
    half2(0.5h, -0.0h), half2(0.75h, -0.0h), half2(1.0h, -0.0h), half2(1.5h, -0.0h),
    half2(-0.0h, -0.0h), half2(-0.125h, -0.0h), half2(-0.25h, -0.0h), half2(-0.375h, -0.0h),
    half2(-0.5h, -0.0h), half2(-0.75h, -0.0h), half2(-1.0h, -0.0h), half2(-1.5h, -0.0h),
    half2(0.0h, -0.125h), half2(0.125h, -0.125h), half2(0.25h, -0.125h), half2(0.375h, -0.125h),
    half2(0.5h, -0.125h), half2(0.75h, -0.125h), half2(1.0h, -0.125h), half2(1.5h, -0.125h),
    half2(-0.0h, -0.125h), half2(-0.125h, -0.125h), half2(-0.25h, -0.125h), half2(-0.375h, -0.125h),
    half2(-0.5h, -0.125h), half2(-0.75h, -0.125h), half2(-1.0h, -0.125h), half2(-1.5h, -0.125h),
    half2(0.0h, -0.25h), half2(0.125h, -0.25h), half2(0.25h, -0.25h), half2(0.375h, -0.25h),
    half2(0.5h, -0.25h), half2(0.75h, -0.25h), half2(1.0h, -0.25h), half2(1.5h, -0.25h),
    half2(-0.0h, -0.25h), half2(-0.125h, -0.25h), half2(-0.25h, -0.25h), half2(-0.375h, -0.25h),
    half2(-0.5h, -0.25h), half2(-0.75h, -0.25h), half2(-1.0h, -0.25h), half2(-1.5h, -0.25h),
    half2(0.0h, -0.375h), half2(0.125h, -0.375h), half2(0.25h, -0.375h), half2(0.375h, -0.375h),
    half2(0.5h, -0.375h), half2(0.75h, -0.375h), half2(1.0h, -0.375h), half2(1.5h, -0.375h),
    half2(-0.0h, -0.375h), half2(-0.125h, -0.375h), half2(-0.25h, -0.375h), half2(-0.375h, -0.375h),
    half2(-0.5h, -0.375h), half2(-0.75h, -0.375h), half2(-1.0h, -0.375h), half2(-1.5h, -0.375h),
    half2(0.0h, -0.5h), half2(0.125h, -0.5h), half2(0.25h, -0.5h), half2(0.375h, -0.5h),
    half2(0.5h, -0.5h), half2(0.75h, -0.5h), half2(1.0h, -0.5h), half2(1.5h, -0.5h),
    half2(-0.0h, -0.5h), half2(-0.125h, -0.5h), half2(-0.25h, -0.5h), half2(-0.375h, -0.5h),
    half2(-0.5h, -0.5h), half2(-0.75h, -0.5h), half2(-1.0h, -0.5h), half2(-1.5h, -0.5h),
    half2(0.0h, -0.75h), half2(0.125h, -0.75h), half2(0.25h, -0.75h), half2(0.375h, -0.75h),
    half2(0.5h, -0.75h), half2(0.75h, -0.75h), half2(1.0h, -0.75h), half2(1.5h, -0.75h),
    half2(-0.0h, -0.75h), half2(-0.125h, -0.75h), half2(-0.25h, -0.75h), half2(-0.375h, -0.75h),
    half2(-0.5h, -0.75h), half2(-0.75h, -0.75h), half2(-1.0h, -0.75h), half2(-1.5h, -0.75h),
    half2(0.0h, -1.0h), half2(0.125h, -1.0h), half2(0.25h, -1.0h), half2(0.375h, -1.0h),
    half2(0.5h, -1.0h), half2(0.75h, -1.0h), half2(1.0h, -1.0h), half2(1.5h, -1.0h),
    half2(-0.0h, -1.0h), half2(-0.125h, -1.0h), half2(-0.25h, -1.0h), half2(-0.375h, -1.0h),
    half2(-0.5h, -1.0h), half2(-0.75h, -1.0h), half2(-1.0h, -1.0h), half2(-1.5h, -1.0h),
    half2(0.0h, -1.5h), half2(0.125h, -1.5h), half2(0.25h, -1.5h), half2(0.375h, -1.5h),
    half2(0.5h, -1.5h), half2(0.75h, -1.5h), half2(1.0h, -1.5h), half2(1.5h, -1.5h),
    half2(-0.0h, -1.5h), half2(-0.125h, -1.5h), half2(-0.25h, -1.5h), half2(-0.375h, -1.5h),
    half2(-0.5h, -1.5h), half2(-0.75h, -1.5h), half2(-1.0h, -1.5h), half2(-1.5h, -1.5h),
};

constant float kE4m3PosF[128] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
};

static inline float e4m3_f32_lut(uchar u) {
    float v = kE4m3PosF[u & 0x7fu];
    return (u & 0x80u) ? -v : v;
}

static inline half4 decode_u16_q(uint w16) {
    return half4(kE2m1QPairH2[w16 & 0xffu], kE2m1QPairH2[(w16 >> 8u) & 0xffu]);
}

// ---------------------------------------------------------------------------
// Family 1: Zero-TGEMEM M=1 16-lane sub-SG decode (8 rows/TG, tg=128)
// ---------------------------------------------------------------------------
static inline void run_u4_16l1r_t1(
    device const bfloat* x,
    device const uchar* w_u8,
    device const uchar* sc_u8,
    device bfloat* y,
    constant LaminarNvfp4Gemm4rParams& p,
    uint tid_g,
    uint sgitg,
    uint lane
) {
    uint sub_id = lane >> 4u;
    uint sub_lane = lane & 15u;
    uint row = tid_g * 8u + sgitg * 2u + sub_id;
    if (row >= p.n) return;

    ulong w_row = ulong(row) * ulong(p.k >> 1u);
    ulong s_row = ulong(row) * ulong(p.k >> 4u);
    float acc = 0.0f;

    uint kk0 = sub_lane * 32u;
    if ((p.k & 31u) == 0u) {
        // Fast aligned path: K % 32 == 0 guarantees 16B-aligned uint4 weight loads & 2B-aligned uchar2 scales.
        for (uint kb = 0u; kb < p.k; kb += 512u) {
            uint kk = kb + kk0;
            if (kk < p.k) {
                uint4 wv = *reinterpret_cast<device const uint4*>(w_u8 + w_row + ulong(kk >> 1u));
                uchar2 sc2 = *reinterpret_cast<device const uchar2*>(sc_u8 + s_row + ulong(kk >> 4u));
                float sf0 = e4m3_f32_lut(sc2.x);
                float sf1 = e4m3_f32_lut(sc2.y);

                half4 x0 = half4(*reinterpret_cast<device const bfloat4*>(x + kk));
                acc = fma(float(dot(decode_u16_q(wv.x), x0)), sf0, acc);
                half4 x1 = half4(*reinterpret_cast<device const bfloat4*>(x + kk + 4u));
                acc = fma(float(dot(decode_u16_q(wv.x >> 16u), x1)), sf0, acc);
                half4 x2 = half4(*reinterpret_cast<device const bfloat4*>(x + kk + 8u));
                acc = fma(float(dot(decode_u16_q(wv.y), x2)), sf0, acc);
                half4 x3 = half4(*reinterpret_cast<device const bfloat4*>(x + kk + 12u));
                acc = fma(float(dot(decode_u16_q(wv.y >> 16u), x3)), sf0, acc);

                half4 x4 = half4(*reinterpret_cast<device const bfloat4*>(x + kk + 16u));
                acc = fma(float(dot(decode_u16_q(wv.z), x4)), sf1, acc);
                half4 x5 = half4(*reinterpret_cast<device const bfloat4*>(x + kk + 20u));
                acc = fma(float(dot(decode_u16_q(wv.z >> 16u), x5)), sf1, acc);
                half4 x6 = half4(*reinterpret_cast<device const bfloat4*>(x + kk + 24u));
                acc = fma(float(dot(decode_u16_q(wv.w), x6)), sf1, acc);
                half4 x7 = half4(*reinterpret_cast<device const bfloat4*>(x + kk + 28u));
                acc = fma(float(dot(decode_u16_q(wv.w >> 16u), x7)), sf1, acc);
            }
        }
    } else {
        // Odd-multiple-of-16 K: 8B-aligned uint2 weight loads and byte-aligned scale loads.
        for (uint kb = 0u; kb < p.k; kb += 256u) {
            uint kk = kb + sub_lane * 16u;
            if (kk < p.k) {
                uint2 wv = *reinterpret_cast<device const uint2*>(w_u8 + w_row + ulong(kk >> 1u));
                float sf0 = e4m3_f32_lut(sc_u8[s_row + ulong(kk >> 4u)]);
                acc = fma(float(dot(decode_u16_q(wv.x), half4(*reinterpret_cast<device const bfloat4*>(x + kk)))), sf0, acc);
                acc = fma(float(dot(decode_u16_q(wv.x >> 16u), half4(*reinterpret_cast<device const bfloat4*>(x + kk + 4u)))), sf0, acc);
                acc = fma(float(dot(decode_u16_q(wv.y), half4(*reinterpret_cast<device const bfloat4*>(x + kk + 8u)))), sf0, acc);
                acc = fma(float(dot(decode_u16_q(wv.y >> 16u), half4(*reinterpret_cast<device const bfloat4*>(x + kk + 12u)))), sf0, acc);
            }
        }
    }

    acc += simd_shuffle_down(acc, 8u);
    acc += simd_shuffle_down(acc, 4u);
    acc += simd_shuffle_down(acc, 2u);
    acc += simd_shuffle_down(acc, 1u);
    if (sub_lane == 0u) {
        float val = acc * (4.0f * p.gs2);
        y[row] = (p.add_inplace != 0u) ? bfloat(float(y[row]) + val) : bfloat(val);
    }
}

static inline void run_u2_16l1r_t1(
    device const bfloat* x,
    device const uchar* w_u8,
    device const uchar* sc_u8,
    device bfloat* y,
    constant LaminarNvfp4Gemm4rParams& p,
    uint tid_g,
    uint sgitg,
    uint lane
) {
    uint sub_id = lane >> 4u;
    uint sub_lane = lane & 15u;
    uint row = tid_g * 8u + sgitg * 2u + sub_id;
    if (row >= p.n) return;

    ulong w_row = ulong(row) * ulong(p.k >> 1u);
    ulong s_row = ulong(row) * ulong(p.k >> 4u);
    float acc = 0.0f;

    uint kk0 = sub_lane * 16u;
    for (uint kb = 0u; kb < p.k; kb += 256u) {
        uint kk = kb + kk0;
        if (kk < p.k) {
            uint2 wv = *reinterpret_cast<device const uint2*>(w_u8 + w_row + ulong(kk >> 1u));
            float sf = e4m3_f32_lut(sc_u8[s_row + ulong(kk >> 4u)]);
            half ds = dot(decode_u16_q(wv.x), half4(*reinterpret_cast<device const bfloat4*>(x + kk)));
            ds += dot(decode_u16_q(wv.x >> 16u), half4(*reinterpret_cast<device const bfloat4*>(x + kk + 4u)));
            ds += dot(decode_u16_q(wv.y), half4(*reinterpret_cast<device const bfloat4*>(x + kk + 8u)));
            ds += dot(decode_u16_q(wv.y >> 16u), half4(*reinterpret_cast<device const bfloat4*>(x + kk + 12u)));
            acc = fma(float(ds), sf, acc);
        }
    }

    acc += simd_shuffle_down(acc, 8u);
    acc += simd_shuffle_down(acc, 4u);
    acc += simd_shuffle_down(acc, 2u);
    acc += simd_shuffle_down(acc, 1u);
    if (sub_lane == 0u) {
        float val = acc * (4.0f * p.gs2);
        y[row] = (p.add_inplace != 0u) ? bfloat(float(y[row]) + val) : bfloat(val);
    }
}

// ---------------------------------------------------------------------------
// Family 2: Zero-TGEMEM 2-phase split-X register-tiled verify (R=4 or R=2)
// ---------------------------------------------------------------------------
template <uint NT, uint R>
static inline void run_u32s_32l(
    device const bfloat* x,
    device const uchar* w_u8,
    device const uchar* sc_u8,
    device bfloat* y,
    constant LaminarNvfp4Gemm4rParams& p,
    uint tid_g,
    uint sgitg,
    uint lane
) {
    uint base_row = (tid_g * 4u + sgitg) * R;
    if (base_row >= p.n) return;

    uint k_packed = p.k >> 1u;
    uint k_sc = p.k >> 4u;
    float acc[R][NT];
    for (uint r = 0u; r < R; ++r) {
        for (uint t = 0u; t < NT; ++t) acc[r][t] = 0.0f;
    }

    // Clamp out-of-bounds tail rows once outside the K-loop so the inner loop has zero row branches.
    device const uchar* w_ptr[R];
    device const uchar* s_ptr[R];
    for (uint r = 0u; r < R; ++r) {
        uint row = min(base_row + r, p.n - 1u);
        w_ptr[r] = w_u8 + ulong(row) * ulong(k_packed);
        s_ptr[r] = sc_u8 + ulong(row) * ulong(k_sc);
    }

    uint kk0 = lane * 8u;
    for (uint kb = 0u; kb < p.k; kb += 256u) {
        uint kk = kb + kk0;
        if (kk < p.k) {
            uint wp = kk >> 1u;
            uint sp = kk >> 4u;
            // Phase 0: load low 4 BF16 inputs per token into single half4 xv[NT] register bank.
            half4 xv[NT];
            for (uint t = 0u; t < NT; ++t) {
                xv[t] = half4(*reinterpret_cast<device const bfloat4*>(x + ulong(t) * ulong(p.k) + kk));
            }
            uint wv[R];
            float sf[R];
            half d0[R][NT];
            for (uint r = 0u; r < R; ++r) {
                wv[r] = *reinterpret_cast<device const uint*>(w_ptr[r] + wp);
                sf[r] = e4m3_f32_lut(s_ptr[r][sp]);
                half4 w0 = decode_u16_q(wv[r]);
                for (uint t = 0u; t < NT; ++t) {
                    d0[r][t] = dot(w0, xv[t]);
                }
            }
            // Phase 1: overwrite xv[NT] with high 4 BF16 inputs and emit 1 float FMA per 8 weights.
            for (uint t = 0u; t < NT; ++t) {
                xv[t] = half4(*reinterpret_cast<device const bfloat4*>(x + ulong(t) * ulong(p.k) + kk + 4u));
            }
            for (uint r = 0u; r < R; ++r) {
                half4 w1 = decode_u16_q(wv[r] >> 16u);
                for (uint t = 0u; t < NT; ++t) {
                    acc[r][t] = fma(float(d0[r][t] + dot(w1, xv[t])), sf[r], acc[r][t]);
                }
            }
        }
    }

    float gscale = 4.0f * p.gs2;
    ulong n_u64 = ulong(p.n);
    for (uint r = 0u; r < R; ++r) {
        uint row = base_row + r;
        if (row < p.n) {
            for (uint t = 0u; t < NT; ++t) {
                float s = simd_sum(acc[r][t]);
                if (lane == 0u) {
                    float val = s * gscale;
                    ulong idx = ulong(t) * n_u64 + ulong(row);
                    y[idx] = (p.add_inplace != 0u) ? bfloat(float(y[idx]) + val) : bfloat(val);
                }
            }
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// ---------------------------------------------------------------------------
// Family 3: Apple10 Metal 4 Neural Accelerator 8x16x64 Split-K (LD=72, aliased s_red)
// ---------------------------------------------------------------------------
template <uint NSG>
static inline void run_m4_sk_8x16x64(
    device const bfloat* x,
    device const uchar* w_u8,
    device const uchar* sc_u8,
    device bfloat* y,
    constant LaminarNvfp4GemmM4Params& p,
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
    ulong w_row = ulong(row) * k_packed;
    ulong s_row = ulong(row) * k_sc;
    threadgroup half* dst = my_w + r_off * LD + g_half * 32u;

    if ((p.k & 63u) == 0u) {
        // Fast aligned path: K % 64 == 0 guarantees 16B-aligned uint4 weight loads & 2B-aligned uchar2 scales.
        for (uint kt = sgitg; kt < k_tiles; kt += NSG) {
            uint k0 = kt << 6u;
            if (row_ok) {
                ulong wp = ulong(k0 >> 1u) + ulong(g_half * 16u);
                ulong sp = ulong(k0 >> 4u) + ulong(g_half * 2u);
                uint4 wv = *reinterpret_cast<device const uint4*>(w_u8 + w_row + wp);
                uchar2 sc2 = *reinterpret_cast<device const uchar2*>(sc_u8 + s_row + sp);
                half s0 = half(e4m3_f32_lut(sc2.x));
                half s1 = half(e4m3_f32_lut(sc2.y));
                *reinterpret_cast<threadgroup half4*>(dst + 0u)  = decode_u16_q(wv.x) * s0;
                *reinterpret_cast<threadgroup half4*>(dst + 4u)  = decode_u16_q(wv.x >> 16u) * s0;
                *reinterpret_cast<threadgroup half4*>(dst + 8u)  = decode_u16_q(wv.y) * s0;
                *reinterpret_cast<threadgroup half4*>(dst + 12u) = decode_u16_q(wv.y >> 16u) * s0;
                *reinterpret_cast<threadgroup half4*>(dst + 16u) = decode_u16_q(wv.z) * s1;
                *reinterpret_cast<threadgroup half4*>(dst + 20u) = decode_u16_q(wv.z >> 16u) * s1;
                *reinterpret_cast<threadgroup half4*>(dst + 24u) = decode_u16_q(wv.w) * s1;
                *reinterpret_cast<threadgroup half4*>(dst + 28u) = decode_u16_q(wv.w >> 16u) * s1;
            } else {
                for (uint j = 0u; j < 32u; j += 4u) {
                    *reinterpret_cast<threadgroup half4*>(dst + j) = half4(0.0h);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto tA = tA0.slice(int(k0), 0);
            op.run(tA, tB, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        // General K % 16 == 0 path (tail K-tile or odd-multiple-of-16 K).
        for (uint kt = sgitg; kt < k_tiles; kt += NSG) {
            uint k0 = kt << 6u;
            uint k_base = k0 + g_half * 32u;
            for (uint blk = 0u; blk < 2u; ++blk) {
                uint kb = k_base + blk * 16u;
                threadgroup half* bdst = dst + blk * 16u;
                if (row_ok) {
                    uint2 wv = *reinterpret_cast<device const uint2*>(w_u8 + w_row + ulong(kb >> 1u));
                    half sf = half(e4m3_f32_lut(sc_u8[s_row + ulong(kb >> 4u)]));
                    *reinterpret_cast<threadgroup half4*>(bdst + 0u)  = decode_u16_q(wv.x) * sf;
                    *reinterpret_cast<threadgroup half4*>(bdst + 4u)  = decode_u16_q(wv.x >> 16u) * sf;
                    *reinterpret_cast<threadgroup half4*>(bdst + 8u)  = decode_u16_q(wv.y) * sf;
                    *reinterpret_cast<threadgroup half4*>(bdst + 12u) = decode_u16_q(wv.y >> 16u) * sf;
                } else {
                    *reinterpret_cast<threadgroup half4*>(bdst + 0u)  = half4(0.0h);
                    *reinterpret_cast<threadgroup half4*>(bdst + 4u)  = half4(0.0h);
                    *reinterpret_cast<threadgroup half4*>(bdst + 8u)  = half4(0.0h);
                    *reinterpret_cast<threadgroup half4*>(bdst + 12u) = half4(0.0h);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto tA = tA0.slice(int(k0), 0);
            op.run(tA, tB, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Alias s_red onto s_w after all simdgroups finish reading s_w: keeps sk7 <= 16 KiB (2 TGs/core)
    // and sk14 <= 32 KiB (Apple10 threadgroup memory limit).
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
            for (uint s = 0u; s < NSG; ++s) {
                sum += s_red[s * 128u + lid];
            }
            // Finish partial tiles in complete NVFP4 groups of 16.
            for (uint k = k_tiles * 64u; k < p.k; k += 16u) {
                half scale = half(e4m3_f32_lut(sc_u8[ulong(out_row) * k_sc + (k >> 4u)]));
                device const bfloat4* a = reinterpret_cast<device const bfloat4*>(x + ulong(m0 + tm) * k_u64 + k);
                device const ushort* b = reinterpret_cast<device const ushort*>(w_u8 + ulong(out_row) * k_packed + (k >> 1u));
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    sum += dot(float4(a[j]), float4(decode_u16_q(b[j]) * scale));
                }
            }
            float val = sum * (4.0f * p.gs2);
            ulong idx = ulong(m0 + tm) * ulong(p.n) + ulong(out_row);
            y[idx] = (p.add_inplace != 0u) ? bfloat(float(y[idx]) + val) : bfloat(val);
        }
    }
}
#endif

} // namespace laminar_nvfp4_fast

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_nvfp4_gemm_fast_u4_16l1r_t1(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w_u8 [[buffer(1)]],
    device const uchar* sc_u8 [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant LaminarNvfp4Gemm4rParams& p [[buffer(4)]],
    uint tid_g [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    laminar_nvfp4_fast::run_u4_16l1r_t1(x, w_u8, sc_u8, y, p, tid_g, sgitg, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_nvfp4_gemm_fast_u2_16l1r_t1(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w_u8 [[buffer(1)]],
    device const uchar* sc_u8 [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant LaminarNvfp4Gemm4rParams& p [[buffer(4)]],
    uint tid_g [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    laminar_nvfp4_fast::run_u2_16l1r_t1(x, w_u8, sc_u8, y, p, tid_g, sgitg, lane);
}
";

const NVFP4_FAST_M4_SK_MSL: &str = r"
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_nvfp4_gemm_m4_sk4_8x16x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w_u8 [[buffer(1)]],
    device const uchar* sc_u8 [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant LaminarNvfp4GemmM4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half s_w[4 * 16 * 72];
    laminar_nvfp4_fast::run_m4_sk_8x16x64<4u>(x, w_u8, sc_u8, y, p, s_w, tgid, sgitg, lane);
}

[[max_total_threads_per_threadgroup(224)]]
kernel void laminar_nvfp4_gemm_m4_sk7_8x16x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w_u8 [[buffer(1)]],
    device const uchar* sc_u8 [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant LaminarNvfp4GemmM4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half s_w[7 * 16 * 72];
    laminar_nvfp4_fast::run_m4_sk_8x16x64<7u>(x, w_u8, sc_u8, y, p, s_w, tgid, sgitg, lane);
}

[[max_total_threads_per_threadgroup(448)]]
kernel void laminar_nvfp4_gemm_m4_sk14_8x16x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w_u8 [[buffer(1)]],
    device const uchar* sc_u8 [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant LaminarNvfp4GemmM4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half s_w[14 * 16 * 72];
    laminar_nvfp4_fast::run_m4_sk_8x16x64<14u>(x, w_u8, sc_u8, y, p, s_w, tgid, sgitg, lane);
}
#endif
";

/// Emits the Apple10 Metal 4 & MSL 3.1+ NVFP4 `M = 1..8` fast-path kernels into `out`
/// (assuming `LaminarNvfp4Gemm4rParams` and `LaminarNvfp4GemmM4Params` are already emitted).
pub(super) fn emit_nvfp4_fast_kernels(out: &mut String) {
    out.push_str(NVFP4_FAST_HELPERS_MSL);

    for nt in 2u32..=6u32 {
        let _ = write!(
            out,
            r"
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_nvfp4_gemm_fast_32l4r_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w_u8 [[buffer(1)]],
    device const uchar* sc_u8 [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant LaminarNvfp4Gemm4rParams& p [[buffer(4)]],
    uint tid_g [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    laminar_nvfp4_fast::run_u32s_32l<{nt}u, 4u>(x, w_u8, sc_u8, y, p, tid_g, sgitg, lane);
}}
"
        );
    }

    for nt in 2u32..=8u32 {
        let _ = write!(
            out,
            r"
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_nvfp4_gemm_fast_32l2r_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w_u8 [[buffer(1)]],
    device const uchar* sc_u8 [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant LaminarNvfp4Gemm4rParams& p [[buffer(4)]],
    uint tid_g [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    laminar_nvfp4_fast::run_u32s_32l<{nt}u, 2u>(x, w_u8, sc_u8, y, p, tid_g, sgitg, lane);
}}
"
        );
    }

    out.push_str(NVFP4_FAST_M4_SK_MSL);
}
