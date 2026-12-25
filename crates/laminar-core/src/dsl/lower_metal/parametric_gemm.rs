//! Unified Parametric Metal Quantized GEMM Lowering Engine (`WeightCodec x Layout x Epilogue x Schedule`).
//!
//! Connects Laminar's unified [`TensorFormat`] algebra ([`crate::format`]) to a single
//! zero-overhead MSL 3.1+ (`4r`/`2r` register-tiled decode/verify `t1..t8`) and Apple10 Metal 4
//! (`mpp::tensor_ops::matmul2d` double-buffered prefill) codegen engine.
//!
//! Each weight format implements the compact [`MetalWeightCodec`] trait (~35–45 lines of MSL
//! decode/staging hooks), while:
//! - Shared math & LUT helpers (`FP8_E4M3_H256`, `ue8m0_mul16_f32`, `e4m3_to_f32`, `kE2M1Q`,
//!   `sigmoid_f32`) are emitted **once** per translation unit.
//! - The register-tiled `N_TOK = 1..=8` decode/verify loop (`pgemm_decode_run`,
//!   `pgemm_gate_up_swiglu_2r_run`) is written **once** across Linear (`BF16`/`F32`/`AddInplace`),
//!   Tail Interleaved RoPE, Grouped Projection, and Fused Dual Gate+Up+Clamped SwiGLU.
//! - The Apple10 Metal 4 `matmul2d` double-buffered tile engine (`pgemm_m4_run`,
//!   `pgemm_gate_up_swiglu_m4_run`) is written **once** across `64x32x64` and `128x64x64`.

use std::fmt::Write as _;

use crate::{dsl::metal4_abi::Metal4FastPathFlags, format::TensorFormat};

/// Parametric Metal weight-format codec connecting [`TensorFormat`] metadata to
/// zero-overhead MSL 3.1+ decode/verify and Apple10 Metal 4 `matmul2d` prefill lowering.
pub trait MetalWeightCodec {
    /// Canonical lowercase codec identifier (`"fp8_b32"`, `"nvfp4"`, `"int8_rowwise"`, `"bf16"`).
    fn id(&self) -> &'static str;
    /// Unified Laminar [`TensorFormat`] descriptor for this weight encoding.
    fn tensor_format(&self) -> TensorFormat;
    /// MSL `struct` identifier implementing the `laminar_pgemm` codec concept.
    fn msl_codec_type(&self) -> &'static str;
    /// Whether MSL kernels using this codec require a 16-entry `threadgroup half lut[16]`.
    fn needs_tg_lut(&self) -> bool;
    /// Elements processed per simdgroup K-step (`128` for FP8/INT8/BF16, `256` for NVFP4).
    fn decode_k_step(&self) -> u32;
    /// Emits the codec's compact MSL `struct` implementing `init_lut`, `load_x`, `load_w_row`,
    /// `fma_dot`, `post_scale`, and (for Metal 4) `stage_m4_tile`.
    fn emit_msl_codec(&self, out: &mut String, emit_m4: bool);
}

/// OCP FP8 E4M3 + block-32×32 UE8M0 weight codec (overflow-proof `FP8 / 16` + `ue8m0_mul16`).
pub struct Fp8B32Ue8m0Codec;

/// ModelOpt NVFP4 (FP4 E2M1 + block-16 FP8 E4M3 + scalar F32 `gs2`) weight codec
/// (`threadgroup half lut[16]` pre-scaled by `1/4` + `4.0 * gs2` post-scale).
pub struct Nvfp4E4m3Gs2Codec;

/// Rowwise symmetric INT8 (`char4` + per-row `float w_scale[n]`) weight codec.
pub struct Int8RowwiseCodec;

/// Dense BF16 with uniform F32 output scale weight codec.
pub struct Bf16ScaleCodec;

/// Returns all built-in parametric Metal weight codecs connected to [`TensorFormat`].
#[must_use]
pub fn registered_metal_weight_codecs() -> [&'static dyn MetalWeightCodec; 4] {
    [
        &Fp8B32Ue8m0Codec,
        &Nvfp4E4m3Gs2Codec,
        &Int8RowwiseCodec,
        &Bf16ScaleCodec,
    ]
}

impl MetalWeightCodec for Fp8B32Ue8m0Codec {
    fn id(&self) -> &'static str {
        "fp8_b32"
    }

    fn tensor_format(&self) -> TensorFormat {
        TensorFormat::mxfp8()
    }

    fn msl_codec_type(&self) -> &'static str {
        "Fp8B32Ue8m0Codec"
    }

    fn needs_tg_lut(&self) -> bool {
        false
    }

    fn decode_k_step(&self) -> u32 {
        128
    }

    fn emit_msl_codec(&self, out: &mut String, emit_m4: bool) {
        out.push_str(FP8_CODEC_MSL);
        if emit_m4 {
            out.push_str(FP8_CODEC_M4_MSL);
        }
    }
}

impl MetalWeightCodec for Nvfp4E4m3Gs2Codec {
    fn id(&self) -> &'static str {
        "nvfp4"
    }

    fn tensor_format(&self) -> TensorFormat {
        TensorFormat::nvfp4()
    }

    fn msl_codec_type(&self) -> &'static str {
        "Nvfp4E4m3Gs2Codec"
    }

    fn needs_tg_lut(&self) -> bool {
        true
    }

    fn decode_k_step(&self) -> u32 {
        256
    }

    fn emit_msl_codec(&self, out: &mut String, emit_m4: bool) {
        out.push_str(NVFP4_CODEC_MSL);
        if emit_m4 {
            out.push_str(NVFP4_CODEC_M4_MSL);
        }
    }
}

impl MetalWeightCodec for Int8RowwiseCodec {
    fn id(&self) -> &'static str {
        "int8_rowwise"
    }

    fn tensor_format(&self) -> TensorFormat {
        TensorFormat::int8()
    }

    fn msl_codec_type(&self) -> &'static str {
        "Int8RowwiseCodec"
    }

    fn needs_tg_lut(&self) -> bool {
        false
    }

    fn decode_k_step(&self) -> u32 {
        128
    }

    fn emit_msl_codec(&self, out: &mut String, _emit_m4: bool) {
        out.push_str(INT8_ROWWISE_KERNELS_MSL);
    }
}

impl MetalWeightCodec for Bf16ScaleCodec {
    fn id(&self) -> &'static str {
        "bf16"
    }

    fn tensor_format(&self) -> TensorFormat {
        TensorFormat::bf16()
    }

    fn msl_codec_type(&self) -> &'static str {
        "Bf16ScaleCodec"
    }

    fn needs_tg_lut(&self) -> bool {
        false
    }

    fn decode_k_step(&self) -> u32 {
        128
    }

    fn emit_msl_codec(&self, out: &mut String, _emit_m4: bool) {
        out.push_str(BF16_SCALE_KERNELS_MSL);
    }
}

// ---------------------------------------------------------------------------
// Shared Math, LUT, and ABI Parameter Struct Definitions (Emitted Once)
// ---------------------------------------------------------------------------

const PGEMM_COMMON_MATH_MSL: &str = r"
// --- Laminar Parametric Quantized GEMM Engine (Shared Helpers) ---
namespace laminar_pgemm {

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

} // namespace laminar_pgemm
";

const PGEMM_FP8_LUT_MSL: &str = r"
namespace laminar_pgemm {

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

static inline half4 decode4_fp8_div16(uchar4 w) {
    return half4(
        FP8_E4M3_H256[w.x],
        FP8_E4M3_H256[w.y],
        FP8_E4M3_H256[w.z],
        FP8_E4M3_H256[w.w]
    ) * 0.0625h;
}

} // namespace laminar_pgemm
";

const FP8_ABI_STRUCTS_MSL: &str = r"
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

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
struct LaminarFp8GemmM4Params {
    uint m;
    uint n;
    uint k;
    uint s_stride;
    uint add_inplace;
};

struct LaminarFp8GemmM4RopeParams {
    uint m;
    uint n;
    uint k;
    uint s_stride;
    uint head_dim;
    uint rope_dim;
};

struct LaminarGroupedFp8M4Params {
    uint m;
    uint o_groups;
    uint o_rank;
    uint group_in;
    uint s_stride;
};

struct LaminarFp8GateUpM4Params {
    uint m;
    uint n;
    uint k;
    uint s_stride;
    float limit;
};
#endif
";

const NVFP4_ABI_STRUCTS_MSL: &str = r"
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
#endif
";

// ---------------------------------------------------------------------------
// Weight Codec Implementations (~35–45 lines each)
// ---------------------------------------------------------------------------

const FP8_CODEC_MSL: &str = r"
namespace laminar_pgemm {

struct Fp8B32Ue8m0Codec {
    enum : uint {
        K_SHIFT = 7u, // 128 elems per step
        SYMMETRIC_GATE_CLAMP = 1u,
    };

    struct WeightDesc {
        device const uchar* w;
        device const uchar* sc;
        ulong ku;
        ulong s_stride;
    };

    struct XTile {
        half4 v0;
    };

    struct WTile {
        half4 w0;
        float sc;
    };

    static inline void init_lut(threadgroup half*, uint) {}

    static inline XTile load_x(device const bfloat* xp, uint st, uint lane) {
        ulong col = ulong((st << 7u) + (lane << 2u));
        return XTile { half4(*(device const bfloat4*)(xp + col)) };
    }

    static inline WTile load_w_row(
        WeightDesc wd,
        uint row_g,
        uint st,
        uint lane,
        threadgroup const half*
    ) {
        ulong col = ulong((st << 7u) + (lane << 2u));
        ulong s_idx = ulong(row_g >> 5u) * wd.s_stride + ulong((st << 2u) + (lane >> 3u));
        half4 wv = decode4_fp8_div16(*(device const uchar4*)(wd.w + ulong(row_g) * wd.ku + col));
        return WTile { wv, ue8m0_mul16_f32(wd.sc[s_idx]) };
    }

    static inline float fma_dot(WTile wt, XTile xt, float acc) {
        return fma(float(dot(xt.v0, wt.w0)), wt.sc, acc);
    }

    static inline float post_scale(WeightDesc) {
        return 1.0f;
    }

    template <uint COLS_PER_THREAD>
    static inline void stage_m4_tile(
        WeightDesc wd,
        uint row_g,
        uint k_col,
        threadgroup const half*,
        threadgroup bfloat4* sw4
    ) {
        float sf = ue8m0_f32(wd.sc[ulong(row_g >> 5u) * wd.s_stride + ulong(k_col >> 5u)]);
        device const uchar4* wp4 = (device const uchar4*)(wd.w + ulong(row_g) * wd.ku + ulong(k_col));
        #pragma unroll
        for (uint j = 0u; j < COLS_PER_THREAD / 4u; ++j) {
            uchar4 wv = wp4[j];
            sw4[j] = bfloat4(float4(
                float(FP8_E4M3_H256[wv.x]),
                float(FP8_E4M3_H256[wv.y]),
                float(FP8_E4M3_H256[wv.z]),
                float(FP8_E4M3_H256[wv.w])
            ) * sf);
        }
    }
};

} // namespace laminar_pgemm
";

const FP8_CODEC_M4_MSL: &str = "";

const NVFP4_CODEC_MSL: &str = r"
namespace laminar_pgemm {

static inline float e4m3_to_f32(uchar b) {
    uint exp = (uint(b) >> 3u) & 0x0Fu;
    uint man = uint(b) & 0x07u;
    ushort hbits = ushort(((exp + 8u) << 10u) | (man << 7u));
    half hv = (exp == 0u) ? (half(man) * 0.001953125h) : as_type<half>(hbits);
    return float(hv);
}

static inline void init_nvfp4_tg_lut(threadgroup half* lut, uint tid) {
    if (tid < 16u) {
        constexpr half kE2M1Q[16] = {
            0.0h, 0.125h, 0.25h, 0.375h, 0.5h, 0.75h, 1.0h, 1.5h,
            -0.0h, -0.125h, -0.25h, -0.375h, -0.5h, -0.75h, -1.0h, -1.5h,
        };
        lut[tid] = kE2M1Q[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

static inline half4 decode4_nvfp4_tg(uint packed4, threadgroup const half* lut) {
    return half4(
        lut[packed4 & 0xFu],
        lut[(packed4 >> 4u) & 0xFu],
        lut[(packed4 >> 8u) & 0xFu],
        lut[(packed4 >> 12u) & 0xFu]
    );
}

static inline void decode8_nvfp4_tg(
    uint w_u32,
    threadgroup const half* lut,
    thread half4& w0,
    thread half4& w1
) {
    w0 = decode4_nvfp4_tg(w_u32, lut);
    w1 = decode4_nvfp4_tg(w_u32 >> 16u, lut);
}

static inline void unpack16_nvfp4_to_bf4(
    device const uchar* w_ptr,
    float sf_gs2,
    threadgroup const half* lut,
    threadgroup bfloat4* dst
) {
    uint v0 = *(device const uint*)(w_ptr);
    uint v1 = *(device const uint*)(w_ptr + 4u);
    float s4 = 4.0f * sf_gs2;
    half4 h0, h1, h2, h3;
    decode8_nvfp4_tg(v0, lut, h0, h1);
    decode8_nvfp4_tg(v1, lut, h2, h3);
    dst[0] = bfloat4(float4(h0) * s4);
    dst[1] = bfloat4(float4(h1) * s4);
    dst[2] = bfloat4(float4(h2) * s4);
    dst[3] = bfloat4(float4(h3) * s4);
}

struct Nvfp4E4m3Gs2Codec {
    enum : uint {
        K_SHIFT = 8u, // 256 elems per step
        SYMMETRIC_GATE_CLAMP = 0u,
    };

    struct WeightDesc {
        device const uchar* w;
        device const uchar* sc;
        ulong ws;
        ulong ss;
        float gs2;
    };

    struct XTile {
        half4 v0;
        half4 v1;
    };

    struct WTile {
        half4 w0;
        half4 w1;
        float sc;
    };

    static inline void init_lut(threadgroup half* lut, uint tid) {
        init_nvfp4_tg_lut(lut, tid);
    }

    static inline XTile load_x(device const bfloat* xp, uint st, uint lane) {
        device const bfloat* p = xp + ulong((st << 8u) + (lane << 3u));
        return XTile {
            half4(*(device const bfloat4*)(p)),
            half4(*(device const bfloat4*)(p + 4u)),
        };
    }

    static inline WTile load_w_row(
        WeightDesc wd,
        uint row_g,
        uint st,
        uint lane,
        threadgroup const half* lut
    ) {
        ulong w_off = ulong(row_g) * wd.ws + ulong((st << 7u) + (lane << 2u));
        ulong s_off = ulong(row_g) * wd.ss + ulong((st << 4u) + (lane >> 1u));
        half4 w0, w1;
        decode8_nvfp4_tg(*(device const uint*)(wd.w + w_off), lut, w0, w1);
        return WTile { w0, w1, e4m3_to_f32(wd.sc[s_off]) };
    }

    static inline float fma_dot(WTile wt, XTile xt, float acc) {
        return fma(float(dot(wt.w0, xt.v0) + dot(wt.w1, xt.v1)), wt.sc, acc);
    }

    static inline float post_scale(WeightDesc wd) {
        return 4.0f * wd.gs2;
    }

    template <uint COLS_PER_THREAD>
    static inline void stage_m4_tile(
        WeightDesc wd,
        uint row_g,
        uint k_col,
        threadgroup const half* lut,
        threadgroup bfloat4* sw4
    ) {
        ulong w_row_base = ulong(row_g) * wd.ws;
        ulong s_row_base = ulong(row_g) * wd.ss;
        constexpr uint kBlksPerThread = COLS_PER_THREAD / 16u;
        #pragma unroll
        for (uint b = 0u; b < kBlksPerThread; ++b) {
            uint kc = k_col + b * 16u;
            float sf = e4m3_to_f32(wd.sc[s_row_base + ulong(kc >> 4u)]) * wd.gs2;
            unpack16_nvfp4_to_bf4(wd.w + w_row_base + ulong(kc >> 1u), sf, lut, sw4 + b * 4u);
        }
    }
};

} // namespace laminar_pgemm
";

const NVFP4_CODEC_M4_MSL: &str = "";

// ---------------------------------------------------------------------------
// Unified MSL 3.1+ Parametric Decode/Verify Engine (Written ONCE!)
// ---------------------------------------------------------------------------

const PGEMM_DECODE_ENGINE_MSL: &str = r"
namespace laminar_pgemm {

template <
    typename Codec,
    uint N_TOK,
    uint ROWS_PER_SG,
    bool OUT_F32,
    bool HAS_ROPE
>
static inline void pgemm_decode_run(
    device const bfloat* x,
    typename Codec::WeightDesc wd,
    device void* y_void,
    device const float* cos_tbl,
    device const float* sin_tbl,
    device const uint* pos_ids,
    uint row_lim,
    uint k_dim,
    uint out_row_offset,
    ulong x_row_stride,
    ulong x_group_off,
    ulong y_row_stride,
    uint add_inplace,
    uint head_dim,
    uint rope_dim,
    threadgroup half* lut,
    uint tg_x,
    uint tg_y,
    uint tid,
    uint sg,
    uint lane
) {
    Codec::init_lut(lut, tid);

    uint local_n0 = tg_x * (4u * ROWS_PER_SG) + sg * ROWS_PER_SG;
    if (local_n0 >= row_lim) return;
    uint t_base = tg_y * N_TOK;
    uint out_n0 = out_row_offset + local_n0;

    bool ok[ROWS_PER_SG];
    uint row_g[ROWS_PER_SG];
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        ok[r] = (local_n0 + r) < row_lim;
        row_g[r] = ok[r] ? (out_n0 + r) : out_n0;
    }

    float acc[ROWS_PER_SG][N_TOK];
    #pragma unroll
    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    device const bfloat* x_base = x + ulong(t_base) * x_row_stride + x_group_off;
    uint n_steps = k_dim >> Codec::K_SHIFT;
    for (uint st = 0u; st < n_steps; ++st) {
        typename Codec::XTile xt[N_TOK];
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            xt[t] = Codec::load_x(x_base + ulong(t) * x_row_stride, st, lane);
        }
        #pragma unroll
        for (uint r = 0u; r < ROWS_PER_SG; ++r) {
            auto wt = Codec::load_w_row(wd, row_g[r], st, lane, lut);
            #pragma unroll
            for (uint t = 0u; t < N_TOK; ++t) {
                acc[r][t] = Codec::fma_dot(wt, xt[t], acc[r][t]);
            }
        }
    }

    float psc = Codec::post_scale(wd);
    uint ch0 = (HAS_ROPE && head_dim > 0u) ? (out_n0 % head_dim) : 0u;
    uint rope_start = HAS_ROPE ? (head_dim - rope_dim) : 0u;
    uint half_rope = HAS_ROPE ? (rope_dim >> 1u) : 0u;

    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        float val[ROWS_PER_SG];
        #pragma unroll
        for (uint r = 0u; r < ROWS_PER_SG; ++r) {
            val[r] = simd_sum(acc[r][t]) * psc;
        }
        if (lane == 0u) {
            ulong di0 = ulong(t_base + t) * y_row_stride + ulong(out_n0);
            if (HAS_ROPE) {
                device bfloat* yb = (device bfloat*)y_void;
                ulong pos_base = (rope_dim > 0u)
                    ? (ulong(pos_ids[t_base + t]) * ulong(half_rope))
                    : 0ul;
                #pragma unroll
                for (uint p_idx = 0u; p_idx < (ROWS_PER_SG >> 1u); ++p_idx) {
                    uint r0 = p_idx * 2u;
                    uint r1 = r0 + 1u;
                    uint ch = ch0 + r0;
                    if (ok[r1] && rope_dim > 0u && ch >= rope_start) {
                        ulong cs = pos_base + ulong((ch - rope_start) >> 1u);
                        float c = cos_tbl[cs];
                        float s = sin_tbl[cs];
                        yb[di0 + ulong(r0)] = bfloat(fma(val[r0], c, -val[r1] * s));
                        yb[di0 + ulong(r1)] = bfloat(fma(val[r0], s,  val[r1] * c));
                    } else {
                        if (ok[r0]) yb[di0 + ulong(r0)] = bfloat(val[r0]);
                        if (ok[r1]) yb[di0 + ulong(r1)] = bfloat(val[r1]);
                    }
                }
            } else if (OUT_F32) {
                device float* yf = (device float*)y_void;
                #pragma unroll
                for (uint r = 0u; r < ROWS_PER_SG; ++r) {
                    if (ok[r]) yf[di0 + ulong(r)] = val[r];
                }
            } else {
                device bfloat* yb = (device bfloat*)y_void;
                if (add_inplace != 0u) {
                    #pragma unroll
                    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
                        if (ok[r]) yb[di0 + ulong(r)] = bfloat(float(yb[di0 + ulong(r)]) + val[r]);
                    }
                } else {
                    #pragma unroll
                    for (uint r = 0u; r < ROWS_PER_SG; ++r) {
                        if (ok[r]) yb[di0 + ulong(r)] = bfloat(val[r]);
                    }
                }
            }
        }
    }
}

template <typename Codec, uint N_TOK>
static inline void pgemm_gate_up_swiglu_2r_run(
    device const bfloat* x,
    typename Codec::WeightDesc wd_g,
    typename Codec::WeightDesc wd_u,
    device bfloat* y,
    uint n_dim,
    uint k_dim,
    float limit,
    threadgroup half* lut,
    uint2 tgid,
    uint tid,
    uint sg,
    uint lane
) {
    Codec::init_lut(lut, tid);

    uint n0 = tgid.x * 8u + sg * 2u;
    if (n0 >= n_dim) return;
    uint t_base = tgid.y * N_TOK;
    bool ok1 = (n0 + 1u) < n_dim;
    uint row0 = n0;
    uint row1 = ok1 ? (n0 + 1u) : n0;

    float ag0[N_TOK], ag1[N_TOK], au0[N_TOK], au1[N_TOK];
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        ag0[t] = 0.0f; ag1[t] = 0.0f; au0[t] = 0.0f; au1[t] = 0.0f;
    }

    ulong ku = ulong(k_dim);
    device const bfloat* x_base = x + ulong(t_base) * ku;
    uint n_steps = k_dim >> Codec::K_SHIFT;
    for (uint st = 0u; st < n_steps; ++st) {
        typename Codec::XTile xt[N_TOK];
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) {
            xt[t] = Codec::load_x(x_base + ulong(t) * ku, st, lane);
        }
        auto wg0 = Codec::load_w_row(wd_g, row0, st, lane, lut);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) ag0[t] = Codec::fma_dot(wg0, xt[t], ag0[t]);
        auto wu0 = Codec::load_w_row(wd_u, row0, st, lane, lut);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) au0[t] = Codec::fma_dot(wu0, xt[t], au0[t]);
        auto wg1 = Codec::load_w_row(wd_g, row1, st, lane, lut);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) ag1[t] = Codec::fma_dot(wg1, xt[t], ag1[t]);
        auto wu1 = Codec::load_w_row(wd_u, row1, st, lane, lut);
        #pragma unroll
        for (uint t = 0u; t < N_TOK; ++t) au1[t] = Codec::fma_dot(wu1, xt[t], au1[t]);
    }

    float g_sc = Codec::post_scale(wd_g);
    float u_sc = Codec::post_scale(wd_u);
    ulong nu = ulong(n_dim);
    #pragma unroll
    for (uint t = 0u; t < N_TOK; ++t) {
        float gs0 = simd_sum(ag0[t]) * g_sc;
        float us0 = simd_sum(au0[t]) * u_sc;
        float gs1 = simd_sum(ag1[t]) * g_sc;
        float us1 = simd_sum(au1[t]) * u_sc;
        if (lane == 0u) {
            ulong base = ulong(t_base + t) * nu + ulong(n0);
            float gc0 = (limit > 0.0f)
                ? (Codec::SYMMETRIC_GATE_CLAMP ? clamp(gs0, -limit, limit) : min(gs0, limit))
                : gs0;
            float uc0 = (limit > 0.0f) ? clamp(us0, -limit, limit) : us0;
            y[base] = bfloat((gc0 * sigmoid_f32(gc0)) * uc0);
            if (ok1) {
                float gc1 = (limit > 0.0f)
                    ? (Codec::SYMMETRIC_GATE_CLAMP ? clamp(gs1, -limit, limit) : min(gs1, limit))
                    : gs1;
                float uc1 = (limit > 0.0f) ? clamp(us1, -limit, limit) : us1;
                y[base + 1ul] = bfloat((gc1 * sigmoid_f32(gc1)) * uc1);
            }
        }
    }
}

} // namespace laminar_pgemm
";

// ---------------------------------------------------------------------------
// Unified Apple10 Metal 4 (`mpp::tensor_ops::matmul2d`) Prefill Engine (Written ONCE!)
// ---------------------------------------------------------------------------

const PGEMM_M4_ENGINE_MSL: &str = r"
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)

namespace laminar_pgemm {

template <
    typename Codec,
    uint BM,
    uint BN,
    uint BK,
    bool OUT_F32,
    bool HAS_ROPE
>
static inline void pgemm_m4_run(
    device const bfloat* x,
    typename Codec::WeightDesc wd,
    device void* y_void,
    device const float* cos_tbl,
    device const float* sin_tbl,
    device const uint* pos_ids,
    uint m_dim,
    uint n_lim,
    uint k_dim,
    uint out_row_offset,
    uint x_row_stride,
    uint x_k_base,
    ulong y_row_stride,
    uint y_col_offset,
    uint add_inplace,
    uint head_dim,
    uint rope_dim,
    threadgroup half* lut,
    threadgroup bfloat* s_w_all,
    uint tg_x,
    uint tg_y,
    uint tid
) {
    Codec::init_lut(lut, tid);

    uint m0 = tg_y * BM;
    uint local_n0 = tg_x * BN;
    if (m0 >= m_dim || local_n0 >= n_lim) return;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(x_row_stride),
        dextents<int, 2>(int(x_row_stride), int(m_dim - m0))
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
    uint w_row_l = tid / kThreadsPerRow;
    uint w_col_l = (tid % kThreadsPerRow) * kColsPerThread;
    uint local_row = local_n0 + w_row_l;
    uint w_row_g = out_row_offset + local_row;
    uint buf = 0u;

    for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
        threadgroup bfloat* s_w = s_w_all + buf * (BN * BK);
        uint k_col = k0 + w_col_l;
        threadgroup bfloat4* sw4 = (threadgroup bfloat4*)(&s_w[w_row_l * BK + w_col_l]);
        if (local_row < n_lim && k_col < k_dim) {
            Codec::template stage_m4_tile<kColsPerThread>(wd, w_row_g, k_col, lut, sw4);
        } else {
            #pragma unroll
            for (uint j = 0u; j < kColsPerThread / 4u; ++j) sw4[j] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tA0.slice(int(x_k_base + k0), 0);
        if (buf == 0u) op.run(tA, tB0, c_coop);
        else           op.run(tA, tB1, c_coop);
        buf ^= 1u;
    }

    if (HAS_ROPE) {
        device bfloat* yb = (device bfloat*)y_void;
        uint n0 = y_col_offset + local_n0;
        uint ch0 = (head_dim > 0u) ? (n0 % head_dim) : 0u;
        uint rope_start = head_dim - rope_dim;
        if (rope_dim > 0u && ch0 + BN > rope_start) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float* s_c = (threadgroup float*)s_w_all;
            auto tC = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(
                s_c, dextents<int, 2>(int(BN), int(BM))
            );
            c_coop.store(tC);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint half_rope = rope_dim >> 1u;
            uint pairs_per_row = BN >> 1u;
            uint m_lim = min(BM, m_dim - m0);
            for (uint pidx = tid; pidx < m_lim * pairs_per_row; pidx += 128u) {
                uint lm = pidx / pairs_per_row;
                uint lp = pidx % pairs_per_row;
                uint ln = local_n0 + lp * 2u;
                if (ln < n_lim) {
                    float a = s_c[lm * BN + lp * 2u];
                    float b = s_c[lm * BN + lp * 2u + 1u];
                    uint ch = ch0 + lp * 2u;
                    if (ch >= rope_start && ln + 1u < n_lim) {
                        ulong cs_idx = ulong(pos_ids[m0 + lm]) * ulong(half_rope)
                                     + ulong((ch - rope_start) >> 1u);
                        float c = cos_tbl[cs_idx];
                        float s = sin_tbl[cs_idx];
                        float ra = fma(a, c, -b * s);
                        float rb = fma(a, s,  b * c);
                        a = ra; b = rb;
                    }
                    ulong di = ulong(m0 + lm) * y_row_stride + ulong(y_col_offset + ln);
                    yb[di] = bfloat(a);
                    if (ln + 1u < n_lim) yb[di + 1ul] = bfloat(b);
                }
            }
            return;
        }
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < c_coop.get_capacity(); ++i) {
        if (c_coop.is_valid_element(i)) {
            auto idx = c_coop.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint ln = local_n0 + uint(idx[0]);
            if (gm < m_dim && ln < n_lim) {
                ulong di = ulong(gm) * y_row_stride + ulong(y_col_offset + ln);
                float v = c_coop[i];
                if (OUT_F32) {
                    ((device float*)y_void)[di] = v;
                } else {
                    device bfloat* yb = (device bfloat*)y_void;
                    yb[di] = (add_inplace != 0u) ? bfloat(float(yb[di]) + v) : bfloat(v);
                }
            }
        }
    }
}

template <typename Codec, uint BM, uint BN, uint BK>
static inline void pgemm_gate_up_swiglu_m4_run(
    device const bfloat* x,
    typename Codec::WeightDesc wd_g,
    typename Codec::WeightDesc wd_u,
    device bfloat* y,
    uint m_dim,
    uint n_dim,
    uint k_dim,
    float limit,
    threadgroup half* lut,
    threadgroup bfloat* s_wg,
    threadgroup bfloat* s_wu,
    uint2 tgid,
    uint tid
) {
    Codec::init_lut(lut, tid);

    uint m0 = tgid.y * BM;
    uint n0 = tgid.x * BN;
    if (m0 >= m_dim || n0 >= n_dim) return;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(k_dim),
        dextents<int, 2>(int(k_dim), int(m_dim - m0))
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
    uint w_row_l = tid / kThreadsPerRow;
    uint w_col_l = (tid % kThreadsPerRow) * kColsPerThread;
    uint w_row_g = n0 + w_row_l;

    for (uint k0 = 0u; k0 < k_dim; k0 += BK) {
        uint k_col = k0 + w_col_l;
        threadgroup bfloat4* dg4 = (threadgroup bfloat4*)(&s_wg[w_row_l * BK + w_col_l]);
        threadgroup bfloat4* du4 = (threadgroup bfloat4*)(&s_wu[w_row_l * BK + w_col_l]);
        if (w_row_g < n_dim && k_col < k_dim) {
            Codec::template stage_m4_tile<kColsPerThread>(wd_g, w_row_g, k_col, lut, dg4);
            Codec::template stage_m4_tile<kColsPerThread>(wd_u, w_row_g, k_col, lut, du4);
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

    ulong nu = ulong(n_dim);
    #pragma clang loop unroll(full)
    for (int i = 0; i < cg.get_capacity(); ++i) {
        if (cg.is_valid_element(i)) {
            auto idx = cg.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < m_dim && gn < n_dim) {
                float gc = (limit > 0.0f)
                    ? (Codec::SYMMETRIC_GATE_CLAMP ? clamp(cg[i], -limit, limit) : min(cg[i], limit))
                    : cg[i];
                float uc = (limit > 0.0f) ? clamp(cu[i], -limit, limit) : cu[i];
                y[ulong(gm) * nu + ulong(gn)] = bfloat((gc * sigmoid_f32(gc)) * uc);
            }
        }
    }
}

} // namespace laminar_pgemm

#endif
";

// ---------------------------------------------------------------------------
// INT8 Rowwise & BF16 Scaled Codec Kernels
// ---------------------------------------------------------------------------

const INT8_ROWWISE_KERNELS_MSL: &str = r"
// --- Laminar Rowwise INT8 Codec Kernels (MSL 3.1+ t1..t8 + AddBase + Metal 4 64x32x64) ---
struct LaminarInt8RowwiseAddBaseParams {
    uint n;
    uint k;
};

namespace laminar_pgemm {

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

    float a[N_TOK], b[N_TOK];
    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) { a[i] = 0.0f; b[i] = 0.0f; }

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
            if (ok1) y_f32[y_off1 + n_u64 * ulong(i)] = sb;
        }
    }
}

} // namespace laminar_pgemm

[[max_total_threads_per_threadgroup(128)]]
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

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
struct LaminarInt8RowwiseM4Params {
    uint m;
    uint n;
    uint k;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_gemm_int8_rowwise_m4_64x32x64(
    device const bfloat* x [[buffer(0)]],
    device const char* w_q [[buffer(1)]],
    device const float* w_scale [[buffer(2)]],
    device float* y_f32 [[buffer(3)]],
    constant LaminarInt8RowwiseM4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.m || n0 >= p.n) return;

    threadgroup half s_w_all[2 * 32 * 64];
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 32, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(min(64u, p.m - m0)))
    );
    auto tW0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(s_w_all, dextents<int, 2>(64, 32));
    auto tW1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(s_w_all + 32 * 64, dextents<int, 2>(64, 32));
    auto cc = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) if (cc.is_valid_element(i)) cc[i] = 0.0f;

    uint row_in_iter = tid >> 4u;
    uint col4 = (tid & 15u) * 4u;
    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.k; k0 += 64u) {
        threadgroup half* sw = s_w_all + buf * (32u * 64u);
        #pragma unroll
        for (uint r0 = 0u; r0 < 32u; r0 += 8u) {
            uint r = r0 + row_in_iter;
            uint gn = n0 + r;
            threadgroup half4* dst = (threadgroup half4*)(&sw[r * 64u + col4]);
            *dst = (gn < p.n && (k0 + col4) < p.k)
                ? half4(*(device const char4*)(w_q + ulong(gn) * ulong(p.k) + ulong(k0 + col4)))
                : half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tA0.slice(int(k0), 0);
        if (buf == 0u) op.run(tA, tW0, cc);
        else           op.run(tA, tW1, cc);
        buf ^= 1u;
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) {
        if (cc.is_valid_element(i)) {
            auto idx = cc.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < p.m && gn < p.n) {
                y_f32[ulong(gm) * ulong(p.n) + ulong(gn)] = cc[i] * w_scale[gn];
            }
        }
    }
}
#endif
";

const BF16_SCALE_KERNELS_MSL: &str = r"
// --- Laminar BF16 Scaled Codec Kernels (MSL 3.1+ t1..t8 + Metal 4 64x32x64) ---
struct LaminarBf16GemmScaleFastParams {
    uint n;
    uint k;
    float scale;
};

namespace laminar_pgemm {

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
        if (lane == 0u) y_f32[y_off] = s;
        return;
    }

    float acc[N_TOK];
    #pragma unroll
    for (uint i = 0u; i < N_TOK; ++i) acc[i] = 0.0f;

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
        if (lane == 0u) y_f32[y_off + n_u64 * ulong(i)] = s;
    }
}

} // namespace laminar_pgemm

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
struct LaminarBf16GemmScaleM4Params {
    uint m;
    uint n;
    uint k;
    float scale;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_bf16_gemm_f32_scale_m4_64x32x64(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device float* y_f32 [[buffer(2)]],
    constant LaminarBf16GemmScaleM4Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint m0 = tgid.y * 64u;
    uint n0 = tgid.x * 32u;
    if (m0 >= p.m || n0 >= p.n) return;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 32, 64, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(min(64u, p.m - m0)))
    );
    auto tB0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(w) + ulong(n0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(min(32u, p.n - n0)))
    );
    auto cc = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB0.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) if (cc.is_valid_element(i)) cc[i] = 0.0f;

    for (uint k0 = 0u; k0 < p.k; k0 += 64u) {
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
            if (gm < p.m && gn < p.n) {
                y_f32[ulong(gm) * ulong(p.n) + ulong(gn)] = cc[i] * p.scale;
            }
        }
    }
}
#endif
";

// ---------------------------------------------------------------------------
// Data-Driven Entrypoint Stampers (Preserves Exact Canonical ABI Symbols)
// ---------------------------------------------------------------------------

struct CodecEntrypointCfg {
    codec: &'static str,
    wd_linear: &'static str,
    wd_grouped: &'static str,
    wd_g1: &'static str,
    wd_g3: &'static str,
    lut_decl: &'static str,
    lut_arg: &'static str,
    linear_prefix: &'static str,
    grouped_prefix: &'static str,
    gate_up_prefix: &'static str,
    m4_linear_prefix: &'static str,
    m4_grouped_prefix: &'static str,
    m4_gate_up_prefix: &'static str,
    p_linear: &'static str,
    p_rope: &'static str,
    p_grouped: &'static str,
    p_gate_up: &'static str,
    p_m4_linear: &'static str,
    p_m4_rope: &'static str,
    p_m4_grouped: &'static str,
    p_m4_gate_up: &'static str,
    emit_f32_out: bool,
    t8_rows_per_sg: u32,
}

const FP8_ENTRY_CFG: CodecEntrypointCfg = CodecEntrypointCfg {
    codec: "laminar_pgemm::Fp8B32Ue8m0Codec",
    wd_linear: "laminar_pgemm::Fp8B32Ue8m0Codec::WeightDesc{w, scale, ulong(p.k), ulong(p.s_stride)}",
    wd_grouped: "laminar_pgemm::Fp8B32Ue8m0Codec::WeightDesc{w, scale, ulong(p.group_in), ulong(p.s_stride)}",
    wd_g1: "laminar_pgemm::Fp8B32Ue8m0Codec::WeightDesc{w1, s1, ulong(p.k), ulong(p.s_stride)}",
    wd_g3: "laminar_pgemm::Fp8B32Ue8m0Codec::WeightDesc{w3, s3, ulong(p.k), ulong(p.s_stride)}",
    lut_decl: "",
    lut_arg: "nullptr",
    linear_prefix: "laminar_fp8_b32_gemm_4r_h4",
    grouped_prefix: "laminar_grouped_fp8_4r_h4",
    gate_up_prefix: "laminar_fp8_gate_up_swiglu_2r_h4",
    m4_linear_prefix: "laminar_fp8_b32_gemm_m4",
    m4_grouped_prefix: "laminar_grouped_fp8_b32_m4",
    m4_gate_up_prefix: "laminar_fp8_b32_gate_up_swiglu_m4",
    p_linear: "LaminarFp8Gemm4rH4Params",
    p_rope: "LaminarFp8Gemm4rH4RopeParams",
    p_grouped: "LaminarGroupedFp84rH4Params",
    p_gate_up: "LaminarFp8GateUp2rH4Params",
    p_m4_linear: "LaminarFp8GemmM4Params",
    p_m4_rope: "LaminarFp8GemmM4RopeParams",
    p_m4_grouped: "LaminarGroupedFp8M4Params",
    p_m4_gate_up: "LaminarFp8GateUpM4Params",
    emit_f32_out: false,
    t8_rows_per_sg: 4,
};

const NVFP4_ENTRY_CFG: CodecEntrypointCfg = CodecEntrypointCfg {
    codec: "laminar_pgemm::Nvfp4E4m3Gs2Codec",
    wd_linear: "laminar_pgemm::Nvfp4E4m3Gs2Codec::WeightDesc{w, scale, ulong(p.k) >> 1u, ulong(p.k) >> 4u, p.gs2}",
    wd_grouped: "laminar_pgemm::Nvfp4E4m3Gs2Codec::WeightDesc{w, scale, ulong(p.group_in) >> 1u, ulong(p.group_in) >> 4u, p.gs2}",
    wd_g1: "laminar_pgemm::Nvfp4E4m3Gs2Codec::WeightDesc{w1, s1, ulong(p.k) >> 1u, ulong(p.k) >> 4u, p.gs1}",
    wd_g3: "laminar_pgemm::Nvfp4E4m3Gs2Codec::WeightDesc{w3, s3, ulong(p.k) >> 1u, ulong(p.k) >> 4u, p.gs3}",
    lut_decl: "    threadgroup half lut[16];\n",
    lut_arg: "lut",
    linear_prefix: "laminar_nvfp4_gemm_4r_h4",
    grouped_prefix: "laminar_grouped_nvfp4_4r_h4",
    gate_up_prefix: "laminar_nvfp4_gate_up_swiglu_2r_h4",
    m4_linear_prefix: "laminar_nvfp4_gemm_m4",
    m4_grouped_prefix: "laminar_grouped_nvfp4_m4",
    m4_gate_up_prefix: "laminar_nvfp4_gate_up_swiglu_m4",
    p_linear: "LaminarNvfp4Gemm4rParams",
    p_rope: "LaminarNvfp4Gemm4rRopeParams",
    p_grouped: "LaminarGroupedNvfp44rParams",
    p_gate_up: "LaminarNvfp4GateUp2rParams",
    p_m4_linear: "LaminarNvfp4GemmM4Params",
    p_m4_rope: "LaminarNvfp4GemmM4RopeParams",
    p_m4_grouped: "LaminarGroupedNvfp4M4Params",
    p_m4_gate_up: "LaminarNvfp4GateUpM4Params",
    emit_f32_out: true,
    t8_rows_per_sg: 2,
};

#[expect(
    clippy::too_many_lines,
    reason = "Stamps canonical MSL 3.1+ t1..t8 entrypoints from one declarative CodecEntrypointCfg."
)]
fn emit_decode_entrypoints(out: &mut String, c: &CodecEntrypointCfg) {
    let out_modes: &[(&str, &str)] = if c.emit_f32_out {
        &[("bf16", "false"), ("f32", "true")]
    } else {
        &[("bf16", "false")]
    };

    for &(suffix, out_f32) in out_modes {
        for nt in 1u32..=8u32 {
            let rpsg = if nt < 8 { 4u32 } else { c.t8_rows_per_sg };
            let _ = write!(
                out,
                r"
[[max_total_threads_per_threadgroup(128)]]
kernel void {lp}_{suffix}_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device void* y_void [[buffer(3)]],
    constant {pl}& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
{ld}    laminar_pgemm::pgemm_decode_run<{codec}, {nt}u, {rpsg}u, {out_f32}, false>(
        x, {wd}, y_void, nullptr, nullptr, nullptr,
        p.n, p.k, 0u, ulong(p.k), 0ul, ulong(p.n), p.add_inplace, 0u, 0u,
        {la}, tgid.x, tgid.y, tid, sg, lane
    );
}}
",
                lp = c.linear_prefix,
                pl = c.p_linear,
                ld = c.lut_decl,
                codec = c.codec,
                wd = c.wd_linear,
                la = c.lut_arg,
            );
        }
    }

    for nt in 1u32..=8u32 {
        let rpsg = if nt < 8 { 4u32 } else { c.t8_rows_per_sg };
        let _ = write!(
            out,
            r"
[[max_total_threads_per_threadgroup(128)]]
kernel void {lp}_rope_bf16_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    device const float* cos_tbl [[buffer(4)]],
    device const float* sin_tbl [[buffer(5)]],
    device const uint* pos_ids [[buffer(6)]],
    constant {pr}& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
{ld}    laminar_pgemm::pgemm_decode_run<{codec}, {nt}u, {rpsg}u, false, true>(
        x, {wd}, y, cos_tbl, sin_tbl, pos_ids,
        p.n, p.k, 0u, ulong(p.k), 0ul, ulong(p.n), 0u, p.head_dim, p.rope_dim,
        {la}, tgid.x, tgid.y, tid, sg, lane
    );
}}
",
            lp = c.linear_prefix,
            pr = c.p_rope,
            ld = c.lut_decl,
            codec = c.codec,
            wd = c.wd_linear,
            la = c.lut_arg,
        );
    }

    for nt in 1u32..=8u32 {
        let rpsg = if nt < 8 { 4u32 } else { c.t8_rows_per_sg };
        let _ = write!(
            out,
            r"
[[max_total_threads_per_threadgroup(128)]]
kernel void {gp}_bf16_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant {pg}& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
{ld}    uint g = tgid.z;
    if (g >= p.o_groups) return;
    ulong k_u64 = ulong(p.group_in);
    laminar_pgemm::pgemm_decode_run<{codec}, {nt}u, {rpsg}u, false, false>(
        x, {wd}, y, nullptr, nullptr, nullptr,
        p.o_rank, p.group_in, g * p.o_rank,
        ulong(p.o_groups) * k_u64, ulong(g) * k_u64, ulong(p.o_groups) * ulong(p.o_rank),
        0u, 0u, 0u,
        {la}, tgid.x, tgid.y, tid, sg, lane
    );
}}
",
            gp = c.grouped_prefix,
            pg = c.p_grouped,
            ld = c.lut_decl,
            codec = c.codec,
            wd = c.wd_grouped,
            la = c.lut_arg,
        );
    }

    for nt in 1u32..=8u32 {
        let _ = write!(
            out,
            r"
[[max_total_threads_per_threadgroup(128)]]
kernel void {gup}_bf16_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w1 [[buffer(1)]],
    device const uchar* s1 [[buffer(2)]],
    device const uchar* w3 [[buffer(3)]],
    device const uchar* s3 [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant {pgu}& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
{ld}    laminar_pgemm::pgemm_gate_up_swiglu_2r_run<{codec}, {nt}u>(
        x, {wd1}, {wd3}, y, p.n, p.k, p.limit, {la}, tgid, tid, sg, lane
    );
}}
",
            gup = c.gate_up_prefix,
            pgu = c.p_gate_up,
            ld = c.lut_decl,
            codec = c.codec,
            wd1 = c.wd_g1,
            wd3 = c.wd_g3,
            la = c.lut_arg,
        );
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Stamps Apple10 Metal 4 matmul2d prefill entrypoints from one CodecEntrypointCfg."
)]
fn emit_m4_entrypoints(out: &mut String, c: &CodecEntrypointCfg) {
    out.push_str("\n#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)\n");
    for (bm, bn, bk) in [
        (16u32, 32u32, 64u32),
        (64u32, 32u32, 64u32),
        (128u32, 64u32, 64u32),
    ] {
        let _ = write!(
            out,
            r"
[[max_total_threads_per_threadgroup(128)]]
kernel void {mp}_{bm}x{bn}x{bk}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device void* y_void [[buffer(3)]],
    constant {pm}& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {{
{ld}    threadgroup bfloat s_w_all[2 * {bn} * {bk}];
    laminar_pgemm::pgemm_m4_run<{codec}, {bm}u, {bn}u, {bk}u, false, false>(
        x, {wd}, y_void, nullptr, nullptr, nullptr,
        p.m, p.n, p.k, 0u, p.k, 0u, ulong(p.n), 0u, p.add_inplace, 0u, 0u,
        {la}, s_w_all, tgid.x, tgid.y, tid
    );
}}
",
            mp = c.m4_linear_prefix,
            pm = c.p_m4_linear,
            ld = c.lut_decl,
            codec = c.codec,
            wd = c.wd_linear,
            la = c.lut_arg,
        );
    }

    if c.emit_f32_out {
        let _ = write!(
            out,
            r"
[[max_total_threads_per_threadgroup(128)]]
kernel void {mp}_64x32x64_f32(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device void* y_void [[buffer(3)]],
    constant {pm}& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {{
{ld}    threadgroup bfloat s_w_all[2 * 32 * 64];
    laminar_pgemm::pgemm_m4_run<{codec}, 64u, 32u, 64u, true, false>(
        x, {wd}, y_void, nullptr, nullptr, nullptr,
        p.m, p.n, p.k, 0u, p.k, 0u, ulong(p.n), 0u, 0u, 0u, 0u,
        {la}, s_w_all, tgid.x, tgid.y, tid
    );
}}
",
            mp = c.m4_linear_prefix,
            pm = c.p_m4_linear,
            ld = c.lut_decl,
            codec = c.codec,
            wd = c.wd_linear,
            la = c.lut_arg,
        );
    }

    let _ = write!(
        out,
        r"
[[max_total_threads_per_threadgroup(128)]]
kernel void {mp}_64x32x64_rope(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    device const float* cos_tbl [[buffer(4)]],
    device const float* sin_tbl [[buffer(5)]],
    device const uint* pos_ids [[buffer(6)]],
    constant {pr}& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {{
{ld}    threadgroup bfloat s_w_all[2 * 32 * 64];
    laminar_pgemm::pgemm_m4_run<{codec}, 64u, 32u, 64u, false, true>(
        x, {wd}, y, cos_tbl, sin_tbl, pos_ids,
        p.m, p.n, p.k, 0u, p.k, 0u, ulong(p.n), 0u, 0u, p.head_dim, p.rope_dim,
        {la}, s_w_all, tgid.x, tgid.y, tid
    );
}}
",
        mp = c.m4_linear_prefix,
        pr = c.p_m4_rope,
        ld = c.lut_decl,
        codec = c.codec,
        wd = c.wd_linear,
        la = c.lut_arg,
    );

    for (bm, bn, bk) in [
        (16u32, 32u32, 64u32),
        (64u32, 32u32, 64u32),
        (128u32, 64u32, 64u32),
    ] {
        let _ = write!(
            out,
            r"
[[max_total_threads_per_threadgroup(128)]]
kernel void {gp}_{bm}x{bn}x{bk}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant {pg}& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {{
{ld}    uint g = tgid.z;
    if (g >= p.o_groups) return;
    threadgroup bfloat s_w_all[2 * {bn} * {bk}];
    laminar_pgemm::pgemm_m4_run<{codec}, {bm}u, {bn}u, {bk}u, false, false>(
        x, {wd}, y, nullptr, nullptr, nullptr,
        p.m, p.o_rank, p.group_in, g * p.o_rank,
        p.o_groups * p.group_in, g * p.group_in,
        ulong(p.o_groups) * ulong(p.o_rank), g * p.o_rank,
        0u, 0u, 0u,
        {la}, s_w_all, tgid.x, tgid.y, tid
    );
}}
",
            gp = c.m4_grouped_prefix,
            pg = c.p_m4_grouped,
            ld = c.lut_decl,
            codec = c.codec,
            wd = c.wd_grouped,
            la = c.lut_arg,
        );
    }

    for (bm, bn, bk) in [
        (16u32, 32u32, 64u32),
        (64u32, 32u32, 64u32),
        (128u32, 64u32, 64u32),
    ] {
        let _ = write!(
            out,
            r"
[[max_total_threads_per_threadgroup(128)]]
kernel void {gup}_{bm}x{bn}x{bk}(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w1 [[buffer(1)]],
    device const uchar* s1 [[buffer(2)]],
    device const uchar* w3 [[buffer(3)]],
    device const uchar* s3 [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant {pgu}& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {{
{ld}    threadgroup bfloat s_wg[{bn} * {bk}];
    threadgroup bfloat s_wu[{bn} * {bk}];
    laminar_pgemm::pgemm_gate_up_swiglu_m4_run<{codec}, {bm}u, {bn}u, {bk}u>(
        x, {wd1}, {wd3}, y, p.m, p.n, p.k, p.limit,
        {la}, s_wg, s_wu, tgid, tid
    );
}}
",
            gup = c.m4_gate_up_prefix,
            pgu = c.p_m4_gate_up,
            ld = c.lut_decl,
            codec = c.codec,
            wd1 = c.wd_g1,
            wd3 = c.wd_g3,
            la = c.lut_arg,
        );
    }
    out.push_str("\n#endif\n");
}

const PGEMM_NVFP4_FC_AND_SPLITK_MSL: &str = r"
// --- Laminar Metal function_constant & Split-K NVFP4 Fast Paths ---
constant uint kLaminarFcK [[function_constant(0)]];
constant bool kLaminarFcAddInplace [[function_constant(1)]];
constant bool kLaminarFcHasK = is_function_constant_defined(kLaminarFcK);
constant bool kLaminarFcHasAdd = is_function_constant_defined(kLaminarFcAddInplace);

struct LaminarNvfp4SplitKParams {
    uint n;
    uint k;
    uint split_k;
    float gs2;
};

struct LaminarSplitKReduceParams {
    uint n;
    uint split_k;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_nvfp4_gemm_4r_h4_fc_bf16_t1(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device void* y_void [[buffer(3)]],
    constant LaminarNvfp4Gemm4rParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half lut[16];
    const uint eff_k = kLaminarFcHasK ? kLaminarFcK : p.k;
    const uint eff_add = kLaminarFcHasAdd ? uint(kLaminarFcAddInplace) : p.add_inplace;
    laminar_pgemm::pgemm_decode_run<laminar_pgemm::Nvfp4E4m3Gs2Codec, 1u, 4u, false, false>(
        x,
        laminar_pgemm::Nvfp4E4m3Gs2Codec::WeightDesc{w, scale, ulong(eff_k) >> 1u, ulong(eff_k) >> 4u, p.gs2},
        y_void, nullptr, nullptr, nullptr,
        p.n, eff_k, 0u, ulong(eff_k), 0ul, ulong(p.n), eff_add, 0u, 0u,
        lut, tgid.x, tgid.y, tid, sg, lane
    );
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_nvfp4_gemm_splitk_f32_t1(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device float* partial_f32 [[buffer(3)]],
    constant LaminarNvfp4SplitKParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup half lut[16];
    laminar_pgemm::Nvfp4E4m3Gs2Codec::init_lut(lut, tid);
    uint n0 = tgid.x * 8u + sg * 2u;
    if (n0 >= p.n) return;
    bool ok1 = (n0 + 1u) < p.n;
    uint row0 = n0;
    uint row1 = ok1 ? (n0 + 1u) : n0;
    uint split = tgid.z;
    uint total_steps = p.k >> 8u;
    uint steps_per_split = (total_steps + p.split_k - 1u) / p.split_k;
    uint st_lo = split * steps_per_split;
    uint st_hi = min(st_lo + steps_per_split, total_steps);
    laminar_pgemm::Nvfp4E4m3Gs2Codec::WeightDesc wd{w, scale, ulong(p.k) >> 1u, ulong(p.k) >> 4u, p.gs2};
    float a0 = 0.0f;
    float a1 = 0.0f;
    for (uint st = st_lo; st < st_hi; ++st) {
        auto xt = laminar_pgemm::Nvfp4E4m3Gs2Codec::load_x(x, st, lane);
        auto w0 = laminar_pgemm::Nvfp4E4m3Gs2Codec::load_w_row(wd, row0, st, lane, lut);
        a0 = laminar_pgemm::Nvfp4E4m3Gs2Codec::fma_dot(w0, xt, a0);
        auto w1 = laminar_pgemm::Nvfp4E4m3Gs2Codec::load_w_row(wd, row1, st, lane, lut);
        a1 = laminar_pgemm::Nvfp4E4m3Gs2Codec::fma_dot(w1, xt, a1);
    }
    float ps = laminar_pgemm::Nvfp4E4m3Gs2Codec::post_scale(wd);
    float s0 = simd_sum(a0) * ps;
    float s1 = simd_sum(a1) * ps;
    if (lane == 0u) {
        ulong base = ulong(split) * ulong(p.n) + ulong(n0);
        partial_f32[base] = s0;
        if (ok1) partial_f32[base + 1ul] = s1;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void laminar_splitk_reduce_f32_to_bf16(
    device const float* partial_f32 [[buffer(0)]],
    device bfloat* y [[buffer(1)]],
    constant LaminarSplitKReduceParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n) return;
    float acc = 0.0f;
    for (uint s = 0u; s < p.split_k; ++s) {
        acc += partial_f32[ulong(s) * ulong(p.n) + ulong(gid)];
    }
    y[gid] = bfloat(acc);
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_nvfp4_gemm_m4_fc_64x32x64(
    device const bfloat* x [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const uchar* scale [[buffer(2)]],
    device void* y_void [[buffer(3)]],
    constant LaminarNvfp4GemmM4Params& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup half lut[16];
    threadgroup bfloat s_w_all[2 * 32 * 64];
    const uint eff_k = kLaminarFcHasK ? kLaminarFcK : p.k;
    const uint eff_add = kLaminarFcHasAdd ? uint(kLaminarFcAddInplace) : p.add_inplace;
    laminar_pgemm::pgemm_m4_run<laminar_pgemm::Nvfp4E4m3Gs2Codec, 64u, 32u, 64u, false, false>(
        x,
        laminar_pgemm::Nvfp4E4m3Gs2Codec::WeightDesc{w, scale, ulong(eff_k) >> 1u, ulong(eff_k) >> 4u, p.gs2},
        y_void, nullptr, nullptr, nullptr,
        p.m, p.n, eff_k, 0u, eff_k, 0u, ulong(p.n), 0u, eff_add, 0u, 0u,
        lut, s_w_all, tgid.x, tgid.y, tid
    );
}
#endif
";

/// Emits all requested parametric quantized GEMM kernels (FP8 B32 UE8M0, NVFP4 E4M3 GS2,
/// INT8 Rowwise, and BF16 Scaled) across both MSL 3.1+ decode/verify (`t1..t8`) and
/// Apple10 Metal 4 (`mpp::tensor_ops::matmul2d`) prefill tiers.
pub(super) fn emit_parametric_metal_gemm_kernels(out: &mut String, flags: Metal4FastPathFlags) {
    let need_fp8 = flags.fp8_b32 || flags.fp8_4r_h4;
    let need_nvfp4 = flags.nvfp4_fast;
    let need_block_engine = need_fp8 || need_nvfp4;
    let need_m4_block_engine = flags.fp8_b32 || need_nvfp4;

    if need_block_engine || flags.int8_rowwise || flags.bf16_scale {
        out.push_str(PGEMM_COMMON_MATH_MSL);
    }
    if need_fp8 {
        out.push_str(PGEMM_FP8_LUT_MSL);
        out.push_str(FP8_ABI_STRUCTS_MSL);
        Fp8B32Ue8m0Codec.emit_msl_codec(out, flags.fp8_b32);
    }
    if need_nvfp4 {
        out.push_str(NVFP4_ABI_STRUCTS_MSL);
        Nvfp4E4m3Gs2Codec.emit_msl_codec(out, true);
    }
    if flags.fp8_4r_h4 || need_nvfp4 {
        out.push_str(PGEMM_DECODE_ENGINE_MSL);
    }
    if need_m4_block_engine {
        out.push_str(PGEMM_M4_ENGINE_MSL);
    }

    if flags.fp8_4r_h4 {
        emit_decode_entrypoints(out, &FP8_ENTRY_CFG);
    }
    if flags.fp8_b32 {
        emit_m4_entrypoints(out, &FP8_ENTRY_CFG);
    }
    if need_nvfp4 {
        emit_decode_entrypoints(out, &NVFP4_ENTRY_CFG);
        emit_m4_entrypoints(out, &NVFP4_ENTRY_CFG);
        out.push_str(PGEMM_NVFP4_FC_AND_SPLITK_MSL);
        super::nvfp4_fast::emit_nvfp4_fast_kernels(out);
    }

    if flags.int8_rowwise {
        Int8RowwiseCodec.emit_msl_codec(out, true);
        for nt in 1u32..=8u32 {
            let _ = write!(
                out,
                r"
[[max_total_threads_per_threadgroup(128)]]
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
    laminar_pgemm::gemv_int8_rowwise_t8_f32_run<{nt}u>(
        x, w_q, w_scale, y_f32, p, tgid, sg, lane
    );
}}
"
            );
        }
    }

    if flags.bf16_scale {
        Bf16ScaleCodec.emit_msl_codec(out, true);
        for nt in 1u32..=8u32 {
            let _ = write!(
                out,
                r"
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_bf16_gemm_f32_scale_fast_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device float* y_f32 [[buffer(2)]],
    constant LaminarBf16GemmScaleFastParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    laminar_pgemm::bf16_gemm_f32_scale_fast_run<{nt}u>(
        x, w, y_f32, p, tgid, sg, lane
    );
}}
"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_codecs_match_canonical_tensor_formats_and_deduplicate_luts() {
        let codecs: [&dyn MetalWeightCodec; 4] = [
            &Fp8B32Ue8m0Codec,
            &Nvfp4E4m3Gs2Codec,
            &Int8RowwiseCodec,
            &Bf16ScaleCodec,
        ];
        assert_eq!(codecs[0].id(), "fp8_b32");
        assert_eq!(codecs[0].tensor_format().group_size(), 32);
        assert_eq!(codecs[0].decode_k_step(), 128);
        assert!(!codecs[0].needs_tg_lut());

        assert_eq!(codecs[1].id(), "nvfp4");
        assert_eq!(codecs[1].tensor_format().group_size(), 16);
        assert_eq!(codecs[1].decode_k_step(), 256);
        assert!(codecs[1].needs_tg_lut());

        assert_eq!(codecs[2].id(), "int8_rowwise");
        assert_eq!(codecs[2].msl_codec_type(), "Int8RowwiseCodec");
        assert_eq!(codecs[3].id(), "bf16");
        assert_eq!(codecs[3].msl_codec_type(), "Bf16ScaleCodec");

        // All flags enabled simultaneously must emit FP8_E4M3_H256 and sigmoid_f32 EXACTLY ONCE.
        let mut src = String::new();
        emit_parametric_metal_gemm_kernels(&mut src, Metal4FastPathFlags::all());
        assert_eq!(
            src.matches("constant half FP8_E4M3_H256[256]").count(),
            1,
            "FP8 LUT must be emitted once across all FP8 fast + M4 kernels"
        );
        assert_eq!(
            src.matches("static inline float sigmoid_f32").count(),
            1,
            "sigmoid_f32 must be emitted once across FP8 + NVFP4"
        );
        assert_eq!(
            src.matches("pgemm_decode_run<").count(),
            8 * 7 + 1, // 57 call sites (FP8: 24 + NVFP4: 32 + NVFP4 function_constant: 1)
        );
    }
}
