//! Apple Silicon Metal 3.1+ low-register `M=1..8` GEMV/MoE fast paths and Apple10 Metal 4
//! (`__METAL_VERSION__ >= 400`, `mpp::tensor_ops::matmul2d`) prefill kernels for:
//! - Dense BF16 GEMV (`1r`/`2r`/`4r`/`coop` 128-bit `M=1`, `t2..t8`) + Direct-Device Metal 4 `matmul2d`
//! - Block-128×128 FP8 E4M3fn (`uint4` + hoisted scale `M=1`, `t2..t8`) + Metal 4 `matmul2d`
//! - Strided Batched BF16 BMM (`2r` `M=2..8`) + Metal 4 `matmul2d`
//! - Symmetric Packed INT4-G128 MoE (`2r_u2` `M=1`, `u2` CSR2 `M=2..64`, Metal 4 `16×32×64` CSR)

use std::fmt::Write as _;

mod bf16_bmm;
mod fp8;
mod int4_dense;
mod int4_moe;
mod int4_moe_fast;
mod prefill_lm_fast;

pub(super) use prefill_lm_fast::emit_metal4_prefill_lm_fast_kernels;

const DENSE_MOE_COMMON_HEAD_MSL: &str = r"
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

";

const DENSE_MOE_COMMON_TAIL_MSL: &str = r"
} // namespace laminar_dm
";

const M4_HELPER_OPEN_MSL: &str = r"#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)

";
const M4_HELPER_CLOSE_MSL: &str = r"
#endif

";
const M4_ENTRY_OPEN_MSL: &str = r"#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)

";
const M4_ENTRY_CLOSE_MSL: &str = r"#endif
";

/// Emits lean Dense BF16 GEMV (`1r`/`2r`/`4r`/`coop`, `t2..=t8`) and Apple10 Metal 4
/// `matmul2d` (`16x32x64`, `64x32x64`, `128x64x64`) fast paths without MoE/FP8/INT4/BMM shaders.
pub(super) fn emit_metal4_dense_bf16_kernels(out: &mut String) {
    out.push_str(
        "\n// --- Laminar Dense BF16 Metal Fast Paths ---\n\
         namespace laminar_dm {\n\
         struct GemmDimsParams {\n\
             uint m;\n\
             uint n;\n\
             uint k;\n\
         };\n",
    );
    out.push_str(bf16_bmm::BF16_HELPERS_MSL);
    out.push_str(M4_HELPER_OPEN_MSL);
    out.push_str(bf16_bmm::BF16_M4_HELPER_MSL);
    out.push_str(M4_HELPER_CLOSE_MSL);
    out.push_str(DENSE_MOE_COMMON_TAIL_MSL);

    out.push_str(bf16_bmm::BF16_ENTRYPOINTS_MSL);
    out.push_str(M4_ENTRY_OPEN_MSL);
    out.push_str(bf16_bmm::BF16_M4_ENTRYPOINTS_MSL);
    out.push_str(M4_ENTRY_CLOSE_MSL);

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
"
        );
    }
}

/// Emits all Dense BF16, FP8-B128, Strided BMM, and INT4-G128 MoE Metal 3.1+ & Metal 4 fast paths.
#[expect(
    clippy::too_many_lines,
    reason = "emits compile-time NT=2..=8 dense BF16, FP8-B128, INT4-G128, and BMM Metal entrypoints"
)]
pub(super) fn emit_metal4_dense_moe_kernels(out: &mut String) {
    out.push_str(DENSE_MOE_COMMON_HEAD_MSL);
    out.push_str(bf16_bmm::BF16_HELPERS_MSL);
    out.push_str(fp8::FP8_HELPERS_MSL);
    out.push_str(int4_dense::INT4_HELPER_MSL);
    out.push_str(M4_HELPER_OPEN_MSL);
    out.push_str(bf16_bmm::BF16_M4_HELPER_MSL);
    out.push_str(fp8::FP8_M4_HELPER_MSL);
    out.push_str(bf16_bmm::BMM_M4_HELPER_MSL);
    out.push_str(M4_HELPER_CLOSE_MSL);
    out.push_str(bf16_bmm::BMM_HELPERS_MSL);
    out.push_str(DENSE_MOE_COMMON_TAIL_MSL);

    out.push_str(bf16_bmm::BF16_ENTRYPOINTS_MSL);
    out.push_str(fp8::FP8_ENTRYPOINTS_MSL);
    out.push_str(bf16_bmm::BMM_ENTRYPOINTS_MSL);
    out.push_str(int4_moe::INT4_MOE_ENTRYPOINTS_MSL);
    out.push_str(int4_dense::INT4_DENSE_ENTRYPOINTS_MSL);
    out.push_str(M4_ENTRY_OPEN_MSL);
    out.push_str(bf16_bmm::BF16_M4_ENTRYPOINTS_MSL);
    out.push_str(fp8::FP8_M4_ENTRYPOINTS_MSL);
    out.push_str(bf16_bmm::BMM_M4_ENTRYPOINTS_MSL);
    out.push_str(int4_moe::INT4_MOE_M4_ENTRYPOINTS_MSL);
    out.push_str(M4_ENTRY_CLOSE_MSL);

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
    int4_moe_fast::emit_metal4_int4_moe_fast_kernels(out);
}
