//! Zero-spill CUDA C++ lowering for [`crate::dsl::moe_ir::MoeSpec`].
//!
//! Emits self-contained MoE router (`SigmoidBias`, `Softmax`, `Softmax256`) and routed expert
//! (`Mxfp4`, `Nvfp4`, `Bf16`, `AbsVq256`, `AbsVq4096`, `AbsVq4d256`, `AbsVq8d16`) W1/GateUp and
//! W2+Combine kernels with 0 B stack frame and 0 B register spills on `sm_120a` and `sm_89`.

use std::fmt::Write as _;

use crate::dsl::{
    moe_ir::{MoeActivation, MoeBatchMode, MoeOp, MoeRouterMode, MoeSpec, MoeWeightEnc},
    schedule::{ReduceScope, TileSchedule},
    spec::{ArgRole, KernelProgram, QuantEncoding},
    tile_ir::TileParam,
};

/// Emits shared self-contained CUDA helper functions for `MoeDesc` kernels (FWHT-256, AbsVQ dot
/// products, E8M0 decode, clamped ReLU²).
#[expect(
    clippy::too_many_lines,
    reason = "Single raw CUDA helper namespace string for MoE lowering."
)]
pub fn emit_moe_cuda_prelude(out: &mut String) {
    out.push_str(
        r#"
// --- Laminar Declarative MoE CUDA Helpers ---
namespace siphon_moe_cuda {

__device__ __forceinline__ float e8m0_to_float(uint8_t e) {
    return __uint_as_float(static_cast<uint32_t>(e) << 23u);
}

__device__ __forceinline__ __nv_bfloat16 apply_clamped_relu2(
    float x,
    float clamp_scale,
    float inv_clamp_scale
) {
    float scaled = fminf(fmaxf(x * inv_clamp_scale, -10.0f), 10.0f);
    float c = __bfloat162float(__float2bfloat16_rn(clamp_scale * siphon_dsl::fast_tanh_f32(scaled)));
    float r = fmaxf(0.0f, c);
    return __float2bfloat16_rn(r * r);
}

__device__ __forceinline__ void fwht256_warp(float v[8], uint32_t lane) {
    #pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    #pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float a0 = v[i], a1 = v[i + 1], b0 = v[i + 2], b1 = v[i + 3];
        v[i] = a0 + b0; v[i + 1] = a1 + b1;
        v[i + 2] = a0 - b0; v[i + 3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float a = v[i], b = v[i + 4];
        v[i] = a + b; v[i + 4] = a - b;
    }
    #pragma unroll
    for (uint32_t bit = 1u; bit <= 16u; bit <<= 1u) {
        const bool lower = ((lane & bit) == 0u);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float other = __shfl_xor_sync(0xffffffffu, v[i], static_cast<int>(bit));
            v[i] = lower ? (v[i] + other) : (other - v[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= 0.0625f;
}

__device__ __forceinline__ float absvq_dot8(
    const uint8_t* __restrict__ cb_u8,
    uint32_t idx,
    uint32_t sgn,
    float sc64,
    const float x[8]
) {
    const uint2 cv = *reinterpret_cast<const uint2*>(cb_u8 + static_cast<uint64_t>(idx) * 8ull);
    const float c0 = static_cast<float>(cv.x & 0xffu);
    const float c1 = static_cast<float>((cv.x >> 8u) & 0xffu);
    const float c2 = static_cast<float>((cv.x >> 16u) & 0xffu);
    const float c3 = static_cast<float>(cv.x >> 24u);
    const float c4 = static_cast<float>(cv.y & 0xffu);
    const float c5 = static_cast<float>((cv.y >> 8u) & 0xffu);
    const float c6 = static_cast<float>((cv.y >> 16u) & 0xffu);
    const float c7 = static_cast<float>(cv.y >> 24u);
    float sub = 0.0f;
    sub = fmaf(((sgn & 1u)   != 0u ? -c0 : c0), x[0], sub);
    sub = fmaf(((sgn & 2u)   != 0u ? -c1 : c1), x[1], sub);
    sub = fmaf(((sgn & 4u)   != 0u ? -c2 : c2), x[2], sub);
    sub = fmaf(((sgn & 8u)   != 0u ? -c3 : c3), x[3], sub);
    sub = fmaf(((sgn & 16u)  != 0u ? -c4 : c4), x[4], sub);
    sub = fmaf(((sgn & 32u)  != 0u ? -c5 : c5), x[5], sub);
    sub = fmaf(((sgn & 64u)  != 0u ? -c6 : c6), x[6], sub);
    sub = fmaf(((sgn & 128u) != 0u ? -c7 : c7), x[7], sub);
    return sub * sc64;
}

__device__ __forceinline__ void absvq_decode8(
    const uint8_t* __restrict__ cb_u8,
    uint32_t idx,
    uint32_t sgn,
    float sc64,
    float w[8]
) {
    const uint2 cv = *reinterpret_cast<const uint2*>(cb_u8 + static_cast<uint64_t>(idx) * 8ull);
    const float c0 = static_cast<float>(cv.x & 0xffu) * sc64;
    const float c1 = static_cast<float>((cv.x >> 8u) & 0xffu) * sc64;
    const float c2 = static_cast<float>((cv.x >> 16u) & 0xffu) * sc64;
    const float c3 = static_cast<float>(cv.x >> 24u) * sc64;
    const float c4 = static_cast<float>(cv.y & 0xffu) * sc64;
    const float c5 = static_cast<float>((cv.y >> 8u) & 0xffu) * sc64;
    const float c6 = static_cast<float>((cv.y >> 16u) & 0xffu) * sc64;
    const float c7 = static_cast<float>(cv.y >> 24u) * sc64;
    w[0] = ((sgn & 1u) != 0u) ? -c0 : c0;
    w[1] = ((sgn & 2u) != 0u) ? -c1 : c1;
    w[2] = ((sgn & 4u) != 0u) ? -c2 : c2;
    w[3] = ((sgn & 8u) != 0u) ? -c3 : c3;
    w[4] = ((sgn & 16u) != 0u) ? -c4 : c4;
    w[5] = ((sgn & 32u) != 0u) ? -c5 : c5;
    w[6] = ((sgn & 64u) != 0u) ? -c6 : c6;
    w[7] = ((sgn & 128u) != 0u) ? -c7 : c7;
}

__device__ __forceinline__ void absvq_decode4x2(
    const uint8_t* __restrict__ cb4d_u8,
    uint32_t idx0,
    uint32_t idx1,
    uint32_t sgn,
    float sc64,
    float w[8]
) {
    const uint32_t cv0 = *reinterpret_cast<const uint32_t*>(cb4d_u8 + static_cast<uint64_t>(idx0) * 4ull);
    const uint32_t cv1 = *reinterpret_cast<const uint32_t*>(cb4d_u8 + static_cast<uint64_t>(idx1) * 4ull);
    const float c0 = static_cast<float>(cv0 & 0xffu) * sc64;
    const float c1 = static_cast<float>((cv0 >> 8u) & 0xffu) * sc64;
    const float c2 = static_cast<float>((cv0 >> 16u) & 0xffu) * sc64;
    const float c3 = static_cast<float>(cv0 >> 24u) * sc64;
    const float c4 = static_cast<float>(cv1 & 0xffu) * sc64;
    const float c5 = static_cast<float>((cv1 >> 8u) & 0xffu) * sc64;
    const float c6 = static_cast<float>((cv1 >> 16u) & 0xffu) * sc64;
    const float c7 = static_cast<float>(cv1 >> 24u) * sc64;
    w[0] = ((sgn & 1u) != 0u) ? -c0 : c0;
    w[1] = ((sgn & 2u) != 0u) ? -c1 : c1;
    w[2] = ((sgn & 4u) != 0u) ? -c2 : c2;
    w[3] = ((sgn & 8u) != 0u) ? -c3 : c3;
    w[4] = ((sgn & 16u) != 0u) ? -c4 : c4;
    w[5] = ((sgn & 32u) != 0u) ? -c5 : c5;
    w[6] = ((sgn & 64u) != 0u) ? -c6 : c6;
    w[7] = ((sgn & 128u) != 0u) ? -c7 : c7;
}

__device__ __forceinline__ float dot8_f32(const float w[8], const float x[8]) {
    float s = fmaf(w[0], x[0], 0.0f);
    s = fmaf(w[1], x[1], s);
    s = fmaf(w[2], x[2], s);
    s = fmaf(w[3], x[3], s);
    s = fmaf(w[4], x[4], s);
    s = fmaf(w[5], x[5], s);
    s = fmaf(w[6], x[6], s);
    s = fmaf(w[7], x[7], s);
    return s;
}

__device__ __forceinline__ float absvq_dot4x2(
    const uint8_t* __restrict__ cb4d_u8,
    uint32_t idx0,
    uint32_t idx1,
    uint32_t sgn,
    float sc64,
    const float x[8]
) {
    const uint32_t cv0 = *reinterpret_cast<const uint32_t*>(cb4d_u8 + static_cast<uint64_t>(idx0) * 4ull);
    const uint32_t cv1 = *reinterpret_cast<const uint32_t*>(cb4d_u8 + static_cast<uint64_t>(idx1) * 4ull);
    const float c0 = static_cast<float>(cv0 & 0xffu);
    const float c1 = static_cast<float>((cv0 >> 8u) & 0xffu);
    const float c2 = static_cast<float>((cv0 >> 16u) & 0xffu);
    const float c3 = static_cast<float>(cv0 >> 24u);
    const float c4 = static_cast<float>(cv1 & 0xffu);
    const float c5 = static_cast<float>((cv1 >> 8u) & 0xffu);
    const float c6 = static_cast<float>((cv1 >> 16u) & 0xffu);
    const float c7 = static_cast<float>(cv1 >> 24u);
    float sub = 0.0f;
    sub = fmaf(((sgn & 1u)   != 0u ? -c0 : c0), x[0], sub);
    sub = fmaf(((sgn & 2u)   != 0u ? -c1 : c1), x[1], sub);
    sub = fmaf(((sgn & 4u)   != 0u ? -c2 : c2), x[2], sub);
    sub = fmaf(((sgn & 8u)   != 0u ? -c3 : c3), x[3], sub);
    sub = fmaf(((sgn & 16u)  != 0u ? -c4 : c4), x[4], sub);
    sub = fmaf(((sgn & 32u)  != 0u ? -c5 : c5), x[5], sub);
    sub = fmaf(((sgn & 64u)  != 0u ? -c6 : c6), x[6], sub);
    sub = fmaf(((sgn & 128u) != 0u ? -c7 : c7), x[7], sub);
    return sub * sc64;
}

__device__ __forceinline__ float dot8_bf16_u4(uint4 a, uint4 b, float acc) {
    acc = fmaf(siphon_dsl::bf16_lo(a.x), siphon_dsl::bf16_lo(b.x), acc);
    acc = fmaf(siphon_dsl::bf16_hi(a.x), siphon_dsl::bf16_hi(b.x), acc);
    acc = fmaf(siphon_dsl::bf16_lo(a.y), siphon_dsl::bf16_lo(b.y), acc);
    acc = fmaf(siphon_dsl::bf16_hi(a.y), siphon_dsl::bf16_hi(b.y), acc);
    acc = fmaf(siphon_dsl::bf16_lo(a.z), siphon_dsl::bf16_lo(b.z), acc);
    acc = fmaf(siphon_dsl::bf16_hi(a.z), siphon_dsl::bf16_hi(b.z), acc);
    acc = fmaf(siphon_dsl::bf16_lo(a.w), siphon_dsl::bf16_lo(b.w), acc);
    acc = fmaf(siphon_dsl::bf16_hi(a.w), siphon_dsl::bf16_hi(b.w), acc);
    return acc;
}

__device__ __forceinline__ float dot16_e4m3_bf16(const uint32_t* xp, uint4 wv) {
    float acc = 0.0f;
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f0 = siphon_dsl::e4m3x2_to_float2(words[j] & 0xffffu);
        const float2 f1 = siphon_dsl::e4m3x2_to_float2(words[j] >> 16);
        acc = fmaf(siphon_dsl::bf16_lo(xp[j * 2]), f0.x, acc);
        acc = fmaf(siphon_dsl::bf16_hi(xp[j * 2]), f0.y, acc);
        acc = fmaf(siphon_dsl::bf16_lo(xp[j * 2 + 1]), f1.x, acc);
        acc = fmaf(siphon_dsl::bf16_hi(xp[j * 2 + 1]), f1.y, acc);
    }
    return acc;
}

__device__ __forceinline__ uint4 load_weight_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint4 load_weight_u4_evict(const void* p, uint64_t pol) {
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint2 load_weight_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 load_weight_u2_evict(const void* p, uint64_t pol) {
    uint2 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0, %1}, [%2], %3;"
        : "=r"(v.x), "=r"(v.y)
        : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ uint32_t load_weight_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint16_t load_scale_u16(const __half* p) {
    uint16_t bits;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];"
                 : "=h"(bits)
                 : "l"(p));
    return bits;
}

__device__ __forceinline__ float load_scale_f16(const __half* p) {
    return __half2float(__ushort_as_half(load_scale_u16(p)));
}

__device__ __forceinline__ void load_bf16x8(const __nv_bfloat16* p, float dst[8]) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    dst[0] = siphon_dsl::bf16_lo(v.x); dst[1] = siphon_dsl::bf16_hi(v.x);
    dst[2] = siphon_dsl::bf16_lo(v.y); dst[3] = siphon_dsl::bf16_hi(v.y);
    dst[4] = siphon_dsl::bf16_lo(v.z); dst[5] = siphon_dsl::bf16_hi(v.z);
    dst[6] = siphon_dsl::bf16_lo(v.w); dst[7] = siphon_dsl::bf16_hi(v.w);
}

__device__ __forceinline__ void u8x4_to_f2x2(uint32_t cv, float2& f01, float2& f23) {
    const __half2 bias = __float2half2_rn(-1024.0f);
    const uint32_t h01 = __byte_perm(cv, 0x00006400u, 0x5150u);
    const uint32_t h23 = __byte_perm(cv, 0x00006400u, 0x5352u);
    f01 = __half22float2(__hadd2(*reinterpret_cast<const __half2*>(&h01), bias));
    f23 = __half22float2(__hadd2(*reinterpret_cast<const __half2*>(&h23), bias));
}

__device__ __forceinline__ float absvq_dot4x2_smem(
    const uint32_t* __restrict__ s_cb,
    uint32_t idx0,
    uint32_t idx1,
    uint32_t sgn,
    float sc,
    const float x[8]
) {
    float2 a01, a23, b01, b23;
    u8x4_to_f2x2(s_cb[idx0], a01, a23);
    u8x4_to_f2x2(s_cb[idx1], b01, b23);
    float s0 = (((sgn & 1u)   != 0u) ? -a01.x : a01.x) * x[0];
    float s1 = (((sgn & 2u)   != 0u) ? -a01.y : a01.y) * x[1];
    float s2 = (((sgn & 4u)   != 0u) ? -a23.x : a23.x) * x[2];
    float s3 = (((sgn & 8u)   != 0u) ? -a23.y : a23.y) * x[3];
    s0 = fmaf((((sgn & 16u)  != 0u) ? -b01.x : b01.x), x[4], s0);
    s1 = fmaf((((sgn & 32u)  != 0u) ? -b01.y : b01.y), x[5], s1);
    s2 = fmaf((((sgn & 64u)  != 0u) ? -b23.x : b23.x), x[6], s2);
    s3 = fmaf((((sgn & 128u) != 0u) ? -b23.y : b23.y), x[7], s3);
    return ((s0 + s1) + (s2 + s3)) * (sc * 0.015625f);
}

__device__ __forceinline__ float absvq_dot4x2_smem_bf16u4(
    const uint32_t* __restrict__ s_cb,
    uint32_t idx0,
    uint32_t idx1,
    uint32_t sgn,
    float sc,
    uint4 xv
) {
    float2 a01, a23, b01, b23;
    u8x4_to_f2x2(s_cb[idx0], a01, a23);
    u8x4_to_f2x2(s_cb[idx1], b01, b23);
    float s0 = (((sgn & 1u)   != 0u) ? -a01.x : a01.x) * siphon_dsl::bf16_lo(xv.x);
    float s1 = (((sgn & 2u)   != 0u) ? -a01.y : a01.y) * siphon_dsl::bf16_hi(xv.x);
    float s2 = (((sgn & 4u)   != 0u) ? -a23.x : a23.x) * siphon_dsl::bf16_lo(xv.y);
    float s3 = (((sgn & 8u)   != 0u) ? -a23.y : a23.y) * siphon_dsl::bf16_hi(xv.y);
    s0 = fmaf((((sgn & 16u)  != 0u) ? -b01.x : b01.x), siphon_dsl::bf16_lo(xv.z), s0);
    s1 = fmaf((((sgn & 32u)  != 0u) ? -b01.y : b01.y), siphon_dsl::bf16_hi(xv.z), s1);
    s2 = fmaf((((sgn & 64u)  != 0u) ? -b23.x : b23.x), siphon_dsl::bf16_lo(xv.w), s2);
    s3 = fmaf((((sgn & 128u) != 0u) ? -b23.y : b23.y), siphon_dsl::bf16_hi(xv.w), s3);
    return ((s0 + s1) + (s2 + s3)) * (sc * 0.015625f);
}

__device__ __forceinline__ float dot8_f32_bf16u4(const float w[8], uint4 xv) {
    float s0 = w[0] * siphon_dsl::bf16_lo(xv.x);
    float s1 = w[1] * siphon_dsl::bf16_hi(xv.x);
    float s2 = w[2] * siphon_dsl::bf16_lo(xv.y);
    float s3 = w[3] * siphon_dsl::bf16_hi(xv.y);
    s0 = fmaf(w[4], siphon_dsl::bf16_lo(xv.z), s0);
    s1 = fmaf(w[5], siphon_dsl::bf16_hi(xv.z), s1);
    s2 = fmaf(w[6], siphon_dsl::bf16_lo(xv.w), s2);
    s3 = fmaf(w[7], siphon_dsl::bf16_hi(xv.w), s3);
    return (s0 + s1) + (s2 + s3);
}

__device__ __forceinline__ void absvq_decode4x2_smem(
    const uint32_t* __restrict__ s_cb,
    uint32_t idx0,
    uint32_t idx1,
    uint32_t sgn,
    float sc,
    float w[8]
) {
    const float sc64 = sc * 0.015625f;
    float2 a01, a23, b01, b23;
    u8x4_to_f2x2(s_cb[idx0], a01, a23);
    u8x4_to_f2x2(s_cb[idx1], b01, b23);
    w[0] = (((sgn & 1u)   != 0u) ? -a01.x : a01.x) * sc64;
    w[1] = (((sgn & 2u)   != 0u) ? -a01.y : a01.y) * sc64;
    w[2] = (((sgn & 4u)   != 0u) ? -a23.x : a23.x) * sc64;
    w[3] = (((sgn & 8u)   != 0u) ? -a23.y : a23.y) * sc64;
    w[4] = (((sgn & 16u)  != 0u) ? -b01.x : b01.x) * sc64;
    w[5] = (((sgn & 32u)  != 0u) ? -b01.y : b01.y) * sc64;
    w[6] = (((sgn & 64u)  != 0u) ? -b23.x : b23.x) * sc64;
    w[7] = (((sgn & 128u) != 0u) ? -b23.y : b23.y) * sc64;
}

} // namespace siphon_moe_cuda
"#,
    );
}

fn format_cuda_signature(params: &[TileParam], pdl_enabled: bool) -> String {
    params
        .iter()
        .map(|p| match p {
            TileParam::Buffer {
                name,
                role,
                encoding,
                read_only,
                ..
            } => {
                let c_ty = encoding.cuda_storage_type();
                let const_q = if *read_only { "const " } else { "" };
                let restrict_q = if role.allows_cuda_restrict(pdl_enabled)
                    || (*role == ArgRole::Output && !*read_only)
                {
                    " __restrict__"
                } else {
                    ""
                };
                format!("{const_q}{c_ty}*{restrict_q} {name}")
            }
            TileParam::Scalar { name, encoding } => {
                let c_ty = match encoding {
                    QuantEncoding::I32 => "int",
                    other => other.cuda_storage_type(),
                };
                format!("{c_ty} {name}")
            }
        })
        .collect::<Vec<_>>()
        .join(",\n    ")
}

fn attrs_for(sched: &TileSchedule, is_sm89: bool) -> String {
    let cluster = if is_sm89 {
        String::new()
    } else if let ReduceScope::Cluster { size } = sched.reduce_scope {
        if size > 8 {
            format!("SIPHON_CLUSTER16_DIMS({size}) ")
        } else {
            format!("SIPHON_CLUSTER_DIMS({size}) ")
        }
    } else {
        String::new()
    };
    let threads = sched.block_threads.max(32);
    if sched.occupancy.min_blocks_per_sm > 0 {
        format!(
            "{cluster}__launch_bounds__({}, {})",
            threads, sched.occupancy.min_blocks_per_sm
        )
    } else {
        format!("{cluster}__launch_bounds__({threads})")
    }
}

/// Emits a [`MoeSpec`] as a CUDA `__global__` kernel into `out`.
///
/// Returns the default launch grid `[gx, gy, gz]`.
pub fn emit_moe_desc_cuda(
    out: &mut String,
    sym: &str,
    spec: &MoeSpec,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
) -> [u32; 3] {
    let params = spec.full_cuda_params();
    let sig = format_cuda_signature(&params, pdl_enabled);
    let attrs = attrs_for(&program.schedule, is_sm89);

    match spec.op {
        MoeOp::RouterTopK => emit_router_cuda(out, sym, spec, &sig, &attrs, pdl_enabled),
        MoeOp::ExpertW1Act => emit_expert_w1_cuda(out, sym, spec, &sig, &attrs),
        MoeOp::ExpertGateUp => {
            if params
                .iter()
                .any(|p| matches!(p, TileParam::Scalar { name, .. } if name == "inter"))
            {
                emit_qwen4_expert_gate_up_cuda(out, sym, spec, &params, &sig, &attrs)
            } else if spec.batch_mode == MoeBatchMode::Csr {
                emit_expert_gate_up_csr_cuda(out, sym, spec, &sig, &attrs)
            } else {
                emit_expert_gate_up_cuda(out, sym, spec, &sig, &attrs)
            }
        }
        MoeOp::ExpertDownCombine => {
            if params
                .iter()
                .any(|p| matches!(p, TileParam::Buffer { name, .. } if name == "shared_out"))
            {
                emit_qwen4_expert_down_combine_cuda(out, sym, spec, &params, &sig, &attrs)
            } else if spec.batch_mode == MoeBatchMode::Csr {
                emit_expert_w2_combine_csr_cuda(out, sym, spec, &sig, &attrs)
            } else {
                emit_expert_w2_combine_cuda(out, sym, spec, &sig, &attrs)
            }
        }
        MoeOp::ExpertGroup => emit_expert_group_cuda(out, sym, &sig, &attrs),
        MoeOp::ExpertCsrGroup => emit_expert_csr_group_cuda(out, sym, &sig, &attrs),
    }
}

fn emit_router_cuda(
    out: &mut String,
    sym: &str,
    spec: &MoeSpec,
    sig: &str,
    attrs: &str,
    pdl_enabled: bool,
) -> [u32; 3] {
    match spec.router_mode {
        MoeRouterMode::SigmoidBias | MoeRouterMode::Softmax | MoeRouterMode::GroupTopk => {
            unreachable!("lowered by BlockIr")
        }
        MoeRouterMode::Softmax256 => {
            let pdl_hooks = if pdl_enabled {
                "    siphon_dsl::pdl_wait();\n    siphon_dsl::pdl_trigger();\n"
            } else {
                ""
            };
            let _ = writeln!(
                out,
                "\n// Composable MoE IR (fast 1-warp 256-expert softmax router)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     const int r = blockIdx.x;\n\
                     if (r >= rows) return;\n\
                 {pdl_hooks}\
                     const int lane = threadIdx.x;\n\
                     const uint4 q = reinterpret_cast<const uint4*>(logits + static_cast<uint64_t>(r) * 256)[lane];\n\
                     float v[8] = {{\n\
                         siphon_dsl::bf16_lo(q.x), siphon_dsl::bf16_hi(q.x), siphon_dsl::bf16_lo(q.y), siphon_dsl::bf16_hi(q.y),\n\
                         siphon_dsl::bf16_lo(q.z), siphon_dsl::bf16_hi(q.z), siphon_dsl::bf16_lo(q.w), siphon_dsl::bf16_hi(q.w),\n\
                     }};\n\
                     float lm = v[0];\n\
                     #pragma unroll\n\
                     for (int j = 1; j < 8; ++j) lm = fmaxf(lm, v[j]);\n\
                     const float gmax = siphon_dsl::warp_max_f32(lm);\n\
                     float lsum = 0.0f;\n\
                     #pragma unroll\n\
                     for (int j = 0; j < 8; ++j) {{ v[j] = expf(v[j] - gmax); lsum += v[j]; }}\n\
                     const float inv_total = 1.0f / siphon_dsl::warp_sum_f32(lsum);\n\
                     #pragma unroll\n\
                     for (int j = 0; j < 8; ++j) v[j] *= inv_total;\n\
                     const int base_id = lane * 8;\n\
                     int32_t my_id = 0;\n\
                     float my_w = 0.0f;\n\
                     float w_sum = 0.0f;\n\
                     for (int k = 0; k < top_k; ++k) {{\n\
                         float bv = v[0];\n\
                         int32_t bi = base_id;\n\
                         #pragma unroll\n\
                         for (int j = 1; j < 8; ++j) {{ if (v[j] > bv) {{ bv = v[j]; bi = base_id + j; }} }}\n\
                         #pragma unroll\n\
                         for (int offset = 16; offset > 0; offset >>= 1) {{\n\
                             const float ov = __shfl_xor_sync(0xffffffffu, bv, offset);\n\
                             const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, offset);\n\
                             if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}\n\
                         }}\n\
                         if (lane == k) {{ my_id = bi; my_w = bv; }}\n\
                         w_sum += bv;\n\
                         #pragma unroll\n\
                         for (int j = 0; j < 8; ++j) {{ if (base_id + j == bi) v[j] = -2.0f; }}\n\
                     }}\n\
                     if (lane < top_k) {{\n\
                         const float inv = (norm_topk && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;\n\
                         topk_ids[r * top_k + lane] = my_id;\n\
                         topk_weights[r * top_k + lane] = __bfloat162float(__float2bfloat16_rn(my_w * inv));\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits exact zero-spill CUDA routed expert W1 kernels across MXFP4, NVFP4, BF16, and AbsVQ encodings."
)]
fn emit_expert_w1_cuda(
    out: &mut String,
    sym: &str,
    spec: &MoeSpec,
    sig: &str,
    attrs: &str,
) -> [u32; 3] {
    let epilogue_store = match spec.activation {
        MoeActivation::ClampedRelu2 => {
            "expert_hidden[dst] = siphon_moe_cuda::apply_clamped_relu2(acc, clamp_scale, inv_clamp_scale);"
        }
        MoeActivation::Relu2 => {
            "{ const float r = fmaxf(0.0f, acc); expert_hidden[dst] = __float2bfloat16_rn(r * r); }"
        }
        MoeActivation::SwiGlu | MoeActivation::ClampedSwiGlu => {
            "expert_hidden[dst] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(acc));"
        }
        MoeActivation::None => "expert_hidden[dst] = __float2bfloat16_rn(acc);",
    };

    let inner = match spec.weight_enc {
        MoeWeightEnc::Mxfp4 => {
            r"    const uint32_t n_blocks = latent_dim >> 5u;
    const uint32_t row_q_bytes = latent_dim >> 1u;
    const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(hidden_dim) + out_n;
    const uint8_t* q_ptr = w1_q + expert_row * static_cast<uint64_t>(row_q_bytes);
    const uint8_t* s_ptr = w1_s + expert_row * static_cast<uint64_t>(n_blocks);
    const __nv_bfloat16* x_ptr = latent_in + static_cast<uint64_t>(row) * static_cast<uint64_t>(latent_dim);
    float acc = 0.0f;
    uint32_t b0 = 0u;
    const uint32_t lane_blk16 = lane >> 1u;
    const uint32_t lane_half = lane & 1u;
    for (; b0 + 16u <= n_blocks; b0 += 16u) {
        const uint32_t b = b0 + lane_blk16;
        const float sc = siphon_moe_cuda::e8m0_to_float(s_ptr[b]);
        const uint2 q8 = *reinterpret_cast<const uint2*>(q_ptr + (b << 4u) + (lane_half << 3u));
        const uint32_t* x_bf16x2 = reinterpret_cast<const uint32_t*>(x_ptr + (b << 5u) + (lane_half << 4u));
        const float sub = siphon_dsl::dot16_e2m1_bf16(x_bf16x2, q8.x, q8.y);
        acc = fmaf(sub, sc, acc);
    }
    const uint32_t lane_blk8 = lane >> 2u;
    const uint32_t lane_sub8 = lane & 3u;
    for (; b0 + 8u <= n_blocks; b0 += 8u) {
        const uint32_t b = b0 + lane_blk8;
        const float sc = siphon_moe_cuda::e8m0_to_float(s_ptr[b]);
        const uint32_t q4 = *reinterpret_cast<const uint32_t*>(q_ptr + (b << 4u) + (lane_sub8 << 2u));
        const uint4 xv = *reinterpret_cast<const uint4*>(x_ptr + (b << 5u) + (lane_sub8 << 3u));
        const float2 w0 = siphon_dsl::e2m1x2_to_float2(q4 & 0xffu);
        const float2 w1 = siphon_dsl::e2m1x2_to_float2((q4 >> 8u) & 0xffu);
        const float2 w2 = siphon_dsl::e2m1x2_to_float2((q4 >> 16u) & 0xffu);
        const float2 w3 = siphon_dsl::e2m1x2_to_float2(q4 >> 24u);
        float sub = fmaf(siphon_dsl::bf16_lo(xv.x), w0.x, 0.0f);
        sub = fmaf(siphon_dsl::bf16_hi(xv.x), w0.y, sub);
        sub = fmaf(siphon_dsl::bf16_lo(xv.y), w1.x, sub);
        sub = fmaf(siphon_dsl::bf16_hi(xv.y), w1.y, sub);
        sub = fmaf(siphon_dsl::bf16_lo(xv.z), w2.x, sub);
        sub = fmaf(siphon_dsl::bf16_hi(xv.z), w2.y, sub);
        sub = fmaf(siphon_dsl::bf16_lo(xv.w), w3.x, sub);
        sub = fmaf(siphon_dsl::bf16_hi(xv.w), w3.y, sub);
        acc = fmaf(sub, sc, acc);
    }
    const uint32_t lane_blk4 = lane >> 3u;
    const uint32_t lane_sub4 = lane & 7u;
    for (; b0 + 4u <= n_blocks; b0 += 4u) {
        const uint32_t b = b0 + lane_blk4;
        const float sc = siphon_moe_cuda::e8m0_to_float(s_ptr[b]);
        const uint16_t q2 = *reinterpret_cast<const uint16_t*>(q_ptr + (b << 4u) + (lane_sub4 << 1u));
        const uint2 xv = *reinterpret_cast<const uint2*>(x_ptr + (b << 5u) + (lane_sub4 << 2u));
        const float2 w0 = siphon_dsl::e2m1x2_to_float2(q2 & 0xffu);
        const float2 w1 = siphon_dsl::e2m1x2_to_float2(q2 >> 8u);
        float sub = fmaf(siphon_dsl::bf16_lo(xv.x), w0.x, 0.0f);
        sub = fmaf(siphon_dsl::bf16_hi(xv.x), w0.y, sub);
        sub = fmaf(siphon_dsl::bf16_lo(xv.y), w1.x, sub);
        sub = fmaf(siphon_dsl::bf16_hi(xv.y), w1.y, sub);
        acc = fmaf(sub, sc, acc);
    }
    for (uint32_t b = b0; b < n_blocks; ++b) {
        const float sc = siphon_moe_cuda::e8m0_to_float(s_ptr[b]);
        const uint8_t qb = q_ptr[(b << 4u) + (lane >> 1u)];
        const float2 wf = siphon_dsl::e2m1x2_to_float2(qb);
        const float w_val = ((lane & 1u) == 0u) ? wf.x : wf.y;
        acc = fmaf(w_val * __bfloat162float(x_ptr[(b << 5u) + lane]), sc, acc);
    }
    acc = siphon_dsl::warp_sum_f32(acc);"
        }
        MoeWeightEnc::Nvfp4 | MoeWeightEnc::Nvfp4Pe => {
            r"    const uint32_t n_blocks16 = latent_dim >> 4u;
    const uint32_t row_q_bytes = latent_dim >> 1u;
    const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(hidden_dim) + out_n;
    const uint8_t* q_ptr = w1_q + expert_row * static_cast<uint64_t>(row_q_bytes);
    const uint8_t* s_ptr = w1_s + expert_row * static_cast<uint64_t>(n_blocks16);
    const __nv_bfloat16* x_ptr = latent_in + static_cast<uint64_t>(row) * static_cast<uint64_t>(latent_dim);
    float acc = 0.0f;
    uint32_t b0 = 0u;
    for (; b0 + 32u <= n_blocks16; b0 += 32u) {
        const uint32_t b = b0 + lane;
        const float sc = siphon_dsl::e4m3_to_f32(s_ptr[b]);
        const uint2 q8 = *reinterpret_cast<const uint2*>(q_ptr + (b << 3u));
        const uint32_t* x_bf16x2 = reinterpret_cast<const uint32_t*>(x_ptr + (b << 4u));
        acc = fmaf(siphon_dsl::dot16_e2m1_bf16(x_bf16x2, q8.x, q8.y), sc, acc);
    }
    if (b0 + lane < n_blocks16) {
        const uint32_t b = b0 + lane;
        const float sc = siphon_dsl::e4m3_to_f32(s_ptr[b]);
        const uint2 q8 = *reinterpret_cast<const uint2*>(q_ptr + (b << 3u));
        const uint32_t* x_bf16x2 = reinterpret_cast<const uint32_t*>(x_ptr + (b << 4u));
        acc = fmaf(siphon_dsl::dot16_e2m1_bf16(x_bf16x2, q8.x, q8.y), sc, acc);
    }
    acc = siphon_dsl::warp_sum_f32(acc) * global_scale;"
        }
        MoeWeightEnc::AbsVq256 => {
            r"    const uint32_t row_codes = latent_dim >> 3u;
    const uint32_t row_scales = latent_dim >> group_shift;
    const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(hidden_dim) + out_n;
    const uint16_t* q_ptr = w1_q + expert_row * static_cast<uint64_t>(row_codes);
    const __half* s_ptr = w1_s + expert_row * static_cast<uint64_t>(row_scales);
    const __nv_bfloat16* x_ptr = latent_in + static_cast<uint64_t>(row) * static_cast<uint64_t>(latent_dim);
    float acc = 0.0f;
    for (uint32_t c0 = 0u; c0 < latent_dim; c0 += 256u) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x_ptr + c0 + lane * 8u);
        float x[8];
        x[0] = siphon_dsl::bf16_lo(xv.x); x[1] = siphon_dsl::bf16_hi(xv.x);
        x[2] = siphon_dsl::bf16_lo(xv.y); x[3] = siphon_dsl::bf16_hi(xv.y);
        x[4] = siphon_dsl::bf16_lo(xv.z); x[5] = siphon_dsl::bf16_hi(xv.z);
        x[6] = siphon_dsl::bf16_lo(xv.w); x[7] = siphon_dsl::bf16_hi(xv.w);
        siphon_moe_cuda::fwht256_warp(x, lane);
        const uint16_t code = q_ptr[(c0 >> 3u) + lane];
        const uint32_t idx = code & 0xffu;
        const uint32_t sgn = code >> 8u;
        const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;
        const float sc64 = __half2float(s_ptr[s_idx]) * 0.015625f;
        acc += siphon_moe_cuda::absvq_dot8(cb_u8, idx, sgn, sc64, x);
    }
    acc = siphon_dsl::warp_sum_f32(acc);"
        }
        MoeWeightEnc::AbsVq4096 => {
            r"    const uint32_t n_chunks = latent_dim >> 8u;
    const uint32_t row_bytes = n_chunks * 80u;
    const uint32_t row_scales = latent_dim >> group_shift;
    const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(hidden_dim) + out_n;
    const uint8_t* q_ptr = w1_q + expert_row * static_cast<uint64_t>(row_bytes);
    const __half* s_ptr = w1_s + expert_row * static_cast<uint64_t>(row_scales);
    const __nv_bfloat16* x_ptr = latent_in + static_cast<uint64_t>(row) * static_cast<uint64_t>(latent_dim);
    const uint32_t pair_off = (lane >> 1u) * 3u;
    const bool odd_lane = (lane & 1u) != 0u;
    float acc = 0.0f;
    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const uint32_t c0 = ch << 8u;
        const uint4 xv = *reinterpret_cast<const uint4*>(x_ptr + c0 + lane * 8u);
        float x[8];
        x[0] = siphon_dsl::bf16_lo(xv.x); x[1] = siphon_dsl::bf16_hi(xv.x);
        x[2] = siphon_dsl::bf16_lo(xv.y); x[3] = siphon_dsl::bf16_hi(xv.y);
        x[4] = siphon_dsl::bf16_lo(xv.z); x[5] = siphon_dsl::bf16_hi(xv.z);
        x[6] = siphon_dsl::bf16_lo(xv.w); x[7] = siphon_dsl::bf16_hi(xv.w);
        siphon_moe_cuda::fwht256_warp(x, lane);
        const uint8_t* ch_q = q_ptr + static_cast<uint64_t>(ch) * 80ull;
        const uint32_t idx = odd_lane
            ? ((static_cast<uint32_t>(ch_q[pair_off + 1u]) >> 4u) | (static_cast<uint32_t>(ch_q[pair_off + 2u]) << 4u))
            : (static_cast<uint32_t>(ch_q[pair_off]) | ((static_cast<uint32_t>(ch_q[pair_off + 1u]) & 0x0fu) << 8u));
        const uint32_t sgn = ch_q[48u + lane];
        const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;
        const float sc64 = __half2float(s_ptr[s_idx]) * 0.015625f;
        acc += siphon_moe_cuda::absvq_dot8(cb_u8, idx, sgn, sc64, x);
    }
    acc = siphon_dsl::warp_sum_f32(acc);"
        }
        MoeWeightEnc::AbsVq4d256 => {
            r"    const uint32_t n_chunks = latent_dim >> 8u;
    const uint32_t row_bytes = n_chunks * 96u;
    const uint32_t row_scales = latent_dim >> group_shift;
    const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(hidden_dim) + out_n;
    const uint8_t* q_ptr = w1_q + expert_row * static_cast<uint64_t>(row_bytes);
    const __half* s_ptr = w1_s + expert_row * static_cast<uint64_t>(row_scales);
    const __nv_bfloat16* x_ptr = latent_in + static_cast<uint64_t>(row) * static_cast<uint64_t>(latent_dim);
    float acc = 0.0f;
    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const uint32_t c0 = ch << 8u;
        const uint4 xv = *reinterpret_cast<const uint4*>(x_ptr + c0 + lane * 8u);
        float x[8];
        x[0] = siphon_dsl::bf16_lo(xv.x); x[1] = siphon_dsl::bf16_hi(xv.x);
        x[2] = siphon_dsl::bf16_lo(xv.y); x[3] = siphon_dsl::bf16_hi(xv.y);
        x[4] = siphon_dsl::bf16_lo(xv.z); x[5] = siphon_dsl::bf16_hi(xv.z);
        x[6] = siphon_dsl::bf16_lo(xv.w); x[7] = siphon_dsl::bf16_hi(xv.w);
        siphon_moe_cuda::fwht256_warp(x, lane);
        const uint8_t* ch_q = q_ptr + static_cast<uint64_t>(ch) * 96ull;
        const uint32_t idxs = *reinterpret_cast<const uint16_t*>(ch_q + lane * 2u);
        const uint32_t idx0 = idxs & 0xffu;
        const uint32_t idx1 = idxs >> 8u;
        const uint32_t sgn = ch_q[64u + lane];
        const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;
        const float sc64 = __half2float(s_ptr[s_idx]) * 0.015625f;
        acc += siphon_moe_cuda::absvq_dot4x2(cb_u8, idx0, idx1, sgn, sc64, x);
    }
    acc = siphon_dsl::warp_sum_f32(acc);"
        }
        MoeWeightEnc::AbsVq8d16 => {
            r"    const uint32_t n_chunks = latent_dim >> 8u;
    const uint32_t row_bytes = n_chunks * 48u;
    const uint32_t row_scales = latent_dim >> group_shift;
    const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(hidden_dim) + out_n;
    const uint8_t* q_ptr = w1_q + expert_row * static_cast<uint64_t>(row_bytes);
    const __half* s_ptr = w1_s + expert_row * static_cast<uint64_t>(row_scales);
    const __nv_bfloat16* x_ptr = latent_in + static_cast<uint64_t>(row) * static_cast<uint64_t>(latent_dim);
    float acc = 0.0f;
    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const uint32_t c0 = ch << 8u;
        const uint4 xv = *reinterpret_cast<const uint4*>(x_ptr + c0 + lane * 8u);
        float x[8];
        x[0] = siphon_dsl::bf16_lo(xv.x); x[1] = siphon_dsl::bf16_hi(xv.x);
        x[2] = siphon_dsl::bf16_lo(xv.y); x[3] = siphon_dsl::bf16_hi(xv.y);
        x[4] = siphon_dsl::bf16_lo(xv.z); x[5] = siphon_dsl::bf16_hi(xv.z);
        x[6] = siphon_dsl::bf16_lo(xv.w); x[7] = siphon_dsl::bf16_hi(xv.w);
        siphon_moe_cuda::fwht256_warp(x, lane);
        const uint8_t* ch_q = q_ptr + static_cast<uint64_t>(ch) * 48ull;
        const uint8_t nib_b = ch_q[lane >> 1u];
        const uint32_t idx = ((lane & 1u) != 0u) ? (nib_b >> 4u) : (nib_b & 0x0fu);
        const uint32_t sgn = ch_q[16u + lane];
        const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;
        const float sc64 = __half2float(s_ptr[s_idx]) * 0.015625f;
        acc += siphon_moe_cuda::absvq_dot8(cb_u8, idx, sgn, sc64, x);
    }
    acc = siphon_dsl::warp_sum_f32(acc);"
        }
        MoeWeightEnc::Bf16
        | MoeWeightEnc::Fp8E4m3
        | MoeWeightEnc::Fp8B128
        | MoeWeightEnc::Mxfp8
        | MoeWeightEnc::Int8 => {
            r"    const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(hidden_dim) + out_n;
    const __nv_bfloat16* w_ptr = w1 + expert_row * static_cast<uint64_t>(latent_dim);
    const __nv_bfloat16* x_ptr = latent_in + static_cast<uint64_t>(row) * static_cast<uint64_t>(latent_dim);
    float acc = 0.0f;
    for (uint32_t c = lane; c < latent_dim; c += 32u) {
        acc = fmaf(__bfloat162float(w_ptr[c]), __bfloat162float(x_ptr[c]), acc);
    }
    acc = siphon_dsl::warp_sum_f32(acc);"
        }
    };

    let _ = writeln!(
        out,
        "\n// Composable MoE IR (routed expert W1 + activation, weight = {})\n\
         extern \"C\" __global__ {attrs} void {sym}(\n\
             {sig}\n\
         ) {{\n\
             const uint32_t warp_id = threadIdx.x >> 5u;\n\
             const uint32_t lane = threadIdx.x & 31u;\n\
             const uint32_t out_n = blockIdx.x * 4u + warp_id;\n\
             const uint32_t slot = blockIdx.y;\n\
             const uint32_t row = blockIdx.z;\n\
             if (out_n >= hidden_dim || slot >= topk || row >= num_tokens) return;\n\
             const uint32_t expert_id = topk_ids[static_cast<uint64_t>(row) * static_cast<uint64_t>(topk) + slot];\n\
         {inner}\n\
             if (lane == 0u) {{\n\
                 const uint64_t dst = (static_cast<uint64_t>(row) * static_cast<uint64_t>(topk) + slot) * static_cast<uint64_t>(hidden_dim) + out_n;\n\
                 {epilogue_store}\n\
             }}\n\
         }}",
        spec.weight_enc.keyword()
    );
    [
        u32::try_from(spec.intermediate_dim.div_ceil(4))
            .unwrap_or(1)
            .max(1),
        u32::try_from(spec.top_k).unwrap_or(1).max(1),
        1,
    ]
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits exact zero-spill CUDA routed expert Gate+Up+SwiGLU across NVFP4, NVFP4-PE, MXFP4, AbsVQ-4D-256, and BF16."
)]
fn emit_expert_gate_up_cuda(
    out: &mut String,
    sym: &str,
    spec: &MoeSpec,
    sig: &str,
    attrs: &str,
) -> [u32; 3] {
    if spec.weight_enc == MoeWeightEnc::AbsVq4d256 {
        let act_store = if spec.activation == MoeActivation::ClampedSwiGlu {
            "if (swiglu_limit > 0.0f) { acc_g = fminf(acc_g, swiglu_limit); acc_u = fminf(fmaxf(acc_u, -swiglu_limit), swiglu_limit); }\n\
                 expert_hidden[dst] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(acc_g) * acc_u);"
        } else {
            "expert_hidden[dst] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(acc_g) * acc_u);"
        };
        let _ = writeln!(
            out,
            "\n// Composable MoE IR (routed expert fused Gate+Up+SwiGLU, weight = absvq_4d256, SMEM LUT + 4-warp FWHT + uint4/scale prefetch)\n\
             extern \"C\" __global__ __launch_bounds__(128, 8) void {sym}(\n\
                 {sig}\n\
             ) {{\n\
                 const uint32_t slot = blockIdx.y;\n\
                 const uint32_t row = blockIdx.z;\n\
                 if (slot >= topk || row >= num_tokens) return;\n\
                 __shared__ uint32_t s_cb[256];\n\
                 __shared__ float s_rx[4][2][128];\n\
                 __shared__ uint4 s_qg[4][24];\n\
                 __shared__ uint4 s_qu[4][24];\n\
                 __shared__ uint16_t s_gs[4][16];\n\
                 __shared__ uint16_t s_us[4][16];\n\
                 const uint32_t tid = threadIdx.x;\n\
                 #pragma unroll\n\
                 for (uint32_t i = tid; i < 256u; i += 128u) {{\n\
                     s_cb[i] = *reinterpret_cast<const uint32_t*>(cb_u8 + i * 4u);\n\
                 }}\n\
                 __syncthreads();\n\
                 const uint32_t warp_id = tid >> 5u;\n\
                 const uint32_t lane = tid & 31u;\n\
                 const uint32_t out_n = blockIdx.x * 4u + warp_id;\n\
                 const bool n_ok = (out_n < inter_dim);\n\
                 const uint32_t expert_id = topk_ids[static_cast<uint64_t>(row) * static_cast<uint64_t>(topk) + slot];\n\
                 const uint32_t n_chunks = hidden_dim >> 8u;\n\
                 const uint32_t row_bytes = n_chunks * 96u;\n\
                 const uint32_t row_scales = hidden_dim >> group_shift;\n\
                 const bool fast_sc = (group_shift >= 6u && group_shift <= 10u);\n\
                 const uint32_t n_sc4 = fast_sc ? (1024u >> group_shift) : 0u;\n\
                 const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(inter_dim) + (n_ok ? static_cast<uint64_t>(out_n) : 0ull);\n\
                 const uint8_t* gq_ptr = w_gate_q + expert_row * static_cast<uint64_t>(row_bytes);\n\
                 const __half* gs_ptr = w_gate_s + expert_row * static_cast<uint64_t>(row_scales);\n\
                 const uint8_t* uq_ptr = w_up_q + expert_row * static_cast<uint64_t>(row_bytes);\n\
                 const __half* us_ptr = w_up_s + expert_row * static_cast<uint64_t>(row_scales);\n\
                 const __nv_bfloat16* x_ptr = x + static_cast<uint64_t>(row) * static_cast<uint64_t>(hidden_dim);\n\
                 float acc_g = 0.0f;\n\
                 float acc_u = 0.0f;\n\
                 uint32_t ch = 0u;\n\
                 for (; ch + 4u <= n_chunks; ch += 4u) {{\n\
                     uint4 g4 = make_uint4(0u, 0u, 0u, 0u);\n\
                     uint4 u4 = make_uint4(0u, 0u, 0u, 0u);\n\
                     uint16_t gs0 = 0u, gs1 = 0u, us0 = 0u, us1 = 0u;\n\
                     if (n_ok) {{\n\
                         if (lane < 24u) {{\n\
                             const uint64_t q_off = static_cast<uint64_t>(ch) * 96ull + static_cast<uint64_t>(lane) * 16ull;\n\
                             g4 = siphon_moe_cuda::load_weight_u4(gq_ptr + q_off);\n\
                             u4 = siphon_moe_cuda::load_weight_u4(uq_ptr + q_off);\n\
                         }} else if (fast_sc) {{\n\
                             const uint32_t j = lane - 24u;\n\
                             const uint32_t s_base = (ch << 8u) >> group_shift;\n\
                             if (j < n_sc4) {{\n\
                                 gs0 = siphon_moe_cuda::load_scale_u16(gs_ptr + s_base + j);\n\
                                 us0 = siphon_moe_cuda::load_scale_u16(us_ptr + s_base + j);\n\
                             }}\n\
                             if (j + 8u < n_sc4) {{\n\
                                 gs1 = siphon_moe_cuda::load_scale_u16(gs_ptr + s_base + j + 8u);\n\
                                 us1 = siphon_moe_cuda::load_scale_u16(us_ptr + s_base + j + 8u);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     float rx[8];\n\
                     siphon_moe_cuda::load_bf16x8(x_ptr + ((ch + warp_id) << 8u) + lane * 8u, rx);\n\
                     siphon_moe_cuda::fwht256_warp(rx, lane);\n\
                     *reinterpret_cast<float4*>(&s_rx[warp_id][0][lane * 4u]) = make_float4(rx[0], rx[1], rx[2], rx[3]);\n\
                     *reinterpret_cast<float4*>(&s_rx[warp_id][1][lane * 4u]) = make_float4(rx[4], rx[5], rx[6], rx[7]);\n\
                     if (n_ok) {{\n\
                         if (lane < 24u) {{\n\
                             s_qg[warp_id][lane] = g4;\n\
                             s_qu[warp_id][lane] = u4;\n\
                         }} else if (fast_sc) {{\n\
                             const uint32_t j = lane - 24u;\n\
                             if (j < n_sc4) {{ s_gs[warp_id][j] = gs0; s_us[warp_id][j] = us0; }}\n\
                             if (j + 8u < n_sc4) {{ s_gs[warp_id][j + 8u] = gs1; s_us[warp_id][j + 8u] = us1; }}\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                     if (n_ok) {{\n\
                         #pragma unroll 1\n\
                         for (uint32_t k = 0u; k < 4u; ++k) {{\n\
                             const float4 r0 = *reinterpret_cast<const float4*>(&s_rx[k][0][lane * 4u]);\n\
                             const float4 r1 = *reinterpret_cast<const float4*>(&s_rx[k][1][lane * 4u]);\n\
                             rx[0] = r0.x; rx[1] = r0.y; rx[2] = r0.z; rx[3] = r0.w;\n\
                             rx[4] = r1.x; rx[5] = r1.y; rx[6] = r1.z; rx[7] = r1.w;\n\
                             const uint32_t local_s = ((k << 8u) + lane * 8u) >> group_shift;\n\
                             const uint8_t* g_sq = reinterpret_cast<const uint8_t*>(&s_qg[warp_id][k * 6u]);\n\
                             const uint32_t g_idxs = *reinterpret_cast<const uint16_t*>(g_sq + lane * 2u);\n\
                             const float g_sc = fast_sc ? __half2float(__ushort_as_half(s_gs[warp_id][local_s])) : siphon_moe_cuda::load_scale_f16(gs_ptr + ((((ch + k) << 8u) + lane * 8u) >> group_shift));\n\
                             acc_g += siphon_moe_cuda::absvq_dot4x2_smem(s_cb, g_idxs & 0xffu, g_idxs >> 8u, g_sq[64u + lane], g_sc, rx);\n\
                             const uint8_t* u_sq = reinterpret_cast<const uint8_t*>(&s_qu[warp_id][k * 6u]);\n\
                             const uint32_t u_idxs = *reinterpret_cast<const uint16_t*>(u_sq + lane * 2u);\n\
                             const float u_sc = fast_sc ? __half2float(__ushort_as_half(s_us[warp_id][local_s])) : siphon_moe_cuda::load_scale_f16(us_ptr + ((((ch + k) << 8u) + lane * 8u) >> group_shift));\n\
                             acc_u += siphon_moe_cuda::absvq_dot4x2_smem(s_cb, u_idxs & 0xffu, u_idxs >> 8u, u_sq[64u + lane], u_sc, rx);\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                 }}\n\
                 if (!n_ok) return;\n\
                 for (; ch < n_chunks; ++ch) {{\n\
                     if (lane < 24u) {{\n\
                         const uint64_t q_off = static_cast<uint64_t>(ch) * 96ull + static_cast<uint64_t>(lane) * 4ull;\n\
                         reinterpret_cast<uint32_t*>(s_qg[warp_id])[lane] = siphon_moe_cuda::load_weight_u32(gq_ptr + q_off);\n\
                         reinterpret_cast<uint32_t*>(s_qu[warp_id])[lane] = siphon_moe_cuda::load_weight_u32(uq_ptr + q_off);\n\
                     }}\n\
                     const uint32_t c0 = ch << 8u;\n\
                     float rx[8];\n\
                     siphon_moe_cuda::load_bf16x8(x_ptr + c0 + lane * 8u, rx);\n\
                     siphon_moe_cuda::fwht256_warp(rx, lane);\n\
                     __syncwarp();\n\
                     const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;\n\
                     const uint8_t* g_sq = reinterpret_cast<const uint8_t*>(s_qg[warp_id]);\n\
                     const uint32_t g_idxs = *reinterpret_cast<const uint16_t*>(g_sq + lane * 2u);\n\
                     const float g_sc = siphon_moe_cuda::load_scale_f16(gs_ptr + s_idx);\n\
                     acc_g += siphon_moe_cuda::absvq_dot4x2_smem(s_cb, g_idxs & 0xffu, g_idxs >> 8u, g_sq[64u + lane], g_sc, rx);\n\
                     const uint8_t* u_sq = reinterpret_cast<const uint8_t*>(s_qu[warp_id]);\n\
                     const uint32_t u_idxs = *reinterpret_cast<const uint16_t*>(u_sq + lane * 2u);\n\
                     const float u_sc = siphon_moe_cuda::load_scale_f16(us_ptr + s_idx);\n\
                     acc_u += siphon_moe_cuda::absvq_dot4x2_smem(s_cb, u_idxs & 0xffu, u_idxs >> 8u, u_sq[64u + lane], u_sc, rx);\n\
                     __syncwarp();\n\
                 }}\n\
                 acc_g = siphon_dsl::warp_sum_f32(acc_g);\n\
                 acc_u = siphon_dsl::warp_sum_f32(acc_u);\n\
                 if (lane == 0u) {{\n\
                     const uint64_t dst = (static_cast<uint64_t>(row) * static_cast<uint64_t>(topk) + slot) * static_cast<uint64_t>(inter_dim) + out_n;\n\
                     {act_store}\n\
                 }}\n\
             }}"
        );
        return [
            u32::try_from(spec.intermediate_dim.div_ceil(4))
                .unwrap_or(1)
                .max(1),
            u32::try_from(spec.top_k).unwrap_or(1).max(1),
            1,
        ];
    }
    let body = match spec.weight_enc {
        MoeWeightEnc::Nvfp4 => {
            r"    const uint32_t n_blocks16 = hidden_dim >> 4u;
    const uint32_t row_q_bytes = hidden_dim >> 1u;
    const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(inter_dim) + out_n;
    const uint8_t* gq = w_gate_q + expert_row * static_cast<uint64_t>(row_q_bytes);
    const uint8_t* gs = w_gate_s + expert_row * static_cast<uint64_t>(n_blocks16);
    const uint8_t* uq = w_up_q + expert_row * static_cast<uint64_t>(row_q_bytes);
    const uint8_t* us = w_up_s + expert_row * static_cast<uint64_t>(n_blocks16);
    const __nv_bfloat16* x_ptr = x + static_cast<uint64_t>(row) * static_cast<uint64_t>(hidden_dim);
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint32_t b = lane; b < n_blocks16; b += 32u) {
        const uint32_t* x_bf16x2 = reinterpret_cast<const uint32_t*>(x_ptr + (b << 4u));
        const uint2 qg = *reinterpret_cast<const uint2*>(gq + (b << 3u));
        const uint2 qu = *reinterpret_cast<const uint2*>(uq + (b << 3u));
        acc_g = fmaf(siphon_dsl::dot16_e2m1_bf16(x_bf16x2, qg.x, qg.y), siphon_dsl::e4m3_to_f32(gs[b]), acc_g);
        acc_u = fmaf(siphon_dsl::dot16_e2m1_bf16(x_bf16x2, qu.x, qu.y), siphon_dsl::e4m3_to_f32(us[b]), acc_u);
    }
    acc_g = siphon_dsl::warp_sum_f32(acc_g) * gs2_gate;
    acc_u = siphon_dsl::warp_sum_f32(acc_u) * gs2_up;"
        }
        MoeWeightEnc::Nvfp4Pe => {
            r"    const uint32_t n_blocks16 = hidden_dim >> 4u;
    const uint32_t row_q_bytes = hidden_dim >> 1u;
    const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(inter_dim) + out_n;
    const uint8_t* gq = w_gate_q + expert_row * static_cast<uint64_t>(row_q_bytes);
    const uint8_t* gs = w_gate_s + expert_row * static_cast<uint64_t>(n_blocks16);
    const uint8_t* uq = w_up_q + expert_row * static_cast<uint64_t>(row_q_bytes);
    const uint8_t* us = w_up_s + expert_row * static_cast<uint64_t>(n_blocks16);
    const __nv_bfloat16* x_ptr = x + static_cast<uint64_t>(row) * static_cast<uint64_t>(hidden_dim);
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint32_t b = lane; b < n_blocks16; b += 32u) {
        const uint32_t* x_bf16x2 = reinterpret_cast<const uint32_t*>(x_ptr + (b << 4u));
        const uint2 qg = *reinterpret_cast<const uint2*>(gq + (b << 3u));
        const uint2 qu = *reinterpret_cast<const uint2*>(uq + (b << 3u));
        acc_g = fmaf(siphon_dsl::dot16_e2m1_bf16(x_bf16x2, qg.x, qg.y), siphon_dsl::e4m3_to_f32(gs[b]), acc_g);
        acc_u = fmaf(siphon_dsl::dot16_e2m1_bf16(x_bf16x2, qu.x, qu.y), siphon_dsl::e4m3_to_f32(us[b]), acc_u);
    }
    acc_g = siphon_dsl::warp_sum_f32(acc_g) * w_gate_gs2[expert_id];
    acc_u = siphon_dsl::warp_sum_f32(acc_u) * w_up_gs2[expert_id];"
        }
        MoeWeightEnc::Mxfp4 => {
            r"    const uint32_t n_blocks = hidden_dim >> 5u;
    const uint32_t row_q_bytes = hidden_dim >> 1u;
    const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(inter_dim) + out_n;
    const uint8_t* gq = w_gate_q + expert_row * static_cast<uint64_t>(row_q_bytes);
    const uint8_t* gs = w_gate_s + expert_row * static_cast<uint64_t>(n_blocks);
    const uint8_t* uq = w_up_q + expert_row * static_cast<uint64_t>(row_q_bytes);
    const uint8_t* us = w_up_s + expert_row * static_cast<uint64_t>(n_blocks);
    const __nv_bfloat16* x_ptr = x + static_cast<uint64_t>(row) * static_cast<uint64_t>(hidden_dim);
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    uint32_t b0 = 0u;
    const uint32_t lane_blk16 = lane >> 1u;
    const uint32_t lane_half = lane & 1u;
    for (; b0 + 16u <= n_blocks; b0 += 16u) {
        const uint32_t b = b0 + lane_blk16;
        const float scg = siphon_moe_cuda::e8m0_to_float(gs[b]);
        const float scu = siphon_moe_cuda::e8m0_to_float(us[b]);
        const uint32_t q_off = (b << 4u) + (lane_half << 3u);
        const uint2 qg = *reinterpret_cast<const uint2*>(gq + q_off);
        const uint2 qu = *reinterpret_cast<const uint2*>(uq + q_off);
        const uint32_t* x_bf16x2 = reinterpret_cast<const uint32_t*>(x_ptr + (b << 5u) + (lane_half << 4u));
        acc_g = fmaf(siphon_dsl::dot16_e2m1_bf16(x_bf16x2, qg.x, qg.y), scg, acc_g);
        acc_u = fmaf(siphon_dsl::dot16_e2m1_bf16(x_bf16x2, qu.x, qu.y), scu, acc_u);
    }
    for (uint32_t b = b0; b < n_blocks; ++b) {
        const float scg = siphon_moe_cuda::e8m0_to_float(gs[b]);
        const float scu = siphon_moe_cuda::e8m0_to_float(us[b]);
        const float xv = __bfloat162float(x_ptr[(b << 5u) + lane]);
        const float2 wgf = siphon_dsl::e2m1x2_to_float2(gq[(b << 4u) + (lane >> 1u)]);
        const float2 wuf = siphon_dsl::e2m1x2_to_float2(uq[(b << 4u) + (lane >> 1u)]);
        const float wgv = ((lane & 1u) == 0u) ? wgf.x : wgf.y;
        const float wuv = ((lane & 1u) == 0u) ? wuf.x : wuf.y;
        acc_g = fmaf(wgv * xv, scg, acc_g);
        acc_u = fmaf(wuv * xv, scu, acc_u);
    }
    acc_g = siphon_dsl::warp_sum_f32(acc_g);
    acc_u = siphon_dsl::warp_sum_f32(acc_u);"
        }
        MoeWeightEnc::AbsVq4d256 => {
            r"    const uint32_t n_chunks = hidden_dim >> 8u;
    const uint32_t row_bytes = n_chunks * 96u;
    const uint32_t row_scales = hidden_dim >> group_shift;
    const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(inter_dim) + out_n;
    const uint8_t* gq_ptr = w_gate_q + expert_row * static_cast<uint64_t>(row_bytes);
    const __half* gs_ptr = w_gate_s + expert_row * static_cast<uint64_t>(row_scales);
    const uint8_t* uq_ptr = w_up_q + expert_row * static_cast<uint64_t>(row_bytes);
    const __half* us_ptr = w_up_s + expert_row * static_cast<uint64_t>(row_scales);
    const __nv_bfloat16* x_ptr = x + static_cast<uint64_t>(row) * static_cast<uint64_t>(hidden_dim);
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const uint32_t c0 = ch << 8u;
        const uint4 xv = *reinterpret_cast<const uint4*>(x_ptr + c0 + lane * 8u);
        float rx[8];
        rx[0] = siphon_dsl::bf16_lo(xv.x); rx[1] = siphon_dsl::bf16_hi(xv.x);
        rx[2] = siphon_dsl::bf16_lo(xv.y); rx[3] = siphon_dsl::bf16_hi(xv.y);
        rx[4] = siphon_dsl::bf16_lo(xv.z); rx[5] = siphon_dsl::bf16_hi(xv.z);
        rx[6] = siphon_dsl::bf16_lo(xv.w); rx[7] = siphon_dsl::bf16_hi(xv.w);
        siphon_moe_cuda::fwht256_warp(rx, lane);
        const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;
        const uint8_t* g_ch = gq_ptr + static_cast<uint64_t>(ch) * 96ull;
        const uint32_t g_idxs = *reinterpret_cast<const uint16_t*>(g_ch + lane * 2u);
        const float g_sc = __half2float(gs_ptr[s_idx]) * 0.015625f;
        acc_g += siphon_moe_cuda::absvq_dot4x2(cb_u8, g_idxs & 0xffu, g_idxs >> 8u, g_ch[64u + lane], g_sc, rx);
        const uint8_t* u_ch = uq_ptr + static_cast<uint64_t>(ch) * 96ull;
        const uint32_t u_idxs = *reinterpret_cast<const uint16_t*>(u_ch + lane * 2u);
        const float u_sc = __half2float(us_ptr[s_idx]) * 0.015625f;
        acc_u += siphon_moe_cuda::absvq_dot4x2(cb_u8, u_idxs & 0xffu, u_idxs >> 8u, u_ch[64u + lane], u_sc, rx);
    }
    acc_g = siphon_dsl::warp_sum_f32(acc_g);
    acc_u = siphon_dsl::warp_sum_f32(acc_u);"
        }
        MoeWeightEnc::AbsVq4096 => {
            r"    const uint32_t n_chunks = hidden_dim >> 8u;
    const uint32_t row_bytes = n_chunks * 80u;
    const uint32_t row_scales = hidden_dim >> group_shift;
    const uint32_t pair_off = (lane >> 1u) * 3u;
    const bool odd_lane = (lane & 1u) != 0u;
    const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(inter_dim) + out_n;
    const uint8_t* gq_ptr = w_gate_q + expert_row * static_cast<uint64_t>(row_bytes);
    const __half* gs_ptr = w_gate_s + expert_row * static_cast<uint64_t>(row_scales);
    const uint8_t* uq_ptr = w_up_q + expert_row * static_cast<uint64_t>(row_bytes);
    const __half* us_ptr = w_up_s + expert_row * static_cast<uint64_t>(row_scales);
    const __nv_bfloat16* x_ptr = x + static_cast<uint64_t>(row) * static_cast<uint64_t>(hidden_dim);
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        const uint32_t c0 = ch << 8u;
        const uint4 xv = *reinterpret_cast<const uint4*>(x_ptr + c0 + lane * 8u);
        float rx[8];
        rx[0] = siphon_dsl::bf16_lo(xv.x); rx[1] = siphon_dsl::bf16_hi(xv.x);
        rx[2] = siphon_dsl::bf16_lo(xv.y); rx[3] = siphon_dsl::bf16_hi(xv.y);
        rx[4] = siphon_dsl::bf16_lo(xv.z); rx[5] = siphon_dsl::bf16_hi(xv.z);
        rx[6] = siphon_dsl::bf16_lo(xv.w); rx[7] = siphon_dsl::bf16_hi(xv.w);
        siphon_moe_cuda::fwht256_warp(rx, lane);
        const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;
        const uint8_t* g_ch = gq_ptr + static_cast<uint64_t>(ch) * 80ull;
        const uint32_t g_idx = odd_lane
            ? ((static_cast<uint32_t>(g_ch[pair_off + 1u]) >> 4u) | (static_cast<uint32_t>(g_ch[pair_off + 2u]) << 4u))
            : (static_cast<uint32_t>(g_ch[pair_off]) | ((static_cast<uint32_t>(g_ch[pair_off + 1u]) & 0x0fu) << 8u));
        const float g_sc = __half2float(gs_ptr[s_idx]) * 0.015625f;
        acc_g += siphon_moe_cuda::absvq_dot8(cb_u8, g_idx, g_ch[48u + lane], g_sc, rx);
        const uint8_t* u_ch = uq_ptr + static_cast<uint64_t>(ch) * 80ull;
        const uint32_t u_idx = odd_lane
            ? ((static_cast<uint32_t>(u_ch[pair_off + 1u]) >> 4u) | (static_cast<uint32_t>(u_ch[pair_off + 2u]) << 4u))
            : (static_cast<uint32_t>(u_ch[pair_off]) | ((static_cast<uint32_t>(u_ch[pair_off + 1u]) & 0x0fu) << 8u));
        const float u_sc = __half2float(us_ptr[s_idx]) * 0.015625f;
        acc_u += siphon_moe_cuda::absvq_dot8(cb_u8, u_idx, u_ch[48u + lane], u_sc, rx);
    }
    acc_g = siphon_dsl::warp_sum_f32(acc_g);
    acc_u = siphon_dsl::warp_sum_f32(acc_u);"
        }
        _ => {
            r"    const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(inter_dim) + out_n;
    const __nv_bfloat16* wg = w_gate + expert_row * static_cast<uint64_t>(hidden_dim);
    const __nv_bfloat16* wu = w_up + expert_row * static_cast<uint64_t>(hidden_dim);
    const __nv_bfloat16* x_ptr = x + static_cast<uint64_t>(row) * static_cast<uint64_t>(hidden_dim);
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint32_t c = lane; c < hidden_dim; c += 32u) {
        const float xv = __bfloat162float(x_ptr[c]);
        acc_g = fmaf(__bfloat162float(wg[c]), xv, acc_g);
        acc_u = fmaf(__bfloat162float(wu[c]), xv, acc_u);
    }
    acc_g = siphon_dsl::warp_sum_f32(acc_g);
    acc_u = siphon_dsl::warp_sum_f32(acc_u);"
        }
    };
    let act_store = if spec.activation == MoeActivation::ClampedSwiGlu {
        "if (swiglu_limit > 0.0f) { acc_g = fminf(acc_g, swiglu_limit); acc_u = fminf(fmaxf(acc_u, -swiglu_limit), swiglu_limit); }\n\
                 expert_hidden[dst] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(acc_g) * acc_u);"
    } else {
        "expert_hidden[dst] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(acc_g) * acc_u);"
    };
    let _ = writeln!(
        out,
        "\n// Composable MoE IR (routed expert fused Gate+Up+SwiGLU, weight = {})\n\
         extern \"C\" __global__ {attrs} void {sym}(\n\
             {sig}\n\
         ) {{\n\
             const uint32_t warp_id = threadIdx.x >> 5u;\n\
             const uint32_t lane = threadIdx.x & 31u;\n\
             const uint32_t out_n = blockIdx.x * 4u + warp_id;\n\
             const uint32_t slot = blockIdx.y;\n\
             const uint32_t row = blockIdx.z;\n\
             if (out_n >= inter_dim || slot >= topk || row >= num_tokens) return;\n\
             const uint32_t expert_id = topk_ids[static_cast<uint64_t>(row) * static_cast<uint64_t>(topk) + slot];\n\
         {body}\n\
             if (lane == 0u) {{\n\
                 const uint64_t dst = (static_cast<uint64_t>(row) * static_cast<uint64_t>(topk) + slot) * static_cast<uint64_t>(inter_dim) + out_n;\n\
                 {act_store}\n\
             }}\n\
         }}",
        spec.weight_enc.keyword()
    );
    [
        u32::try_from(spec.intermediate_dim.div_ceil(4))
            .unwrap_or(1)
            .max(1),
        u32::try_from(spec.top_k).unwrap_or(1).max(1),
        1,
    ]
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits exact zero-spill CUDA routed expert W2 + weighted combine kernels across MXFP4, NVFP4, BF16, and AbsVQ."
)]
fn emit_expert_w2_combine_cuda(
    out: &mut String,
    sym: &str,
    spec: &MoeSpec,
    sig: &str,
    attrs: &str,
) -> [u32; 3] {
    if spec.weight_enc == MoeWeightEnc::AbsVq4d256 {
        let _ = writeln!(
            out,
            "\n// Composable MoE IR (routed expert W2 + weighted combine, weight = absvq_4d256, 1KB u32 SMEM LUT + 4-warp FWHT + uint4/scale prefetch)\n\
             extern \"C\" __global__ __launch_bounds__(128, 6) void {sym}(\n\
                 {sig}\n\
             ) {{\n\
                 const uint32_t row = blockIdx.y;\n\
                 if (row >= num_tokens) return;\n\
                 __shared__ uint32_t s_cb[256];\n\
                 __shared__ float s_rx[4][2][128];\n\
                 __shared__ uint4 s_q[4][24];\n\
                 __shared__ uint16_t s_sc[4][16];\n\
                 const uint32_t tid = threadIdx.x;\n\
                 #pragma unroll\n\
                 for (uint32_t i = tid; i < 256u; i += 128u) {{\n\
                     s_cb[i] = *reinterpret_cast<const uint32_t*>(cb_u8 + i * 4u);\n\
                 }}\n\
                 __syncthreads();\n\
                 const uint32_t warp_id = tid >> 5u;\n\
                 const uint32_t lane = tid & 31u;\n\
                 const uint32_t out_d = blockIdx.x * 4u + warp_id;\n\
                 const bool d_ok = (out_d < latent_dim);\n\
                 const uint32_t n_chunks = hidden_dim >> 8u;\n\
                 const uint32_t row_bytes = n_chunks * 96u;\n\
                 const uint32_t row_scales = hidden_dim >> group_shift;\n\
                 const bool fast_sc = (group_shift >= 6u && group_shift <= 10u);\n\
                 const uint32_t n_sc4 = fast_sc ? (1024u >> group_shift) : 0u;\n\
                 float total = 0.0f;\n\
                 for (uint32_t slot = 0u; slot < topk; ++slot) {{\n\
                     const uint64_t slot_idx = static_cast<uint64_t>(row) * static_cast<uint64_t>(topk) + slot;\n\
                     const uint32_t expert_id = topk_ids[slot_idx];\n\
                     const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(latent_dim) + (d_ok ? static_cast<uint64_t>(out_d) : 0ull);\n\
                     const uint8_t* q_ptr = w2_q + expert_row * static_cast<uint64_t>(row_bytes);\n\
                     const __half* s_ptr = w2_s + expert_row * static_cast<uint64_t>(row_scales);\n\
                     const __nv_bfloat16* h_ptr = expert_hidden + slot_idx * static_cast<uint64_t>(hidden_dim);\n\
                     float acc = 0.0f;\n\
                     uint32_t ch = 0u;\n\
                     for (; ch + 4u <= n_chunks; ch += 4u) {{\n\
                         uint4 w4 = make_uint4(0u, 0u, 0u, 0u);\n\
                         if (d_ok) {{\n\
                             if (lane < 24u) {{\n\
                                 w4 = siphon_moe_cuda::load_weight_u4(q_ptr + (ch * 96u + lane * 16u));\n\
                             }} else if (fast_sc) {{\n\
                                 const uint32_t j = lane - 24u;\n\
                                 const uint32_t s_base = (ch << 8u) >> group_shift;\n\
                                 if (j < n_sc4) s_sc[warp_id][j] = siphon_moe_cuda::load_scale_u16(s_ptr + s_base + j);\n\
                                 if (j + 8u < n_sc4) s_sc[warp_id][j + 8u] = siphon_moe_cuda::load_scale_u16(s_ptr + s_base + j + 8u);\n\
                             }}\n\
                         }}\n\
                         float x[8];\n\
                         siphon_moe_cuda::load_bf16x8(h_ptr + ((ch + warp_id) << 8u) + lane * 8u, x);\n\
                         siphon_moe_cuda::fwht256_warp(x, lane);\n\
                         *reinterpret_cast<float4*>(&s_rx[warp_id][0][lane * 4u]) = make_float4(x[0], x[1], x[2], x[3]);\n\
                         *reinterpret_cast<float4*>(&s_rx[warp_id][1][lane * 4u]) = make_float4(x[4], x[5], x[6], x[7]);\n\
                         if (d_ok && lane < 24u) s_q[warp_id][lane] = w4;\n\
                         __syncthreads();\n\
                         if (d_ok) {{\n\
                             #pragma unroll 1\n\
                             for (uint32_t k = 0u; k < 4u; ++k) {{\n\
                                 const float4 r0 = *reinterpret_cast<const float4*>(&s_rx[k][0][lane * 4u]);\n\
                                 const float4 r1 = *reinterpret_cast<const float4*>(&s_rx[k][1][lane * 4u]);\n\
                                 x[0] = r0.x; x[1] = r0.y; x[2] = r0.z; x[3] = r0.w;\n\
                                 x[4] = r1.x; x[5] = r1.y; x[6] = r1.z; x[7] = r1.w;\n\
                                 const uint8_t* sq = reinterpret_cast<const uint8_t*>(&s_q[warp_id][k * 6u]);\n\
                                 const uint32_t idxs = *reinterpret_cast<const uint16_t*>(sq + lane * 2u);\n\
                                 const uint32_t local_s = ((k << 8u) + lane * 8u) >> group_shift;\n\
                                 const float sc = fast_sc ? __half2float(__ushort_as_half(s_sc[warp_id][local_s])) : siphon_moe_cuda::load_scale_f16(s_ptr + ((((ch + k) << 8u) + lane * 8u) >> group_shift));\n\
                                 acc += siphon_moe_cuda::absvq_dot4x2_smem(s_cb, idxs & 0xffu, idxs >> 8u, sq[64u + lane], sc, x);\n\
                             }}\n\
                         }}\n\
                         __syncthreads();\n\
                     }}\n\
                     if (d_ok) {{\n\
                         for (; ch < n_chunks; ++ch) {{\n\
                             if (lane < 24u) {{\n\
                                 reinterpret_cast<uint32_t*>(s_q[warp_id])[lane] = siphon_moe_cuda::load_weight_u32(q_ptr + (ch * 96u + lane * 4u));\n\
                             }}\n\
                             const uint32_t c0 = ch << 8u;\n\
                             float x[8];\n\
                             siphon_moe_cuda::load_bf16x8(h_ptr + c0 + lane * 8u, x);\n\
                             siphon_moe_cuda::fwht256_warp(x, lane);\n\
                             __syncwarp();\n\
                             const uint8_t* sq = reinterpret_cast<const uint8_t*>(s_q[warp_id]);\n\
                             const uint32_t idxs = *reinterpret_cast<const uint16_t*>(sq + lane * 2u);\n\
                             const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;\n\
                             const float sc = siphon_moe_cuda::load_scale_f16(s_ptr + s_idx);\n\
                             acc += siphon_moe_cuda::absvq_dot4x2_smem(s_cb, idxs & 0xffu, idxs >> 8u, sq[64u + lane], sc, x);\n\
                             __syncwarp();\n\
                         }}\n\
                         total = fmaf(acc, topk_weights[slot_idx], total);\n\
                     }}\n\
                 }}\n\
                 if (!d_ok) return;\n\
                 total = siphon_dsl::warp_sum_f32(total);\n\
                 if (lane == 0u) {{\n\
                     latent_out[static_cast<uint64_t>(row) * static_cast<uint64_t>(latent_dim) + out_d] = __float2bfloat16_rn(total);\n\
                 }}\n\
             }}"
        );
        return [
            u32::try_from(spec.hidden_dim.div_ceil(4))
                .unwrap_or(1)
                .max(1),
            1,
            1,
        ];
    }
    let body = match spec.weight_enc {
        MoeWeightEnc::Mxfp4 => {
            r"    const uint32_t n_blocks = hidden_dim >> 5u;
    const uint32_t row_q_bytes = hidden_dim >> 1u;
    const uint32_t lane_blk16 = lane >> 1u;
    const uint32_t lane_half = lane & 1u;
    const uint32_t lane_blk4 = lane >> 3u;
    const uint32_t lane_sub4 = lane & 7u;
    float total = 0.0f;
    for (uint32_t slot = 0u; slot < topk; ++slot) {
        const uint64_t slot_idx = static_cast<uint64_t>(row) * static_cast<uint64_t>(topk) + slot;
        const uint32_t expert_id = topk_ids[slot_idx];
        const float weight = topk_weights[slot_idx];
        const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(latent_dim) + out_d;
        const uint8_t* q_ptr = w2_q + expert_row * static_cast<uint64_t>(row_q_bytes);
        const uint8_t* s_ptr = w2_s + expert_row * static_cast<uint64_t>(n_blocks);
        const __nv_bfloat16* h_ptr = expert_hidden + slot_idx * static_cast<uint64_t>(hidden_dim);
        float acc = 0.0f;
        uint32_t b0 = 0u;
        for (; b0 + 16u <= n_blocks; b0 += 16u) {
            const uint32_t b = b0 + lane_blk16;
            const float sc = siphon_moe_cuda::e8m0_to_float(s_ptr[b]);
            const uint2 q8 = *reinterpret_cast<const uint2*>(q_ptr + (b << 4u) + (lane_half << 3u));
            const uint32_t* h_bf16x2 = reinterpret_cast<const uint32_t*>(h_ptr + (b << 5u) + (lane_half << 4u));
            const float sub = siphon_dsl::dot16_e2m1_bf16(h_bf16x2, q8.x, q8.y);
            acc = fmaf(sub, sc, acc);
        }
        for (; b0 + 4u <= n_blocks; b0 += 4u) {
            const uint32_t b = b0 + lane_blk4;
            const float sc = siphon_moe_cuda::e8m0_to_float(s_ptr[b]);
            const uint16_t q2 = *reinterpret_cast<const uint16_t*>(q_ptr + (b << 4u) + (lane_sub4 << 1u));
            const uint2 hv = *reinterpret_cast<const uint2*>(h_ptr + (b << 5u) + (lane_sub4 << 2u));
            const float2 w0 = siphon_dsl::e2m1x2_to_float2(q2 & 0xffu);
            const float2 w1 = siphon_dsl::e2m1x2_to_float2(q2 >> 8u);
            float sub = fmaf(siphon_dsl::bf16_lo(hv.x), w0.x, 0.0f);
            sub = fmaf(siphon_dsl::bf16_hi(hv.x), w0.y, sub);
            sub = fmaf(siphon_dsl::bf16_lo(hv.y), w1.x, sub);
            sub = fmaf(siphon_dsl::bf16_hi(hv.y), w1.y, sub);
            acc = fmaf(sub, sc, acc);
        }
        for (uint32_t b = b0; b < n_blocks; ++b) {
            const float sc = siphon_moe_cuda::e8m0_to_float(s_ptr[b]);
            const uint8_t qb = q_ptr[(b << 4u) + (lane >> 1u)];
            const float2 wf = siphon_dsl::e2m1x2_to_float2(qb);
            const float w_val = ((lane & 1u) == 0u) ? wf.x : wf.y;
            acc = fmaf(w_val * __bfloat162float(h_ptr[(b << 5u) + lane]), sc, acc);
        }
        total = fmaf(acc, weight, total);
    }"
        }
        MoeWeightEnc::Nvfp4 => {
            r"    const uint32_t n_blocks16 = hidden_dim >> 4u;
    const uint32_t row_q_bytes = hidden_dim >> 1u;
    float total = 0.0f;
    for (uint32_t slot = 0u; slot < topk; ++slot) {
        const uint64_t slot_idx = static_cast<uint64_t>(row) * static_cast<uint64_t>(topk) + slot;
        const uint32_t expert_id = topk_ids[slot_idx];
        const float weight = topk_weights[slot_idx] * global_scale;
        const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(latent_dim) + out_d;
        const uint8_t* q_ptr = w2_q + expert_row * static_cast<uint64_t>(row_q_bytes);
        const uint8_t* s_ptr = w2_s + expert_row * static_cast<uint64_t>(n_blocks16);
        const __nv_bfloat16* h_ptr = expert_hidden + slot_idx * static_cast<uint64_t>(hidden_dim);
        float acc = 0.0f;
        uint32_t b0 = 0u;
        for (; b0 + 32u <= n_blocks16; b0 += 32u) {
            const uint32_t b = b0 + lane;
            const float sc = siphon_dsl::e4m3_to_f32(s_ptr[b]);
            const uint2 q8 = *reinterpret_cast<const uint2*>(q_ptr + (b << 3u));
            const uint32_t* h_bf16x2 = reinterpret_cast<const uint32_t*>(h_ptr + (b << 4u));
            acc = fmaf(siphon_dsl::dot16_e2m1_bf16(h_bf16x2, q8.x, q8.y), sc, acc);
        }
        if (b0 + lane < n_blocks16) {
            const uint32_t b = b0 + lane;
            const float sc = siphon_dsl::e4m3_to_f32(s_ptr[b]);
            const uint2 q8 = *reinterpret_cast<const uint2*>(q_ptr + (b << 3u));
            const uint32_t* h_bf16x2 = reinterpret_cast<const uint32_t*>(h_ptr + (b << 4u));
            acc = fmaf(siphon_dsl::dot16_e2m1_bf16(h_bf16x2, q8.x, q8.y), sc, acc);
        }
        total = fmaf(acc, weight, total);
    }"
        }
        MoeWeightEnc::Nvfp4Pe => {
            r"    const uint32_t n_blocks16 = hidden_dim >> 4u;
    const uint32_t row_q_bytes = hidden_dim >> 1u;
    float total = 0.0f;
    for (uint32_t slot = 0u; slot < topk; ++slot) {
        const uint64_t slot_idx = static_cast<uint64_t>(row) * static_cast<uint64_t>(topk) + slot;
        const uint32_t expert_id = topk_ids[slot_idx];
        const float weight = topk_weights[slot_idx] * w_gs2[expert_id];
        const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(latent_dim) + out_d;
        const uint8_t* q_ptr = w2_q + expert_row * static_cast<uint64_t>(row_q_bytes);
        const uint8_t* s_ptr = w2_s + expert_row * static_cast<uint64_t>(n_blocks16);
        const __nv_bfloat16* h_ptr = expert_hidden + slot_idx * static_cast<uint64_t>(hidden_dim);
        float acc = 0.0f;
        uint32_t b0 = 0u;
        for (; b0 + 32u <= n_blocks16; b0 += 32u) {
            const uint32_t b = b0 + lane;
            const float sc = siphon_dsl::e4m3_to_f32(s_ptr[b]);
            const uint2 q8 = *reinterpret_cast<const uint2*>(q_ptr + (b << 3u));
            const uint32_t* h_bf16x2 = reinterpret_cast<const uint32_t*>(h_ptr + (b << 4u));
            acc = fmaf(siphon_dsl::dot16_e2m1_bf16(h_bf16x2, q8.x, q8.y), sc, acc);
        }
        if (b0 + lane < n_blocks16) {
            const uint32_t b = b0 + lane;
            const float sc = siphon_dsl::e4m3_to_f32(s_ptr[b]);
            const uint2 q8 = *reinterpret_cast<const uint2*>(q_ptr + (b << 3u));
            const uint32_t* h_bf16x2 = reinterpret_cast<const uint32_t*>(h_ptr + (b << 4u));
            acc = fmaf(siphon_dsl::dot16_e2m1_bf16(h_bf16x2, q8.x, q8.y), sc, acc);
        }
        total = fmaf(acc, weight, total);
    }"
        }
        MoeWeightEnc::AbsVq256 => {
            r"    const uint32_t row_codes = hidden_dim >> 3u;
    const uint32_t row_scales = hidden_dim >> group_shift;
    float total = 0.0f;
    for (uint32_t slot = 0u; slot < topk; ++slot) {
        const uint64_t slot_idx = static_cast<uint64_t>(row) * static_cast<uint64_t>(topk) + slot;
        const uint32_t expert_id = topk_ids[slot_idx];
        const float weight = topk_weights[slot_idx];
        const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(latent_dim) + out_d;
        const uint16_t* q_ptr = w2_q + expert_row * static_cast<uint64_t>(row_codes);
        const __half* s_ptr = w2_s + expert_row * static_cast<uint64_t>(row_scales);
        const __nv_bfloat16* h_ptr = expert_hidden + slot_idx * static_cast<uint64_t>(hidden_dim);
        float acc = 0.0f;
        for (uint32_t c0 = 0u; c0 < hidden_dim; c0 += 256u) {
            const uint4 hv = *reinterpret_cast<const uint4*>(h_ptr + c0 + lane * 8u);
            float x[8];
            x[0] = siphon_dsl::bf16_lo(hv.x); x[1] = siphon_dsl::bf16_hi(hv.x);
            x[2] = siphon_dsl::bf16_lo(hv.y); x[3] = siphon_dsl::bf16_hi(hv.y);
            x[4] = siphon_dsl::bf16_lo(hv.z); x[5] = siphon_dsl::bf16_hi(hv.z);
            x[6] = siphon_dsl::bf16_lo(hv.w); x[7] = siphon_dsl::bf16_hi(hv.w);
            siphon_moe_cuda::fwht256_warp(x, lane);
            const uint16_t code = q_ptr[(c0 >> 3u) + lane];
            const uint32_t idx = code & 0xffu;
            const uint32_t sgn = code >> 8u;
            const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;
            const float sc64 = __half2float(s_ptr[s_idx]) * 0.015625f;
            acc += siphon_moe_cuda::absvq_dot8(cb_u8, idx, sgn, sc64, x);
        }
        total = fmaf(acc, weight, total);
    }"
        }
        MoeWeightEnc::AbsVq4096 => {
            r"    const uint32_t n_chunks = hidden_dim >> 8u;
    const uint32_t row_bytes = n_chunks * 80u;
    const uint32_t row_scales = hidden_dim >> group_shift;
    const uint32_t pair_off = (lane >> 1u) * 3u;
    const bool odd_lane = (lane & 1u) != 0u;
    float total = 0.0f;
    for (uint32_t slot = 0u; slot < topk; ++slot) {
        const uint64_t slot_idx = static_cast<uint64_t>(row) * static_cast<uint64_t>(topk) + slot;
        const uint32_t expert_id = topk_ids[slot_idx];
        const float weight = topk_weights[slot_idx];
        const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(latent_dim) + out_d;
        const uint8_t* q_ptr = w2_q + expert_row * static_cast<uint64_t>(row_bytes);
        const __half* s_ptr = w2_s + expert_row * static_cast<uint64_t>(row_scales);
        const __nv_bfloat16* h_ptr = expert_hidden + slot_idx * static_cast<uint64_t>(hidden_dim);
        float acc = 0.0f;
        for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
            const uint32_t c0 = ch << 8u;
            const uint4 hv = *reinterpret_cast<const uint4*>(h_ptr + c0 + lane * 8u);
            float x[8];
            x[0] = siphon_dsl::bf16_lo(hv.x); x[1] = siphon_dsl::bf16_hi(hv.x);
            x[2] = siphon_dsl::bf16_lo(hv.y); x[3] = siphon_dsl::bf16_hi(hv.y);
            x[4] = siphon_dsl::bf16_lo(hv.z); x[5] = siphon_dsl::bf16_hi(hv.z);
            x[6] = siphon_dsl::bf16_lo(hv.w); x[7] = siphon_dsl::bf16_hi(hv.w);
            siphon_moe_cuda::fwht256_warp(x, lane);
            const uint8_t* ch_q = q_ptr + static_cast<uint64_t>(ch) * 80ull;
            const uint32_t idx = odd_lane
                ? ((static_cast<uint32_t>(ch_q[pair_off + 1u]) >> 4u) | (static_cast<uint32_t>(ch_q[pair_off + 2u]) << 4u))
                : (static_cast<uint32_t>(ch_q[pair_off]) | ((static_cast<uint32_t>(ch_q[pair_off + 1u]) & 0x0fu) << 8u));
            const uint32_t sgn = ch_q[48u + lane];
            const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;
            const float sc64 = __half2float(s_ptr[s_idx]) * 0.015625f;
            acc += siphon_moe_cuda::absvq_dot8(cb_u8, idx, sgn, sc64, x);
        }
        total = fmaf(acc, weight, total);
    }"
        }
        MoeWeightEnc::AbsVq4d256 => {
            r"    const uint32_t n_chunks = hidden_dim >> 8u;
    const uint32_t row_bytes = n_chunks * 96u;
    const uint32_t row_scales = hidden_dim >> group_shift;
    float total = 0.0f;
    for (uint32_t slot = 0u; slot < topk; ++slot) {
        const uint64_t slot_idx = static_cast<uint64_t>(row) * static_cast<uint64_t>(topk) + slot;
        const uint32_t expert_id = topk_ids[slot_idx];
        const float weight = topk_weights[slot_idx];
        const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(latent_dim) + out_d;
        const uint8_t* q_ptr = w2_q + expert_row * static_cast<uint64_t>(row_bytes);
        const __half* s_ptr = w2_s + expert_row * static_cast<uint64_t>(row_scales);
        const __nv_bfloat16* h_ptr = expert_hidden + slot_idx * static_cast<uint64_t>(hidden_dim);
        float acc = 0.0f;
        for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
            const uint32_t c0 = ch << 8u;
            const uint4 hv = *reinterpret_cast<const uint4*>(h_ptr + c0 + lane * 8u);
            float x[8];
            x[0] = siphon_dsl::bf16_lo(hv.x); x[1] = siphon_dsl::bf16_hi(hv.x);
            x[2] = siphon_dsl::bf16_lo(hv.y); x[3] = siphon_dsl::bf16_hi(hv.y);
            x[4] = siphon_dsl::bf16_lo(hv.z); x[5] = siphon_dsl::bf16_hi(hv.z);
            x[6] = siphon_dsl::bf16_lo(hv.w); x[7] = siphon_dsl::bf16_hi(hv.w);
            siphon_moe_cuda::fwht256_warp(x, lane);
            const uint8_t* ch_q = q_ptr + static_cast<uint64_t>(ch) * 96ull;
            const uint32_t idxs = *reinterpret_cast<const uint16_t*>(ch_q + lane * 2u);
            const uint32_t idx0 = idxs & 0xffu;
            const uint32_t idx1 = idxs >> 8u;
            const uint32_t sgn = ch_q[64u + lane];
            const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;
            const float sc64 = __half2float(s_ptr[s_idx]) * 0.015625f;
            acc += siphon_moe_cuda::absvq_dot4x2(cb_u8, idx0, idx1, sgn, sc64, x);
        }
        total = fmaf(acc, weight, total);
    }"
        }
        MoeWeightEnc::AbsVq8d16 => {
            r"    const uint32_t n_chunks = hidden_dim >> 8u;
    const uint32_t row_bytes = n_chunks * 48u;
    const uint32_t row_scales = hidden_dim >> group_shift;
    float total = 0.0f;
    for (uint32_t slot = 0u; slot < topk; ++slot) {
        const uint64_t slot_idx = static_cast<uint64_t>(row) * static_cast<uint64_t>(topk) + slot;
        const uint32_t expert_id = topk_ids[slot_idx];
        const float weight = topk_weights[slot_idx];
        const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(latent_dim) + out_d;
        const uint8_t* q_ptr = w2_q + expert_row * static_cast<uint64_t>(row_bytes);
        const __half* s_ptr = w2_s + expert_row * static_cast<uint64_t>(row_scales);
        const __nv_bfloat16* h_ptr = expert_hidden + slot_idx * static_cast<uint64_t>(hidden_dim);
        float acc = 0.0f;
        for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
            const uint32_t c0 = ch << 8u;
            const uint4 hv = *reinterpret_cast<const uint4*>(h_ptr + c0 + lane * 8u);
            float x[8];
            x[0] = siphon_dsl::bf16_lo(hv.x); x[1] = siphon_dsl::bf16_hi(hv.x);
            x[2] = siphon_dsl::bf16_lo(hv.y); x[3] = siphon_dsl::bf16_hi(hv.y);
            x[4] = siphon_dsl::bf16_lo(hv.z); x[5] = siphon_dsl::bf16_hi(hv.z);
            x[6] = siphon_dsl::bf16_lo(hv.w); x[7] = siphon_dsl::bf16_hi(hv.w);
            siphon_moe_cuda::fwht256_warp(x, lane);
            const uint8_t* ch_q = q_ptr + static_cast<uint64_t>(ch) * 48ull;
            const uint8_t nib_b = ch_q[lane >> 1u];
            const uint32_t idx = ((lane & 1u) != 0u) ? (nib_b >> 4u) : (nib_b & 0x0fu);
            const uint32_t sgn = ch_q[16u + lane];
            const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;
            const float sc64 = __half2float(s_ptr[s_idx]) * 0.015625f;
            acc += siphon_moe_cuda::absvq_dot8(cb_u8, idx, sgn, sc64, x);
        }
        total = fmaf(acc, weight, total);
    }"
        }
        MoeWeightEnc::Bf16
        | MoeWeightEnc::Fp8E4m3
        | MoeWeightEnc::Fp8B128
        | MoeWeightEnc::Mxfp8
        | MoeWeightEnc::Int8 => {
            r"    float total = 0.0f;
    for (uint32_t slot = 0u; slot < topk; ++slot) {
        const uint64_t slot_idx = static_cast<uint64_t>(row) * static_cast<uint64_t>(topk) + slot;
        const uint32_t expert_id = topk_ids[slot_idx];
        const float weight = topk_weights[slot_idx];
        const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(latent_dim) + out_d;
        const __nv_bfloat16* w_ptr = w2 + expert_row * static_cast<uint64_t>(hidden_dim);
        const __nv_bfloat16* h_ptr = expert_hidden + slot_idx * static_cast<uint64_t>(hidden_dim);
        float acc = 0.0f;
        for (uint32_t c = lane; c < hidden_dim; c += 32u) {
            acc = fmaf(__bfloat162float(w_ptr[c]), __bfloat162float(h_ptr[c]), acc);
        }
        total = fmaf(acc, weight, total);
    }"
        }
    };

    let _ = writeln!(
        out,
        "\n// Composable MoE IR (routed expert W2 + weighted combine, weight = {})\n\
         extern \"C\" __global__ {attrs} void {sym}(\n\
             {sig}\n\
         ) {{\n\
             const uint32_t warp_id = threadIdx.x >> 5u;\n\
             const uint32_t lane = threadIdx.x & 31u;\n\
             const uint32_t out_d = blockIdx.x * 4u + warp_id;\n\
             const uint32_t row = blockIdx.y;\n\
             if (out_d >= latent_dim || row >= num_tokens) return;\n\
         {body}\n\
             total = siphon_dsl::warp_sum_f32(total);\n\
             if (lane == 0u) {{\n\
                 latent_out[static_cast<uint64_t>(row) * static_cast<uint64_t>(latent_dim) + out_d] = __float2bfloat16_rn(total);\n\
             }}\n\
         }}",
        spec.weight_enc.keyword()
    );
    [
        u32::try_from(spec.hidden_dim.div_ceil(4))
            .unwrap_or(1)
            .max(1),
        1,
        1,
    ]
}

fn emit_expert_group_cuda(out: &mut String, sym: &str, sig: &str, attrs: &str) -> [u32; 3] {
    let _ = writeln!(
        out,
        "\n// Composable MoE IR (block-1024 expert histogram, prefix scan, tile generation, and permute)\n\
         extern \"C\" __global__ {attrs} void {sym}(\n\
             {sig}\n\
         ) {{\n\
             constexpr int kMaxExperts = 1024;\n\
             constexpr int kGroupThreads = 1024;\n\
             constexpr int kTileT = 16;\n\
             int4* tiles4 = reinterpret_cast<int4*>(tiles);\n\
             __shared__ int counts[kMaxExperts];\n\
             __shared__ int write_off[kMaxExperts];\n\
             __shared__ int warp_sums[32];\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             const int lane = tid & 31;\n\
             const int warp = tid >> 5;\n\
             auto block_scan_1024 = [&](int val) -> int {{\n\
                 #pragma unroll\n\
                 for (int off = 1; off < 32; off <<= 1) {{\n\
                     const int n = __shfl_up_sync(0xffffffffu, val, off);\n\
                     if (lane >= off) val += n;\n\
                 }}\n\
                 if (lane == 31) warp_sums[warp] = val;\n\
                 __syncthreads();\n\
                 if (warp == 0) {{\n\
                     int ws = warp_sums[lane];\n\
                     #pragma unroll\n\
                     for (int off = 1; off < 32; off <<= 1) {{\n\
                         const int n = __shfl_up_sync(0xffffffffu, ws, off);\n\
                         if (lane >= off) ws += n;\n\
                     }}\n\
                     warp_sums[lane] = ws;\n\
                 }}\n\
                 __syncthreads();\n\
                 const int add = (warp > 0) ? warp_sums[warp - 1] : 0;\n\
                 return val + add;\n\
             }};\n\
             counts[tid] = 0;\n\
             __syncthreads();\n\
             for (int p = tid; p < pairs; p += kGroupThreads) {{\n\
                 const int e = topk_ids[p];\n\
                 if (e >= 0 && e < num_experts) atomicAdd(&counts[e], 1);\n\
             }}\n\
             __syncthreads();\n\
             const int cnt = tid < num_experts ? counts[tid] : 0;\n\
             const int tile_cnt = (cnt + kTileT - 1) / kTileT;\n\
             const int end_pos = block_scan_1024(cnt);\n\
             const int start_pos = end_pos - cnt;\n\
             if (tid < num_experts) write_off[tid] = start_pos;\n\
             const int end_tile = block_scan_1024(tile_cnt);\n\
             const int start_tile = end_tile - tile_cnt;\n\
             if (tid == num_experts - 1) {{ group_counts[0] = end_tile; group_counts[1] = end_pos; }}\n\
             if (tid < num_experts) {{\n\
                 for (int ti = 0; ti < tile_cnt; ++ti) {{\n\
                     tiles4[start_tile + ti] = make_int4(tid, start_pos + ti * kTileT, min(kTileT, cnt - ti * kTileT), 0);\n\
                 }}\n\
             }}\n\
             __syncthreads();\n\
             for (int p = tid; p < pairs; p += kGroupThreads) {{\n\
                 const int e = topk_ids[p];\n\
                 if (e >= 0 && e < num_experts) {{\n\
                     const int dst = atomicAdd(&write_off[e], 1);\n\
                     perm[dst] = p;\n\
                 }}\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits Qwen 4 routed expert Gate+Up+SwiGLU CUDA kernels across BF16, per-row FP8, block-128 FP8, and NVFP4."
)]
fn emit_qwen4_expert_gate_up_cuda(
    out: &mut String,
    sym: &str,
    spec: &MoeSpec,
    params: &[TileParam],
    sig: &str,
    attrs: &str,
) -> [u32; 3] {
    let has_rows = params
        .iter()
        .any(|p| matches!(p, TileParam::Scalar { name, .. } if name == "rows"));
    let row_setup = if has_rows {
        "    const int pair = static_cast<int>(blockIdx.x);\n\
             const int r = pair / top_k;\n\
             if (r >= rows) return;\n\
             const __nv_bfloat16* x_row = x + static_cast<uint64_t>(r) * hidden;\n\
             const int e = topk_ids[pair];\n\
             __nv_bfloat16* mid_row = mid + static_cast<uint64_t>(pair) * inter;\n"
    } else {
        "    const int slot = static_cast<int>(blockIdx.x);\n\
             const __nv_bfloat16* x_row = x;\n\
             const int e = topk_ids[slot];\n\
             __nv_bfloat16* mid_row = mid + static_cast<uint64_t>(slot) * inter;\n"
    };
    let inner = match spec.weight_enc {
        MoeWeightEnc::Bf16 => {
            "    __shared__ __align__(16) uint32_t sx[1024];\n\
                 const int k_vec8 = hidden >> 3;\n\
                 const uint4* x_v4 = reinterpret_cast<const uint4*>(x_row);\n\
                 uint4* sx_v4 = reinterpret_cast<uint4*>(sx);\n\
                 for (int i = threadIdx.x; i < k_vec8; i += blockDim.x) sx_v4[i] = x_v4[i];\n\
                 __syncthreads();\n\
                 if (n >= inter) return;\n\
                 const uint64_t e_row_base = static_cast<uint64_t>(e) * (2 * inter);\n\
                 const uint4* gw = reinterpret_cast<const uint4*>(gate_up_w + (e_row_base + n) * hidden);\n\
                 const uint4* uw = reinterpret_cast<const uint4*>(gate_up_w + (e_row_base + inter + n) * hidden);\n\
                 float g_acc = 0.0f, u_acc = 0.0f;\n\
                 for (int i = lane; i < k_vec8; i += 32) {\n\
                     const uint4 xq = sx_v4[i];\n\
                     g_acc = siphon_moe_cuda::dot8_bf16_u4(xq, gw[i], g_acc);\n\
                     u_acc = siphon_moe_cuda::dot8_bf16_u4(xq, uw[i], u_acc);\n\
                 }\n\
                 g_acc = siphon_dsl::warp_sum_f32(g_acc);\n\
                 u_acc = siphon_dsl::warp_sum_f32(u_acc);"
        }
        MoeWeightEnc::Fp8E4m3 => {
            "    __shared__ __align__(16) uint32_t sx[1024];\n\
                 const int k_vec8 = hidden >> 3;\n\
                 const uint4* x_v4 = reinterpret_cast<const uint4*>(x_row);\n\
                 uint4* sx_v4 = reinterpret_cast<uint4*>(sx);\n\
                 for (int i = threadIdx.x; i < k_vec8; i += blockDim.x) sx_v4[i] = x_v4[i];\n\
                 __syncthreads();\n\
                 if (n >= inter) return;\n\
                 const uint64_t row_idx = static_cast<uint64_t>(e) * inter + n;\n\
                 const uint4* gw = reinterpret_cast<const uint4*>(gate_q + row_idx * hidden);\n\
                 const uint4* uw = reinterpret_cast<const uint4*>(up_q + row_idx * hidden);\n\
                 const int vec16 = hidden >> 4;\n\
                 float g_acc = 0.0f, u_acc = 0.0f;\n\
                 for (int v = lane; v < vec16; v += 32) {\n\
                     const uint32_t* xp = &sx[v * 8];\n\
                     g_acc += siphon_moe_cuda::dot16_e4m3_bf16(xp, gw[v]);\n\
                     u_acc += siphon_moe_cuda::dot16_e4m3_bf16(xp, uw[v]);\n\
                 }\n\
                 g_acc = siphon_dsl::warp_sum_f32(g_acc) * gate_s[row_idx];\n\
                 u_acc = siphon_dsl::warp_sum_f32(u_acc) * up_s[row_idx];"
        }
        MoeWeightEnc::Fp8B128 => {
            "    __shared__ __align__(16) uint32_t sx[1024];\n\
                 const int k_vec8 = hidden >> 3;\n\
                 const uint4* x_v4 = reinterpret_cast<const uint4*>(x_row);\n\
                 uint4* sx_v4 = reinterpret_cast<uint4*>(sx);\n\
                 for (int i = threadIdx.x; i < k_vec8; i += blockDim.x) sx_v4[i] = x_v4[i];\n\
                 __syncthreads();\n\
                 if (n >= inter) return;\n\
                 const uint64_t row_idx = static_cast<uint64_t>(e) * inter + n;\n\
                 const uint4* gw = reinterpret_cast<const uint4*>(gate_w + row_idx * hidden);\n\
                 const uint4* uw = reinterpret_cast<const uint4*>(up_w + row_idx * hidden);\n\
                 const int n_blocks = (inter + 127) >> 7;\n\
                 const int k_blocks = (hidden + 127) >> 7;\n\
                 const uint64_t s_row_base = (static_cast<uint64_t>(e) * n_blocks + (n >> 7)) * k_blocks;\n\
                 const int vec16 = hidden >> 4;\n\
                 float g_acc = 0.0f, u_acc = 0.0f;\n\
                 if (vec16 == 128) {\n\
                     uint4 gw_r[4], uw_r[4];\n\
                     float gs_r[4], us_r[4];\n\
                     #pragma unroll\n\
                     for (int i = 0; i < 4; ++i) {\n\
                         const int v = lane + i * 32;\n\
                         const int k_blk = v >> 3;\n\
                         gw_r[i] = siphon_moe_cuda::load_weight_u4(gw + v);\n\
                         uw_r[i] = siphon_moe_cuda::load_weight_u4(uw + v);\n\
                         gs_r[i] = __ldg(gate_s + s_row_base + k_blk);\n\
                         us_r[i] = __ldg(up_s + s_row_base + k_blk);\n\
                     }\n\
                     #pragma unroll\n\
                     for (int i = 0; i < 4; ++i) {\n\
                         const uint32_t* xp = &sx[(lane + i * 32) * 8];\n\
                         g_acc = fmaf(siphon_moe_cuda::dot16_e4m3_bf16(xp, gw_r[i]), gs_r[i], g_acc);\n\
                         u_acc = fmaf(siphon_moe_cuda::dot16_e4m3_bf16(xp, uw_r[i]), us_r[i], u_acc);\n\
                     }\n\
                 } else {\n\
                     for (int v = lane; v < vec16; v += 32) {\n\
                         const uint32_t* xp = &sx[v * 8];\n\
                         const int k_blk = v >> 3;\n\
                         g_acc = fmaf(siphon_moe_cuda::dot16_e4m3_bf16(xp, siphon_moe_cuda::load_weight_u4(gw + v)), __ldg(gate_s + s_row_base + k_blk), g_acc);\n\
                         u_acc = fmaf(siphon_moe_cuda::dot16_e4m3_bf16(xp, siphon_moe_cuda::load_weight_u4(uw + v)), __ldg(up_s + s_row_base + k_blk), u_acc);\n\
                     }\n\
                 }\n\
                 g_acc = siphon_dsl::warp_sum_f32(g_acc);\n\
                 u_acc = siphon_dsl::warp_sum_f32(u_acc);"
        }
        MoeWeightEnc::Nvfp4 => {
            "    const int groups = hidden >> 4;\n\
                 const uint64_t w_row_bytes = static_cast<uint64_t>(hidden >> 1);\n\
                 const uint64_t s_row_bytes = static_cast<uint64_t>(hidden >> 4);\n\
                 uint4 gw0, gw1, uw0, uw1;\n\
                 uint16_t gsc0 = 0, gsc1 = 0, usc0 = 0, usc1 = 0;\n\
                 float g_s2 = 0.0f, u_s2 = 0.0f;\n\
                 if (groups == 128) {\n\
                     const uint64_t pol = siphon_dsl::evict_first_policy();\n\
                     const uint64_t row_idx = static_cast<uint64_t>(e) * inter + min(n, inter - 1);\n\
                     const uint4* gw4 = reinterpret_cast<const uint4*>(gate_w + row_idx * w_row_bytes);\n\
                     const uint4* uw4 = reinterpret_cast<const uint4*>(up_w + row_idx * w_row_bytes);\n\
                     const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(gate_s + row_idx * s_row_bytes);\n\
                     const uint16_t* us2 = reinterpret_cast<const uint16_t*>(up_s + row_idx * s_row_bytes);\n\
                     gw0 = siphon_moe_cuda::load_weight_u4_evict(gw4 + lane, pol);\n\
                     gw1 = siphon_moe_cuda::load_weight_u4_evict(gw4 + lane + 32, pol);\n\
                     uw0 = siphon_moe_cuda::load_weight_u4_evict(uw4 + lane, pol);\n\
                     uw1 = siphon_moe_cuda::load_weight_u4_evict(uw4 + lane + 32, pol);\n\
                     gsc0 = __ldg(gs2 + lane); gsc1 = __ldg(gs2 + lane + 32);\n\
                     usc0 = __ldg(us2 + lane); usc1 = __ldg(us2 + lane + 32);\n\
                     g_s2 = __ldg(gate_s2 + e); u_s2 = __ldg(up_s2 + e);\n\
                 }\n\
                 __shared__ __align__(16) uint32_t sx[1024];\n\
                 const int k_vec8 = hidden >> 3;\n\
                 const uint4* x_v4 = reinterpret_cast<const uint4*>(x_row);\n\
                 uint4* sx_v4 = reinterpret_cast<uint4*>(sx);\n\
                 for (int i = threadIdx.x; i < k_vec8; i += blockDim.x) sx_v4[i] = x_v4[i];\n\
                 __syncthreads();\n\
                 if (n >= inter) return;\n\
                 float g_acc = 0.0f, u_acc = 0.0f;\n\
                 if (groups == 128) {\n\
                     const int g0 = lane * 2, g1 = (lane + 32) * 2;\n\
                     g_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&sx[g0 * 8], gw0.x, gw0.y), siphon_dsl::e4m3_to_f32(gsc0 & 0xffu), g_acc);\n\
                     g_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&sx[(g0 + 1) * 8], gw0.z, gw0.w), siphon_dsl::e4m3_to_f32(gsc0 >> 8), g_acc);\n\
                     g_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&sx[g1 * 8], gw1.x, gw1.y), siphon_dsl::e4m3_to_f32(gsc1 & 0xffu), g_acc);\n\
                     g_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&sx[(g1 + 1) * 8], gw1.z, gw1.w), siphon_dsl::e4m3_to_f32(gsc1 >> 8), g_acc);\n\
                     u_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&sx[g0 * 8], uw0.x, uw0.y), siphon_dsl::e4m3_to_f32(usc0 & 0xffu), u_acc);\n\
                     u_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&sx[(g0 + 1) * 8], uw0.z, uw0.w), siphon_dsl::e4m3_to_f32(usc0 >> 8), u_acc);\n\
                     u_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&sx[g1 * 8], uw1.x, uw1.y), siphon_dsl::e4m3_to_f32(usc1 & 0xffu), u_acc);\n\
                     u_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&sx[(g1 + 1) * 8], uw1.z, uw1.w), siphon_dsl::e4m3_to_f32(usc1 >> 8), u_acc);\n\
                     g_acc = siphon_dsl::warp_sum_f32(g_acc) * g_s2;\n\
                     u_acc = siphon_dsl::warp_sum_f32(u_acc) * u_s2;\n\
                 } else {\n\
                     const uint64_t row_idx = static_cast<uint64_t>(e) * inter + n;\n\
                     const uint2* gw = reinterpret_cast<const uint2*>(gate_w + row_idx * w_row_bytes);\n\
                     const uint8_t* gs = gate_s + row_idx * s_row_bytes;\n\
                     const uint2* uw = reinterpret_cast<const uint2*>(up_w + row_idx * w_row_bytes);\n\
                     const uint8_t* us = up_s + row_idx * s_row_bytes;\n\
                     for (int grp = lane; grp < groups; grp += 32) {\n\
                         const uint32_t* xp = &sx[grp * 8];\n\
                         const uint2 gv = siphon_moe_cuda::load_weight_u2(gw + grp);\n\
                         const uint2 uv = siphon_moe_cuda::load_weight_u2(uw + grp);\n\
                         g_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(xp, gv.x, gv.y), siphon_dsl::e4m3_to_f32(__ldg(gs + grp)), g_acc);\n\
                         u_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(xp, uv.x, uv.y), siphon_dsl::e4m3_to_f32(__ldg(us + grp)), u_acc);\n\
                     }\n\
                     g_acc = siphon_dsl::warp_sum_f32(g_acc) * gate_s2[e];\n\
                     u_acc = siphon_dsl::warp_sum_f32(u_acc) * up_s2[e];\n\
                 }"
        }
        _ => unreachable!("unsupported Qwen 4 gate_up encoding"),
    };
    let _ = writeln!(
        out,
        "\n// Composable MoE IR (Qwen 4 routed expert Gate+Up+SwiGLU, weight = {})\n\
         extern \"C\" __global__ {attrs} void {sym}(\n\
             {sig}\n\
         ) {{\n\
         {row_setup}\
             const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
             const int lane = static_cast<int>(threadIdx.x) & 31;\n\
             const int n = static_cast<int>(blockIdx.y) * (static_cast<int>(blockDim.x) >> 5) + warp;\n\
         {inner}\n\
             if (lane == 0) {{\n\
                 const float g_bf = siphon_dsl::bf16_to_f32(siphon_dsl::f32_to_bf16(g_acc));\n\
                 const float u_bf = siphon_dsl::bf16_to_f32(siphon_dsl::f32_to_bf16(u_acc));\n\
                 mid_row[n] = siphon_dsl::f32_to_bf16(siphon_dsl::siluf(g_bf) * u_bf);\n\
             }}\n\
         }}",
        spec.weight_enc.keyword()
    );
    [1, 1, 1]
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits Qwen 4 routed expert Down+Combine+Shared CUDA kernels across BF16, per-row FP8, block-128 FP8, and NVFP4."
)]
fn emit_qwen4_expert_down_combine_cuda(
    out: &mut String,
    sym: &str,
    spec: &MoeSpec,
    params: &[TileParam],
    sig: &str,
    attrs: &str,
) -> [u32; 3] {
    let has_rows = params
        .iter()
        .any(|p| matches!(p, TileParam::Scalar { name, .. } if name == "rows"));
    let row_setup = if has_rows {
        "    const int r = static_cast<int>(blockIdx.x);\n\
             if (r >= rows) return;\n\
             const int d = static_cast<int>(blockIdx.y) * 4 + (static_cast<int>(threadIdx.x) >> 5);\n\
             const __nv_bfloat16* mid_row = mid + static_cast<uint64_t>(r) * top_k * inter;\n\
             const int32_t* ids_row = topk_ids + r * top_k;\n\
             const float* w_row = topk_weights + r * top_k;\n\
             const __nv_bfloat16* shared_out_row = shared_out + static_cast<uint64_t>(r) * hidden;\n\
             const __nv_bfloat16 shared_gate_val = shared_gate[r];\n\
             __nv_bfloat16* out_row = out + static_cast<uint64_t>(r) * hidden;\n"
    } else {
        "    const int d = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);\n\
             const __nv_bfloat16* mid_row = mid;\n\
             const int32_t* ids_row = topk_ids;\n\
             const float* w_row = topk_weights;\n\
             const __nv_bfloat16* shared_out_row = shared_out;\n\
             const __nv_bfloat16 shared_gate_val = shared_gate[0];\n\
             __nv_bfloat16* out_row = out;\n"
    };
    let inner = match spec.weight_enc {
        MoeWeightEnc::Bf16 => {
            "    const int inter_vec8 = inter >> 3;\n\
                 float total = 0.0f;\n\
                 for (int slot = 0; slot < top_k; ++slot) {\n\
                     const int e = ids_row[slot];\n\
                     const uint64_t row_idx = static_cast<uint64_t>(e) * hidden + d;\n\
                     const uint4* dw = reinterpret_cast<const uint4*>(down_w + row_idx * inter);\n\
                     const uint4* mp = reinterpret_cast<const uint4*>(&smid[slot * (inter >> 1)]);\n\
                     float acc = 0.0f;\n\
                     for (int i = lane; i < inter_vec8; i += 32) acc = siphon_moe_cuda::dot8_bf16_u4(mp[i], dw[i], acc);\n\
                     acc = siphon_dsl::warp_sum_f32(acc);\n\
                     const float exp_bf = siphon_dsl::bf16_to_f32(siphon_dsl::f32_to_bf16(acc));\n\
                     total = fmaf(exp_bf, w_row[slot], total);\n\
                 }"
        }
        MoeWeightEnc::Fp8E4m3 => {
            "    const int vec16 = inter >> 4;\n\
                 float total = 0.0f;\n\
                 for (int slot = 0; slot < top_k; ++slot) {\n\
                     const int e = ids_row[slot];\n\
                     const uint64_t row_idx = static_cast<uint64_t>(e) * hidden + d;\n\
                     const uint4* dw = reinterpret_cast<const uint4*>(down_q + row_idx * inter);\n\
                     const uint32_t* mp = &smid[slot * (inter >> 1)];\n\
                     float acc = 0.0f;\n\
                     for (int v = lane; v < vec16; v += 32) acc += siphon_moe_cuda::dot16_e4m3_bf16(&mp[v * 8], dw[v]);\n\
                     acc = siphon_dsl::warp_sum_f32(acc) * down_s[row_idx];\n\
                     const float exp_bf = siphon_dsl::bf16_to_f32(siphon_dsl::f32_to_bf16(acc));\n\
                     total = fmaf(exp_bf, w_row[slot], total);\n\
                 }"
        }
        MoeWeightEnc::Fp8B128 => {
            "    const int n_blocks = (hidden + 127) >> 7;\n\
                 const int k_blocks = (inter + 127) >> 7;\n\
                 const int vec16 = inter >> 4;\n\
                 float total = 0.0f;\n\
                 if (top_k == 8 && vec16 == 32) {\n\
                     const int d_blk = d >> 7, k_blk = lane >> 3;\n\
                     #pragma unroll\n\
                     for (int b = 0; b < 8; b += 4) {\n\
                         uint4 dw_r[4]; float ds_r[4]; float tw_r[4];\n\
                         #pragma unroll\n\
                         for (int j = 0; j < 4; ++j) {\n\
                             const int slot = b + j, e = ids_row[slot];\n\
                             const uint64_t row_idx = static_cast<uint64_t>(e) * hidden + d;\n\
                             dw_r[j] = siphon_moe_cuda::load_weight_u4(reinterpret_cast<const uint4*>(down_w + row_idx * inter) + lane);\n\
                             const uint64_t s_row_base = (static_cast<uint64_t>(e) * n_blocks + d_blk) * k_blocks;\n\
                             ds_r[j] = __ldg(down_s + s_row_base + k_blk);\n\
                             tw_r[j] = w_row[slot];\n\
                         }\n\
                         #pragma unroll\n\
                         for (int j = 0; j < 4; ++j) {\n\
                             const uint32_t* mp = &smid[(b + j) * (inter >> 1) + lane * 8];\n\
                             const float acc = siphon_dsl::warp_sum_f32(siphon_moe_cuda::dot16_e4m3_bf16(mp, dw_r[j]) * ds_r[j]);\n\
                             const float exp_bf = siphon_dsl::bf16_to_f32(siphon_dsl::f32_to_bf16(acc));\n\
                             total = fmaf(exp_bf, tw_r[j], total);\n\
                         }\n\
                     }\n\
                 } else {\n\
                     for (int slot = 0; slot < top_k; ++slot) {\n\
                         const int e = ids_row[slot];\n\
                         const uint64_t row_idx = static_cast<uint64_t>(e) * hidden + d;\n\
                         const uint4* dw = reinterpret_cast<const uint4*>(down_w + row_idx * inter);\n\
                         const uint64_t s_row_base = (static_cast<uint64_t>(e) * n_blocks + (d >> 7)) * k_blocks;\n\
                         const uint32_t* mp = &smid[slot * (inter >> 1)];\n\
                         float acc = 0.0f;\n\
                         for (int v = lane; v < vec16; v += 32) {\n\
                             acc = fmaf(siphon_moe_cuda::dot16_e4m3_bf16(&mp[v * 8], siphon_moe_cuda::load_weight_u4(dw + v)), __ldg(down_s + s_row_base + (v >> 3)), acc);\n\
                         }\n\
                         acc = siphon_dsl::warp_sum_f32(acc);\n\
                         const float exp_bf = siphon_dsl::bf16_to_f32(siphon_dsl::f32_to_bf16(acc));\n\
                         total = fmaf(exp_bf, w_row[slot], total);\n\
                     }\n\
                 }"
        }
        MoeWeightEnc::Nvfp4 => {
            "    const uint64_t w_row_bytes = static_cast<uint64_t>(inter >> 1);\n\
                 const uint64_t s_row_bytes = static_cast<uint64_t>(inter >> 4);\n\
                 const int groups = inter >> 4;\n\
                 float total = 0.0f;\n\
                 if (top_k == 8 && groups == 32) {\n\
                     const uint64_t pol = siphon_dsl::evict_first_policy();\n\
                     uint2 dw_r[8]; uint8_t ds_r[8]; float s2_r[8]; float tw_r[8];\n\
                     #pragma unroll\n\
                     for (int slot = 0; slot < 8; ++slot) {\n\
                         const int e = ids_row[slot];\n\
                         const uint64_t row_idx = static_cast<uint64_t>(e) * hidden + d;\n\
                         dw_r[slot] = siphon_moe_cuda::load_weight_u2_evict(reinterpret_cast<const uint2*>(down_w + row_idx * w_row_bytes) + lane, pol);\n\
                         ds_r[slot] = __ldg(down_s + row_idx * s_row_bytes + lane);\n\
                         s2_r[slot] = __ldg(down_s2 + e);\n\
                         tw_r[slot] = w_row[slot];\n\
                     }\n\
                     #pragma unroll\n\
                     for (int slot = 0; slot < 8; ++slot) {\n\
                         const uint32_t* mp = &smid[slot * (inter >> 1) + lane * 8];\n\
                         const float dot = siphon_dsl::dot16_e2m1_bf16(mp, dw_r[slot].x, dw_r[slot].y);\n\
                         const float acc = siphon_dsl::warp_sum_f32(dot * siphon_dsl::e4m3_to_f32(ds_r[slot])) * s2_r[slot];\n\
                         const float exp_bf = siphon_dsl::bf16_to_f32(siphon_dsl::f32_to_bf16(acc));\n\
                         total = fmaf(exp_bf, tw_r[slot], total);\n\
                     }\n\
                 } else {\n\
                     for (int slot = 0; slot < top_k; ++slot) {\n\
                         const int e = ids_row[slot];\n\
                         const uint64_t row_idx = static_cast<uint64_t>(e) * hidden + d;\n\
                         const uint2* dw = reinterpret_cast<const uint2*>(down_w + row_idx * w_row_bytes);\n\
                         const uint8_t* ds = down_s + row_idx * s_row_bytes;\n\
                         const uint32_t* mp = &smid[slot * (inter >> 1)];\n\
                         float acc = 0.0f;\n\
                         for (int grp = lane; grp < groups; grp += 32) {\n\
                             const uint2 dv = siphon_moe_cuda::load_weight_u2(dw + grp);\n\
                             acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&mp[grp * 8], dv.x, dv.y), siphon_dsl::e4m3_to_f32(__ldg(ds + grp)), acc);\n\
                         }\n\
                         acc = siphon_dsl::warp_sum_f32(acc) * down_s2[e];\n\
                         const float exp_bf = siphon_dsl::bf16_to_f32(siphon_dsl::f32_to_bf16(acc));\n\
                         total = fmaf(exp_bf, w_row[slot], total);\n\
                     }\n\
                 }"
        }
        _ => unreachable!("unsupported Qwen 4 down_combine encoding"),
    };
    let _ = writeln!(
        out,
        "\n// Composable MoE IR (Qwen 4 routed expert Down+Combine+Shared, weight = {})\n\
         extern \"C\" __global__ {attrs} void {sym}(\n\
             {sig}\n\
         ) {{\n\
         {row_setup}\
             const int lane = static_cast<int>(threadIdx.x) & 31;\n\
             __shared__ __align__(16) uint32_t smid[2048];\n\
             const int total_v4 = (top_k * inter) >> 3;\n\
             const uint4* mid_v4 = reinterpret_cast<const uint4*>(mid_row);\n\
             uint4* smid_v4 = reinterpret_cast<uint4*>(smid);\n\
             for (int i = threadIdx.x; i < total_v4; i += blockDim.x) smid_v4[i] = mid_v4[i];\n\
             __syncthreads();\n\
             if (d >= hidden) return;\n\
         {inner}\n\
             if (lane == 0) {{\n\
                 const float sg = siphon_dsl::sigmoidf_fast(siphon_dsl::bf16_to_f32(shared_gate_val));\n\
                 const float sh = siphon_dsl::bf16_to_f32(shared_out_row[d]);\n\
                 out_row[d] = siphon_dsl::f32_to_bf16(fmaf(sg, sh, total));\n\
             }}\n\
         }}",
        spec.weight_enc.keyword()
    );
    [1, 1, 1]
}

fn emit_expert_csr_group_cuda(out: &mut String, sym: &str, sig: &str, attrs: &str) -> [u32; 3] {
    let _ = writeln!(
        out,
        "\n// Composable MoE IR (single-CTA deterministic GPU unique-expert CSR grouping, <=512 experts)\n\
         extern \"C\" __global__ {attrs} void {sym}(\n\
             {sig}\n\
         ) {{\n\
             __shared__ uint32_t s_counts[512];\n\
             __shared__ uint32_t s_offsets[512];\n\
             __shared__ uint32_t s_num_unique;\n\
             const uint32_t tid = threadIdx.x;\n\
             const uint32_t n_exp = (num_experts <= 512u) ? num_experts : 512u;\n\
             s_counts[tid] = 0u;\n\
             s_counts[tid + 256u] = 0u;\n\
             __syncthreads();\n\
             for (uint32_t i = tid; i < total_slots; i += 256u) {{\n\
                 const uint32_t e = topk_ids[i];\n\
                 if (e < n_exp) atomicAdd(&s_counts[e], 1u);\n\
             }}\n\
             __syncthreads();\n\
             if (tid == 0u) {{\n\
                 uint32_t u = 0u;\n\
                 uint32_t off = 0u;\n\
                 for (uint32_t e = 0u; e < n_exp; ++e) {{\n\
                     const uint32_t c = s_counts[e];\n\
                     if (c > 0u) {{\n\
                         unique_expert_ids[u] = e;\n\
                         csr_offsets[u] = off;\n\
                         s_offsets[e] = off;\n\
                         u += 1u;\n\
                         off += c;\n\
                     }}\n\
                 }}\n\
                 csr_offsets[u] = off;\n\
                 num_unique_out[0] = u;\n\
                 s_num_unique = u;\n\
             }}\n\
             __syncthreads();\n\
             if (total_slots <= 1024u) {{\n\
                 if (tid == 0u) {{\n\
                     for (uint32_t i = 0u; i < total_slots; ++i) {{\n\
                         const uint32_t e = topk_ids[i];\n\
                         if (e < n_exp) {{\n\
                             const uint32_t pos = s_offsets[e];\n\
                             s_offsets[e] = pos + 1u;\n\
                             sorted_tok_slot[pos] = i;\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }} else {{\n\
                 for (uint32_t i = tid; i < total_slots; i += 256u) {{\n\
                     const uint32_t e = topk_ids[i];\n\
                     if (e < n_exp) {{\n\
                         const uint32_t pos = atomicAdd(&s_offsets[e], 1u);\n\
                         sorted_tok_slot[pos] = i;\n\
                     }}\n\
                 }}\n\
             }}\n\
             __syncthreads();\n\
             if (total_slots > 1024u) {{\n\
                 const uint32_t nu = s_num_unique;\n\
                 for (uint32_t u = tid; u < nu; u += 256u) {{\n\
                     const uint32_t lo = csr_offsets[u];\n\
                     const uint32_t hi = csr_offsets[u + 1u];\n\
                     for (uint32_t a = lo + 1u; a < hi; ++a) {{\n\
                         const uint32_t key = sorted_tok_slot[a];\n\
                         uint32_t b = a;\n\
                         while (b > lo && sorted_tok_slot[b - 1u] > key) {{\n\
                             sorted_tok_slot[b] = sorted_tok_slot[b - 1u];\n\
                             b -= 1u;\n\
                         }}\n\
                         sorted_tok_slot[b] = key;\n\
                     }}\n\
                 }}\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits zero-spill CUDA CSR multi-token weight-reuse Gate+Up+SwiGLU across NVFP4-PE, MXFP4, AbsVQ-4D256, and AbsVQ-8D4096."
)]
fn emit_expert_gate_up_csr_cuda(
    out: &mut String,
    sym: &str,
    spec: &MoeSpec,
    sig: &str,
    attrs: &str,
) -> [u32; 3] {
    if spec.weight_enc == MoeWeightEnc::AbsVq4d256 {
        let _ = writeln!(
            out,
            "\n// Composable MoE IR (CSR multi-token T_TILE=8 weight-reuse Gate+Up+SwiGLU, weight = absvq_4d256, 1KB u32 SMEM LUT + pipelined uint4/scale prefetch)\n\
             extern \"C\" __global__ __launch_bounds__(128, 6) void {sym}(\n\
                 {sig}\n\
             ) {{\n\
                 const uint32_t u = blockIdx.y;\n\
                 if (u >= num_unique_out[0] || num_tokens == 0u || topk == 0u) return;\n\
                 __shared__ uint32_t s_cb[256];\n\
                 __shared__ float s_rx[4][2][128];\n\
                 __shared__ uint4 s_qg[4][24];\n\
                 __shared__ uint4 s_qu[4][24];\n\
                 __shared__ uint16_t s_gs[4][16];\n\
                 __shared__ uint16_t s_us[4][16];\n\
                 __shared__ uint32_t s_ts[8];\n\
                 __shared__ uint64_t s_xoff[8];\n\
                 const uint32_t tid = threadIdx.x;\n\
                 #pragma unroll\n\
                 for (uint32_t i = tid; i < 256u; i += 128u) {{\n\
                     s_cb[i] = *reinterpret_cast<const uint32_t*>(cb_u8 + i * 4u);\n\
                 }}\n\
                 __syncthreads();\n\
                 const uint32_t warp_id = tid >> 5u;\n\
                 const uint32_t lane = tid & 31u;\n\
                 const uint32_t out_n = blockIdx.x * 4u + warp_id;\n\
                 const bool n_ok = (out_n < inter_dim);\n\
                 const uint32_t expert_id = unique_expert_ids[u];\n\
                 const uint32_t start = csr_offsets[u];\n\
                 const uint32_t end = csr_offsets[u + 1u];\n\
                 const uint32_t n_chunks = hidden_dim >> 8u;\n\
                 const uint32_t row_bytes = n_chunks * 96u;\n\
                 const uint32_t row_scales = hidden_dim >> group_shift;\n\
                 const bool fast_sc = (group_shift >= 6u && group_shift <= 10u);\n\
                 const uint32_t n_sc4 = fast_sc ? (1024u >> group_shift) : 0u;\n\
                 const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(inter_dim) + (n_ok ? static_cast<uint64_t>(out_n) : 0ull);\n\
                 const uint8_t* gq_ptr = w_gate_q + expert_row * static_cast<uint64_t>(row_bytes);\n\
                 const __half* gs_ptr = w_gate_s + expert_row * static_cast<uint64_t>(row_scales);\n\
                 const uint8_t* uq_ptr = w_up_q + expert_row * static_cast<uint64_t>(row_bytes);\n\
                 const __half* us_ptr = w_up_s + expert_row * static_cast<uint64_t>(row_scales);\n\
                 auto load_4ch_weights = [&](uint32_t ch) {{\n\
                     if (!n_ok) return;\n\
                     if (lane < 24u) {{\n\
                         const uint32_t q_off = ch * 96u + lane * 16u;\n\
                         s_qg[warp_id][lane] = siphon_moe_cuda::load_weight_u4(gq_ptr + q_off);\n\
                         s_qu[warp_id][lane] = siphon_moe_cuda::load_weight_u4(uq_ptr + q_off);\n\
                     }} else if (fast_sc) {{\n\
                         const uint32_t j = lane - 24u;\n\
                         const uint32_t s_base = (ch << 8u) >> group_shift;\n\
                         if (j < n_sc4) {{\n\
                             s_gs[warp_id][j] = siphon_moe_cuda::load_scale_u16(gs_ptr + s_base + j);\n\
                             s_us[warp_id][j] = siphon_moe_cuda::load_scale_u16(us_ptr + s_base + j);\n\
                         }}\n\
                         if (j + 8u < n_sc4) {{\n\
                             s_gs[warp_id][j + 8u] = siphon_moe_cuda::load_scale_u16(gs_ptr + s_base + j + 8u);\n\
                             s_us[warp_id][j + 8u] = siphon_moe_cuda::load_scale_u16(us_ptr + s_base + j + 8u);\n\
                         }}\n\
                     }}\n\
                 }};\n\
                 uint32_t p = start;\n\
                 while (p < end) {{\n\
                     const uint32_t bc = (end - p >= 8u) ? 8u : (end - p);\n\
                     if (bc == 1u) {{\n\
                         const uint32_t ts0 = sorted_tok_slot[p];\n\
                         const __nv_bfloat16* x0 = x + static_cast<uint64_t>(ts0 / topk) * static_cast<uint64_t>(hidden_dim);\n\
                         float ag0 = 0.0f, au0 = 0.0f;\n\
                         uint32_t ch = 0u;\n\
                         if (pre_rotated != 0u) {{\n\
                             if (n_ok) {{\n\
                                 uint4 g_cur = make_uint4(0u, 0u, 0u, 0u), u_cur = make_uint4(0u, 0u, 0u, 0u);\n\
                                 if (n_chunks >= 4u && lane < 24u) {{\n\
                                     g_cur = siphon_moe_cuda::load_weight_u4(gq_ptr + lane * 16u);\n\
                                     u_cur = siphon_moe_cuda::load_weight_u4(uq_ptr + lane * 16u);\n\
                                 }}\n\
                                 for (; ch + 4u <= n_chunks; ch += 4u) {{\n\
                                     if (lane < 24u) {{ s_qg[warp_id][lane] = g_cur; s_qu[warp_id][lane] = u_cur; }}\n\
                                     else if (fast_sc) {{\n\
                                         const uint32_t j = lane - 24u;\n\
                                         const uint32_t s_base = (ch << 8u) >> group_shift;\n\
                                         if (j < n_sc4) {{ s_gs[warp_id][j] = siphon_moe_cuda::load_scale_u16(gs_ptr + s_base + j); s_us[warp_id][j] = siphon_moe_cuda::load_scale_u16(us_ptr + s_base + j); }}\n\
                                         if (j + 8u < n_sc4) {{ s_gs[warp_id][j + 8u] = siphon_moe_cuda::load_scale_u16(gs_ptr + s_base + j + 8u); s_us[warp_id][j + 8u] = siphon_moe_cuda::load_scale_u16(us_ptr + s_base + j + 8u); }}\n\
                                     }}\n\
                                     __syncwarp();\n\
                                     if (ch + 8u <= n_chunks && lane < 24u) {{\n\
                                         const uint32_t q_off = (ch + 4u) * 96u + lane * 16u;\n\
                                         g_cur = siphon_moe_cuda::load_weight_u4(gq_ptr + q_off);\n\
                                         u_cur = siphon_moe_cuda::load_weight_u4(uq_ptr + q_off);\n\
                                     }}\n\
                                     #pragma unroll 1\n\
                                     for (uint32_t k = 0u; k < 4u; ++k) {{\n\
                                         const uint32_t c0 = (ch + k) << 8u;\n\
                                         const uint4 xv = *reinterpret_cast<const uint4*>(x0 + c0 + lane * 8u);\n\
                                         const uint32_t local_s = ((k << 8u) + lane * 8u) >> group_shift;\n\
                                         const uint8_t* g_sq = reinterpret_cast<const uint8_t*>(&s_qg[warp_id][k * 6u]);\n\
                                         const uint32_t g_idxs = *reinterpret_cast<const uint16_t*>(g_sq + lane * 2u);\n\
                                         const float g_sc = fast_sc ? __half2float(__ushort_as_half(s_gs[warp_id][local_s])) : siphon_moe_cuda::load_scale_f16(gs_ptr + ((c0 + lane * 8u) >> group_shift));\n\
                                         ag0 += siphon_moe_cuda::absvq_dot4x2_smem_bf16u4(s_cb, g_idxs & 0xffu, g_idxs >> 8u, g_sq[64u + lane], g_sc, xv);\n\
                                         const uint8_t* u_sq = reinterpret_cast<const uint8_t*>(&s_qu[warp_id][k * 6u]);\n\
                                         const uint32_t u_idxs = *reinterpret_cast<const uint16_t*>(u_sq + lane * 2u);\n\
                                         const float u_sc = fast_sc ? __half2float(__ushort_as_half(s_us[warp_id][local_s])) : siphon_moe_cuda::load_scale_f16(us_ptr + ((c0 + lane * 8u) >> group_shift));\n\
                                         au0 += siphon_moe_cuda::absvq_dot4x2_smem_bf16u4(s_cb, u_idxs & 0xffu, u_idxs >> 8u, u_sq[64u + lane], u_sc, xv);\n\
                                     }}\n\
                                     __syncwarp();\n\
                                 }}\n\
                                 for (; ch < n_chunks; ++ch) {{\n\
                                     if (lane < 24u) {{\n\
                                         const uint32_t q_off = ch * 96u + lane * 4u;\n\
                                         reinterpret_cast<uint32_t*>(s_qg[warp_id])[lane] = siphon_moe_cuda::load_weight_u32(gq_ptr + q_off);\n\
                                         reinterpret_cast<uint32_t*>(s_qu[warp_id])[lane] = siphon_moe_cuda::load_weight_u32(uq_ptr + q_off);\n\
                                     }}\n\
                                     const uint32_t c0 = ch << 8u;\n\
                                     const uint4 xv = *reinterpret_cast<const uint4*>(x0 + c0 + lane * 8u);\n\
                                     __syncwarp();\n\
                                     const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;\n\
                                     const uint8_t* g_sq = reinterpret_cast<const uint8_t*>(s_qg[warp_id]);\n\
                                     const uint32_t g_idxs = *reinterpret_cast<const uint16_t*>(g_sq + lane * 2u);\n\
                                     const float g_sc = siphon_moe_cuda::load_scale_f16(gs_ptr + s_idx);\n\
                                     ag0 += siphon_moe_cuda::absvq_dot4x2_smem_bf16u4(s_cb, g_idxs & 0xffu, g_idxs >> 8u, g_sq[64u + lane], g_sc, xv);\n\
                                     const uint8_t* u_sq = reinterpret_cast<const uint8_t*>(s_qu[warp_id]);\n\
                                     const uint32_t u_idxs = *reinterpret_cast<const uint16_t*>(u_sq + lane * 2u);\n\
                                     const float u_sc = siphon_moe_cuda::load_scale_f16(us_ptr + s_idx);\n\
                                     au0 += siphon_moe_cuda::absvq_dot4x2_smem_bf16u4(s_cb, u_idxs & 0xffu, u_idxs >> 8u, u_sq[64u + lane], u_sc, xv);\n\
                                     __syncwarp();\n\
                                 }}\n\
                             }}\n\
                         }} else {{\n\
                             for (; ch + 4u <= n_chunks; ch += 4u) {{\n\
                                 load_4ch_weights(ch);\n\
                                 float rx[8];\n\
                                 siphon_moe_cuda::load_bf16x8(x0 + ((ch + warp_id) << 8u) + lane * 8u, rx);\n\
                                 siphon_moe_cuda::fwht256_warp(rx, lane);\n\
                                 *reinterpret_cast<float4*>(&s_rx[warp_id][0][lane * 4u]) = make_float4(rx[0], rx[1], rx[2], rx[3]);\n\
                                 *reinterpret_cast<float4*>(&s_rx[warp_id][1][lane * 4u]) = make_float4(rx[4], rx[5], rx[6], rx[7]);\n\
                                 __syncthreads();\n\
                                 if (n_ok) {{\n\
                                     #pragma unroll 1\n\
                                     for (uint32_t k = 0u; k < 4u; ++k) {{\n\
                                         const float4 r0 = *reinterpret_cast<const float4*>(&s_rx[k][0][lane * 4u]);\n\
                                         const float4 r1 = *reinterpret_cast<const float4*>(&s_rx[k][1][lane * 4u]);\n\
                                         rx[0] = r0.x; rx[1] = r0.y; rx[2] = r0.z; rx[3] = r0.w;\n\
                                         rx[4] = r1.x; rx[5] = r1.y; rx[6] = r1.z; rx[7] = r1.w;\n\
                                         const uint32_t local_s = ((k << 8u) + lane * 8u) >> group_shift;\n\
                                         const uint8_t* g_sq = reinterpret_cast<const uint8_t*>(&s_qg[warp_id][k * 6u]);\n\
                                         const uint32_t g_idxs = *reinterpret_cast<const uint16_t*>(g_sq + lane * 2u);\n\
                                         const float g_sc = fast_sc ? __half2float(__ushort_as_half(s_gs[warp_id][local_s])) : siphon_moe_cuda::load_scale_f16(gs_ptr + ((((ch + k) << 8u) + lane * 8u) >> group_shift));\n\
                                         ag0 += siphon_moe_cuda::absvq_dot4x2_smem(s_cb, g_idxs & 0xffu, g_idxs >> 8u, g_sq[64u + lane], g_sc, rx);\n\
                                         const uint8_t* u_sq = reinterpret_cast<const uint8_t*>(&s_qu[warp_id][k * 6u]);\n\
                                         const uint32_t u_idxs = *reinterpret_cast<const uint16_t*>(u_sq + lane * 2u);\n\
                                         const float u_sc = fast_sc ? __half2float(__ushort_as_half(s_us[warp_id][local_s])) : siphon_moe_cuda::load_scale_f16(us_ptr + ((((ch + k) << 8u) + lane * 8u) >> group_shift));\n\
                                         au0 += siphon_moe_cuda::absvq_dot4x2_smem(s_cb, u_idxs & 0xffu, u_idxs >> 8u, u_sq[64u + lane], u_sc, rx);\n\
                                     }}\n\
                                 }}\n\
                                 __syncthreads();\n\
                             }}\n\
                             if (n_ok) {{\n\
                                 for (; ch < n_chunks; ++ch) {{\n\
                                     if (lane < 24u) {{\n\
                                         const uint32_t q_off = ch * 96u + lane * 4u;\n\
                                         reinterpret_cast<uint32_t*>(s_qg[warp_id])[lane] = siphon_moe_cuda::load_weight_u32(gq_ptr + q_off);\n\
                                         reinterpret_cast<uint32_t*>(s_qu[warp_id])[lane] = siphon_moe_cuda::load_weight_u32(uq_ptr + q_off);\n\
                                     }}\n\
                                     const uint32_t c0 = ch << 8u;\n\
                                     float rx[8];\n\
                                     siphon_moe_cuda::load_bf16x8(x0 + c0 + lane * 8u, rx);\n\
                                     siphon_moe_cuda::fwht256_warp(rx, lane);\n\
                                     __syncwarp();\n\
                                     const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;\n\
                                     const uint8_t* g_sq = reinterpret_cast<const uint8_t*>(s_qg[warp_id]);\n\
                                     const uint32_t g_idxs = *reinterpret_cast<const uint16_t*>(g_sq + lane * 2u);\n\
                                     const float g_sc = siphon_moe_cuda::load_scale_f16(gs_ptr + s_idx);\n\
                                     ag0 += siphon_moe_cuda::absvq_dot4x2_smem(s_cb, g_idxs & 0xffu, g_idxs >> 8u, g_sq[64u + lane], g_sc, rx);\n\
                                     const uint8_t* u_sq = reinterpret_cast<const uint8_t*>(s_qu[warp_id]);\n\
                                     const uint32_t u_idxs = *reinterpret_cast<const uint16_t*>(u_sq + lane * 2u);\n\
                                     const float u_sc = siphon_moe_cuda::load_scale_f16(us_ptr + s_idx);\n\
                                     au0 += siphon_moe_cuda::absvq_dot4x2_smem(s_cb, u_idxs & 0xffu, u_idxs >> 8u, u_sq[64u + lane], u_sc, rx);\n\
                                     __syncwarp();\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                         if (n_ok) {{\n\
                             ag0 = siphon_dsl::warp_sum_f32(ag0); au0 = siphon_dsl::warp_sum_f32(au0);\n\
                             if (lane == 0u) {{\n\
                                 if (swiglu_limit > 0.0f) {{ ag0 = fminf(ag0, swiglu_limit); au0 = fminf(fmaxf(au0, -swiglu_limit), swiglu_limit); }}\n\
                                 expert_hidden[static_cast<uint64_t>(ts0) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag0) * au0);\n\
                             }}\n\
                         }}\n\
                     }} else if (bc > 1u) {{\n\
                         if (tid < bc) {{\n\
                             const uint32_t ts = sorted_tok_slot[p + tid];\n\
                             s_ts[tid] = ts;\n\
                             s_xoff[tid] = static_cast<uint64_t>(ts / topk) * static_cast<uint64_t>(hidden_dim);\n\
                         }}\n\
                         __syncthreads();\n\
                         float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f, ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;\n\
                         float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f, au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;\n\
                         if (pre_rotated != 0u) {{\n\
                                 if (n_ok) {{\n\
                                     auto dot_t = [&](uint32_t ti, const float wg[8], const float wu[8], uint32_t col, float& ag, float& au) {{\n\
                                         const uint4 xv = *reinterpret_cast<const uint4*>(x + s_xoff[ti] + col);\n\
                                         ag += siphon_moe_cuda::dot8_f32_bf16u4(wg, xv);\n\
                                         au += siphon_moe_cuda::dot8_f32_bf16u4(wu, xv);\n\
                                     }};\n\
                                     auto accum_chunk_prerot = [&](const uint8_t* g_sq, const uint8_t* u_sq, float g_sc, float u_sc, uint32_t c0) {{\n\
                                         const uint32_t col = c0 + lane * 8u;\n\
                                         float wg[8], wu[8];\n\
                                         const uint32_t g_idxs = *reinterpret_cast<const uint16_t*>(g_sq + lane * 2u);\n\
                                         siphon_moe_cuda::absvq_decode4x2_smem(s_cb, g_idxs & 0xffu, g_idxs >> 8u, g_sq[64u + lane], g_sc, wg);\n\
                                         const uint32_t u_idxs = *reinterpret_cast<const uint16_t*>(u_sq + lane * 2u);\n\
                                         siphon_moe_cuda::absvq_decode4x2_smem(s_cb, u_idxs & 0xffu, u_idxs >> 8u, u_sq[64u + lane], u_sc, wu);\n\
                                         dot_t(0u, wg, wu, col, ag0, au0);\n\
                                         dot_t(1u, wg, wu, col, ag1, au1);\n\
                                         if (bc >= 3u) dot_t(2u, wg, wu, col, ag2, au2);\n\
                                         if (bc >= 4u) dot_t(3u, wg, wu, col, ag3, au3);\n\
                                         if (bc >= 5u) dot_t(4u, wg, wu, col, ag4, au4);\n\
                                         if (bc >= 6u) dot_t(5u, wg, wu, col, ag5, au5);\n\
                                         if (bc >= 7u) dot_t(6u, wg, wu, col, ag6, au6);\n\
                                         if (bc >= 8u) dot_t(7u, wg, wu, col, ag7, au7);\n\
                                     }};\n\
                                     uint32_t ch = 0u;\n\
                                     for (; ch + 4u <= n_chunks; ch += 4u) {{\n\
                                         load_4ch_weights(ch);\n\
                                         __syncwarp();\n\
                                         #pragma unroll 1\n\
                                         for (uint32_t k = 0u; k < 4u; ++k) {{\n\
                                             const uint32_t local_s = ((k << 8u) + lane * 8u) >> group_shift;\n\
                                             const float g_sc = fast_sc ? __half2float(__ushort_as_half(s_gs[warp_id][local_s])) : siphon_moe_cuda::load_scale_f16(gs_ptr + ((((ch + k) << 8u) + lane * 8u) >> group_shift));\n\
                                             const float u_sc = fast_sc ? __half2float(__ushort_as_half(s_us[warp_id][local_s])) : siphon_moe_cuda::load_scale_f16(us_ptr + ((((ch + k) << 8u) + lane * 8u) >> group_shift));\n\
                                             accum_chunk_prerot(\n\
                                                 reinterpret_cast<const uint8_t*>(&s_qg[warp_id][k * 6u]),\n\
                                                 reinterpret_cast<const uint8_t*>(&s_qu[warp_id][k * 6u]),\n\
                                                 g_sc, u_sc, (ch + k) << 8u\n\
                                             );\n\
                                         }}\n\
                                         __syncwarp();\n\
                                     }}\n\
                                 for (; ch < n_chunks; ++ch) {{\n\
                                     if (lane < 24u) {{\n\
                                         const uint32_t q_off = ch * 96u + lane * 4u;\n\
                                         reinterpret_cast<uint32_t*>(s_qg[warp_id])[lane] = siphon_moe_cuda::load_weight_u32(gq_ptr + q_off);\n\
                                         reinterpret_cast<uint32_t*>(s_qu[warp_id])[lane] = siphon_moe_cuda::load_weight_u32(uq_ptr + q_off);\n\
                                     }}\n\
                                     __syncwarp();\n\
                                     const uint32_t s_idx = ((ch << 8u) + lane * 8u) >> group_shift;\n\
                                     accum_chunk_prerot(\n\
                                         reinterpret_cast<const uint8_t*>(s_qg[warp_id]),\n\
                                         reinterpret_cast<const uint8_t*>(s_qu[warp_id]),\n\
                                         siphon_moe_cuda::load_scale_f16(gs_ptr + s_idx),\n\
                                         siphon_moe_cuda::load_scale_f16(us_ptr + s_idx),\n\
                                         ch << 8u\n\
                                     );\n\
                                     __syncwarp();\n\
                                 }}\n\
                             }}\n\
                         }} else {{\n\
                             auto accum_chunk_rot = [&](const uint8_t* g_sq, const uint8_t* u_sq, uint32_t c0) {{\n\
                                 for (uint32_t tb = 0u; tb < bc; tb += 4u) {{\n\
                                     if (tb + warp_id < bc) {{\n\
                                         float rx[8];\n\
                                         siphon_moe_cuda::load_bf16x8(x + s_xoff[tb + warp_id] + c0 + lane * 8u, rx);\n\
                                         siphon_moe_cuda::fwht256_warp(rx, lane);\n\
                                         *reinterpret_cast<float4*>(&s_rx[warp_id][0][lane * 4u]) = make_float4(rx[0], rx[1], rx[2], rx[3]);\n\
                                         *reinterpret_cast<float4*>(&s_rx[warp_id][1][lane * 4u]) = make_float4(rx[4], rx[5], rx[6], rx[7]);\n\
                                     }}\n\
                                     __syncthreads();\n\
                                     if (n_ok) {{\n\
                                         const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;\n\
                                         float wv[8], rx[8];\n\
                                         auto load_s_rx = [&](uint32_t slot_w) {{\n\
                                             const float4 r0 = *reinterpret_cast<const float4*>(&s_rx[slot_w][0][lane * 4u]);\n\
                                             const float4 r1 = *reinterpret_cast<const float4*>(&s_rx[slot_w][1][lane * 4u]);\n\
                                             rx[0] = r0.x; rx[1] = r0.y; rx[2] = r0.z; rx[3] = r0.w;\n\
                                             rx[4] = r1.x; rx[5] = r1.y; rx[6] = r1.z; rx[7] = r1.w;\n\
                                         }};\n\
                                         const uint32_t g_idxs = *reinterpret_cast<const uint16_t*>(g_sq + lane * 2u);\n\
                                         siphon_moe_cuda::absvq_decode4x2_smem(s_cb, g_idxs & 0xffu, g_idxs >> 8u, g_sq[64u + lane], siphon_moe_cuda::load_scale_f16(gs_ptr + s_idx), wv);\n\
                                         if (tb == 0u) {{\n\
                                             load_s_rx(0u); ag0 += siphon_moe_cuda::dot8_f32(wv, rx);\n\
                                             load_s_rx(1u); ag1 += siphon_moe_cuda::dot8_f32(wv, rx);\n\
                                             if (bc >= 3u) {{ load_s_rx(2u); ag2 += siphon_moe_cuda::dot8_f32(wv, rx); }}\n\
                                             if (bc >= 4u) {{ load_s_rx(3u); ag3 += siphon_moe_cuda::dot8_f32(wv, rx); }}\n\
                                         }} else {{\n\
                                             load_s_rx(0u); ag4 += siphon_moe_cuda::dot8_f32(wv, rx);\n\
                                             if (bc >= 6u) {{ load_s_rx(1u); ag5 += siphon_moe_cuda::dot8_f32(wv, rx); }}\n\
                                             if (bc >= 7u) {{ load_s_rx(2u); ag6 += siphon_moe_cuda::dot8_f32(wv, rx); }}\n\
                                             if (bc >= 8u) {{ load_s_rx(3u); ag7 += siphon_moe_cuda::dot8_f32(wv, rx); }}\n\
                                         }}\n\
                                         const uint32_t u_idxs = *reinterpret_cast<const uint16_t*>(u_sq + lane * 2u);\n\
                                         siphon_moe_cuda::absvq_decode4x2_smem(s_cb, u_idxs & 0xffu, u_idxs >> 8u, u_sq[64u + lane], siphon_moe_cuda::load_scale_f16(us_ptr + s_idx), wv);\n\
                                         if (tb == 0u) {{\n\
                                             load_s_rx(0u); au0 += siphon_moe_cuda::dot8_f32(wv, rx);\n\
                                             load_s_rx(1u); au1 += siphon_moe_cuda::dot8_f32(wv, rx);\n\
                                             if (bc >= 3u) {{ load_s_rx(2u); au2 += siphon_moe_cuda::dot8_f32(wv, rx); }}\n\
                                             if (bc >= 4u) {{ load_s_rx(3u); au3 += siphon_moe_cuda::dot8_f32(wv, rx); }}\n\
                                         }} else {{\n\
                                             load_s_rx(0u); au4 += siphon_moe_cuda::dot8_f32(wv, rx);\n\
                                             if (bc >= 6u) {{ load_s_rx(1u); au5 += siphon_moe_cuda::dot8_f32(wv, rx); }}\n\
                                             if (bc >= 7u) {{ load_s_rx(2u); au6 += siphon_moe_cuda::dot8_f32(wv, rx); }}\n\
                                             if (bc >= 8u) {{ load_s_rx(3u); au7 += siphon_moe_cuda::dot8_f32(wv, rx); }}\n\
                                         }}\n\
                                     }}\n\
                                     __syncthreads();\n\
                                 }}\n\
                             }};\n\
                             uint32_t ch = 0u;\n\
                             for (; ch + 4u <= n_chunks; ch += 4u) {{\n\
                                 load_4ch_weights(ch);\n\
                                 __syncwarp();\n\
                                 #pragma unroll 1\n\
                                 for (uint32_t k = 0u; k < 4u; ++k) {{\n\
                                     accum_chunk_rot(\n\
                                         reinterpret_cast<const uint8_t*>(&s_qg[warp_id][k * 6u]),\n\
                                         reinterpret_cast<const uint8_t*>(&s_qu[warp_id][k * 6u]),\n\
                                         (ch + k) << 8u\n\
                                     );\n\
                                 }}\n\
                             }}\n\
                             for (; ch < n_chunks; ++ch) {{\n\
                                 if (n_ok && lane < 24u) {{\n\
                                     const uint32_t q_off = ch * 96u + lane * 4u;\n\
                                     reinterpret_cast<uint32_t*>(s_qg[warp_id])[lane] = siphon_moe_cuda::load_weight_u32(gq_ptr + q_off);\n\
                                     reinterpret_cast<uint32_t*>(s_qu[warp_id])[lane] = siphon_moe_cuda::load_weight_u32(uq_ptr + q_off);\n\
                                 }}\n\
                                 __syncwarp();\n\
                                 accum_chunk_rot(\n\
                                     reinterpret_cast<const uint8_t*>(s_qg[warp_id]),\n\
                                     reinterpret_cast<const uint8_t*>(s_qu[warp_id]),\n\
                                     ch << 8u\n\
                                 );\n\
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
                             finish_tok(0u, ag0, au0);\n\
                             finish_tok(1u, ag1, au1);\n\
                             if (bc >= 3u) finish_tok(2u, ag2, au2);\n\
                             if (bc >= 4u) finish_tok(3u, ag3, au3);\n\
                             if (bc >= 5u) finish_tok(4u, ag4, au4);\n\
                             if (bc >= 6u) finish_tok(5u, ag5, au5);\n\
                             if (bc >= 7u) finish_tok(6u, ag6, au6);\n\
                             if (bc >= 8u) finish_tok(7u, ag7, au7);\n\
                         }}\n\
                         __syncthreads();\n\
                     }}\n\
                     p += bc;\n\
                 }}\n\
             }}"
        );
        return [
            u32::try_from(spec.intermediate_dim.div_ceil(4))
                .unwrap_or(1)
                .max(1),
            u32::try_from(spec.top_k).unwrap_or(1).max(1),
            1,
        ];
    }
    let body = match spec.weight_enc {
        MoeWeightEnc::Nvfp4Pe => {
            r"    const uint32_t n_blocks16 = hidden_dim >> 4u;
    const uint32_t row_q_bytes = hidden_dim >> 1u;
    const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(inter_dim) + out_n;
    const uint8_t* gq = w_gate_q + expert_row * static_cast<uint64_t>(row_q_bytes);
    const uint8_t* gs = w_gate_s + expert_row * static_cast<uint64_t>(n_blocks16);
    const uint8_t* uq = w_up_q + expert_row * static_cast<uint64_t>(row_q_bytes);
    const uint8_t* us = w_up_s + expert_row * static_cast<uint64_t>(n_blocks16);
    const float g_gs2 = w_gate_gs2[expert_id];
    const float u_gs2 = w_up_gs2[expert_id];
    uint32_t p = start;
    while (p < end) {
        const uint32_t bc = (end - p >= 4u) ? 4u : (end - p);
        const uint32_t ts0 = sorted_tok_slot[p];
        const __nv_bfloat16* x0 = x + static_cast<uint64_t>(ts0 / topk) * static_cast<uint64_t>(hidden_dim);
        if (bc == 1u) {
            float ag0 = 0.0f, au0 = 0.0f;
            for (uint32_t b = lane; b < n_blocks16; b += 32u) {
                const uint2 qg = *reinterpret_cast<const uint2*>(gq + (b << 3u));
                const uint2 qu = *reinterpret_cast<const uint2*>(uq + (b << 3u));
                const float scg = siphon_dsl::e4m3_to_f32(gs[b]);
                const float scu = siphon_dsl::e4m3_to_f32(us[b]);
                const uint32_t* xp0 = reinterpret_cast<const uint32_t*>(x0 + (b << 4u));
                ag0 = fmaf(siphon_dsl::dot16_e2m1_bf16(xp0, qg.x, qg.y), scg, ag0);
                au0 = fmaf(siphon_dsl::dot16_e2m1_bf16(xp0, qu.x, qu.y), scu, au0);
            }
            ag0 = siphon_dsl::warp_sum_f32(ag0) * g_gs2;
            au0 = siphon_dsl::warp_sum_f32(au0) * u_gs2;
            if (lane == 0u) {
                if (swiglu_limit > 0.0f) { ag0 = fminf(ag0, swiglu_limit); au0 = fminf(fmaxf(au0, -swiglu_limit), swiglu_limit); }
                expert_hidden[static_cast<uint64_t>(ts0) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag0) * au0);
            }
        } else {
            const uint32_t ts1 = sorted_tok_slot[p + 1u];
            const uint32_t ts2 = (bc >= 3u) ? sorted_tok_slot[p + 2u] : ts0;
            const uint32_t ts3 = (bc >= 4u) ? sorted_tok_slot[p + 3u] : ts0;
            const __nv_bfloat16* x1 = x + static_cast<uint64_t>(ts1 / topk) * static_cast<uint64_t>(hidden_dim);
            const __nv_bfloat16* x2 = x + static_cast<uint64_t>(ts2 / topk) * static_cast<uint64_t>(hidden_dim);
            const __nv_bfloat16* x3 = x + static_cast<uint64_t>(ts3 / topk) * static_cast<uint64_t>(hidden_dim);
            float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
            float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
            for (uint32_t b = lane; b < n_blocks16; b += 32u) {
                const uint2 qg = *reinterpret_cast<const uint2*>(gq + (b << 3u));
                const uint2 qu = *reinterpret_cast<const uint2*>(uq + (b << 3u));
                const float scg = siphon_dsl::e4m3_to_f32(gs[b]);
                const float scu = siphon_dsl::e4m3_to_f32(us[b]);
                const uint32_t off = b << 4u;
                const uint32_t* xp0 = reinterpret_cast<const uint32_t*>(x0 + off);
                ag0 = fmaf(siphon_dsl::dot16_e2m1_bf16(xp0, qg.x, qg.y), scg, ag0);
                au0 = fmaf(siphon_dsl::dot16_e2m1_bf16(xp0, qu.x, qu.y), scu, au0);
                const uint32_t* xp1 = reinterpret_cast<const uint32_t*>(x1 + off);
                ag1 = fmaf(siphon_dsl::dot16_e2m1_bf16(xp1, qg.x, qg.y), scg, ag1);
                au1 = fmaf(siphon_dsl::dot16_e2m1_bf16(xp1, qu.x, qu.y), scu, au1);
                if (bc >= 3u) {
                    const uint32_t* xp2 = reinterpret_cast<const uint32_t*>(x2 + off);
                    ag2 = fmaf(siphon_dsl::dot16_e2m1_bf16(xp2, qg.x, qg.y), scg, ag2);
                    au2 = fmaf(siphon_dsl::dot16_e2m1_bf16(xp2, qu.x, qu.y), scu, au2);
                }
                if (bc >= 4u) {
                    const uint32_t* xp3 = reinterpret_cast<const uint32_t*>(x3 + off);
                    ag3 = fmaf(siphon_dsl::dot16_e2m1_bf16(xp3, qg.x, qg.y), scg, ag3);
                    au3 = fmaf(siphon_dsl::dot16_e2m1_bf16(xp3, qu.x, qu.y), scu, au3);
                }
            }
            ag0 = siphon_dsl::warp_sum_f32(ag0) * g_gs2; au0 = siphon_dsl::warp_sum_f32(au0) * u_gs2;
            ag1 = siphon_dsl::warp_sum_f32(ag1) * g_gs2; au1 = siphon_dsl::warp_sum_f32(au1) * u_gs2;
            if (bc >= 3u) { ag2 = siphon_dsl::warp_sum_f32(ag2) * g_gs2; au2 = siphon_dsl::warp_sum_f32(au2) * u_gs2; }
            if (bc >= 4u) { ag3 = siphon_dsl::warp_sum_f32(ag3) * g_gs2; au3 = siphon_dsl::warp_sum_f32(au3) * u_gs2; }
            if (lane == 0u) {
                if (swiglu_limit > 0.0f) {
                    ag0 = fminf(ag0, swiglu_limit); au0 = fminf(fmaxf(au0, -swiglu_limit), swiglu_limit);
                    ag1 = fminf(ag1, swiglu_limit); au1 = fminf(fmaxf(au1, -swiglu_limit), swiglu_limit);
                    if (bc >= 3u) { ag2 = fminf(ag2, swiglu_limit); au2 = fminf(fmaxf(au2, -swiglu_limit), swiglu_limit); }
                    if (bc >= 4u) { ag3 = fminf(ag3, swiglu_limit); au3 = fminf(fmaxf(au3, -swiglu_limit), swiglu_limit); }
                }
                expert_hidden[static_cast<uint64_t>(ts0) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag0) * au0);
                expert_hidden[static_cast<uint64_t>(ts1) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag1) * au1);
                if (bc >= 3u) expert_hidden[static_cast<uint64_t>(ts2) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag2) * au2);
                if (bc >= 4u) expert_hidden[static_cast<uint64_t>(ts3) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag3) * au3);
            }
        }
        p += bc;
    }"
        }
        MoeWeightEnc::Mxfp4 => {
            r"    const uint32_t n_blocks = hidden_dim >> 5u;
    const uint32_t row_q_bytes = hidden_dim >> 1u;
    const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(inter_dim) + out_n;
    const uint8_t* gq = w_gate_q + expert_row * static_cast<uint64_t>(row_q_bytes);
    const uint8_t* gs = w_gate_s + expert_row * static_cast<uint64_t>(n_blocks);
    const uint8_t* uq = w_up_q + expert_row * static_cast<uint64_t>(row_q_bytes);
    const uint8_t* us = w_up_s + expert_row * static_cast<uint64_t>(n_blocks);
    const uint32_t lane_blk16 = lane >> 1u;
    const uint32_t lane_half = lane & 1u;
    uint32_t p = start;
    while (p < end) {
        const uint32_t bc = (end - p >= 4u) ? 4u : (end - p);
        const uint32_t ts0 = sorted_tok_slot[p];
        const __nv_bfloat16* x0 = x + static_cast<uint64_t>(ts0 / topk) * static_cast<uint64_t>(hidden_dim);
        if (bc == 1u) {
            float ag0 = 0.0f, au0 = 0.0f;
            uint32_t b0 = 0u;
            for (; b0 + 16u <= n_blocks; b0 += 16u) {
                const uint32_t b = b0 + lane_blk16;
                const float scg = siphon_moe_cuda::e8m0_to_float(gs[b]);
                const float scu = siphon_moe_cuda::e8m0_to_float(us[b]);
                const uint32_t q_off = (b << 4u) + (lane_half << 3u);
                const uint2 qg = *reinterpret_cast<const uint2*>(gq + q_off);
                const uint2 qu = *reinterpret_cast<const uint2*>(uq + q_off);
                const uint32_t* xp0 = reinterpret_cast<const uint32_t*>(x0 + (b << 5u) + (lane_half << 4u));
                ag0 = fmaf(siphon_dsl::dot16_e2m1_bf16(xp0, qg.x, qg.y), scg, ag0);
                au0 = fmaf(siphon_dsl::dot16_e2m1_bf16(xp0, qu.x, qu.y), scu, au0);
            }
            for (uint32_t b = b0; b < n_blocks; ++b) {
                const float scg = siphon_moe_cuda::e8m0_to_float(gs[b]);
                const float scu = siphon_moe_cuda::e8m0_to_float(us[b]);
                const float2 wgf = siphon_dsl::e2m1x2_to_float2(gq[(b << 4u) + (lane >> 1u)]);
                const float2 wuf = siphon_dsl::e2m1x2_to_float2(uq[(b << 4u) + (lane >> 1u)]);
                const float wgv = ((lane & 1u) == 0u) ? wgf.x : wgf.y;
                const float wuv = ((lane & 1u) == 0u) ? wuf.x : wuf.y;
                const float xv0 = __bfloat162float(x0[(b << 5u) + lane]);
                ag0 = fmaf(wgv * xv0, scg, ag0);
                au0 = fmaf(wuv * xv0, scu, au0);
            }
            ag0 = siphon_dsl::warp_sum_f32(ag0);
            au0 = siphon_dsl::warp_sum_f32(au0);
            if (lane == 0u) {
                if (swiglu_limit > 0.0f) { ag0 = fminf(ag0, swiglu_limit); au0 = fminf(fmaxf(au0, -swiglu_limit), swiglu_limit); }
                expert_hidden[static_cast<uint64_t>(ts0) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag0) * au0);
            }
        } else {
            const uint32_t ts1 = sorted_tok_slot[p + 1u];
            const uint32_t ts2 = (bc >= 3u) ? sorted_tok_slot[p + 2u] : ts0;
            const uint32_t ts3 = (bc >= 4u) ? sorted_tok_slot[p + 3u] : ts0;
            const __nv_bfloat16* x1 = x + static_cast<uint64_t>(ts1 / topk) * static_cast<uint64_t>(hidden_dim);
            const __nv_bfloat16* x2 = x + static_cast<uint64_t>(ts2 / topk) * static_cast<uint64_t>(hidden_dim);
            const __nv_bfloat16* x3 = x + static_cast<uint64_t>(ts3 / topk) * static_cast<uint64_t>(hidden_dim);
            float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
            float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
            uint32_t b0 = 0u;
            for (; b0 + 16u <= n_blocks; b0 += 16u) {
                const uint32_t b = b0 + lane_blk16;
                const float scg = siphon_moe_cuda::e8m0_to_float(gs[b]);
                const float scu = siphon_moe_cuda::e8m0_to_float(us[b]);
                const uint32_t q_off = (b << 4u) + (lane_half << 3u);
                const uint2 qg = *reinterpret_cast<const uint2*>(gq + q_off);
                const uint2 qu = *reinterpret_cast<const uint2*>(uq + q_off);
                const uint32_t x_off = (b << 5u) + (lane_half << 4u);
                const uint32_t* xp0 = reinterpret_cast<const uint32_t*>(x0 + x_off);
                ag0 = fmaf(siphon_dsl::dot16_e2m1_bf16(xp0, qg.x, qg.y), scg, ag0);
                au0 = fmaf(siphon_dsl::dot16_e2m1_bf16(xp0, qu.x, qu.y), scu, au0);
                const uint32_t* xp1 = reinterpret_cast<const uint32_t*>(x1 + x_off);
                ag1 = fmaf(siphon_dsl::dot16_e2m1_bf16(xp1, qg.x, qg.y), scg, ag1);
                au1 = fmaf(siphon_dsl::dot16_e2m1_bf16(xp1, qu.x, qu.y), scu, au1);
                if (bc >= 3u) {
                    const uint32_t* xp2 = reinterpret_cast<const uint32_t*>(x2 + x_off);
                    ag2 = fmaf(siphon_dsl::dot16_e2m1_bf16(xp2, qg.x, qg.y), scg, ag2);
                    au2 = fmaf(siphon_dsl::dot16_e2m1_bf16(xp2, qu.x, qu.y), scu, au2);
                }
                if (bc >= 4u) {
                    const uint32_t* xp3 = reinterpret_cast<const uint32_t*>(x3 + x_off);
                    ag3 = fmaf(siphon_dsl::dot16_e2m1_bf16(xp3, qg.x, qg.y), scg, ag3);
                    au3 = fmaf(siphon_dsl::dot16_e2m1_bf16(xp3, qu.x, qu.y), scu, au3);
                }
            }
            for (uint32_t b = b0; b < n_blocks; ++b) {
                const float scg = siphon_moe_cuda::e8m0_to_float(gs[b]);
                const float scu = siphon_moe_cuda::e8m0_to_float(us[b]);
                const float2 wgf = siphon_dsl::e2m1x2_to_float2(gq[(b << 4u) + (lane >> 1u)]);
                const float2 wuf = siphon_dsl::e2m1x2_to_float2(uq[(b << 4u) + (lane >> 1u)]);
                const float wgv = ((lane & 1u) == 0u) ? wgf.x : wgf.y;
                const float wuv = ((lane & 1u) == 0u) ? wuf.x : wuf.y;
                const uint32_t idx = (b << 5u) + lane;
                const float xv0 = __bfloat162float(x0[idx]);
                ag0 = fmaf(wgv * xv0, scg, ag0); au0 = fmaf(wuv * xv0, scu, au0);
                const float xv1 = __bfloat162float(x1[idx]);
                ag1 = fmaf(wgv * xv1, scg, ag1); au1 = fmaf(wuv * xv1, scu, au1);
                if (bc >= 3u) { const float xv2 = __bfloat162float(x2[idx]); ag2 = fmaf(wgv * xv2, scg, ag2); au2 = fmaf(wuv * xv2, scu, au2); }
                if (bc >= 4u) { const float xv3 = __bfloat162float(x3[idx]); ag3 = fmaf(wgv * xv3, scg, ag3); au3 = fmaf(wuv * xv3, scu, au3); }
            }
            ag0 = siphon_dsl::warp_sum_f32(ag0); au0 = siphon_dsl::warp_sum_f32(au0);
            ag1 = siphon_dsl::warp_sum_f32(ag1); au1 = siphon_dsl::warp_sum_f32(au1);
            if (bc >= 3u) { ag2 = siphon_dsl::warp_sum_f32(ag2); au2 = siphon_dsl::warp_sum_f32(au2); }
            if (bc >= 4u) { ag3 = siphon_dsl::warp_sum_f32(ag3); au3 = siphon_dsl::warp_sum_f32(au3); }
            if (lane == 0u) {
                if (swiglu_limit > 0.0f) {
                    ag0 = fminf(ag0, swiglu_limit); au0 = fminf(fmaxf(au0, -swiglu_limit), swiglu_limit);
                    ag1 = fminf(ag1, swiglu_limit); au1 = fminf(fmaxf(au1, -swiglu_limit), swiglu_limit);
                    if (bc >= 3u) { ag2 = fminf(ag2, swiglu_limit); au2 = fminf(fmaxf(au2, -swiglu_limit), swiglu_limit); }
                    if (bc >= 4u) { ag3 = fminf(ag3, swiglu_limit); au3 = fminf(fmaxf(au3, -swiglu_limit), swiglu_limit); }
                }
                expert_hidden[static_cast<uint64_t>(ts0) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag0) * au0);
                expert_hidden[static_cast<uint64_t>(ts1) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag1) * au1);
                if (bc >= 3u) expert_hidden[static_cast<uint64_t>(ts2) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag2) * au2);
                if (bc >= 4u) expert_hidden[static_cast<uint64_t>(ts3) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag3) * au3);
            }
        }
        p += bc;
    }"
        }
        MoeWeightEnc::AbsVq4d256 => {
            r"    const uint32_t n_chunks = hidden_dim >> 8u;
    const uint32_t row_bytes = n_chunks * 96u;
    const uint32_t row_scales = hidden_dim >> group_shift;
    const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(inter_dim) + out_n;
    const uint8_t* gq_ptr = w_gate_q + expert_row * static_cast<uint64_t>(row_bytes);
    const __half* gs_ptr = w_gate_s + expert_row * static_cast<uint64_t>(row_scales);
    const uint8_t* uq_ptr = w_up_q + expert_row * static_cast<uint64_t>(row_bytes);
    const __half* us_ptr = w_up_s + expert_row * static_cast<uint64_t>(row_scales);
    uint32_t p = start;
    while (p < end) {
        const uint32_t bc = (end - p >= 4u) ? 4u : (end - p);
        const uint32_t ts0 = sorted_tok_slot[p];
        const __nv_bfloat16* x0 = x + static_cast<uint64_t>(ts0 / topk) * static_cast<uint64_t>(hidden_dim);
        if (bc == 1u) {
            float ag0 = 0.0f, au0 = 0.0f;
            for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
                const uint32_t c0 = ch << 8u;
                const uint4 xv = *reinterpret_cast<const uint4*>(x0 + c0 + lane * 8u);
                float rx[8];
                rx[0] = siphon_dsl::bf16_lo(xv.x); rx[1] = siphon_dsl::bf16_hi(xv.x);
                rx[2] = siphon_dsl::bf16_lo(xv.y); rx[3] = siphon_dsl::bf16_hi(xv.y);
                rx[4] = siphon_dsl::bf16_lo(xv.z); rx[5] = siphon_dsl::bf16_hi(xv.z);
                rx[6] = siphon_dsl::bf16_lo(xv.w); rx[7] = siphon_dsl::bf16_hi(xv.w);
                if (pre_rotated == 0u) siphon_moe_cuda::fwht256_warp(rx, lane);
                const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;
                const uint8_t* g_ch = gq_ptr + static_cast<uint64_t>(ch) * 96ull;
                const uint32_t g_idxs = *reinterpret_cast<const uint16_t*>(g_ch + lane * 2u);
                const float g_sc = __half2float(gs_ptr[s_idx]) * 0.015625f;
                ag0 += siphon_moe_cuda::absvq_dot4x2(cb_u8, g_idxs & 0xffu, g_idxs >> 8u, g_ch[64u + lane], g_sc, rx);
                const uint8_t* u_ch = uq_ptr + static_cast<uint64_t>(ch) * 96ull;
                const uint32_t u_idxs = *reinterpret_cast<const uint16_t*>(u_ch + lane * 2u);
                const float u_sc = __half2float(us_ptr[s_idx]) * 0.015625f;
                au0 += siphon_moe_cuda::absvq_dot4x2(cb_u8, u_idxs & 0xffu, u_idxs >> 8u, u_ch[64u + lane], u_sc, rx);
            }
            ag0 = siphon_dsl::warp_sum_f32(ag0); au0 = siphon_dsl::warp_sum_f32(au0);
            if (lane == 0u) {
                if (swiglu_limit > 0.0f) { ag0 = fminf(ag0, swiglu_limit); au0 = fminf(fmaxf(au0, -swiglu_limit), swiglu_limit); }
                expert_hidden[static_cast<uint64_t>(ts0) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag0) * au0);
            }
        } else {
            const uint32_t ts1 = sorted_tok_slot[p + 1u];
            const uint32_t ts2 = (bc >= 3u) ? sorted_tok_slot[p + 2u] : ts0;
            const uint32_t ts3 = (bc >= 4u) ? sorted_tok_slot[p + 3u] : ts0;
            const __nv_bfloat16* x1 = x + static_cast<uint64_t>(ts1 / topk) * static_cast<uint64_t>(hidden_dim);
            const __nv_bfloat16* x2 = x + static_cast<uint64_t>(ts2 / topk) * static_cast<uint64_t>(hidden_dim);
            const __nv_bfloat16* x3 = x + static_cast<uint64_t>(ts3 / topk) * static_cast<uint64_t>(hidden_dim);
            float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
            float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
            for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
                const uint32_t c0 = ch << 8u;
                const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;
                const uint8_t* g_ch = gq_ptr + static_cast<uint64_t>(ch) * 96ull;
                const uint32_t g_idxs = *reinterpret_cast<const uint16_t*>(g_ch + lane * 2u);
                const float g_sc = __half2float(gs_ptr[s_idx]) * 0.015625f;
                float wg[8];
                siphon_moe_cuda::absvq_decode4x2(cb_u8, g_idxs & 0xffu, g_idxs >> 8u, g_ch[64u + lane], g_sc, wg);
                const uint8_t* u_ch = uq_ptr + static_cast<uint64_t>(ch) * 96ull;
                const uint32_t u_idxs = *reinterpret_cast<const uint16_t*>(u_ch + lane * 2u);
                const float u_sc = __half2float(us_ptr[s_idx]) * 0.015625f;
                float wu[8];
                siphon_moe_cuda::absvq_decode4x2(cb_u8, u_idxs & 0xffu, u_idxs >> 8u, u_ch[64u + lane], u_sc, wu);
                float rx[8];
                {
                    const uint4 xv = *reinterpret_cast<const uint4*>(x0 + c0 + lane * 8u);
                    rx[0] = siphon_dsl::bf16_lo(xv.x); rx[1] = siphon_dsl::bf16_hi(xv.x); rx[2] = siphon_dsl::bf16_lo(xv.y); rx[3] = siphon_dsl::bf16_hi(xv.y);
                    rx[4] = siphon_dsl::bf16_lo(xv.z); rx[5] = siphon_dsl::bf16_hi(xv.z); rx[6] = siphon_dsl::bf16_lo(xv.w); rx[7] = siphon_dsl::bf16_hi(xv.w);
                    if (pre_rotated == 0u) siphon_moe_cuda::fwht256_warp(rx, lane);
                    ag0 += siphon_moe_cuda::dot8_f32(wg, rx); au0 += siphon_moe_cuda::dot8_f32(wu, rx);
                }
                {
                    const uint4 xv = *reinterpret_cast<const uint4*>(x1 + c0 + lane * 8u);
                    rx[0] = siphon_dsl::bf16_lo(xv.x); rx[1] = siphon_dsl::bf16_hi(xv.x); rx[2] = siphon_dsl::bf16_lo(xv.y); rx[3] = siphon_dsl::bf16_hi(xv.y);
                    rx[4] = siphon_dsl::bf16_lo(xv.z); rx[5] = siphon_dsl::bf16_hi(xv.z); rx[6] = siphon_dsl::bf16_lo(xv.w); rx[7] = siphon_dsl::bf16_hi(xv.w);
                    if (pre_rotated == 0u) siphon_moe_cuda::fwht256_warp(rx, lane);
                    ag1 += siphon_moe_cuda::dot8_f32(wg, rx); au1 += siphon_moe_cuda::dot8_f32(wu, rx);
                }
                if (bc >= 3u) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(x2 + c0 + lane * 8u);
                    rx[0] = siphon_dsl::bf16_lo(xv.x); rx[1] = siphon_dsl::bf16_hi(xv.x); rx[2] = siphon_dsl::bf16_lo(xv.y); rx[3] = siphon_dsl::bf16_hi(xv.y);
                    rx[4] = siphon_dsl::bf16_lo(xv.z); rx[5] = siphon_dsl::bf16_hi(xv.z); rx[6] = siphon_dsl::bf16_lo(xv.w); rx[7] = siphon_dsl::bf16_hi(xv.w);
                    if (pre_rotated == 0u) siphon_moe_cuda::fwht256_warp(rx, lane);
                    ag2 += siphon_moe_cuda::dot8_f32(wg, rx); au2 += siphon_moe_cuda::dot8_f32(wu, rx);
                }
                if (bc >= 4u) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(x3 + c0 + lane * 8u);
                    rx[0] = siphon_dsl::bf16_lo(xv.x); rx[1] = siphon_dsl::bf16_hi(xv.x); rx[2] = siphon_dsl::bf16_lo(xv.y); rx[3] = siphon_dsl::bf16_hi(xv.y);
                    rx[4] = siphon_dsl::bf16_lo(xv.z); rx[5] = siphon_dsl::bf16_hi(xv.z); rx[6] = siphon_dsl::bf16_lo(xv.w); rx[7] = siphon_dsl::bf16_hi(xv.w);
                    if (pre_rotated == 0u) siphon_moe_cuda::fwht256_warp(rx, lane);
                    ag3 += siphon_moe_cuda::dot8_f32(wg, rx); au3 += siphon_moe_cuda::dot8_f32(wu, rx);
                }
            }
            ag0 = siphon_dsl::warp_sum_f32(ag0); au0 = siphon_dsl::warp_sum_f32(au0);
            ag1 = siphon_dsl::warp_sum_f32(ag1); au1 = siphon_dsl::warp_sum_f32(au1);
            if (bc >= 3u) { ag2 = siphon_dsl::warp_sum_f32(ag2); au2 = siphon_dsl::warp_sum_f32(au2); }
            if (bc >= 4u) { ag3 = siphon_dsl::warp_sum_f32(ag3); au3 = siphon_dsl::warp_sum_f32(au3); }
            if (lane == 0u) {
                if (swiglu_limit > 0.0f) {
                    ag0 = fminf(ag0, swiglu_limit); au0 = fminf(fmaxf(au0, -swiglu_limit), swiglu_limit);
                    ag1 = fminf(ag1, swiglu_limit); au1 = fminf(fmaxf(au1, -swiglu_limit), swiglu_limit);
                    if (bc >= 3u) { ag2 = fminf(ag2, swiglu_limit); au2 = fminf(fmaxf(au2, -swiglu_limit), swiglu_limit); }
                    if (bc >= 4u) { ag3 = fminf(ag3, swiglu_limit); au3 = fminf(fmaxf(au3, -swiglu_limit), swiglu_limit); }
                }
                expert_hidden[static_cast<uint64_t>(ts0) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag0) * au0);
                expert_hidden[static_cast<uint64_t>(ts1) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag1) * au1);
                if (bc >= 3u) expert_hidden[static_cast<uint64_t>(ts2) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag2) * au2);
                if (bc >= 4u) expert_hidden[static_cast<uint64_t>(ts3) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag3) * au3);
            }
        }
        p += bc;
    }"
        }
        MoeWeightEnc::AbsVq4096 => {
            r"    const uint32_t n_chunks = hidden_dim >> 8u;
    const uint32_t row_bytes = n_chunks * 80u;
    const uint32_t row_scales = hidden_dim >> group_shift;
    const uint32_t pair_off = (lane >> 1u) * 3u;
    const bool odd_lane = (lane & 1u) != 0u;
    const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(inter_dim) + out_n;
    const uint8_t* gq_ptr = w_gate_q + expert_row * static_cast<uint64_t>(row_bytes);
    const __half* gs_ptr = w_gate_s + expert_row * static_cast<uint64_t>(row_scales);
    const uint8_t* uq_ptr = w_up_q + expert_row * static_cast<uint64_t>(row_bytes);
    const __half* us_ptr = w_up_s + expert_row * static_cast<uint64_t>(row_scales);
    uint32_t p = start;
    while (p < end) {
        const uint32_t bc = (end - p >= 4u) ? 4u : (end - p);
        const uint32_t ts0 = sorted_tok_slot[p];
        const __nv_bfloat16* x0 = x + static_cast<uint64_t>(ts0 / topk) * static_cast<uint64_t>(hidden_dim);
        if (bc == 1u) {
            float ag0 = 0.0f, au0 = 0.0f;
            for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
                const uint32_t c0 = ch << 8u;
                const uint4 xv = *reinterpret_cast<const uint4*>(x0 + c0 + lane * 8u);
                float rx[8];
                rx[0] = siphon_dsl::bf16_lo(xv.x); rx[1] = siphon_dsl::bf16_hi(xv.x);
                rx[2] = siphon_dsl::bf16_lo(xv.y); rx[3] = siphon_dsl::bf16_hi(xv.y);
                rx[4] = siphon_dsl::bf16_lo(xv.z); rx[5] = siphon_dsl::bf16_hi(xv.z);
                rx[6] = siphon_dsl::bf16_lo(xv.w); rx[7] = siphon_dsl::bf16_hi(xv.w);
                if (pre_rotated == 0u) siphon_moe_cuda::fwht256_warp(rx, lane);
                const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;
                const uint8_t* g_ch = gq_ptr + static_cast<uint64_t>(ch) * 80ull;
                const uint32_t g_idx = odd_lane
                    ? ((static_cast<uint32_t>(g_ch[pair_off + 1u]) >> 4u) | (static_cast<uint32_t>(g_ch[pair_off + 2u]) << 4u))
                    : (static_cast<uint32_t>(g_ch[pair_off]) | ((static_cast<uint32_t>(g_ch[pair_off + 1u]) & 0x0fu) << 8u));
                const float g_sc = __half2float(gs_ptr[s_idx]) * 0.015625f;
                ag0 += siphon_moe_cuda::absvq_dot8(cb_u8, g_idx, g_ch[48u + lane], g_sc, rx);
                const uint8_t* u_ch = uq_ptr + static_cast<uint64_t>(ch) * 80ull;
                const uint32_t u_idx = odd_lane
                    ? ((static_cast<uint32_t>(u_ch[pair_off + 1u]) >> 4u) | (static_cast<uint32_t>(u_ch[pair_off + 2u]) << 4u))
                    : (static_cast<uint32_t>(u_ch[pair_off]) | ((static_cast<uint32_t>(u_ch[pair_off + 1u]) & 0x0fu) << 8u));
                const float u_sc = __half2float(us_ptr[s_idx]) * 0.015625f;
                au0 += siphon_moe_cuda::absvq_dot8(cb_u8, u_idx, u_ch[48u + lane], u_sc, rx);
            }
            ag0 = siphon_dsl::warp_sum_f32(ag0); au0 = siphon_dsl::warp_sum_f32(au0);
            if (lane == 0u) {
                if (swiglu_limit > 0.0f) { ag0 = fminf(ag0, swiglu_limit); au0 = fminf(fmaxf(au0, -swiglu_limit), swiglu_limit); }
                expert_hidden[static_cast<uint64_t>(ts0) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag0) * au0);
            }
        } else {
            const uint32_t ts1 = sorted_tok_slot[p + 1u];
            const uint32_t ts2 = (bc >= 3u) ? sorted_tok_slot[p + 2u] : ts0;
            const uint32_t ts3 = (bc >= 4u) ? sorted_tok_slot[p + 3u] : ts0;
            const __nv_bfloat16* x1 = x + static_cast<uint64_t>(ts1 / topk) * static_cast<uint64_t>(hidden_dim);
            const __nv_bfloat16* x2 = x + static_cast<uint64_t>(ts2 / topk) * static_cast<uint64_t>(hidden_dim);
            const __nv_bfloat16* x3 = x + static_cast<uint64_t>(ts3 / topk) * static_cast<uint64_t>(hidden_dim);
            float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
            float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
            for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
                const uint32_t c0 = ch << 8u;
                const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;
                const uint8_t* g_ch = gq_ptr + static_cast<uint64_t>(ch) * 80ull;
                const uint32_t g_idx = odd_lane
                    ? ((static_cast<uint32_t>(g_ch[pair_off + 1u]) >> 4u) | (static_cast<uint32_t>(g_ch[pair_off + 2u]) << 4u))
                    : (static_cast<uint32_t>(g_ch[pair_off]) | ((static_cast<uint32_t>(g_ch[pair_off + 1u]) & 0x0fu) << 8u));
                const float g_sc = __half2float(gs_ptr[s_idx]) * 0.015625f;
                float wg[8];
                siphon_moe_cuda::absvq_decode8(cb_u8, g_idx, g_ch[48u + lane], g_sc, wg);
                const uint8_t* u_ch = uq_ptr + static_cast<uint64_t>(ch) * 80ull;
                const uint32_t u_idx = odd_lane
                    ? ((static_cast<uint32_t>(u_ch[pair_off + 1u]) >> 4u) | (static_cast<uint32_t>(u_ch[pair_off + 2u]) << 4u))
                    : (static_cast<uint32_t>(u_ch[pair_off]) | ((static_cast<uint32_t>(u_ch[pair_off + 1u]) & 0x0fu) << 8u));
                const float u_sc = __half2float(us_ptr[s_idx]) * 0.015625f;
                float wu[8];
                siphon_moe_cuda::absvq_decode8(cb_u8, u_idx, u_ch[48u + lane], u_sc, wu);
                float rx[8];
                {
                    const uint4 xv = *reinterpret_cast<const uint4*>(x0 + c0 + lane * 8u);
                    rx[0] = siphon_dsl::bf16_lo(xv.x); rx[1] = siphon_dsl::bf16_hi(xv.x); rx[2] = siphon_dsl::bf16_lo(xv.y); rx[3] = siphon_dsl::bf16_hi(xv.y);
                    rx[4] = siphon_dsl::bf16_lo(xv.z); rx[5] = siphon_dsl::bf16_hi(xv.z); rx[6] = siphon_dsl::bf16_lo(xv.w); rx[7] = siphon_dsl::bf16_hi(xv.w);
                    if (pre_rotated == 0u) siphon_moe_cuda::fwht256_warp(rx, lane);
                    ag0 += siphon_moe_cuda::dot8_f32(wg, rx); au0 += siphon_moe_cuda::dot8_f32(wu, rx);
                }
                {
                    const uint4 xv = *reinterpret_cast<const uint4*>(x1 + c0 + lane * 8u);
                    rx[0] = siphon_dsl::bf16_lo(xv.x); rx[1] = siphon_dsl::bf16_hi(xv.x); rx[2] = siphon_dsl::bf16_lo(xv.y); rx[3] = siphon_dsl::bf16_hi(xv.y);
                    rx[4] = siphon_dsl::bf16_lo(xv.z); rx[5] = siphon_dsl::bf16_hi(xv.z); rx[6] = siphon_dsl::bf16_lo(xv.w); rx[7] = siphon_dsl::bf16_hi(xv.w);
                    if (pre_rotated == 0u) siphon_moe_cuda::fwht256_warp(rx, lane);
                    ag1 += siphon_moe_cuda::dot8_f32(wg, rx); au1 += siphon_moe_cuda::dot8_f32(wu, rx);
                }
                if (bc >= 3u) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(x2 + c0 + lane * 8u);
                    rx[0] = siphon_dsl::bf16_lo(xv.x); rx[1] = siphon_dsl::bf16_hi(xv.x); rx[2] = siphon_dsl::bf16_lo(xv.y); rx[3] = siphon_dsl::bf16_hi(xv.y);
                    rx[4] = siphon_dsl::bf16_lo(xv.z); rx[5] = siphon_dsl::bf16_hi(xv.z); rx[6] = siphon_dsl::bf16_lo(xv.w); rx[7] = siphon_dsl::bf16_hi(xv.w);
                    if (pre_rotated == 0u) siphon_moe_cuda::fwht256_warp(rx, lane);
                    ag2 += siphon_moe_cuda::dot8_f32(wg, rx); au2 += siphon_moe_cuda::dot8_f32(wu, rx);
                }
                if (bc >= 4u) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(x3 + c0 + lane * 8u);
                    rx[0] = siphon_dsl::bf16_lo(xv.x); rx[1] = siphon_dsl::bf16_hi(xv.x); rx[2] = siphon_dsl::bf16_lo(xv.y); rx[3] = siphon_dsl::bf16_hi(xv.y);
                    rx[4] = siphon_dsl::bf16_lo(xv.z); rx[5] = siphon_dsl::bf16_hi(xv.z); rx[6] = siphon_dsl::bf16_lo(xv.w); rx[7] = siphon_dsl::bf16_hi(xv.w);
                    if (pre_rotated == 0u) siphon_moe_cuda::fwht256_warp(rx, lane);
                    ag3 += siphon_moe_cuda::dot8_f32(wg, rx); au3 += siphon_moe_cuda::dot8_f32(wu, rx);
                }
            }
            ag0 = siphon_dsl::warp_sum_f32(ag0); au0 = siphon_dsl::warp_sum_f32(au0);
            ag1 = siphon_dsl::warp_sum_f32(ag1); au1 = siphon_dsl::warp_sum_f32(au1);
            if (bc >= 3u) { ag2 = siphon_dsl::warp_sum_f32(ag2); au2 = siphon_dsl::warp_sum_f32(au2); }
            if (bc >= 4u) { ag3 = siphon_dsl::warp_sum_f32(ag3); au3 = siphon_dsl::warp_sum_f32(au3); }
            if (lane == 0u) {
                if (swiglu_limit > 0.0f) {
                    ag0 = fminf(ag0, swiglu_limit); au0 = fminf(fmaxf(au0, -swiglu_limit), swiglu_limit);
                    ag1 = fminf(ag1, swiglu_limit); au1 = fminf(fmaxf(au1, -swiglu_limit), swiglu_limit);
                    if (bc >= 3u) { ag2 = fminf(ag2, swiglu_limit); au2 = fminf(fmaxf(au2, -swiglu_limit), swiglu_limit); }
                    if (bc >= 4u) { ag3 = fminf(ag3, swiglu_limit); au3 = fminf(fmaxf(au3, -swiglu_limit), swiglu_limit); }
                }
                expert_hidden[static_cast<uint64_t>(ts0) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag0) * au0);
                expert_hidden[static_cast<uint64_t>(ts1) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag1) * au1);
                if (bc >= 3u) expert_hidden[static_cast<uint64_t>(ts2) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag2) * au2);
                if (bc >= 4u) expert_hidden[static_cast<uint64_t>(ts3) * static_cast<uint64_t>(inter_dim) + out_n] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(ag3) * au3);
            }
        }
        p += bc;
    }"
        }
        _ => unreachable!("unsupported CSR Gate+Up weight encoding"),
    };
    let _ = writeln!(
        out,
        "\n// Composable MoE IR (CSR multi-token weight-reuse Gate+Up+SwiGLU, weight = {})\n\
         extern \"C\" __global__ {attrs} void {sym}(\n\
             {sig}\n\
         ) {{\n\
             const uint32_t warp_id = threadIdx.x >> 5u;\n\
             const uint32_t lane = threadIdx.x & 31u;\n\
             const uint32_t out_n = blockIdx.x * 4u + warp_id;\n\
             const uint32_t u = blockIdx.y;\n\
             if (out_n >= inter_dim || u >= num_unique_out[0] || num_tokens == 0u || topk == 0u) return;\n\
             const uint32_t expert_id = unique_expert_ids[u];\n\
             const uint32_t start = csr_offsets[u];\n\
             const uint32_t end = csr_offsets[u + 1u];\n\
         {body}\n\
         }}",
        spec.weight_enc.keyword()
    );
    [
        u32::try_from(spec.intermediate_dim.div_ceil(4))
            .unwrap_or(1)
            .max(1),
        u32::try_from(spec.top_k).unwrap_or(1).max(1),
        1,
    ]
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits zero-spill, 0-atomic, 100% deterministic CUDA CSR multi-token weight-reuse W2+Combine across NVFP4-PE, MXFP4, AbsVQ-4D256, and AbsVQ-8D4096."
)]
fn emit_expert_w2_combine_csr_cuda(
    out: &mut String,
    sym: &str,
    spec: &MoeSpec,
    sig: &str,
    attrs: &str,
) -> [u32; 3] {
    if spec.weight_enc == MoeWeightEnc::AbsVq4d256 {
        let _ = writeln!(
            out,
            "\n// Composable MoE IR (CSR multi-token T_TILE=8 weight-reuse W2+Combine, 0-atomic deterministic, weight = absvq_4d256, 1KB u32 SMEM LUT + pipelined uint4/scale prefetch)\n\
             extern \"C\" __global__ __launch_bounds__(128, 6) void {sym}(\n\
                 {sig}\n\
             ) {{\n\
                 const uint32_t t_base = blockIdx.y * 8u;\n\
                 if (t_base >= num_tokens || topk == 0u) return;\n\
                 __shared__ uint32_t s_cb[256];\n\
                 __shared__ float s_rx[4][2][128];\n\
                 __shared__ uint4 s_q[4][24];\n\
                 __shared__ uint16_t s_sc[4][16];\n\
                 __shared__ float s_tot[4][8];\n\
                 __shared__ uint32_t s_ts[8];\n\
                 __shared__ uint32_t s_lt[8];\n\
                 __shared__ uint64_t s_hoff[8];\n\
                 const uint32_t tid = threadIdx.x;\n\
                 #pragma unroll\n\
                 for (uint32_t i = tid; i < 256u; i += 128u) {{\n\
                     s_cb[i] = *reinterpret_cast<const uint32_t*>(cb_u8 + i * 4u);\n\
                 }}\n\
                 const uint32_t warp_id = tid >> 5u;\n\
                 const uint32_t lane = tid & 31u;\n\
                 if (lane < 8u) s_tot[warp_id][lane] = 0.0f;\n\
                 __syncthreads();\n\
                 const uint32_t out_d = blockIdx.x * 4u + warp_id;\n\
                 const bool d_ok = (out_d < latent_dim);\n\
                 const uint32_t tc = (num_tokens - t_base < 8u) ? (num_tokens - t_base) : 8u;\n\
                 const uint32_t n_uniq = num_unique_out[0];\n\
                 const uint32_t n_chunks = hidden_dim >> 8u;\n\
                 const bool fast_sc = (group_shift >= 6u && group_shift <= 10u);\n\
                 for (uint32_t u = 0u; u < n_uniq; ++u) {{\n\
                     const uint64_t expert_row = static_cast<uint64_t>(unique_expert_ids[u]) * static_cast<uint64_t>(latent_dim) + (d_ok ? static_cast<uint64_t>(out_d) : 0ull);\n\
                     const uint8_t* q_ptr = w2_q + expert_row * static_cast<uint64_t>(n_chunks * 96u);\n\
                     const __half* s_ptr = w2_s + expert_row * static_cast<uint64_t>(hidden_dim >> group_shift);\n\
                     const uint32_t end = csr_offsets[u + 1u];\n\
                     uint32_t p = csr_offsets[u];\n\
                     auto load_4ch_w2 = [&](uint32_t ch) {{\n\
                         if (!d_ok) return;\n\
                         if (lane < 24u) {{\n\
                             s_q[warp_id][lane] = siphon_moe_cuda::load_weight_u4(q_ptr + (ch * 96u + lane * 16u));\n\
                         }} else if (fast_sc) {{\n\
                             const uint32_t j = lane - 24u;\n\
                             const uint32_t n_sc4 = 1024u >> group_shift;\n\
                             const uint32_t s_base = (ch << 8u) >> group_shift;\n\
                             if (j < n_sc4) s_sc[warp_id][j] = siphon_moe_cuda::load_scale_u16(s_ptr + s_base + j);\n\
                             if (j + 8u < n_sc4) s_sc[warp_id][j + 8u] = siphon_moe_cuda::load_scale_u16(s_ptr + s_base + j + 8u);\n\
                         }}\n\
                     }};\n\
                     while (p < end) {{\n\
                         uint32_t bc = 0u;\n\
                         while (p < end && bc < 8u) {{\n\
                             const uint32_t ts = sorted_tok_slot[p++];\n\
                             const uint32_t tok = ts / topk;\n\
                             if (tok >= t_base && tok < t_base + tc) {{\n\
                                 if (tid == 0u) {{\n\
                                     s_ts[bc] = ts;\n\
                                     s_lt[bc] = tok - t_base;\n\
                                     s_hoff[bc] = static_cast<uint64_t>(ts) * static_cast<uint64_t>(hidden_dim);\n\
                                 }}\n\
                                 bc += 1u;\n\
                             }}\n\
                         }}\n\
                         if (bc == 0u) break;\n\
                         __syncthreads();\n\
                         if (bc == 1u) {{\n\
                             const __nv_bfloat16* h0 = expert_hidden + s_hoff[0];\n\
                             float acc0 = 0.0f;\n\
                             uint32_t ch = 0u;\n\
                             if (pre_rotated != 0u) {{\n\
                                 if (d_ok) {{\n\
                                     uint4 w_cur = make_uint4(0u, 0u, 0u, 0u);\n\
                                     if (n_chunks >= 4u && lane < 24u) w_cur = siphon_moe_cuda::load_weight_u4(q_ptr + lane * 16u);\n\
                                     for (; ch + 4u <= n_chunks; ch += 4u) {{\n\
                                         if (lane < 24u) s_q[warp_id][lane] = w_cur;\n\
                                         else if (fast_sc) {{\n\
                                             const uint32_t j = lane - 24u;\n\
                                             const uint32_t n_sc4 = 1024u >> group_shift;\n\
                                             const uint32_t s_base = (ch << 8u) >> group_shift;\n\
                                             if (j < n_sc4) s_sc[warp_id][j] = siphon_moe_cuda::load_scale_u16(s_ptr + s_base + j);\n\
                                             if (j + 8u < n_sc4) s_sc[warp_id][j + 8u] = siphon_moe_cuda::load_scale_u16(s_ptr + s_base + j + 8u);\n\
                                         }}\n\
                                         __syncwarp();\n\
                                         if (ch + 8u <= n_chunks && lane < 24u) {{\n\
                                             w_cur = siphon_moe_cuda::load_weight_u4(q_ptr + ((ch + 4u) * 96u + lane * 16u));\n\
                                         }}\n\
                                         #pragma unroll 1\n\
                                         for (uint32_t k = 0u; k < 4u; ++k) {{\n\
                                             const uint32_t c0 = (ch + k) << 8u;\n\
                                             const uint4 xv = *reinterpret_cast<const uint4*>(h0 + c0 + lane * 8u);\n\
                                             const uint8_t* sq = reinterpret_cast<const uint8_t*>(&s_q[warp_id][k * 6u]);\n\
                                             const uint32_t idxs = *reinterpret_cast<const uint16_t*>(sq + lane * 2u);\n\
                                             const uint32_t local_s = ((k << 8u) + lane * 8u) >> group_shift;\n\
                                             const float sc = fast_sc ? __half2float(__ushort_as_half(s_sc[warp_id][local_s])) : siphon_moe_cuda::load_scale_f16(s_ptr + ((c0 + lane * 8u) >> group_shift));\n\
                                             acc0 += siphon_moe_cuda::absvq_dot4x2_smem_bf16u4(s_cb, idxs & 0xffu, idxs >> 8u, sq[64u + lane], sc, xv);\n\
                                         }}\n\
                                         __syncwarp();\n\
                                     }}\n\
                                     for (; ch < n_chunks; ++ch) {{\n\
                                         if (lane < 24u) {{\n\
                                             reinterpret_cast<uint32_t*>(s_q[warp_id])[lane] = siphon_moe_cuda::load_weight_u32(q_ptr + (ch * 96u + lane * 4u));\n\
                                         }}\n\
                                         const uint32_t c0 = ch << 8u;\n\
                                         const uint4 xv = *reinterpret_cast<const uint4*>(h0 + c0 + lane * 8u);\n\
                                         __syncwarp();\n\
                                         const uint8_t* sq = reinterpret_cast<const uint8_t*>(s_q[warp_id]);\n\
                                         const uint32_t idxs = *reinterpret_cast<const uint16_t*>(sq + lane * 2u);\n\
                                         const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;\n\
                                         const float sc = siphon_moe_cuda::load_scale_f16(s_ptr + s_idx);\n\
                                         acc0 += siphon_moe_cuda::absvq_dot4x2_smem_bf16u4(s_cb, idxs & 0xffu, idxs >> 8u, sq[64u + lane], sc, xv);\n\
                                         __syncwarp();\n\
                                     }}\n\
                                 }}\n\
                             }} else {{\n\
                                 for (; ch + 4u <= n_chunks; ch += 4u) {{\n\
                                     load_4ch_w2(ch);\n\
                                     float x[8];\n\
                                     siphon_moe_cuda::load_bf16x8(h0 + ((ch + warp_id) << 8u) + lane * 8u, x);\n\
                                     siphon_moe_cuda::fwht256_warp(x, lane);\n\
                                     *reinterpret_cast<float4*>(&s_rx[warp_id][0][lane * 4u]) = make_float4(x[0], x[1], x[2], x[3]);\n\
                                     *reinterpret_cast<float4*>(&s_rx[warp_id][1][lane * 4u]) = make_float4(x[4], x[5], x[6], x[7]);\n\
                                     __syncthreads();\n\
                                     if (d_ok) {{\n\
                                         #pragma unroll 1\n\
                                         for (uint32_t k = 0u; k < 4u; ++k) {{\n\
                                             const float4 r0 = *reinterpret_cast<const float4*>(&s_rx[k][0][lane * 4u]);\n\
                                             const float4 r1 = *reinterpret_cast<const float4*>(&s_rx[k][1][lane * 4u]);\n\
                                             x[0] = r0.x; x[1] = r0.y; x[2] = r0.z; x[3] = r0.w;\n\
                                             x[4] = r1.x; x[5] = r1.y; x[6] = r1.z; x[7] = r1.w;\n\
                                             const uint8_t* sq = reinterpret_cast<const uint8_t*>(&s_q[warp_id][k * 6u]);\n\
                                             const uint32_t idxs = *reinterpret_cast<const uint16_t*>(sq + lane * 2u);\n\
                                             const uint32_t local_s = ((k << 8u) + lane * 8u) >> group_shift;\n\
                                             const float sc = fast_sc ? __half2float(__ushort_as_half(s_sc[warp_id][local_s])) : siphon_moe_cuda::load_scale_f16(s_ptr + ((((ch + k) << 8u) + lane * 8u) >> group_shift));\n\
                                             acc0 += siphon_moe_cuda::absvq_dot4x2_smem(s_cb, idxs & 0xffu, idxs >> 8u, sq[64u + lane], sc, x);\n\
                                         }}\n\
                                     }}\n\
                                     __syncthreads();\n\
                                 }}\n\
                                 if (d_ok) {{\n\
                                     for (; ch < n_chunks; ++ch) {{\n\
                                         if (lane < 24u) {{\n\
                                             reinterpret_cast<uint32_t*>(s_q[warp_id])[lane] = siphon_moe_cuda::load_weight_u32(q_ptr + (ch * 96u + lane * 4u));\n\
                                         }}\n\
                                         const uint32_t c0 = ch << 8u;\n\
                                         float x[8];\n\
                                         siphon_moe_cuda::load_bf16x8(h0 + c0 + lane * 8u, x);\n\
                                         siphon_moe_cuda::fwht256_warp(x, lane);\n\
                                         __syncwarp();\n\
                                         const uint8_t* sq = reinterpret_cast<const uint8_t*>(s_q[warp_id]);\n\
                                         const uint32_t idxs = *reinterpret_cast<const uint16_t*>(sq + lane * 2u);\n\
                                         const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;\n\
                                         const float sc = siphon_moe_cuda::load_scale_f16(s_ptr + s_idx);\n\
                                         acc0 += siphon_moe_cuda::absvq_dot4x2_smem(s_cb, idxs & 0xffu, idxs >> 8u, sq[64u + lane], sc, x);\n\
                                         __syncwarp();\n\
                                     }}\n\
                                 }}\n\
                             }}\n\
                             if (d_ok) {{\n\
                                 acc0 = siphon_dsl::warp_sum_f32(acc0);\n\
                                 if (lane == 0u) s_tot[warp_id][s_lt[0]] = fmaf(acc0, topk_weights[s_ts[0]], s_tot[warp_id][s_lt[0]]);\n\
                             }}\n\
                         }} else {{\n\
                             float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f, acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;\n\
                             if (pre_rotated != 0u) {{\n\
                                 if (d_ok) {{\n\
                                     auto accum_chunk_prerot = [&](const uint8_t* sq, float sc, uint32_t c0) {{\n\
                                         const uint32_t col = c0 + lane * 8u;\n\
                                         const uint32_t idxs = *reinterpret_cast<const uint16_t*>(sq + lane * 2u);\n\
                                         float wv[8];\n\
                                         siphon_moe_cuda::absvq_decode4x2_smem(s_cb, idxs & 0xffu, idxs >> 8u, sq[64u + lane], sc, wv);\n\
                                         acc0 += siphon_moe_cuda::dot8_f32_bf16u4(wv, *reinterpret_cast<const uint4*>(expert_hidden + s_hoff[0] + col));\n\
                                         acc1 += siphon_moe_cuda::dot8_f32_bf16u4(wv, *reinterpret_cast<const uint4*>(expert_hidden + s_hoff[1] + col));\n\
                                         if (bc >= 3u) acc2 += siphon_moe_cuda::dot8_f32_bf16u4(wv, *reinterpret_cast<const uint4*>(expert_hidden + s_hoff[2] + col));\n\
                                         if (bc >= 4u) acc3 += siphon_moe_cuda::dot8_f32_bf16u4(wv, *reinterpret_cast<const uint4*>(expert_hidden + s_hoff[3] + col));\n\
                                         if (bc >= 5u) acc4 += siphon_moe_cuda::dot8_f32_bf16u4(wv, *reinterpret_cast<const uint4*>(expert_hidden + s_hoff[4] + col));\n\
                                         if (bc >= 6u) acc5 += siphon_moe_cuda::dot8_f32_bf16u4(wv, *reinterpret_cast<const uint4*>(expert_hidden + s_hoff[5] + col));\n\
                                         if (bc >= 7u) acc6 += siphon_moe_cuda::dot8_f32_bf16u4(wv, *reinterpret_cast<const uint4*>(expert_hidden + s_hoff[6] + col));\n\
                                         if (bc >= 8u) acc7 += siphon_moe_cuda::dot8_f32_bf16u4(wv, *reinterpret_cast<const uint4*>(expert_hidden + s_hoff[7] + col));\n\
                                     }};\n\
                                     uint32_t ch = 0u;\n\
                                     for (; ch + 4u <= n_chunks; ch += 4u) {{\n\
                                         load_4ch_w2(ch);\n\
                                         __syncwarp();\n\
                                         #pragma unroll 1\n\
                                         for (uint32_t k = 0u; k < 4u; ++k) {{\n\
                                             const uint32_t local_s = ((k << 8u) + lane * 8u) >> group_shift;\n\
                                             const float sc = fast_sc ? __half2float(__ushort_as_half(s_sc[warp_id][local_s])) : siphon_moe_cuda::load_scale_f16(s_ptr + ((((ch + k) << 8u) + lane * 8u) >> group_shift));\n\
                                             accum_chunk_prerot(reinterpret_cast<const uint8_t*>(&s_q[warp_id][k * 6u]), sc, (ch + k) << 8u);\n\
                                         }}\n\
                                         __syncwarp();\n\
                                     }}\n\
                                     for (; ch < n_chunks; ++ch) {{\n\
                                         if (lane < 24u) {{\n\
                                             reinterpret_cast<uint32_t*>(s_q[warp_id])[lane] = siphon_moe_cuda::load_weight_u32(q_ptr + (ch * 96u + lane * 4u));\n\
                                         }}\n\
                                         __syncwarp();\n\
                                         const float sc = siphon_moe_cuda::load_scale_f16(s_ptr + (((ch << 8u) + lane * 8u) >> group_shift));\n\
                                         accum_chunk_prerot(reinterpret_cast<const uint8_t*>(s_q[warp_id]), sc, ch << 8u);\n\
                                         __syncwarp();\n\
                                     }}\n\
                                 }}\n\
                             }} else {{\n\
                                 auto accum_chunk_rot = [&](const uint8_t* sq, uint32_t c0) {{\n\
                                     for (uint32_t tb = 0u; tb < bc; tb += 4u) {{\n\
                                         if (tb + warp_id < bc) {{\n\
                                             float x[8];\n\
                                             const uint64_t h_off = static_cast<uint64_t>(s_ts[tb + warp_id]) * static_cast<uint64_t>(hidden_dim) + c0 + lane * 8u;\n\
                                             siphon_moe_cuda::load_bf16x8(expert_hidden + h_off, x);\n\
                                             siphon_moe_cuda::fwht256_warp(x, lane);\n\
                                             *reinterpret_cast<float4*>(&s_rx[warp_id][0][lane * 4u]) = make_float4(x[0], x[1], x[2], x[3]);\n\
                                             *reinterpret_cast<float4*>(&s_rx[warp_id][1][lane * 4u]) = make_float4(x[4], x[5], x[6], x[7]);\n\
                                         }}\n\
                                         __syncthreads();\n\
                                         if (d_ok) {{\n\
                                             const uint32_t idxs = *reinterpret_cast<const uint16_t*>(sq + lane * 2u);\n\
                                             const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;\n\
                                             float wv[8];\n\
                                             siphon_moe_cuda::absvq_decode4x2_smem(s_cb, idxs & 0xffu, idxs >> 8u, sq[64u + lane], siphon_moe_cuda::load_scale_f16(s_ptr + s_idx), wv);\n\
                                             auto dot_s_rx = [&](uint32_t slot_w) -> float {{\n\
                                                 const float4 r0 = *reinterpret_cast<const float4*>(&s_rx[slot_w][0][lane * 4u]);\n\
                                                 const float4 r1 = *reinterpret_cast<const float4*>(&s_rx[slot_w][1][lane * 4u]);\n\
                                                 float s0 = wv[0] * r0.x, s1 = wv[1] * r0.y, s2 = wv[2] * r0.z, s3 = wv[3] * r0.w;\n\
                                                 s0 = fmaf(wv[4], r1.x, s0); s1 = fmaf(wv[5], r1.y, s1);\n\
                                                 s2 = fmaf(wv[6], r1.z, s2); s3 = fmaf(wv[7], r1.w, s3);\n\
                                                 return (s0 + s1) + (s2 + s3);\n\
                                             }};\n\
                                             if (tb == 0u) {{\n\
                                                 acc0 += dot_s_rx(0u);\n\
                                                 acc1 += dot_s_rx(1u);\n\
                                                 if (bc >= 3u) acc2 += dot_s_rx(2u);\n\
                                                 if (bc >= 4u) acc3 += dot_s_rx(3u);\n\
                                             }} else {{\n\
                                                 acc4 += dot_s_rx(0u);\n\
                                                 if (bc >= 6u) acc5 += dot_s_rx(1u);\n\
                                                 if (bc >= 7u) acc6 += dot_s_rx(2u);\n\
                                                 if (bc >= 8u) acc7 += dot_s_rx(3u);\n\
                                             }}\n\
                                         }}\n\
                                         __syncthreads();\n\
                                     }}\n\
                                 }};\n\
                                 uint32_t ch = 0u;\n\
                                 for (; ch + 4u <= n_chunks; ch += 4u) {{\n\
                                     load_4ch_w2(ch);\n\
                                     __syncwarp();\n\
                                     #pragma unroll 1\n\
                                     for (uint32_t k = 0u; k < 4u; ++k) {{\n\
                                         accum_chunk_rot(reinterpret_cast<const uint8_t*>(&s_q[warp_id][k * 6u]), (ch + k) << 8u);\n\
                                     }}\n\
                                 }}\n\
                                 for (; ch < n_chunks; ++ch) {{\n\
                                     if (d_ok && lane < 24u) {{\n\
                                         reinterpret_cast<uint32_t*>(s_q[warp_id])[lane] = siphon_moe_cuda::load_weight_u32(q_ptr + (ch * 96u + lane * 4u));\n\
                                     }}\n\
                                     __syncwarp();\n\
                                     accum_chunk_rot(reinterpret_cast<const uint8_t*>(s_q[warp_id]), ch << 8u);\n\
                                 }}\n\
                             }}\n\
                             if (d_ok) {{\n\
                                 auto finish_tok = [&](uint32_t ti, float acc) {{\n\
                                     acc = siphon_dsl::warp_sum_f32(acc);\n\
                                     if (lane == 0u) {{\n\
                                         const uint32_t ts = s_ts[ti];\n\
                                         const uint32_t lt = s_lt[ti];\n\
                                         s_tot[warp_id][lt] = fmaf(acc, topk_weights[ts], s_tot[warp_id][lt]);\n\
                                     }}\n\
                                 }};\n\
                                 finish_tok(0u, acc0);\n\
                                 finish_tok(1u, acc1);\n\
                                 if (bc >= 3u) finish_tok(2u, acc2);\n\
                                 if (bc >= 4u) finish_tok(3u, acc3);\n\
                                 if (bc >= 5u) finish_tok(4u, acc4);\n\
                                 if (bc >= 6u) finish_tok(5u, acc5);\n\
                                 if (bc >= 7u) finish_tok(6u, acc6);\n\
                                 if (bc >= 8u) finish_tok(7u, acc7);\n\
                             }}\n\
                         }}\n\
                         __syncthreads();\n\
                     }}\n\
                 }}\n\
                 if (!d_ok) return;\n\
                 __syncwarp();\n\
                 if (lane < tc) {{\n\
                     latent_out[static_cast<uint64_t>(t_base + lane) * static_cast<uint64_t>(latent_dim) + out_d] = __float2bfloat16_rn(s_tot[warp_id][lane]);\n\
                 }}\n\
             }}"
        );
        return [
            u32::try_from(spec.hidden_dim.div_ceil(4))
                .unwrap_or(1)
                .max(1),
            1,
            1,
        ];
    }
    let body = match spec.weight_enc {
        MoeWeightEnc::Nvfp4Pe => {
            r"    const uint32_t n_blocks16 = hidden_dim >> 4u;
    const uint32_t row_q_bytes = hidden_dim >> 1u;
    for (uint32_t u = 0u; u < n_uniq; ++u) {
        const uint32_t expert_id = unique_expert_ids[u];
        const uint32_t start = csr_offsets[u];
        const uint32_t end = csr_offsets[u + 1u];
        const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(latent_dim) + out_d;
        const uint8_t* q_ptr = w2_q + expert_row * static_cast<uint64_t>(row_q_bytes);
        const uint8_t* s_ptr = w2_s + expert_row * static_cast<uint64_t>(n_blocks16);
        const float gs = w_gs2[expert_id];
        uint32_t p = start;
        while (p < end) {
            uint32_t ts0 = 0u, ts1 = 0u, ts2 = 0u, ts3 = 0u;
            uint32_t lt0 = 0u, lt1 = 0u, lt2 = 0u, lt3 = 0u;
            uint32_t bc = 0u;
            while (p < end && bc < 4u) {
                const uint32_t ts = sorted_tok_slot[p++];
                const uint32_t tok = ts / topk;
                if (tok >= t_base && tok < t_end) {
                    const uint32_t lt = tok - t_base;
                    if (bc == 0u) { ts0 = ts; lt0 = lt; }
                    else if (bc == 1u) { ts1 = ts; lt1 = lt; }
                    else if (bc == 2u) { ts2 = ts; lt2 = lt; }
                    else { ts3 = ts; lt3 = lt; }
                    bc += 1u;
                }
            }
            if (bc == 0u) break;
            const __nv_bfloat16* h0 = expert_hidden + static_cast<uint64_t>(ts0) * static_cast<uint64_t>(hidden_dim);
            if (bc == 1u) {
                float acc0 = 0.0f;
                for (uint32_t b = lane; b < n_blocks16; b += 32u) {
                    const float sc = siphon_dsl::e4m3_to_f32(s_ptr[b]);
                    const uint2 q8 = *reinterpret_cast<const uint2*>(q_ptr + (b << 3u));
                    const uint32_t* hp0 = reinterpret_cast<const uint32_t*>(h0 + (b << 4u));
                    acc0 = fmaf(siphon_dsl::dot16_e2m1_bf16(hp0, q8.x, q8.y), sc, acc0);
                }
                acc0 = siphon_dsl::warp_sum_f32(acc0);
                if (lane == 0u) s_tot[warp_id][lt0] = fmaf(acc0, topk_weights[ts0] * gs, s_tot[warp_id][lt0]);
            } else {
                const __nv_bfloat16* h1 = expert_hidden + static_cast<uint64_t>(ts1) * static_cast<uint64_t>(hidden_dim);
                const __nv_bfloat16* h2 = expert_hidden + static_cast<uint64_t>(ts2) * static_cast<uint64_t>(hidden_dim);
                const __nv_bfloat16* h3 = expert_hidden + static_cast<uint64_t>(ts3) * static_cast<uint64_t>(hidden_dim);
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                for (uint32_t b = lane; b < n_blocks16; b += 32u) {
                    const float sc = siphon_dsl::e4m3_to_f32(s_ptr[b]);
                    const uint2 q8 = *reinterpret_cast<const uint2*>(q_ptr + (b << 3u));
                    const uint32_t off = b << 4u;
                    acc0 = fmaf(siphon_dsl::dot16_e2m1_bf16(reinterpret_cast<const uint32_t*>(h0 + off), q8.x, q8.y), sc, acc0);
                    acc1 = fmaf(siphon_dsl::dot16_e2m1_bf16(reinterpret_cast<const uint32_t*>(h1 + off), q8.x, q8.y), sc, acc1);
                    if (bc >= 3u) acc2 = fmaf(siphon_dsl::dot16_e2m1_bf16(reinterpret_cast<const uint32_t*>(h2 + off), q8.x, q8.y), sc, acc2);
                    if (bc >= 4u) acc3 = fmaf(siphon_dsl::dot16_e2m1_bf16(reinterpret_cast<const uint32_t*>(h3 + off), q8.x, q8.y), sc, acc3);
                }
                acc0 = siphon_dsl::warp_sum_f32(acc0);
                acc1 = siphon_dsl::warp_sum_f32(acc1);
                if (bc >= 3u) acc2 = siphon_dsl::warp_sum_f32(acc2);
                if (bc >= 4u) acc3 = siphon_dsl::warp_sum_f32(acc3);
                if (lane == 0u) {
                    s_tot[warp_id][lt0] = fmaf(acc0, topk_weights[ts0] * gs, s_tot[warp_id][lt0]);
                    s_tot[warp_id][lt1] = fmaf(acc1, topk_weights[ts1] * gs, s_tot[warp_id][lt1]);
                    if (bc >= 3u) s_tot[warp_id][lt2] = fmaf(acc2, topk_weights[ts2] * gs, s_tot[warp_id][lt2]);
                    if (bc >= 4u) s_tot[warp_id][lt3] = fmaf(acc3, topk_weights[ts3] * gs, s_tot[warp_id][lt3]);
                }
            }
        }
    }"
        }
        MoeWeightEnc::Mxfp4 => {
            r"    const uint32_t n_blocks = hidden_dim >> 5u;
    const uint32_t row_q_bytes = hidden_dim >> 1u;
    const uint32_t lane_blk16 = lane >> 1u;
    const uint32_t lane_half = lane & 1u;
    for (uint32_t u = 0u; u < n_uniq; ++u) {
        const uint32_t expert_id = unique_expert_ids[u];
        const uint32_t start = csr_offsets[u];
        const uint32_t end = csr_offsets[u + 1u];
        const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(latent_dim) + out_d;
        const uint8_t* q_ptr = w2_q + expert_row * static_cast<uint64_t>(row_q_bytes);
        const uint8_t* s_ptr = w2_s + expert_row * static_cast<uint64_t>(n_blocks);
        uint32_t p = start;
        while (p < end) {
            uint32_t ts0 = 0u, ts1 = 0u, ts2 = 0u, ts3 = 0u;
            uint32_t lt0 = 0u, lt1 = 0u, lt2 = 0u, lt3 = 0u;
            uint32_t bc = 0u;
            while (p < end && bc < 4u) {
                const uint32_t ts = sorted_tok_slot[p++];
                const uint32_t tok = ts / topk;
                if (tok >= t_base && tok < t_end) {
                    const uint32_t lt = tok - t_base;
                    if (bc == 0u) { ts0 = ts; lt0 = lt; }
                    else if (bc == 1u) { ts1 = ts; lt1 = lt; }
                    else if (bc == 2u) { ts2 = ts; lt2 = lt; }
                    else { ts3 = ts; lt3 = lt; }
                    bc += 1u;
                }
            }
            if (bc == 0u) break;
            const __nv_bfloat16* h0 = expert_hidden + static_cast<uint64_t>(ts0) * static_cast<uint64_t>(hidden_dim);
            if (bc == 1u) {
                float acc0 = 0.0f;
                uint32_t b0 = 0u;
                for (; b0 + 16u <= n_blocks; b0 += 16u) {
                    const uint32_t b = b0 + lane_blk16;
                    const float sc = siphon_moe_cuda::e8m0_to_float(s_ptr[b]);
                    const uint2 q8 = *reinterpret_cast<const uint2*>(q_ptr + (b << 4u) + (lane_half << 3u));
                    const uint32_t* hp0 = reinterpret_cast<const uint32_t*>(h0 + (b << 5u) + (lane_half << 4u));
                    acc0 = fmaf(siphon_dsl::dot16_e2m1_bf16(hp0, q8.x, q8.y), sc, acc0);
                }
                for (uint32_t b = b0; b < n_blocks; ++b) {
                    const float sc = siphon_moe_cuda::e8m0_to_float(s_ptr[b]);
                    const float2 wf = siphon_dsl::e2m1x2_to_float2(q_ptr[(b << 4u) + (lane >> 1u)]);
                    const float wv = ((lane & 1u) == 0u) ? wf.x : wf.y;
                    acc0 = fmaf(wv * __bfloat162float(h0[(b << 5u) + lane]), sc, acc0);
                }
                acc0 = siphon_dsl::warp_sum_f32(acc0);
                if (lane == 0u) s_tot[warp_id][lt0] = fmaf(acc0, topk_weights[ts0], s_tot[warp_id][lt0]);
            } else {
                const __nv_bfloat16* h1 = expert_hidden + static_cast<uint64_t>(ts1) * static_cast<uint64_t>(hidden_dim);
                const __nv_bfloat16* h2 = expert_hidden + static_cast<uint64_t>(ts2) * static_cast<uint64_t>(hidden_dim);
                const __nv_bfloat16* h3 = expert_hidden + static_cast<uint64_t>(ts3) * static_cast<uint64_t>(hidden_dim);
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                uint32_t b0 = 0u;
                for (; b0 + 16u <= n_blocks; b0 += 16u) {
                    const uint32_t b = b0 + lane_blk16;
                    const float sc = siphon_moe_cuda::e8m0_to_float(s_ptr[b]);
                    const uint2 q8 = *reinterpret_cast<const uint2*>(q_ptr + (b << 4u) + (lane_half << 3u));
                    const uint32_t off = (b << 5u) + (lane_half << 4u);
                    acc0 = fmaf(siphon_dsl::dot16_e2m1_bf16(reinterpret_cast<const uint32_t*>(h0 + off), q8.x, q8.y), sc, acc0);
                    acc1 = fmaf(siphon_dsl::dot16_e2m1_bf16(reinterpret_cast<const uint32_t*>(h1 + off), q8.x, q8.y), sc, acc1);
                    if (bc >= 3u) acc2 = fmaf(siphon_dsl::dot16_e2m1_bf16(reinterpret_cast<const uint32_t*>(h2 + off), q8.x, q8.y), sc, acc2);
                    if (bc >= 4u) acc3 = fmaf(siphon_dsl::dot16_e2m1_bf16(reinterpret_cast<const uint32_t*>(h3 + off), q8.x, q8.y), sc, acc3);
                }
                for (uint32_t b = b0; b < n_blocks; ++b) {
                    const float sc = siphon_moe_cuda::e8m0_to_float(s_ptr[b]);
                    const float2 wf = siphon_dsl::e2m1x2_to_float2(q_ptr[(b << 4u) + (lane >> 1u)]);
                    const float wv = ((lane & 1u) == 0u) ? wf.x : wf.y;
                    const uint32_t idx = (b << 5u) + lane;
                    acc0 = fmaf(wv * __bfloat162float(h0[idx]), sc, acc0);
                    acc1 = fmaf(wv * __bfloat162float(h1[idx]), sc, acc1);
                    if (bc >= 3u) acc2 = fmaf(wv * __bfloat162float(h2[idx]), sc, acc2);
                    if (bc >= 4u) acc3 = fmaf(wv * __bfloat162float(h3[idx]), sc, acc3);
                }
                acc0 = siphon_dsl::warp_sum_f32(acc0);
                acc1 = siphon_dsl::warp_sum_f32(acc1);
                if (bc >= 3u) acc2 = siphon_dsl::warp_sum_f32(acc2);
                if (bc >= 4u) acc3 = siphon_dsl::warp_sum_f32(acc3);
                if (lane == 0u) {
                    s_tot[warp_id][lt0] = fmaf(acc0, topk_weights[ts0], s_tot[warp_id][lt0]);
                    s_tot[warp_id][lt1] = fmaf(acc1, topk_weights[ts1], s_tot[warp_id][lt1]);
                    if (bc >= 3u) s_tot[warp_id][lt2] = fmaf(acc2, topk_weights[ts2], s_tot[warp_id][lt2]);
                    if (bc >= 4u) s_tot[warp_id][lt3] = fmaf(acc3, topk_weights[ts3], s_tot[warp_id][lt3]);
                }
            }
        }
    }"
        }
        MoeWeightEnc::AbsVq4d256 => {
            r"    const uint32_t n_chunks = hidden_dim >> 8u;
    const uint32_t row_bytes = n_chunks * 96u;
    const uint32_t row_scales = hidden_dim >> group_shift;
    for (uint32_t u = 0u; u < n_uniq; ++u) {
        const uint32_t expert_id = unique_expert_ids[u];
        const uint32_t start = csr_offsets[u];
        const uint32_t end = csr_offsets[u + 1u];
        const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(latent_dim) + out_d;
        const uint8_t* q_ptr = w2_q + expert_row * static_cast<uint64_t>(row_bytes);
        const __half* s_ptr = w2_s + expert_row * static_cast<uint64_t>(row_scales);
        uint32_t p = start;
        while (p < end) {
            uint32_t ts0 = 0u, ts1 = 0u, ts2 = 0u, ts3 = 0u;
            uint32_t lt0 = 0u, lt1 = 0u, lt2 = 0u, lt3 = 0u;
            uint32_t bc = 0u;
            while (p < end && bc < 4u) {
                const uint32_t ts = sorted_tok_slot[p++];
                const uint32_t tok = ts / topk;
                if (tok >= t_base && tok < t_end) {
                    const uint32_t lt = tok - t_base;
                    if (bc == 0u) { ts0 = ts; lt0 = lt; }
                    else if (bc == 1u) { ts1 = ts; lt1 = lt; }
                    else if (bc == 2u) { ts2 = ts; lt2 = lt; }
                    else { ts3 = ts; lt3 = lt; }
                    bc += 1u;
                }
            }
            if (bc == 0u) break;
            const __nv_bfloat16* h0 = expert_hidden + static_cast<uint64_t>(ts0) * static_cast<uint64_t>(hidden_dim);
            if (bc == 1u) {
                float acc0 = 0.0f;
                for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
                    const uint32_t c0 = ch << 8u;
                    const uint4 hv = *reinterpret_cast<const uint4*>(h0 + c0 + lane * 8u);
                    float x[8];
                    x[0] = siphon_dsl::bf16_lo(hv.x); x[1] = siphon_dsl::bf16_hi(hv.x);
                    x[2] = siphon_dsl::bf16_lo(hv.y); x[3] = siphon_dsl::bf16_hi(hv.y);
                    x[4] = siphon_dsl::bf16_lo(hv.z); x[5] = siphon_dsl::bf16_hi(hv.z);
                    x[6] = siphon_dsl::bf16_lo(hv.w); x[7] = siphon_dsl::bf16_hi(hv.w);
                    if (pre_rotated == 0u) siphon_moe_cuda::fwht256_warp(x, lane);
                    const uint8_t* ch_q = q_ptr + static_cast<uint64_t>(ch) * 96ull;
                    const uint32_t idxs = *reinterpret_cast<const uint16_t*>(ch_q + lane * 2u);
                    const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;
                    const float sc64 = __half2float(s_ptr[s_idx]) * 0.015625f;
                    acc0 += siphon_moe_cuda::absvq_dot4x2(cb_u8, idxs & 0xffu, idxs >> 8u, ch_q[64u + lane], sc64, x);
                }
                acc0 = siphon_dsl::warp_sum_f32(acc0);
                if (lane == 0u) s_tot[warp_id][lt0] = fmaf(acc0, topk_weights[ts0], s_tot[warp_id][lt0]);
            } else {
                const __nv_bfloat16* h1 = expert_hidden + static_cast<uint64_t>(ts1) * static_cast<uint64_t>(hidden_dim);
                const __nv_bfloat16* h2 = expert_hidden + static_cast<uint64_t>(ts2) * static_cast<uint64_t>(hidden_dim);
                const __nv_bfloat16* h3 = expert_hidden + static_cast<uint64_t>(ts3) * static_cast<uint64_t>(hidden_dim);
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
                    const uint32_t c0 = ch << 8u;
                    const uint8_t* ch_q = q_ptr + static_cast<uint64_t>(ch) * 96ull;
                    const uint32_t idxs = *reinterpret_cast<const uint16_t*>(ch_q + lane * 2u);
                    const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;
                    const float sc64 = __half2float(s_ptr[s_idx]) * 0.015625f;
                    float wv[8];
                    siphon_moe_cuda::absvq_decode4x2(cb_u8, idxs & 0xffu, idxs >> 8u, ch_q[64u + lane], sc64, wv);
                    float x[8];
                    {
                        const uint4 hv = *reinterpret_cast<const uint4*>(h0 + c0 + lane * 8u);
                        x[0] = siphon_dsl::bf16_lo(hv.x); x[1] = siphon_dsl::bf16_hi(hv.x); x[2] = siphon_dsl::bf16_lo(hv.y); x[3] = siphon_dsl::bf16_hi(hv.y);
                        x[4] = siphon_dsl::bf16_lo(hv.z); x[5] = siphon_dsl::bf16_hi(hv.z); x[6] = siphon_dsl::bf16_lo(hv.w); x[7] = siphon_dsl::bf16_hi(hv.w);
                        if (pre_rotated == 0u) siphon_moe_cuda::fwht256_warp(x, lane);
                        acc0 += siphon_moe_cuda::dot8_f32(wv, x);
                    }
                    {
                        const uint4 hv = *reinterpret_cast<const uint4*>(h1 + c0 + lane * 8u);
                        x[0] = siphon_dsl::bf16_lo(hv.x); x[1] = siphon_dsl::bf16_hi(hv.x); x[2] = siphon_dsl::bf16_lo(hv.y); x[3] = siphon_dsl::bf16_hi(hv.y);
                        x[4] = siphon_dsl::bf16_lo(hv.z); x[5] = siphon_dsl::bf16_hi(hv.z); x[6] = siphon_dsl::bf16_lo(hv.w); x[7] = siphon_dsl::bf16_hi(hv.w);
                        if (pre_rotated == 0u) siphon_moe_cuda::fwht256_warp(x, lane);
                        acc1 += siphon_moe_cuda::dot8_f32(wv, x);
                    }
                    if (bc >= 3u) {
                        const uint4 hv = *reinterpret_cast<const uint4*>(h2 + c0 + lane * 8u);
                        x[0] = siphon_dsl::bf16_lo(hv.x); x[1] = siphon_dsl::bf16_hi(hv.x); x[2] = siphon_dsl::bf16_lo(hv.y); x[3] = siphon_dsl::bf16_hi(hv.y);
                        x[4] = siphon_dsl::bf16_lo(hv.z); x[5] = siphon_dsl::bf16_hi(hv.z); x[6] = siphon_dsl::bf16_lo(hv.w); x[7] = siphon_dsl::bf16_hi(hv.w);
                        if (pre_rotated == 0u) siphon_moe_cuda::fwht256_warp(x, lane);
                        acc2 += siphon_moe_cuda::dot8_f32(wv, x);
                    }
                    if (bc >= 4u) {
                        const uint4 hv = *reinterpret_cast<const uint4*>(h3 + c0 + lane * 8u);
                        x[0] = siphon_dsl::bf16_lo(hv.x); x[1] = siphon_dsl::bf16_hi(hv.x); x[2] = siphon_dsl::bf16_lo(hv.y); x[3] = siphon_dsl::bf16_hi(hv.y);
                        x[4] = siphon_dsl::bf16_lo(hv.z); x[5] = siphon_dsl::bf16_hi(hv.z); x[6] = siphon_dsl::bf16_lo(hv.w); x[7] = siphon_dsl::bf16_hi(hv.w);
                        if (pre_rotated == 0u) siphon_moe_cuda::fwht256_warp(x, lane);
                        acc3 += siphon_moe_cuda::dot8_f32(wv, x);
                    }
                }
                acc0 = siphon_dsl::warp_sum_f32(acc0);
                acc1 = siphon_dsl::warp_sum_f32(acc1);
                if (bc >= 3u) acc2 = siphon_dsl::warp_sum_f32(acc2);
                if (bc >= 4u) acc3 = siphon_dsl::warp_sum_f32(acc3);
                if (lane == 0u) {
                    s_tot[warp_id][lt0] = fmaf(acc0, topk_weights[ts0], s_tot[warp_id][lt0]);
                    s_tot[warp_id][lt1] = fmaf(acc1, topk_weights[ts1], s_tot[warp_id][lt1]);
                    if (bc >= 3u) s_tot[warp_id][lt2] = fmaf(acc2, topk_weights[ts2], s_tot[warp_id][lt2]);
                    if (bc >= 4u) s_tot[warp_id][lt3] = fmaf(acc3, topk_weights[ts3], s_tot[warp_id][lt3]);
                }
            }
        }
    }"
        }
        MoeWeightEnc::AbsVq4096 => {
            r"    const uint32_t n_chunks = hidden_dim >> 8u;
    const uint32_t row_bytes = n_chunks * 80u;
    const uint32_t row_scales = hidden_dim >> group_shift;
    const uint32_t pair_off = (lane >> 1u) * 3u;
    const bool odd_lane = (lane & 1u) != 0u;
    for (uint32_t u = 0u; u < n_uniq; ++u) {
        const uint32_t expert_id = unique_expert_ids[u];
        const uint32_t start = csr_offsets[u];
        const uint32_t end = csr_offsets[u + 1u];
        const uint64_t expert_row = static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(latent_dim) + out_d;
        const uint8_t* q_ptr = w2_q + expert_row * static_cast<uint64_t>(row_bytes);
        const __half* s_ptr = w2_s + expert_row * static_cast<uint64_t>(row_scales);
        uint32_t p = start;
        while (p < end) {
            uint32_t ts0 = 0u, ts1 = 0u, ts2 = 0u, ts3 = 0u;
            uint32_t lt0 = 0u, lt1 = 0u, lt2 = 0u, lt3 = 0u;
            uint32_t bc = 0u;
            while (p < end && bc < 4u) {
                const uint32_t ts = sorted_tok_slot[p++];
                const uint32_t tok = ts / topk;
                if (tok >= t_base && tok < t_end) {
                    const uint32_t lt = tok - t_base;
                    if (bc == 0u) { ts0 = ts; lt0 = lt; }
                    else if (bc == 1u) { ts1 = ts; lt1 = lt; }
                    else if (bc == 2u) { ts2 = ts; lt2 = lt; }
                    else { ts3 = ts; lt3 = lt; }
                    bc += 1u;
                }
            }
            if (bc == 0u) break;
            const __nv_bfloat16* h0 = expert_hidden + static_cast<uint64_t>(ts0) * static_cast<uint64_t>(hidden_dim);
            if (bc == 1u) {
                float acc0 = 0.0f;
                for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
                    const uint32_t c0 = ch << 8u;
                    const uint4 hv = *reinterpret_cast<const uint4*>(h0 + c0 + lane * 8u);
                    float x[8];
                    x[0] = siphon_dsl::bf16_lo(hv.x); x[1] = siphon_dsl::bf16_hi(hv.x);
                    x[2] = siphon_dsl::bf16_lo(hv.y); x[3] = siphon_dsl::bf16_hi(hv.y);
                    x[4] = siphon_dsl::bf16_lo(hv.z); x[5] = siphon_dsl::bf16_hi(hv.z);
                    x[6] = siphon_dsl::bf16_lo(hv.w); x[7] = siphon_dsl::bf16_hi(hv.w);
                    if (pre_rotated == 0u) siphon_moe_cuda::fwht256_warp(x, lane);
                    const uint8_t* ch_q = q_ptr + static_cast<uint64_t>(ch) * 80ull;
                    const uint32_t idx = odd_lane
                        ? ((static_cast<uint32_t>(ch_q[pair_off + 1u]) >> 4u) | (static_cast<uint32_t>(ch_q[pair_off + 2u]) << 4u))
                        : (static_cast<uint32_t>(ch_q[pair_off]) | ((static_cast<uint32_t>(ch_q[pair_off + 1u]) & 0x0fu) << 8u));
                    const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;
                    const float sc64 = __half2float(s_ptr[s_idx]) * 0.015625f;
                    acc0 += siphon_moe_cuda::absvq_dot8(cb_u8, idx, ch_q[48u + lane], sc64, x);
                }
                acc0 = siphon_dsl::warp_sum_f32(acc0);
                if (lane == 0u) s_tot[warp_id][lt0] = fmaf(acc0, topk_weights[ts0], s_tot[warp_id][lt0]);
            } else {
                const __nv_bfloat16* h1 = expert_hidden + static_cast<uint64_t>(ts1) * static_cast<uint64_t>(hidden_dim);
                const __nv_bfloat16* h2 = expert_hidden + static_cast<uint64_t>(ts2) * static_cast<uint64_t>(hidden_dim);
                const __nv_bfloat16* h3 = expert_hidden + static_cast<uint64_t>(ts3) * static_cast<uint64_t>(hidden_dim);
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
                    const uint32_t c0 = ch << 8u;
                    const uint8_t* ch_q = q_ptr + static_cast<uint64_t>(ch) * 80ull;
                    const uint32_t idx = odd_lane
                        ? ((static_cast<uint32_t>(ch_q[pair_off + 1u]) >> 4u) | (static_cast<uint32_t>(ch_q[pair_off + 2u]) << 4u))
                        : (static_cast<uint32_t>(ch_q[pair_off]) | ((static_cast<uint32_t>(ch_q[pair_off + 1u]) & 0x0fu) << 8u));
                    const uint32_t s_idx = (c0 + lane * 8u) >> group_shift;
                    const float sc64 = __half2float(s_ptr[s_idx]) * 0.015625f;
                    float wv[8];
                    siphon_moe_cuda::absvq_decode8(cb_u8, idx, ch_q[48u + lane], sc64, wv);
                    float x[8];
                    {
                        const uint4 hv = *reinterpret_cast<const uint4*>(h0 + c0 + lane * 8u);
                        x[0] = siphon_dsl::bf16_lo(hv.x); x[1] = siphon_dsl::bf16_hi(hv.x); x[2] = siphon_dsl::bf16_lo(hv.y); x[3] = siphon_dsl::bf16_hi(hv.y);
                        x[4] = siphon_dsl::bf16_lo(hv.z); x[5] = siphon_dsl::bf16_hi(hv.z); x[6] = siphon_dsl::bf16_lo(hv.w); x[7] = siphon_dsl::bf16_hi(hv.w);
                        if (pre_rotated == 0u) siphon_moe_cuda::fwht256_warp(x, lane);
                        acc0 += siphon_moe_cuda::dot8_f32(wv, x);
                    }
                    {
                        const uint4 hv = *reinterpret_cast<const uint4*>(h1 + c0 + lane * 8u);
                        x[0] = siphon_dsl::bf16_lo(hv.x); x[1] = siphon_dsl::bf16_hi(hv.x); x[2] = siphon_dsl::bf16_lo(hv.y); x[3] = siphon_dsl::bf16_hi(hv.y);
                        x[4] = siphon_dsl::bf16_lo(hv.z); x[5] = siphon_dsl::bf16_hi(hv.z); x[6] = siphon_dsl::bf16_lo(hv.w); x[7] = siphon_dsl::bf16_hi(hv.w);
                        if (pre_rotated == 0u) siphon_moe_cuda::fwht256_warp(x, lane);
                        acc1 += siphon_moe_cuda::dot8_f32(wv, x);
                    }
                    if (bc >= 3u) {
                        const uint4 hv = *reinterpret_cast<const uint4*>(h2 + c0 + lane * 8u);
                        x[0] = siphon_dsl::bf16_lo(hv.x); x[1] = siphon_dsl::bf16_hi(hv.x); x[2] = siphon_dsl::bf16_lo(hv.y); x[3] = siphon_dsl::bf16_hi(hv.y);
                        x[4] = siphon_dsl::bf16_lo(hv.z); x[5] = siphon_dsl::bf16_hi(hv.z); x[6] = siphon_dsl::bf16_lo(hv.w); x[7] = siphon_dsl::bf16_hi(hv.w);
                        if (pre_rotated == 0u) siphon_moe_cuda::fwht256_warp(x, lane);
                        acc2 += siphon_moe_cuda::dot8_f32(wv, x);
                    }
                    if (bc >= 4u) {
                        const uint4 hv = *reinterpret_cast<const uint4*>(h3 + c0 + lane * 8u);
                        x[0] = siphon_dsl::bf16_lo(hv.x); x[1] = siphon_dsl::bf16_hi(hv.x); x[2] = siphon_dsl::bf16_lo(hv.y); x[3] = siphon_dsl::bf16_hi(hv.y);
                        x[4] = siphon_dsl::bf16_lo(hv.z); x[5] = siphon_dsl::bf16_hi(hv.z); x[6] = siphon_dsl::bf16_lo(hv.w); x[7] = siphon_dsl::bf16_hi(hv.w);
                        if (pre_rotated == 0u) siphon_moe_cuda::fwht256_warp(x, lane);
                        acc3 += siphon_moe_cuda::dot8_f32(wv, x);
                    }
                }
                acc0 = siphon_dsl::warp_sum_f32(acc0);
                acc1 = siphon_dsl::warp_sum_f32(acc1);
                if (bc >= 3u) acc2 = siphon_dsl::warp_sum_f32(acc2);
                if (bc >= 4u) acc3 = siphon_dsl::warp_sum_f32(acc3);
                if (lane == 0u) {
                    s_tot[warp_id][lt0] = fmaf(acc0, topk_weights[ts0], s_tot[warp_id][lt0]);
                    s_tot[warp_id][lt1] = fmaf(acc1, topk_weights[ts1], s_tot[warp_id][lt1]);
                    if (bc >= 3u) s_tot[warp_id][lt2] = fmaf(acc2, topk_weights[ts2], s_tot[warp_id][lt2]);
                    if (bc >= 4u) s_tot[warp_id][lt3] = fmaf(acc3, topk_weights[ts3], s_tot[warp_id][lt3]);
                }
            }
        }
    }"
        }
        _ => unreachable!("unsupported CSR W2+Combine weight encoding"),
    };
    let _ = writeln!(
        out,
        "\n// Composable MoE IR (CSR multi-token weight-reuse W2+Combine, 0-atomic deterministic, weight = {})\n\
         extern \"C\" __global__ {attrs} void {sym}(\n\
             {sig}\n\
         ) {{\n\
             __shared__ float s_tot[4][8];\n\
             const uint32_t warp_id = threadIdx.x >> 5u;\n\
             const uint32_t lane = threadIdx.x & 31u;\n\
             const uint32_t out_d = blockIdx.x * 4u + warp_id;\n\
             const uint32_t t_base = blockIdx.y * 8u;\n\
             if (out_d >= latent_dim || t_base >= num_tokens || topk == 0u) return;\n\
             const uint32_t tc = (num_tokens - t_base < 8u) ? (num_tokens - t_base) : 8u;\n\
             const uint32_t t_end = t_base + tc;\n\
             if (lane < 8u) s_tot[warp_id][lane] = 0.0f;\n\
             __syncwarp();\n\
             const uint32_t n_uniq = num_unique_out[0];\n\
         {body}\n\
             __syncwarp();\n\
             if (lane < tc) {{\n\
                 latent_out[static_cast<uint64_t>(t_base + lane) * static_cast<uint64_t>(latent_dim) + out_d] = __float2bfloat16_rn(s_tot[warp_id][lane]);\n\
             }}\n\
         }}",
        spec.weight_enc.keyword()
    );
    [
        u32::try_from(spec.hidden_dim.div_ceil(4))
            .unwrap_or(1)
            .max(1),
        1,
        1,
    ]
}
