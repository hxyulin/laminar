//! Zero-spill CUDA C++ lowering for [`crate::dsl::moe_ir::MoeSpec`].
//!
//! Emits self-contained MoE router (`SigmoidBias`, `Softmax`, `Softmax256`) and routed expert
//! (`Mxfp4`, `Nvfp4`, `Bf16`, `AbsVq256`, `AbsVq4096`, `AbsVq4d256`, `AbsVq8d16`) W1/GateUp and
//! W2+Combine kernels with 0 B stack frame and 0 B register spills on `sm_120a` and `sm_89`.

use std::fmt::Write as _;

use crate::dsl::{
    moe_ir::{MoeActivation, MoeOp, MoeRouterMode, MoeSpec, MoeWeightEnc},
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
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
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
            } else {
                emit_expert_w2_combine_cuda(out, sym, spec, &sig, &attrs)
            }
        }
        MoeOp::ExpertGroup => emit_expert_group_cuda(out, sym, &sig, &attrs),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits SigmoidBias, Softmax, and Softmax256 CUDA MoE router kernels."
)]
fn emit_router_cuda(
    out: &mut String,
    sym: &str,
    spec: &MoeSpec,
    sig: &str,
    attrs: &str,
    pdl_enabled: bool,
) -> [u32; 3] {
    match spec.router_mode {
        MoeRouterMode::SigmoidBias => {
            let _ = writeln!(
                out,
                "\n// Composable MoE IR (sigmoid + load-balancing bias top-K router)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     const uint32_t row = blockIdx.x;\n\
                     const uint32_t tid = threadIdx.x;\n\
                     const uint32_t warp_id = tid >> 5u;\n\
                     const uint32_t lane = tid & 31u;\n\
                     if (row >= num_tokens) return;\n\
                     __shared__ float sh_keys[512];\n\
                     __shared__ float sh_scores[512];\n\
                     __shared__ float sh_wval[4];\n\
                     __shared__ uint32_t sh_widx[4];\n\
                     __shared__ uint32_t sh_chosen[16];\n\
                     const float* rl = logits + static_cast<uint64_t>(row) * static_cast<uint64_t>(num_experts);\n\
                     for (uint32_t e = tid; e < num_experts; e += 128u) {{\n\
                         const float l = rl[e];\n\
                         const float sc = siphon_dsl::fast_sigmoid_f32(l);\n\
                         const float b = biases[e];\n\
                         sh_scores[e] = sc;\n\
                         sh_keys[e] = (bias_on_logits != 0u) ? (l + b) : (sc + b);\n\
                     }}\n\
                     __syncthreads();\n\
                     for (uint32_t k = 0u; k < topk; ++k) {{\n\
                         float best_val = -3.402823466e38f;\n\
                         uint32_t best_idx = 0xFFFFFFFFu;\n\
                         for (uint32_t e = tid; e < num_experts; e += 128u) {{\n\
                             const float v = sh_keys[e];\n\
                             if (v > best_val || (v == best_val && e < best_idx)) {{\n\
                                 best_val = v;\n\
                                 best_idx = e;\n\
                             }}\n\
                         }}\n\
                         #pragma unroll\n\
                         for (int offset = 16; offset > 0; offset >>= 1) {{\n\
                             const float ov = __shfl_xor_sync(0xffffffffu, best_val, offset);\n\
                             const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_idx, offset);\n\
                             if (ov > best_val || (ov == best_val && oi < best_idx)) {{\n\
                                 best_val = ov;\n\
                                 best_idx = oi;\n\
                             }}\n\
                         }}\n\
                         if (lane == 0u) {{\n\
                             sh_wval[warp_id] = best_val;\n\
                             sh_widx[warp_id] = best_idx;\n\
                         }}\n\
                         __syncthreads();\n\
                         if (tid == 0u) {{\n\
                             float bv = sh_wval[0];\n\
                             uint32_t bi = sh_widx[0];\n\
                             #pragma unroll\n\
                             for (int w = 1; w < 4; ++w) {{\n\
                                 const float wv = sh_wval[w];\n\
                                 const uint32_t wi = sh_widx[w];\n\
                                 if (wv > bv || (wv == bv && wi < bi)) {{\n\
                                     bv = wv;\n\
                                     bi = wi;\n\
                                 }}\n\
                             }}\n\
                             sh_chosen[k] = bi;\n\
                             sh_keys[bi] = -3.402823466e38f;\n\
                         }}\n\
                         __syncthreads();\n\
                     }}\n\
                     if (tid == 0u) {{\n\
                         float w_sum = 0.0f;\n\
                         for (uint32_t k = 0u; k < topk; ++k) w_sum += sh_scores[sh_chosen[k]];\n\
                         const float inv_sum = (w_sum > 0.0f) ? __fdividef(routed_scale, w_sum) : 0.0f;\n\
                         uint32_t* out_i = topk_ids + static_cast<uint64_t>(row) * static_cast<uint64_t>(topk);\n\
                         float* out_w = topk_weights + static_cast<uint64_t>(row) * static_cast<uint64_t>(topk);\n\
                         for (uint32_t k = 0u; k < topk; ++k) {{\n\
                             const uint32_t e = sh_chosen[k];\n\
                             out_i[k] = e;\n\
                             out_w[k] = sh_scores[e] * inv_sum;\n\
                         }}\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        MoeRouterMode::Softmax => {
            let _ = writeln!(
                out,
                "\n// Composable MoE IR (softmax top-K router, <=256 experts)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     const int r = blockIdx.x;\n\
                     const int tid = threadIdx.x;\n\
                     if (r >= rows) return;\n\
                     __shared__ float s_max[8];\n\
                     __shared__ int32_t s_id[8];\n\
                     __shared__ float s_sum[8];\n\
                     __shared__ int32_t s_ids[16];\n\
                     __shared__ float s_ws[16];\n\
                     __shared__ int32_t s_win_id;\n\
                     const bool active = tid < num_experts;\n\
                     const float v = active ? __bfloat162float(logits[static_cast<uint64_t>(r) * num_experts + tid]) : -3.402823466e38f;\n\
                     const int warp = tid >> 5;\n\
                     const int lane = tid & 31;\n\
                     float wm = siphon_dsl::warp_max_f32(v);\n\
                     if (lane == 0) s_max[warp] = wm;\n\
                     __syncthreads();\n\
                     if (warp == 0) {{\n\
                         float m = lane < 8 ? s_max[lane] : -3.402823466e38f;\n\
                         m = siphon_dsl::warp_max_f32(m);\n\
                         if (lane == 0) s_max[0] = m;\n\
                     }}\n\
                     __syncthreads();\n\
                     const float e = active ? expf(v - s_max[0]) : 0.0f;\n\
                     float ws = siphon_dsl::warp_sum_f32(e);\n\
                     if (lane == 0) s_sum[warp] = ws;\n\
                     __syncthreads();\n\
                     if (warp == 0) {{\n\
                         float t = lane < 8 ? s_sum[lane] : 0.0f;\n\
                         t = siphon_dsl::warp_sum_f32(t);\n\
                         if (lane == 0) s_sum[0] = t;\n\
                     }}\n\
                     __syncthreads();\n\
                     float prob = active ? (e / s_sum[0]) : -2.0f;\n\
                     float w_sum = 0.0f;\n\
                     for (int k = 0; k < top_k; ++k) {{\n\
                         float bv = prob;\n\
                         int32_t bi = tid;\n\
                         #pragma unroll\n\
                         for (int offset = 16; offset > 0; offset >>= 1) {{\n\
                             const float ov = __shfl_xor_sync(0xffffffffu, bv, offset);\n\
                             const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, offset);\n\
                             if (ov > bv || (ov == bv && oi < bi)) {{ bv = ov; bi = oi; }}\n\
                         }}\n\
                         if (lane == 0) {{ s_max[warp] = bv; s_id[warp] = bi; }}\n\
                         __syncthreads();\n\
                         if (warp == 0) {{\n\
                             float gv = lane < 8 ? s_max[lane] : -2.0f;\n\
                             int32_t gi = lane < 8 ? s_id[lane] : num_experts;\n\
                             #pragma unroll\n\
                             for (int offset = 4; offset > 0; offset >>= 1) {{\n\
                                 const float ov = __shfl_xor_sync(0xffffffffu, gv, offset);\n\
                                 const int32_t oi = __shfl_xor_sync(0xffffffffu, gi, offset);\n\
                                 if (ov > gv || (ov == gv && oi < gi)) {{ gv = ov; gi = oi; }}\n\
                             }}\n\
                             if (lane == 0) {{\n\
                                 s_win_id = gi;\n\
                                 s_ids[k] = gi;\n\
                                 s_ws[k] = gv;\n\
                                 w_sum += gv;\n\
                             }}\n\
                         }}\n\
                         __syncthreads();\n\
                         if (tid == s_win_id) prob = -2.0f;\n\
                     }}\n\
                     if (tid == 0) {{\n\
                         const float inv = (norm_topk && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;\n\
                         for (int k = 0; k < top_k; ++k) {{\n\
                             topk_ids[r * top_k + k] = s_ids[k];\n\
                             topk_weights[r * top_k + k] = __bfloat162float(__float2bfloat16_rn(s_ws[k] * inv));\n\
                         }}\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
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
        MoeActivation::SwiGlu => {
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
        MoeWeightEnc::Nvfp4 => {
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

fn emit_expert_gate_up_cuda(
    out: &mut String,
    sym: &str,
    spec: &MoeSpec,
    sig: &str,
    attrs: &str,
) -> [u32; 3] {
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
                 expert_hidden[dst] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(acc_g) * acc_u);\n\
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
