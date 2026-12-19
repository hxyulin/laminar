//! Zero-spill CUDA C++ lowering for [`crate::dsl::utility_ir::UtilitySpec`].

use std::fmt::Write as _;

use crate::dsl::{
    schedule::{ReduceScope, TileSchedule},
    spec::{ArgRole, KernelProgram, QuantEncoding},
    tile_ir::TileParam,
    utility_ir::{UtilityOp, UtilitySpec},
};

/// Emits shared CUDA device helpers for `UtilityDesc` (Four-Over-Six NVFP4 quantization).
pub fn emit_utility_cuda_prelude(out: &mut String) {
    out.push_str(
        r#"
// --- Laminar Declarative Utility CUDA Helpers ---
namespace siphon_util_cuda {

__device__ __forceinline__ uint32_t cvt_e2m1x2_val(float lo_in, float hi_in, float& lo_val, float& hi_val) {
#if SIPHON_HAS_BLACKWELL_FP4
    uint32_t byte;
    uint32_t halves;
    asm("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %3, %2; cvt.u32.u8 %0, b; "
        "cvt.rn.f16x2.e2m1x2 %1, b; }"
        : "=r"(byte), "=r"(halves)
        : "f"(lo_in), "f"(hi_in));
    const __half2 h = *reinterpret_cast<const __half2*>(&halves);
    lo_val = __low2float(h);
    hi_val = __high2float(h);
    return byte;
#else
    const uint32_t b0 = siphon_dsl::f32_to_e2m1_nibble(lo_in);
    const uint32_t b1 = siphon_dsl::f32_to_e2m1_nibble(hi_in);
    const uint32_t byte = b0 | (b1 << 4u);
    const float2 vals = siphon_dsl::e2m1x2_to_float2(byte);
    lo_val = vals.x;
    hi_val = vals.y;
    return byte;
#endif
}

__device__ __forceinline__ float fp4_candidate_l2(
    const float (&x)[16], float scale, float inverse, float outer, uint2& packed
) {
    float err = 0.0f;
    uint32_t bytes[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float lv, hv;
        bytes[i] = cvt_e2m1x2_val(__fmul_rn(x[2 * i], inverse), __fmul_rn(x[2 * i + 1], inverse), lv, hv);
        const float d0 = __fsub_rn(__fmul_rn(__fmul_rn(lv, scale), outer), x[2 * i]);
        const float d1 = __fsub_rn(__fmul_rn(__fmul_rn(hv, scale), outer), x[2 * i + 1]);
        err = fmaf(d0, d0, fmaf(d1, d1, err));
    }
    packed.x = bytes[0] | (bytes[1] << 8u) | (bytes[2] << 16u) | (bytes[3] << 24u);
    packed.y = bytes[4] | (bytes[5] << 8u) | (bytes[6] << 16u) | (bytes[7] << 24u);
    return err;
}

__device__ __forceinline__ void quantize_block16_nvfp4_f46(
    const __nv_bfloat16* src, float encoder6, float encoder4, float decoder,
    float outer_scale, uint8_t* dst_v, uint8_t* dst_s
) {
    float x[16];
    const uint4 v0 = *reinterpret_cast<const uint4*>(src);
    const uint4 v1 = *reinterpret_cast<const uint4*>(src + 8);
    x[0] = siphon_dsl::bf16_lo(v0.x); x[1] = siphon_dsl::bf16_hi(v0.x);
    x[2] = siphon_dsl::bf16_lo(v0.y); x[3] = siphon_dsl::bf16_hi(v0.y);
    x[4] = siphon_dsl::bf16_lo(v0.z); x[5] = siphon_dsl::bf16_hi(v0.z);
    x[6] = siphon_dsl::bf16_lo(v0.w); x[7] = siphon_dsl::bf16_hi(v0.w);
    x[8] = siphon_dsl::bf16_lo(v1.x); x[9] = siphon_dsl::bf16_hi(v1.x);
    x[10] = siphon_dsl::bf16_lo(v1.y); x[11] = siphon_dsl::bf16_hi(v1.y);
    x[12] = siphon_dsl::bf16_lo(v1.z); x[13] = siphon_dsl::bf16_hi(v1.z);
    x[14] = siphon_dsl::bf16_lo(v1.w); x[15] = siphon_dsl::bf16_hi(v1.w);
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(x[i]));
    const float sc6 = static_cast<float>(__nv_fp8_e4m3(fminf(__fmul_rn(bmax, encoder6), 448.0f)));
    const float sc4 = static_cast<float>(__nv_fp8_e4m3(fminf(__fmul_rn(bmax, encoder4), 448.0f)));
    const float inv6 = fminf(__fdiv_rn(1.0f, __fmul_rn(sc6, decoder)), 3.4028234663852886e38f);
    const float inv4 = fminf(__fdiv_rn(1.0f, __fmul_rn(sc4, decoder)), 3.4028234663852886e38f);
    uint2 p6, p4;
    const float e6 = fp4_candidate_l2(x, sc6, inv6, outer_scale, p6);
    const float e4 = fp4_candidate_l2(x, sc4, inv4, outer_scale, p4);
    const bool use4 = (e4 < e6);
    const __nv_fp8_e4m3 sc_fp8(use4 ? sc4 : sc6);
    *dst_s = sc_fp8.__x;
    *reinterpret_cast<uint2*>(dst_v) = use4 ? p4 : p6;
}

} // namespace siphon_util_cuda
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

/// Emits a [`UtilitySpec`] as a CUDA `__global__` kernel into `out`.
///
/// Returns the default launch grid `[gx, gy, gz]`.
#[expect(
    clippy::too_many_lines,
    reason = "Emits exact zero-spill CUDA kernels for EmbedQuant, Argmax, QuantActNvfp4, and QuantActFp8E4m3."
)]
pub fn emit_utility_desc_cuda(
    out: &mut String,
    sym: &str,
    spec: &UtilitySpec,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
) -> [u32; 3] {
    let params = spec.full_cuda_params();
    let sig = format_cuda_signature(&params, pdl_enabled);
    let attrs = attrs_for(&program.schedule, is_sm89);

    match spec.op {
        UtilityOp::EmbedQuant => {
            let _ = writeln!(
                out,
                "\n// Composable Utility IR (NVFP4 embedding lookup with optional weightless RMSNorm)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     const uint32_t row = blockIdx.x;\n\
                     if (row >= n_toks) return;\n\
                     const uint32_t tid = threadIdx.x;\n\
                     const uint64_t tok = static_cast<uint64_t>(token_ids[row]);\n\
                     const uint32_t half_h = hidden >> 1u;\n\
                     const uint32_t n_blk = hidden >> 4u;\n\
                     const uint8_t* w_row = w_u8 + tok * static_cast<uint64_t>(half_h);\n\
                     const uint8_t* s_row = sc_u8 + tok * static_cast<uint64_t>(n_blk);\n\
                     __nv_bfloat16* y_row = y + static_cast<uint64_t>(row) * static_cast<uint64_t>(hidden);\n\
                     __shared__ float s_warp[8];\n\
                     float ss = 0.0f;\n\
                     for (uint32_t c = tid * 2u; c < hidden; c += blockDim.x * 2u) {{\n\
                         const uint8_t b = w_row[c >> 1u];\n\
                         const float sc = siphon_dsl::e4m3_to_f32(s_row[c >> 4u]) * gs2;\n\
                         const float v0 = siphon_dsl::e2m1_to_f32(b & 0xFu) * sc;\n\
                         const float v1 = siphon_dsl::e2m1_to_f32((b >> 4u) & 0xFu) * sc;\n\
                         y_row[c] = __float2bfloat16_rn(v0);\n\
                         y_row[c + 1u] = __float2bfloat16_rn(v1);\n\
                         ss = fmaf(v0, v0, ss);\n\
                         ss = fmaf(v1, v1, ss);\n\
                     }}\n\
                     if (apply_norm != 0u) {{\n\
                         ss = siphon_dsl::warp_sum_f32(ss);\n\
                         if ((tid & 31u) == 0u) s_warp[tid >> 5u] = ss;\n\
                         __syncthreads();\n\
                         float total = 0.0f;\n\
                         if (tid < 8u) total = s_warp[tid];\n\
                         if (tid < 32u) {{\n\
                             total = siphon_dsl::warp_sum_f32(total);\n\
                             if (tid == 0u) s_warp[0] = rsqrtf(total / static_cast<float>(hidden) + eps);\n\
                         }}\n\
                         __syncthreads();\n\
                         const float inv = s_warp[0];\n\
                         for (uint32_t c = tid; c < hidden; c += blockDim.x) {{\n\
                             const float v = __bfloat162float(y_row[c]) * inv;\n\
                             y_row[c] = __float2bfloat16_rn(v);\n\
                         }}\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::Argmax => {
            let _ = writeln!(
                out,
                "\n// Composable Utility IR (vectorized float4 GPU greedy argmax)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     const uint32_t row = blockIdx.x;\n\
                     if (row >= n_rows) return;\n\
                     const uint32_t tid = threadIdx.x;\n\
                     const float* lr = logits + static_cast<uint64_t>(row) * static_cast<uint64_t>(vocab);\n\
                     float best_v = -3.402823466e38f;\n\
                     uint32_t best_i = 0u;\n\
                     const uint32_t n4 = vocab >> 2u;\n\
                     const float4* lr4 = reinterpret_cast<const float4*>(lr);\n\
                     for (uint32_t i = tid; i < n4; i += 256u) {{\n\
                         const float4 v = lr4[i];\n\
                         const uint32_t b = i * 4u;\n\
                         if (v.x > best_v || (v.x == best_v && b + 0u < best_i)) {{ best_v = v.x; best_i = b + 0u; }}\n\
                         if (v.y > best_v || (v.y == best_v && b + 1u < best_i)) {{ best_v = v.y; best_i = b + 1u; }}\n\
                         if (v.z > best_v || (v.z == best_v && b + 2u < best_i)) {{ best_v = v.z; best_i = b + 2u; }}\n\
                         if (v.w > best_v || (v.w == best_v && b + 3u < best_i)) {{ best_v = v.w; best_i = b + 3u; }}\n\
                     }}\n\
                     for (uint32_t i = n4 * 4u + tid; i < vocab; i += 256u) {{\n\
                         const float v = lr[i];\n\
                         if (v > best_v || (v == best_v && i < best_i)) {{ best_v = v; best_i = i; }}\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int off = 16; off > 0; off >>= 1) {{\n\
                         const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);\n\
                         const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);\n\
                         if (ov > best_v || (ov == best_v && oi < best_i)) {{ best_v = ov; best_i = oi; }}\n\
                     }}\n\
                     __shared__ float s_v[8];\n\
                     __shared__ uint32_t s_i[8];\n\
                     if ((tid & 31u) == 0u) {{\n\
                         s_v[tid >> 5u] = best_v;\n\
                         s_i[tid >> 5u] = best_i;\n\
                     }}\n\
                     __syncthreads();\n\
                     if (tid < 32u) {{\n\
                         best_v = (tid < 8u) ? s_v[tid] : -3.402823466e38f;\n\
                         best_i = (tid < 8u) ? s_i[tid] : 0xffffffffu;\n\
                         #pragma unroll\n\
                         for (int off = 4; off > 0; off >>= 1) {{\n\
                             const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);\n\
                             const uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);\n\
                             if (ov > best_v || (ov == best_v && oi < best_i)) {{ best_v = ov; best_i = oi; }}\n\
                         }}\n\
                         if (tid == 0u) out_ids[row] = best_i;\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::QuantActNvfp4 => {
            let _ = writeln!(
                out,
                "\n// Composable Utility IR (BF16 -> Four-Over-Six NVFP4 activation quantizer)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     const uint32_t row = blockIdx.x;\n\
                     if (row >= m) return;\n\
                     const uint32_t tid = threadIdx.x;\n\
                     const __nv_bfloat16* xr = x + static_cast<uint64_t>(row) * static_cast<uint64_t>(k);\n\
                     uint8_t* dst_v = x_u8 + static_cast<uint64_t>(row) * static_cast<uint64_t>(k >> 1u);\n\
                     uint8_t* dst_s = x_sc + static_cast<uint64_t>(row) * static_cast<uint64_t>(k >> 4u);\n\
                     __shared__ float s_w[8];\n\
                     float amax = 0.0f;\n\
                     const uint32_t n_vec = k >> 3u;\n\
                     const uint4* xv = reinterpret_cast<const uint4*>(xr);\n\
                     for (uint32_t i = tid; i < n_vec; i += 256u) {{\n\
                         const uint4 v = xv[i];\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_lo(v.x)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_hi(v.x)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_lo(v.y)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_hi(v.y)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_lo(v.z)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_hi(v.z)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_lo(v.w)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_hi(v.w)));\n\
                     }}\n\
                     amax = siphon_dsl::warp_max_f32(amax);\n\
                     if ((tid & 31u) == 0u) s_w[tid >> 5u] = amax;\n\
                     __syncthreads();\n\
                     float tot = (tid < 8u) ? s_w[tid] : 0.0f;\n\
                     if (tid < 32u) {{\n\
                         tot = siphon_dsl::warp_max_f32(tot);\n\
                         if (tid == 0u) s_w[0] = tot;\n\
                     }}\n\
                     __syncthreads();\n\
                     const float row_amax = s_w[0];\n\
                     const float encoder = fminf(__fdiv_rn(1536.0f, row_amax), 3.4028234663852886e38f);\n\
                     const float decoder = __fdiv_rn(1.0f, encoder);\n\
                     const float outer = __fmul_rn(row_amax, 1.0f / 1536.0f);\n\
                     if (tid == 0u) x_outer[row] = outer;\n\
                     const float enc6 = __fmul_rn(encoder, 1.0f / 6.0f);\n\
                     const float enc4 = __fmul_rn(encoder, 0.25f);\n\
                     const uint32_t n_blk = k >> 4u;\n\
                     for (uint32_t b = tid; b < n_blk; b += 256u) {{\n\
                         siphon_util_cuda::quantize_block16_nvfp4_f46(\n\
                             xr + b * 16u, enc6, enc4, decoder, outer, dst_v + b * 8u, dst_s + b\n\
                         );\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::QuantActFp8E4m3 => {
            let _ = writeln!(
                out,
                "\n// Composable Utility IR (per-row dynamic FP8 E4M3 activation quantizer)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     const uint32_t row = blockIdx.x;\n\
                     if (row >= m) return;\n\
                     const uint32_t tid = threadIdx.x;\n\
                     const __nv_bfloat16* xr = x + static_cast<uint64_t>(row) * static_cast<uint64_t>(k);\n\
                     uint8_t* dst = x_fp8 + static_cast<uint64_t>(row) * static_cast<uint64_t>(k);\n\
                     __shared__ float s_w[8];\n\
                     float amax = 0.0f;\n\
                     const uint32_t n_vec = k >> 3u;\n\
                     const uint4* xv = reinterpret_cast<const uint4*>(xr);\n\
                     for (uint32_t i = tid; i < n_vec; i += 256u) {{\n\
                         const uint4 v = xv[i];\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_lo(v.x)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_hi(v.x)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_lo(v.y)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_hi(v.y)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_lo(v.z)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_hi(v.z)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_lo(v.w)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_hi(v.w)));\n\
                     }}\n\
                     for (uint32_t j = (n_vec << 3u) + tid; j < k; j += 256u) {{\n\
                         amax = fmaxf(amax, fabsf(__bfloat162float(xr[j])));\n\
                     }}\n\
                     amax = siphon_dsl::warp_max_f32(amax);\n\
                     if ((tid & 31u) == 0u) s_w[tid >> 5u] = amax;\n\
                     __syncthreads();\n\
                     float tot = (tid < 8u) ? s_w[tid] : 0.0f;\n\
                     if (tid < 32u) {{\n\
                         tot = siphon_dsl::warp_max_f32(tot);\n\
                         if (tid == 0u) s_w[0] = tot;\n\
                     }}\n\
                     __syncthreads();\n\
                     const float scale = fmaxf(s_w[0] * (1.0f / 240.0f), 1e-12f);\n\
                     const float inv_scale = __fdividef(1.0f, scale);\n\
                     if (tid == 0u) x_scale[row] = scale;\n\
                     uint2* dst_u2 = reinterpret_cast<uint2*>(dst);\n\
                     for (uint32_t i = tid; i < n_vec; i += 256u) {{\n\
                         const uint4 v = xv[i];\n\
                         const uint32_t p0 = siphon_dsl::pack_e4m3x4_f32(\n\
                             siphon_dsl::bf16_lo(v.x) * inv_scale,\n\
                             siphon_dsl::bf16_hi(v.x) * inv_scale,\n\
                             siphon_dsl::bf16_lo(v.y) * inv_scale,\n\
                             siphon_dsl::bf16_hi(v.y) * inv_scale\n\
                         );\n\
                         const uint32_t p1 = siphon_dsl::pack_e4m3x4_f32(\n\
                             siphon_dsl::bf16_lo(v.z) * inv_scale,\n\
                             siphon_dsl::bf16_hi(v.z) * inv_scale,\n\
                             siphon_dsl::bf16_lo(v.w) * inv_scale,\n\
                             siphon_dsl::bf16_hi(v.w) * inv_scale\n\
                         );\n\
                         dst_u2[i] = make_uint2(p0, p1);\n\
                     }}\n\
                     for (uint32_t j = (n_vec << 3u) + tid; j < k; j += 256u) {{\n\
                         dst[j] = siphon_dsl::f32_to_fp8_e4m3_bits(__bfloat162float(xr[j]) * inv_scale);\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
    }
}
