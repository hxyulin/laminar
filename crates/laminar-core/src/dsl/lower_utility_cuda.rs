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
                     uint32_t tail_start = 0u;\n\
                     if ((reinterpret_cast<uintptr_t>(lr) & 15u) == 0u) {{\n\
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
                         tail_start = n4 * 4u;\n\
                     }}\n\
                     for (uint32_t i = tail_start + tid; i < vocab; i += 256u) {{\n\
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
        UtilityOp::QuantActInt8 => {
            let _ = writeln!(
                out,
                "\n// Composable Utility IR (per-row symmetric INT8 activation quantizer)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
                     const int lane = static_cast<int>(threadIdx.x) & 31;\n\
                     const int row = static_cast<int>(blockIdx.x) * 8 + warp;\n\
                     if (row >= rows) return;\n\
                     const int vec8 = k >> 3;\n\
                     const uint4* src_u4 = reinterpret_cast<const uint4*>(src) + static_cast<uint64_t>(row) * vec8;\n\
                     uint2* dst_u2 = reinterpret_cast<uint2*>(dst_q) + static_cast<uint64_t>(row) * vec8;\n\
                     float amax = 0.0f;\n\
                     for (int idx = lane; idx < vec8; idx += 32) {{\n\
                         const uint4 v = src_u4[idx];\n\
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
                     const float scale = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;\n\
                     const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;\n\
                     if (lane == 0) dst_scale[row] = scale;\n\
                     auto quant4 = [](uint32_t b01, uint32_t b23, float inv_s) -> uint32_t {{\n\
                         int q0 = max(-127, min(127, __float2int_rn(siphon_dsl::bf16_lo(b01) * inv_s)));\n\
                         int q1 = max(-127, min(127, __float2int_rn(siphon_dsl::bf16_hi(b01) * inv_s)));\n\
                         int q2 = max(-127, min(127, __float2int_rn(siphon_dsl::bf16_lo(b23) * inv_s)));\n\
                         int q3 = max(-127, min(127, __float2int_rn(siphon_dsl::bf16_hi(b23) * inv_s)));\n\
                         return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |\n\
                                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8u) |\n\
                                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16u) |\n\
                                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24u);\n\
                     }};\n\
                     for (int idx = lane; idx < vec8; idx += 32) {{\n\
                         const uint4 v = src_u4[idx];\n\
                         dst_u2[idx] = make_uint2(quant4(v.x, v.y, inv), quant4(v.z, v.w, inv));\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::EmbedWideInit => {
            let _ = writeln!(
                out,
                "\n// Composable Utility IR (wide residual stream embedding initialization)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;\n\
                     const uint32_t row = blockIdx.y;\n\
                     if (col >= dim || row >= num_tokens) return;\n\
                     const uint32_t tok = token_ids[row];\n\
                     const float val = __bfloat162float(embed_table[static_cast<uint64_t>(tok) * static_cast<uint64_t>(dim) + col]);\n\
                     const uint64_t base = static_cast<uint64_t>(row) * static_cast<uint64_t>(num_streams) * static_cast<uint64_t>(dim) + col;\n\
                     for (uint32_t s = 0u; s < num_streams; ++s) {{\n\
                         streams[base + static_cast<uint64_t>(s) * static_cast<uint64_t>(dim)] = val;\n\
                     }}\n\
                 }}"
            );
            [12, 1, 1]
        }
        UtilityOp::GemvFp8 => {
            let has_rows = params
                .iter()
                .any(|p| matches!(p, TileParam::Scalar { name, .. } if name == "rows"));
            if has_rows {
                let helper_sym = format!("{sym}_rows_impl");
                let _ = writeln!(
                    out,
                    "\ntemplate <int R>\n\
                     __device__ __forceinline__ void {helper_sym}(\n\
                         const uint8_t* __restrict__ w, const float* __restrict__ scale,\n\
                         const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, int n, int k\n\
                     ) {{\n\
                         const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
                         const int lane = static_cast<int>(threadIdx.x) & 31;\n\
                         const int warps_per_block = static_cast<int>(blockDim.x) >> 5;\n\
                         const int row = static_cast<int>(blockIdx.x) * warps_per_block + warp;\n\
                         if (row >= n) return;\n\
                         const uint4* w_row = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(row) * k);\n\
                         const int vec16 = k >> 4;\n\
                         const int k_vec8 = k >> 3;\n\
                         const uint4* x_v4 = reinterpret_cast<const uint4*>(x);\n\
                         float acc[R];\n\
                         #pragma unroll\n\
                         for (int r = 0; r < R; ++r) acc[r] = 0.0f;\n\
                         for (int v = lane; v < vec16; v += 32) {{\n\
                             const uint4 wv = w_row[v];\n\
                             const float2 w00 = siphon_dsl::e4m3x2_to_float2(wv.x & 0xffffu);\n\
                             const float2 w01 = siphon_dsl::e4m3x2_to_float2(wv.x >> 16);\n\
                             const float2 w10 = siphon_dsl::e4m3x2_to_float2(wv.y & 0xffffu);\n\
                             const float2 w11 = siphon_dsl::e4m3x2_to_float2(wv.y >> 16);\n\
                             const float2 w20 = siphon_dsl::e4m3x2_to_float2(wv.z & 0xffffu);\n\
                             const float2 w21 = siphon_dsl::e4m3x2_to_float2(wv.z >> 16);\n\
                             const float2 w30 = siphon_dsl::e4m3x2_to_float2(wv.w & 0xffffu);\n\
                             const float2 w31 = siphon_dsl::e4m3x2_to_float2(wv.w >> 16);\n\
                             #pragma unroll\n\
                             for (int r = 0; r < R; ++r) {{\n\
                                 const uint4 xa = __ldg(&x_v4[r * k_vec8 + v * 2]);\n\
                                 const uint4 xb = __ldg(&x_v4[r * k_vec8 + v * 2 + 1]);\n\
                                 float a = acc[r];\n\
                                 a = fmaf(siphon_dsl::bf16_lo(xa.x), w00.x, a); a = fmaf(siphon_dsl::bf16_hi(xa.x), w00.y, a);\n\
                                 a = fmaf(siphon_dsl::bf16_lo(xa.y), w01.x, a); a = fmaf(siphon_dsl::bf16_hi(xa.y), w01.y, a);\n\
                                 a = fmaf(siphon_dsl::bf16_lo(xa.z), w10.x, a); a = fmaf(siphon_dsl::bf16_hi(xa.z), w10.y, a);\n\
                                 a = fmaf(siphon_dsl::bf16_lo(xa.w), w11.x, a); a = fmaf(siphon_dsl::bf16_hi(xa.w), w11.y, a);\n\
                                 a = fmaf(siphon_dsl::bf16_lo(xb.x), w20.x, a); a = fmaf(siphon_dsl::bf16_hi(xb.x), w20.y, a);\n\
                                 a = fmaf(siphon_dsl::bf16_lo(xb.y), w21.x, a); a = fmaf(siphon_dsl::bf16_hi(xb.y), w21.y, a);\n\
                                 a = fmaf(siphon_dsl::bf16_lo(xb.z), w30.x, a); a = fmaf(siphon_dsl::bf16_hi(xb.z), w30.y, a);\n\
                                 a = fmaf(siphon_dsl::bf16_lo(xb.w), w31.x, a); a = fmaf(siphon_dsl::bf16_hi(xb.w), w31.y, a);\n\
                                 acc[r] = a;\n\
                             }}\n\
                         }}\n\
                         const float sc = scale[row];\n\
                         #pragma unroll\n\
                         for (int r = 0; r < R; ++r) {{\n\
                             const float val = siphon_dsl::warp_sum_f32(acc[r]) * sc;\n\
                             if (lane == 0) out[static_cast<uint64_t>(r) * n + row] = siphon_dsl::f32_to_bf16(val);\n\
                         }}\n\
                     }}\n\n\
                     // Composable Utility IR (small-batch 1..=8 FP8 E4M3 GEMV)\n\
                     extern \"C\" __global__ {attrs} void {sym}(\n\
                         {sig}\n\
                     ) {{\n\
                         switch (rows) {{\n\
                             case 1: {helper_sym}<1>(w, scale, x, out, n, k); break;\n\
                             case 2: {helper_sym}<2>(w, scale, x, out, n, k); break;\n\
                             case 3: {helper_sym}<3>(w, scale, x, out, n, k); break;\n\
                             case 4: {helper_sym}<4>(w, scale, x, out, n, k); break;\n\
                             case 5: {helper_sym}<5>(w, scale, x, out, n, k); break;\n\
                             case 6: {helper_sym}<6>(w, scale, x, out, n, k); break;\n\
                             case 7: {helper_sym}<7>(w, scale, x, out, n, k); break;\n\
                             case 8: {helper_sym}<8>(w, scale, x, out, n, k); break;\n\
                             default: break;\n\
                         }}\n\
                     }}"
                );
            } else {
                let _ = writeln!(
                    out,
                    "\n// Composable Utility IR (SMEM-staged per-row FP8 E4M3 GEMV)\n\
                     extern \"C\" __global__ {attrs} void {sym}(\n\
                         {sig}\n\
                     ) {{\n\
                         extern __shared__ uint32_t sx[];\n\
                         const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
                         const int lane = static_cast<int>(threadIdx.x) & 31;\n\
                         const int warps_per_block = static_cast<int>(blockDim.x) >> 5;\n\
                         const int k_vec8 = k >> 3;\n\
                         const uint4* x_v4 = reinterpret_cast<const uint4*>(x);\n\
                         uint4* sx_v4 = reinterpret_cast<uint4*>(sx);\n\
                         for (int i = threadIdx.x; i < k_vec8; i += blockDim.x) sx_v4[i] = x_v4[i];\n\
                         __syncthreads();\n\
                         const int vec16 = k >> 4;\n\
                         if (rows_per_warp == 4) {{\n\
                             const int row0 = (static_cast<int>(blockIdx.x) * warps_per_block + warp) * 4;\n\
                             if (row0 >= n) return;\n\
                             const int valid = min(4, n - row0);\n\
                             const uint4* w0 = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(row0) * k);\n\
                             const uint4* w1 = valid > 1 ? (w0 + vec16) : w0;\n\
                             const uint4* w2 = valid > 2 ? (w0 + 2 * vec16) : w0;\n\
                             const uint4* w3 = valid > 3 ? (w0 + 3 * vec16) : w0;\n\
                             float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n\
                             for (int v = lane; v < vec16; v += 32) {{\n\
                                 const uint32_t* xp = &sx[v * 8];\n\
                                 const float x0 = siphon_dsl::bf16_lo(xp[0]), x1 = siphon_dsl::bf16_hi(xp[0]);\n\
                                 const float x2 = siphon_dsl::bf16_lo(xp[1]), x3 = siphon_dsl::bf16_hi(xp[1]);\n\
                                 const float x4 = siphon_dsl::bf16_lo(xp[2]), x5 = siphon_dsl::bf16_hi(xp[2]);\n\
                                 const float x6 = siphon_dsl::bf16_lo(xp[3]), x7 = siphon_dsl::bf16_hi(xp[3]);\n\
                                 const float x8 = siphon_dsl::bf16_lo(xp[4]), x9 = siphon_dsl::bf16_hi(xp[4]);\n\
                                 const float xa = siphon_dsl::bf16_lo(xp[5]), xb = siphon_dsl::bf16_hi(xp[5]);\n\
                                 const float xc = siphon_dsl::bf16_lo(xp[6]), xd = siphon_dsl::bf16_hi(xp[6]);\n\
                                 const float xe = siphon_dsl::bf16_lo(xp[7]), xf = siphon_dsl::bf16_hi(xp[7]);\n\
                                 auto dot16 = [&](const uint4 wv, float acc) -> float {{\n\
                                     float2 f0 = siphon_dsl::e4m3x2_to_float2(wv.x & 0xffffu);\n\
                                     float2 f1 = siphon_dsl::e4m3x2_to_float2(wv.x >> 16);\n\
                                     acc = fmaf(x0, f0.x, acc); acc = fmaf(x1, f0.y, acc);\n\
                                     acc = fmaf(x2, f1.x, acc); acc = fmaf(x3, f1.y, acc);\n\
                                     f0 = siphon_dsl::e4m3x2_to_float2(wv.y & 0xffffu);\n\
                                     f1 = siphon_dsl::e4m3x2_to_float2(wv.y >> 16);\n\
                                     acc = fmaf(x4, f0.x, acc); acc = fmaf(x5, f0.y, acc);\n\
                                     acc = fmaf(x6, f1.x, acc); acc = fmaf(x7, f1.y, acc);\n\
                                     f0 = siphon_dsl::e4m3x2_to_float2(wv.z & 0xffffu);\n\
                                     f1 = siphon_dsl::e4m3x2_to_float2(wv.z >> 16);\n\
                                     acc = fmaf(x8, f0.x, acc); acc = fmaf(x9, f0.y, acc);\n\
                                     acc = fmaf(xa, f1.x, acc); acc = fmaf(xb, f1.y, acc);\n\
                                     f0 = siphon_dsl::e4m3x2_to_float2(wv.w & 0xffffu);\n\
                                     f1 = siphon_dsl::e4m3x2_to_float2(wv.w >> 16);\n\
                                     acc = fmaf(xc, f0.x, acc); acc = fmaf(xd, f0.y, acc);\n\
                                     acc = fmaf(xe, f1.x, acc); acc = fmaf(xf, f1.y, acc);\n\
                                     return acc;\n\
                                 }};\n\
                                 a0 = dot16(w0[v], a0); a1 = dot16(w1[v], a1);\n\
                                 a2 = dot16(w2[v], a2); a3 = dot16(w3[v], a3);\n\
                             }}\n\
                             a0 = siphon_dsl::warp_sum_f32(a0) * scale[row0];\n\
                             a1 = siphon_dsl::warp_sum_f32(a1) * scale[min(row0 + 1, n - 1)];\n\
                             a2 = siphon_dsl::warp_sum_f32(a2) * scale[min(row0 + 2, n - 1)];\n\
                             a3 = siphon_dsl::warp_sum_f32(a3) * scale[min(row0 + 3, n - 1)];\n\
                             if (lane == 0) {{\n\
                                 out[row0] = siphon_dsl::f32_to_bf16(a0);\n\
                                 if (valid > 1) out[row0 + 1] = siphon_dsl::f32_to_bf16(a1);\n\
                                 if (valid > 2) out[row0 + 2] = siphon_dsl::f32_to_bf16(a2);\n\
                                 if (valid > 3) out[row0 + 3] = siphon_dsl::f32_to_bf16(a3);\n\
                             }}\n\
                             return;\n\
                         }}\n\
                         const int row = static_cast<int>(blockIdx.x) * warps_per_block + warp;\n\
                         if (row >= n) return;\n\
                         const uint4* w_row = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(row) * k);\n\
                         float acc = 0.0f;\n\
                         for (int v = lane; v < vec16; v += 32) {{\n\
                             const uint4 wv = w_row[v];\n\
                             const uint32_t* xp = &sx[v * 8];\n\
                             const uint32_t words[4] = {{wv.x, wv.y, wv.z, wv.w}};\n\
                             #pragma unroll\n\
                             for (int j = 0; j < 4; ++j) {{\n\
                                 const float2 f0 = siphon_dsl::e4m3x2_to_float2(words[j] & 0xffffu);\n\
                                 const float2 f1 = siphon_dsl::e4m3x2_to_float2(words[j] >> 16);\n\
                                 acc = fmaf(siphon_dsl::bf16_lo(xp[j * 2]), f0.x, acc);\n\
                                 acc = fmaf(siphon_dsl::bf16_hi(xp[j * 2]), f0.y, acc);\n\
                                 acc = fmaf(siphon_dsl::bf16_lo(xp[j * 2 + 1]), f1.x, acc);\n\
                                 acc = fmaf(siphon_dsl::bf16_hi(xp[j * 2 + 1]), f1.y, acc);\n\
                             }}\n\
                         }}\n\
                         acc = siphon_dsl::warp_sum_f32(acc) * scale[row];\n\
                         if (lane == 0) out[row] = siphon_dsl::f32_to_bf16(acc);\n\
                     }}"
                );
            }
            [1, 1, 1]
        }
        UtilityOp::LinearInt8Dp4a => {
            let is_argmax = params
                .iter()
                .any(|p| matches!(p, TileParam::Scalar { name, .. } if name == "vocab"));
            let is_multi_row = params
                .iter()
                .any(|p| matches!(p, TileParam::Buffer { name, .. } if name == "x_q"));
            let dp4a_helpers = "    auto warp_sum_i32 = [](int32_t v) -> int32_t {\n\
                     #pragma unroll\n\
                     for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);\n\
                     return v;\n\
                 };\n\
                 auto ld_cs_u4 = [](const void* p) -> uint4 {\n\
                     uint4 v;\n\
                     asm volatile(\"ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\" : \"=r\"(v.x), \"=r\"(v.y), \"=r\"(v.z), \"=r\"(v.w) : \"l\"(p));\n\
                     return v;\n\
                 };\n\
                 auto dot16_dp4a = [](uint4 wv, uint4 xv, int32_t acc) -> int32_t {\n\
                     acc = __dp4a(static_cast<int>(wv.x), static_cast<int>(xv.x), acc);\n\
                     acc = __dp4a(static_cast<int>(wv.y), static_cast<int>(xv.y), acc);\n\
                     acc = __dp4a(static_cast<int>(wv.z), static_cast<int>(xv.z), acc);\n\
                     acc = __dp4a(static_cast<int>(wv.w), static_cast<int>(xv.w), acc);\n\
                     return acc;\n\
                 };\n";
            let quant_x_helper = "    auto quantize_x_1row_to_smem = [&](const __nv_bfloat16* x_in, int8_t* x_q_out, float* wb, int kk) -> float {\n\
                     const int tid_q = static_cast<int>(threadIdx.x);\n\
                     const int warp_q = tid_q >> 5, lane_q = tid_q & 31;\n\
                     const int vec8 = kk >> 3;\n\
                     const uint4* x_u4 = reinterpret_cast<const uint4*>(x_in);\n\
                     float amax = 0.0f;\n\
                     for (int idx = tid_q; idx < vec8; idx += 256) {\n\
                         const uint4 v = x_u4[idx];\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_lo(v.x))); amax = fmaxf(amax, fabsf(siphon_dsl::bf16_hi(v.x)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_lo(v.y))); amax = fmaxf(amax, fabsf(siphon_dsl::bf16_hi(v.y)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_lo(v.z))); amax = fmaxf(amax, fabsf(siphon_dsl::bf16_hi(v.z)));\n\
                         amax = fmaxf(amax, fabsf(siphon_dsl::bf16_lo(v.w))); amax = fmaxf(amax, fabsf(siphon_dsl::bf16_hi(v.w)));\n\
                     }\n\
                     amax = siphon_dsl::warp_max_f32(amax);\n\
                     if (lane_q == 0) wb[warp_q] = amax;\n\
                     __syncthreads();\n\
                     if (warp_q == 0) {\n\
                         float m = (lane_q < 8) ? wb[lane_q] : 0.0f;\n\
                         m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));\n\
                         m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));\n\
                         m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));\n\
                         if (lane_q == 0) wb[0] = m;\n\
                     }\n\
                     __syncthreads();\n\
                     const float gmax = wb[0];\n\
                     const float scale = (gmax > 0.0f) ? (gmax / 127.0f) : 1.0f;\n\
                     const float inv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;\n\
                     auto quant4 = [](uint32_t b01, uint32_t b23, float inv_s) -> uint32_t {\n\
                         int q0 = max(-127, min(127, __float2int_rn(siphon_dsl::bf16_lo(b01) * inv_s)));\n\
                         int q1 = max(-127, min(127, __float2int_rn(siphon_dsl::bf16_hi(b01) * inv_s)));\n\
                         int q2 = max(-127, min(127, __float2int_rn(siphon_dsl::bf16_lo(b23) * inv_s)));\n\
                         int q3 = max(-127, min(127, __float2int_rn(siphon_dsl::bf16_hi(b23) * inv_s)));\n\
                         return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |\n\
                                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8u) |\n\
                                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16u) |\n\
                                (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24u);\n\
                     };\n\
                     uint2* dst_u2 = reinterpret_cast<uint2*>(x_q_out);\n\
                     for (int idx = tid_q; idx < vec8; idx += 256) {\n\
                         const uint4 v = x_u4[idx];\n\
                         dst_u2[idx] = make_uint2(quant4(v.x, v.y, inv), quant4(v.z, v.w, inv));\n\
                     }\n\
                     __syncthreads();\n\
                     return scale;\n\
                 };\n";
            if is_argmax {
                let _ = writeln!(
                    out,
                    "\n// Composable Utility IR (fused B=1 K=2048 INT8 dp4a LM-head + tile argmax)\n\
                     extern \"C\" __global__ {attrs} void {sym}(\n\
                         {sig}\n\
                     ) {{\n\
                     {dp4a_helpers}\
                     {quant_x_helper}\
                         __shared__ int8_t smem_x_q[2048];\n\
                         __shared__ float warp_buf[8];\n\
                         __shared__ float smem_max[8];\n\
                         __shared__ int32_t smem_idx[8];\n\
                         const float x_scale = quantize_x_1row_to_smem(x, smem_x_q, warp_buf, 2048);\n\
                         const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
                         const int lane = static_cast<int>(threadIdx.x) & 31;\n\
                         const int r0 = static_cast<int>(blockIdx.x) * 16 + warp * 2;\n\
                         const int r1 = r0 + 1;\n\
                         const bool v0 = (r0 < vocab), v1 = (r1 < vocab);\n\
                         float best_v = -3.402823466e38f;\n\
                         int32_t best_i = vocab;\n\
                         if (v0) {{\n\
                             const int8_t* w_row0 = w + static_cast<uint64_t>(r0) * 2048;\n\
                             const int8_t* w_row1 = v1 ? (w + static_cast<uint64_t>(r1) * 2048) : w_row0;\n\
                             int32_t acc0 = 0, acc1 = 0;\n\
                             const uint4* xq_u4 = reinterpret_cast<const uint4*>(smem_x_q);\n\
                             #pragma unroll\n\
                             for (int it = 0; it < 4; ++it) {{\n\
                                 const int idx = it * 32 + lane;\n\
                                 const uint4 xv = xq_u4[idx];\n\
                                 acc0 = dot16_dp4a(ld_cs_u4(w_row0 + (idx << 4)), xv, acc0);\n\
                                 if (v1) acc1 = dot16_dp4a(ld_cs_u4(w_row1 + (idx << 4)), xv, acc1);\n\
                             }}\n\
                             acc0 = warp_sum_i32(acc0);\n\
                             if (v1) acc1 = warp_sum_i32(acc1);\n\
                             if (lane == 0) {{\n\
                                 best_v = static_cast<float>(acc0) * (x_scale * w_scale[r0]);\n\
                                 best_i = r0;\n\
                                 if (v1) {{\n\
                                     const float val1 = static_cast<float>(acc1) * (x_scale * w_scale[r1]);\n\
                                     if (val1 > best_v) {{ best_v = val1; best_i = r1; }}\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                         if (lane == 0) {{ smem_max[warp] = best_v; smem_idx[warp] = best_i; }}\n\
                         __syncthreads();\n\
                         if (warp == 0) {{\n\
                             float v = (lane < 8) ? smem_max[lane] : -3.402823466e38f;\n\
                             int32_t id = (lane < 8) ? smem_idx[lane] : vocab;\n\
                             #pragma unroll\n\
                             for (int off = 4; off >= 1; off >>= 1) {{\n\
                                 const float ov = __shfl_xor_sync(0xffffffffu, v, off);\n\
                                 const int32_t oi = __shfl_xor_sync(0xffffffffu, id, off);\n\
                                 if (ov > v || (ov == v && oi < id)) {{ v = ov; id = oi; }}\n\
                             }}\n\
                             if (lane == 0) {{ partial_vals[blockIdx.x] = v; partial_idxs[blockIdx.x] = id; }}\n\
                         }}\n\
                     }}"
                );
            } else if is_multi_row {
                let _ = writeln!(
                    out,
                    "\n// Composable Utility IR (multi-segment multi-row INT8 dp4a GEMV)\n\
                     extern \"C\" __global__ {attrs} void {sym}(\n\
                         {sig}\n\
                     ) {{\n\
                     {dp4a_helpers}\
                         int cta = static_cast<int>(blockIdx.x);\n\
                         int n_rows = n0; uint64_t w_addr = w0, s_addr = s0, o_addr = o0;\n\
                         int b0_cnt = (n0 + 7) >> 3;\n\
                         if (cta >= b0_cnt && num_segs > 1) {{\n\
                             cta -= b0_cnt; n_rows = n1; w_addr = w1; s_addr = s1; o_addr = o1;\n\
                             int b1_cnt = (n1 + 7) >> 3;\n\
                             if (cta >= b1_cnt && num_segs > 2) {{\n\
                                 cta -= b1_cnt; n_rows = n2; w_addr = w2; s_addr = s2; o_addr = o2;\n\
                                 int b2_cnt = (n2 + 7) >> 3;\n\
                                 if (cta >= b2_cnt && num_segs > 3) {{ cta -= b2_cnt; n_rows = n3; w_addr = w3; s_addr = s3; o_addr = o3; }}\n\
                             }}\n\
                         }}\n\
                         const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
                         const int lane = static_cast<int>(threadIdx.x) & 31;\n\
                         const int row = cta * 8 + warp;\n\
                         if (row >= n_rows) return;\n\
                         const int8_t* __restrict__ w_row = reinterpret_cast<const int8_t*>(w_addr) + static_cast<uint64_t>(row) * k;\n\
                         const float w_sc = reinterpret_cast<const float*>(s_addr)[row];\n\
                         __nv_bfloat16* __restrict__ o_base = reinterpret_cast<__nv_bfloat16*>(o_addr);\n\
                         const int vec16 = k >> 4;\n\
                         for (int b0 = 0; b0 < m; b0 += 8) {{\n\
                             const int sub = min(8, m - b0);\n\
                             int32_t acc[8] = {{0, 0, 0, 0, 0, 0, 0, 0}};\n\
                             for (int idx = lane; idx < vec16; idx += 32) {{\n\
                                 const uint4 wv = ld_cs_u4(w_row + (idx << 4));\n\
                                 #pragma unroll\n\
                                 for (int b = 0; b < 8; ++b) {{\n\
                                     if (b < sub) {{\n\
                                         const uint4 xv = *reinterpret_cast<const uint4*>(x_q + static_cast<uint64_t>(b0 + b) * k + (idx << 4));\n\
                                         acc[b] = dot16_dp4a(wv, xv, acc[b]);\n\
                                     }}\n\
                                 }}\n\
                             }}\n\
                             #pragma unroll\n\
                             for (int b = 0; b < 8; ++b) {{\n\
                                 if (b < sub) {{\n\
                                     const int32_t sum = warp_sum_i32(acc[b]);\n\
                                     if (lane == 0) {{\n\
                                         const int bi = b0 + b;\n\
                                         o_base[static_cast<uint64_t>(bi) * n_rows + row] = __float2bfloat16_rn(static_cast<float>(sum) * (x_scale[bi] * w_sc));\n\
                                     }}\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}"
                );
            } else {
                let _ = writeln!(
                    out,
                    "\n// Composable Utility IR (multi-segment B=1 INT8 dp4a GEMV with fused SMEM quant)\n\
                     extern \"C\" __global__ {attrs} void {sym}(\n\
                         {sig}\n\
                     ) {{\n\
                     {dp4a_helpers}\
                     {quant_x_helper}\
                         extern __shared__ int8_t smem_x_q[];\n\
                         __shared__ float warp_buf[8];\n\
                         int cta = static_cast<int>(blockIdx.x);\n\
                         int n_rows = n0; uint64_t w_addr = w0, s_addr = s0, o_addr = o0;\n\
                         int b0 = (n0 + 15) >> 4;\n\
                         if (cta >= b0 && num_segs > 1) {{\n\
                             cta -= b0; n_rows = n1; w_addr = w1; s_addr = s1; o_addr = o1;\n\
                             int b1 = (n1 + 15) >> 4;\n\
                             if (cta >= b1 && num_segs > 2) {{\n\
                                 cta -= b1; n_rows = n2; w_addr = w2; s_addr = s2; o_addr = o2;\n\
                                 int b2 = (n2 + 15) >> 4;\n\
                                 if (cta >= b2 && num_segs > 3) {{ cta -= b2; n_rows = n3; w_addr = w3; s_addr = s3; o_addr = o3; }}\n\
                             }}\n\
                         }}\n\
                         const int8_t* __restrict__ w_base = reinterpret_cast<const int8_t*>(w_addr);\n\
                         const float* __restrict__ s_base = reinterpret_cast<const float*>(s_addr);\n\
                         __nv_bfloat16* __restrict__ o_base = reinterpret_cast<__nv_bfloat16*>(o_addr);\n\
                         const float x_scale = quantize_x_1row_to_smem(x, smem_x_q, warp_buf, k);\n\
                         const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
                         const int lane = static_cast<int>(threadIdx.x) & 31;\n\
                         const int r0 = cta * 16 + warp * 2, r1 = r0 + 1;\n\
                         const bool v0 = (r0 < n_rows), v1 = (r1 < n_rows);\n\
                         if (!v0) return;\n\
                         const int8_t* w_row0 = w_base + static_cast<uint64_t>(r0) * k;\n\
                         const int8_t* w_row1 = v1 ? (w_base + static_cast<uint64_t>(r1) * k) : w_row0;\n\
                         int32_t acc0 = 0, acc1 = 0;\n\
                         const int vec16 = k >> 4;\n\
                         const uint4* xq_u4 = reinterpret_cast<const uint4*>(smem_x_q);\n\
                         for (int idx = lane; idx < vec16; idx += 32) {{\n\
                             const uint4 xv = xq_u4[idx];\n\
                             acc0 = dot16_dp4a(ld_cs_u4(w_row0 + (idx << 4)), xv, acc0);\n\
                             if (v1) acc1 = dot16_dp4a(ld_cs_u4(w_row1 + (idx << 4)), xv, acc1);\n\
                         }}\n\
                         acc0 = warp_sum_i32(acc0);\n\
                         if (v1) acc1 = warp_sum_i32(acc1);\n\
                         if (lane == 0) {{\n\
                             o_base[r0] = __float2bfloat16_rn(static_cast<float>(acc0) * (x_scale * s_base[r0]));\n\
                             if (v1) o_base[r1] = __float2bfloat16_rn(static_cast<float>(acc1) * (x_scale * s_base[r1]));\n\
                         }}\n\
                     }}"
                );
            }
            [1, 1, 1]
        }
    }
}
