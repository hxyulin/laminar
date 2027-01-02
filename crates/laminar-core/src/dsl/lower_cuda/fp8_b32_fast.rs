//! High-throughput CUDA companion emitters for block-32x32 FP8 E4M3 + UE8M0 (`W8A16`) linear
//! projections (`laminar_gemm_fp8_b32_ue8m0_bf16`):
//! - `laminar_gemv_fp8_b32_ue8m0_dual_bf16`: `B=1` `2`-row/warp (`8` rows/CTA) streaming GEMV that
//!   fuses two same-input projections (e.g. `wq_a` + `wkv`) into a single launch (`~271 GB/s` cold
//!   DRAM on GB10), or runs a single matrix when `nb == 0`.
//! - `laminar_gemm_fp8_b32_ue8m0_t16_bf16`: `M = 9..=31` (`B=16`) single-pass `T_TILE=16` `uint4`
//!   streaming GEMM reading weights once across all 16 tokens (`0 B` spills).

use std::fmt::Write as _;

/// Emits companion kernels `laminar_gemv_fp8_b32_ue8m0_dual_bf16` and
/// `laminar_gemm_fp8_b32_ue8m0_t16_bf16` alongside canonical `laminar_gemm_fp8_b32_ue8m0_bf16`.
#[expect(
    clippy::too_many_lines,
    reason = "Self-contained zero-spill CUDA companions for B=1 dual FP8-B32 GEMV and T_TILE=16 FP8-B32 GEMM."
)]
pub(super) fn emit_gemm_fp8_b32_ue8m0_companions_cuda(out: &mut String) {
    let _ = writeln!(
        out,
        "\n// Fast uint4-streaming FP8 E4M3 + UE8M0 Block-32x32 companions (dual B=1 + T_TILE=16)\n\
         static __device__ __forceinline__ float fp8_b32_dot16_u4(uint4 wv, uint4 x0, uint4 x1) {{\n\
             const uint32_t ws[4] = {{wv.x, wv.y, wv.z, wv.w}};\n\
             const uint32_t xs[8] = {{x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w}};\n\
             float s0 = 0.0f, s1 = 0.0f;\n\
             #pragma unroll\n\
             for (int i = 0; i < 4; ++i) {{\n\
         #if SIPHON_HAS_FP8_MMA\n\
                 const __half2_raw h0r = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(ws[i] & 0xffffu), __NV_E4M3);\n\
                 const __half2_raw h1r = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(ws[i] >> 16u), __NV_E4M3);\n\
                 const float2 f0 = __half22float2(__half2(h0r));\n\
                 const float2 f1 = __half22float2(__half2(h1r));\n\
                 s0 = fmaf(siphon_dsl::bf16_lo(xs[i * 2]), f0.x, s0);\n\
                 s1 = fmaf(siphon_dsl::bf16_hi(xs[i * 2]), f0.y, s1);\n\
                 s0 = fmaf(siphon_dsl::bf16_lo(xs[i * 2 + 1]), f1.x, s0);\n\
                 s1 = fmaf(siphon_dsl::bf16_hi(xs[i * 2 + 1]), f1.y, s1);\n\
         #else\n\
                 s0 = fmaf(siphon_dsl::bf16_lo(xs[i * 2]), siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(ws[i] & 0xffu)), s0);\n\
                 s1 = fmaf(siphon_dsl::bf16_hi(xs[i * 2]), siphon_dsl::e4m3_to_f32(static_cast<uint8_t>((ws[i] >> 8u) & 0xffu)), s1);\n\
                 s0 = fmaf(siphon_dsl::bf16_lo(xs[i * 2 + 1]), siphon_dsl::e4m3_to_f32(static_cast<uint8_t>((ws[i] >> 16u) & 0xffu)), s0);\n\
                 s1 = fmaf(siphon_dsl::bf16_hi(xs[i * 2 + 1]), siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(ws[i] >> 24u)), s1);\n\
         #endif\n\
             }}\n\
             return s0 + s1;\n\
         }}\n\
         \n\
         static __device__ __forceinline__ void fp8_b32_unpack16_scaled(uint4 wv, float sc, float wf[16]) {{\n\
             const uint32_t ws[4] = {{wv.x, wv.y, wv.z, wv.w}};\n\
             #pragma unroll\n\
             for (int i = 0; i < 4; ++i) {{\n\
         #if SIPHON_HAS_FP8_MMA\n\
                 const __half2_raw h0r = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(ws[i] & 0xffffu), __NV_E4M3);\n\
                 const __half2_raw h1r = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(ws[i] >> 16u), __NV_E4M3);\n\
                 const float2 f0 = __half22float2(__half2(h0r));\n\
                 const float2 f1 = __half22float2(__half2(h1r));\n\
                 wf[i * 4 + 0] = f0.x * sc;\n\
                 wf[i * 4 + 1] = f0.y * sc;\n\
                 wf[i * 4 + 2] = f1.x * sc;\n\
                 wf[i * 4 + 3] = f1.y * sc;\n\
         #else\n\
                 wf[i * 4 + 0] = siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(ws[i] & 0xffu)) * sc;\n\
                 wf[i * 4 + 1] = siphon_dsl::e4m3_to_f32(static_cast<uint8_t>((ws[i] >> 8u) & 0xffu)) * sc;\n\
                 wf[i * 4 + 2] = siphon_dsl::e4m3_to_f32(static_cast<uint8_t>((ws[i] >> 16u) & 0xffu)) * sc;\n\
                 wf[i * 4 + 3] = siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(ws[i] >> 24u)) * sc;\n\
         #endif\n\
             }}\n\
         }}\n\
         \n\
         static __device__ __forceinline__ float fp8_b32_dot16_wf(uint4 x0, uint4 x1, const float wf[16]) {{\n\
             float d0 = fmaf(siphon_dsl::bf16_lo(x0.x), wf[0], siphon_dsl::bf16_hi(x0.x) * wf[1]);\n\
             d0 = fmaf(siphon_dsl::bf16_lo(x0.y), wf[2], fmaf(siphon_dsl::bf16_hi(x0.y), wf[3], d0));\n\
             d0 = fmaf(siphon_dsl::bf16_lo(x0.z), wf[4], fmaf(siphon_dsl::bf16_hi(x0.z), wf[5], d0));\n\
             d0 = fmaf(siphon_dsl::bf16_lo(x0.w), wf[6], fmaf(siphon_dsl::bf16_hi(x0.w), wf[7], d0));\n\
             d0 = fmaf(siphon_dsl::bf16_lo(x1.x), wf[8], fmaf(siphon_dsl::bf16_hi(x1.x), wf[9], d0));\n\
             d0 = fmaf(siphon_dsl::bf16_lo(x1.y), wf[10], fmaf(siphon_dsl::bf16_hi(x1.y), wf[11], d0));\n\
             d0 = fmaf(siphon_dsl::bf16_lo(x1.z), wf[12], fmaf(siphon_dsl::bf16_hi(x1.z), wf[13], d0));\n\
             d0 = fmaf(siphon_dsl::bf16_lo(x1.w), wf[14], fmaf(siphon_dsl::bf16_hi(x1.w), wf[15], d0));\n\
             return d0;\n\
         }}\n\
         \n\
         // Fused Dual (or Single when nb==0) B=1 FP8-B32-UE8M0 GEMV (2 rows/warp = 8 rows/CTA)\n\
         // Grid: (ceil(na/8) + ceil(nb/8), 1, 1), Block: (128, 1, 1). Requires k % 32 == 0.\n\
         extern \"C\" __global__ __launch_bounds__(128, 6) void laminar_gemv_fp8_b32_ue8m0_dual_bf16(\n\
             const __nv_bfloat16* x,\n\
             const uint8_t* __restrict__ wa, const uint8_t* __restrict__ sa, __nv_bfloat16* ya, uint32_t na,\n\
             const uint8_t* __restrict__ wb, const uint8_t* __restrict__ sb, __nv_bfloat16* yb, uint32_t nb,\n\
             uint32_t k,\n\
             uint32_t s_stride\n\
         ) {{\n\
             const uint32_t blk_a = (na + 7u) >> 3u;\n\
             const bool is_b = (blockIdx.x >= blk_a);\n\
             const uint32_t lbx = is_b ? (blockIdx.x - blk_a) : blockIdx.x;\n\
             const uint8_t* w = is_b ? wb : wa;\n\
             const uint8_t* sc = is_b ? sb : sa;\n\
             __nv_bfloat16* y = is_b ? yb : ya;\n\
             const uint32_t n = is_b ? nb : na;\n\
             const uint32_t wid = threadIdx.x >> 5u, lane = threadIdx.x & 31u;\n\
             const uint32_t r0 = lbx * 8u + wid * 2u;\n\
             if (r0 >= n) return;\n\
             const uint32_t r1 = r0 + 1u;\n\
             const bool has1 = (r1 < n);\n\
             const uint4* w0 = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(r0) * static_cast<uint64_t>(k));\n\
             const uint4* w1 = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(has1 ? r1 : r0) * static_cast<uint64_t>(k));\n\
             // r0 is always even, so (r0 >> 5) == (r1 >> 5): both rows share one UE8M0 scale row.\n\
             const uint8_t* sr = sc + static_cast<uint64_t>(r0 >> 5u) * static_cast<uint64_t>(s_stride);\n\
             const uint4* xu4 = reinterpret_cast<const uint4*>(x);\n\
             const uint32_t k16 = k >> 4u;\n\
             float acc0 = 0.0f, acc1 = 0.0f;\n\
             for (uint32_t c = lane; c < k16; c += 32u) {{\n\
                 const uint4 wv0 = siphon_dsl::load_u4_stream(w0 + c);\n\
                 const uint4 wv1 = siphon_dsl::load_u4_stream(w1 + c);\n\
                 const float s = siphon_dsl::ue8m0_to_f32(__ldg(sr + (c >> 1u)));\n\
                 const uint4 x0 = xu4[c * 2u];\n\
                 const uint4 x1 = xu4[c * 2u + 1u];\n\
                 acc0 = fmaf(fp8_b32_dot16_u4(wv0, x0, x1), s, acc0);\n\
                 acc1 = fmaf(fp8_b32_dot16_u4(wv1, x0, x1), s, acc1);\n\
             }}\n\
             acc0 = siphon_dsl::warp_sum_f32(acc0);\n\
             acc1 = siphon_dsl::warp_sum_f32(acc1);\n\
             if (lane == 0u) {{\n\
                 y[r0] = __float2bfloat16_rn(acc0);\n\
                 if (has1) y[r1] = __float2bfloat16_rn(acc1);\n\
             }}\n\
         }}\n\
         \n\
         // Single-pass T_TILE=16 FP8-B32-UE8M0 GEMM (Grid: (ceil(n/4), ceil(m/16), 1), Block: (128, 1, 1))\n\
         // Reads weights ONCE across up to 16 tokens for M = 9..=31 batched decode. Requires k % 32 == 0.\n\
         extern \"C\" __global__ __launch_bounds__(128, 4) void laminar_gemm_fp8_b32_ue8m0_t16_bf16(\n\
             const __nv_bfloat16* x,\n\
             const uint8_t* __restrict__ w,\n\
             const uint8_t* __restrict__ scale,\n\
             __nv_bfloat16* y,\n\
             uint32_t m,\n\
             uint32_t n,\n\
             uint32_t k,\n\
             uint32_t s_stride\n\
         ) {{\n\
             const uint32_t wid = threadIdx.x >> 5u, lane = threadIdx.x & 31u;\n\
             const uint32_t row = blockIdx.x * 4u + wid;\n\
             const uint32_t m0 = blockIdx.y * 16u;\n\
             if (row >= n || m0 >= m) return;\n\
             const uint32_t n_tok = (m - m0 < 16u) ? (m - m0) : 16u;\n\
             const uint4* wr = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(row) * static_cast<uint64_t>(k));\n\
             const uint8_t* sr = scale + static_cast<uint64_t>(row >> 5u) * static_cast<uint64_t>(s_stride);\n\
             const uint32_t k16 = k >> 4u, k8 = k >> 3u;\n\
             const uint4* xb = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(m0) * static_cast<uint64_t>(k));\n\
             float acc[16];\n\
             #pragma unroll\n\
             for (int t = 0; t < 16; ++t) acc[t] = 0.0f;\n\
             for (uint32_t c = lane; c < k16; c += 32u) {{\n\
                 const uint4 wv = siphon_dsl::load_u4_stream(wr + c);\n\
                 const float sc = siphon_dsl::ue8m0_to_f32(__ldg(sr + (c >> 1u)));\n\
                 float wf[16];\n\
                 fp8_b32_unpack16_scaled(wv, sc, wf);\n\
                 #pragma unroll\n\
                 for (uint32_t t = 0u; t < 16u; ++t) {{\n\
                     if (t < n_tok) {{\n\
                         const uint4 x0 = xb[static_cast<uint64_t>(t) * k8 + c * 2u];\n\
                         const uint4 x1 = xb[static_cast<uint64_t>(t) * k8 + c * 2u + 1u];\n\
                         acc[t] += fp8_b32_dot16_wf(x0, x1, wf);\n\
                     }}\n\
                 }}\n\
             }}\n\
             #pragma unroll\n\
             for (uint32_t t = 0u; t < 16u; ++t) {{\n\
                 if (t < n_tok) {{\n\
                     const float v = siphon_dsl::warp_sum_f32(acc[t]);\n\
                     if (lane == 0u) y[static_cast<uint64_t>(m0 + t) * static_cast<uint64_t>(n) + row] = __float2bfloat16_rn(v);\n\
                 }}\n\
             }}\n\
         }}\n\
         \n\
         // Fused Dual T_TILE=16 FP8-B32-UE8M0 GEMM (fuses wq_a + wkv for M = 2..=31 verify/batch)\n\
         // Grid: (ceil(na/4) + ceil(nb/4), ceil(m/16), 1), Block: (128, 1, 1). Requires k % 32 == 0.\n\
         extern \"C\" __global__ __launch_bounds__(128, 4) void laminar_gemm_fp8_b32_ue8m0_dual_t16_bf16(\n\
             const __nv_bfloat16* x,\n\
             const uint8_t* __restrict__ wa, const uint8_t* __restrict__ sa, __nv_bfloat16* ya, uint32_t na,\n\
             const uint8_t* __restrict__ wb, const uint8_t* __restrict__ sb, __nv_bfloat16* yb, uint32_t nb,\n\
             uint32_t m,\n\
             uint32_t k,\n\
             uint32_t s_stride\n\
         ) {{\n\
             const uint32_t blk_a = (na + 3u) >> 2u;\n\
             const bool is_b = (blockIdx.x >= blk_a);\n\
             const uint32_t lbx = is_b ? (blockIdx.x - blk_a) : blockIdx.x;\n\
             const uint8_t* w = is_b ? wb : wa;\n\
             const uint8_t* scale = is_b ? sb : sa;\n\
             __nv_bfloat16* y = is_b ? yb : ya;\n\
             const uint32_t n = is_b ? nb : na;\n\
             const uint32_t wid = threadIdx.x >> 5u, lane = threadIdx.x & 31u;\n\
             const uint32_t row = lbx * 4u + wid;\n\
             const uint32_t m0 = blockIdx.y * 16u;\n\
             if (row >= n || m0 >= m) return;\n\
             const uint32_t n_tok = (m - m0 < 16u) ? (m - m0) : 16u;\n\
             const uint4* wr = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(row) * static_cast<uint64_t>(k));\n\
             const uint8_t* sr = scale + static_cast<uint64_t>(row >> 5u) * static_cast<uint64_t>(s_stride);\n\
             const uint32_t k16 = k >> 4u, k8 = k >> 3u;\n\
             const uint4* xb = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(m0) * static_cast<uint64_t>(k));\n\
             float acc[16];\n\
             #pragma unroll\n\
             for (int t = 0; t < 16; ++t) acc[t] = 0.0f;\n\
             for (uint32_t c = lane; c < k16; c += 32u) {{\n\
                 const uint4 wv = siphon_dsl::load_u4_stream(wr + c);\n\
                 const float sc = siphon_dsl::ue8m0_to_f32(__ldg(sr + (c >> 1u)));\n\
                 float wf[16];\n\
                 fp8_b32_unpack16_scaled(wv, sc, wf);\n\
                 #pragma unroll\n\
                 for (uint32_t t = 0u; t < 16u; ++t) {{\n\
                     if (t < n_tok) {{\n\
                         const uint4 x0 = xb[static_cast<uint64_t>(t) * k8 + c * 2u];\n\
                         const uint4 x1 = xb[static_cast<uint64_t>(t) * k8 + c * 2u + 1u];\n\
                         acc[t] += fp8_b32_dot16_wf(x0, x1, wf);\n\
                     }}\n\
                 }}\n\
             }}\n\
             #pragma unroll\n\
             for (uint32_t t = 0u; t < 16u; ++t) {{\n\
                 if (t < n_tok) {{\n\
                     const float v = siphon_dsl::warp_sum_f32(acc[t]);\n\
                     if (lane == 0u) y[static_cast<uint64_t>(m0 + t) * static_cast<uint64_t>(n) + row] = __float2bfloat16_rn(v);\n\
                 }}\n\
             }}\n\
         }}"
    );
}
