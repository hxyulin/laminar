//! Zero-spill CUDA C++ lowering for Hybrid Hessian LDLQ AbsVQ encoder [`UtilityOp`] kernels.
//!
//! Emits 6 canonical CUDA kernels (all verified `0B` stack frame, `0B` spills, static SMEM `< 48 KB`
//! on both `sm_89` and `sm_120a`):
//! - `laminar_ldlq_dequant_fwht256_nvfp4`: NVFP4 expert slab dequant (+ optional `active_list`
//!   compaction) + `H_256` FWHT -> `f32 w_rot_out[rows, in_dim]`.
//! - `laminar_ldlq_chunk_absvq4096` / `absvq8d256` / `absvq8d16`: 128-thread cooperative 16-row
//!   Block-8 right-to-left LDLQ via FP16 Tensor Core `mma.sync.aligned.m16n8k8`, exact FP32 `s_wl`
//!   algebraic `cl = (r_acc + wl) / s` recovery (no `O(256^2)` `cl` loop), and 5-point closed-form
//!   H-weighted optimal `f16` scale search.
//! - `laminar_ldlq_chunk_absvq4d256`: 128-thread 16-row exact FP32 Block-4 right-to-left LDLQ
//!   with the same algebraic `cl` recovery and 5-point scale search.
//! - `laminar_ldlq_cross_chunk_gemm_f32`: 32x32 SMEM-tiled SGEMM accumulating
//!   `r_cross[0..rows, 0..b0] += e_orig[0..rows, 0..256] @ l_off[256, 0..b0]`.

use std::fmt::Write as _;

use crate::dsl::utility_ir::UtilityOp;

/// Emits one of the 6 Hybrid Hessian LDLQ AbsVQ CUDA kernels into `out`.
#[expect(
    clippy::too_many_lines,
    reason = "Emits the 4 distinct zero-spill LDLQ CUDA kernels (dequant+FWHT, 8D TC LDLQ, 4D FP32 LDLQ, cross-chunk GEMM)."
)]
pub(crate) fn emit_ldlq_utility_cuda(
    out: &mut String,
    sym: &str,
    op: UtilityOp,
    attrs: &str,
    sig: &str,
) -> [u32; 3] {
    match op {
        UtilityOp::LdlqDequantFwht256Nvfp4 => {
            let _ = writeln!(
                out,
                "\n// Composable Utility IR (GPU Hybrid LDLQ: NVFP4 dequant + optional active_list compaction + H_256 FWHT)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     static constexpr float kE2m1[16] = {{\n\
                         0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,\n\
                         -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f\n\
                     }};\n\
                     const uint32_t n_chunks = in_dim >> 8u;\n\
                     const uint64_t chunk_id = static_cast<uint64_t>(blockIdx.x) * 4ull + (threadIdx.x >> 5u);\n\
                     const uint32_t lane = threadIdx.x & 31u;\n\
                     if (chunk_id >= static_cast<uint64_t>(rows) * static_cast<uint64_t>(n_chunks) || n_chunks == 0u || out_dim == 0u) return;\n\
                     const uint32_t comp_row = static_cast<uint32_t>(chunk_id / n_chunks);\n\
                     const uint32_t ch = static_cast<uint32_t>(chunk_id % n_chunks);\n\
                     const uint32_t comp_e = comp_row / out_dim;\n\
                     const uint32_t r_in_e = comp_row % out_dim;\n\
                     const uint32_t src_e = (active_list != nullptr) ? __ldg(active_list + comp_e) : comp_e;\n\
                     const uint64_t src_row = static_cast<uint64_t>(src_e) * static_cast<uint64_t>(out_dim) + r_in_e;\n\
                     const uint32_t blk16 = lane >> 1u;\n\
                     const uint8_t s_byte = __ldg(w_s + src_row * static_cast<uint64_t>(in_dim >> 4u) + (ch << 4u) + blk16);\n\
                     const uint32_t s_exp = (s_byte >> 3u) & 0x0fu;\n\
                     const uint32_t s_man = s_byte & 0x07u;\n\
                     float s_e4m3 = (s_exp == 0u) ? (static_cast<float>(s_man) * (1.0f / 512.0f))\n\
                                                  : ldexpf(1.0f + static_cast<float>(s_man) * 0.125f, static_cast<int>(s_exp) - 7);\n\
                     if (s_byte & 0x80u) s_e4m3 = -s_e4m3;\n\
                     const float sc = s_e4m3 * __ldg(gs2 + src_e);\n\
                     const uint32_t q4 = *reinterpret_cast<const uint32_t*>(w_q + src_row * static_cast<uint64_t>(in_dim >> 1u) + (ch << 7u) + (lane << 2u));\n\
                     float v[8];\n\
                     #pragma unroll\n\
                     for (int i = 0; i < 4; ++i) {{\n\
                         const uint32_t b = (q4 >> (i * 8)) & 0xffu;\n\
                         v[2 * i] = kE2m1[b & 0x0fu] * sc;\n\
                         v[2 * i + 1] = kE2m1[b >> 4u] * sc;\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int i = 0; i < 8; i += 2) {{ float a = v[i], b = v[i + 1]; v[i] = a + b; v[i + 1] = a - b; }}\n\
                     #pragma unroll\n\
                     for (int i = 0; i < 8; i += 4) {{\n\
                         float a0 = v[i], b0 = v[i + 2]; v[i] = a0 + b0; v[i + 2] = a0 - b0;\n\
                         float a1 = v[i + 1], b1 = v[i + 3]; v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int i = 0; i < 4; ++i) {{ float a = v[i], b = v[i + 4]; v[i] = a + b; v[i + 4] = a - b; }}\n\
                     #pragma unroll\n\
                     for (int mask = 1; mask <= 16; mask <<= 1) {{\n\
                         const bool hi = (lane & mask) != 0u;\n\
                         #pragma unroll\n\
                         for (int i = 0; i < 8; ++i) {{\n\
                             const float o = __shfl_xor_sync(0xffffffffu, v[i], mask);\n\
                             v[i] = hi ? (o - v[i]) : (v[i] + o);\n\
                         }}\n\
                     }}\n\
                     float* dst = w_rot_out + static_cast<uint64_t>(comp_row) * static_cast<uint64_t>(in_dim) + static_cast<uint64_t>(ch) * 256ull + (lane << 3u);\n\
                     constexpr float kNorm = 0.0625f;\n\
                     *reinterpret_cast<float4*>(dst) = make_float4(v[0] * kNorm, v[1] * kNorm, v[2] * kNorm, v[3] * kNorm);\n\
                     *reinterpret_cast<float4*>(dst + 4) = make_float4(v[4] * kNorm, v[5] * kNorm, v[6] * kNorm, v[7] * kNorm);\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::LdlqChunkAbsvq4096 => {
            let _ = writeln!(
                out,
                "\n// Composable Utility IR (GPU Hybrid LDLQ Block-8 AbsVQ-8D-4096: FP16 TC top-16 shortlist + exact L_{{j,j}} sign/metric re-rank + 0B stack/spills)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     __shared__ alignas(4) __half s_nhn2[4096];\n\
                     __shared__ float s_r_acc[16][256];\n\
                     __shared__ float s_wl[16][256];\n\
                     __shared__ alignas(4) __half s_u[16][8];\n\
                     __shared__ float s_wtgt[16][8];\n\
                     __shared__ float s_e_j[16][8];\n\
                     __shared__ uint16_t s_cand[16][16];\n\
                     __shared__ uint16_t s_best_idx_all[16][32];\n\
                     __shared__ uint8_t s_best_sgn_all[16][32];\n\
                     __shared__ uint16_t s_cur_idx_all[16][32];\n\
                     __shared__ uint8_t s_cur_sgn_all[16][32];\n\
                     __shared__ float s_rms[16];\n\
                     __shared__ float s_best_err[16];\n\
                     __shared__ uint16_t s_best_sc[16];\n\
                     const uint32_t tid = threadIdx.x;\n\
                     const uint32_t warp = tid >> 5u;\n\
                     const uint32_t lane = tid & 31u;\n\
                     const uint32_t row_base = blockIdx.x * 16u;\n\
                     if (row_base >= rows) return;\n\
                     const uint2* cb_u2 = reinterpret_cast<const uint2*>(cb_u8);\n\
                     for (uint32_t i = tid; i < 4096u; i += 128u) {{\n\
                         const uint2 cv = __ldg(cb_u2 + i);\n\
                         const float c0 = static_cast<float>(cv.x & 0xffu);\n\
                         const float c1 = static_cast<float>((cv.x >> 8u) & 0xffu);\n\
                         const float c2 = static_cast<float>((cv.x >> 16u) & 0xffu);\n\
                         const float c3 = static_cast<float>(cv.x >> 24u);\n\
                         const float c4 = static_cast<float>(cv.y & 0xffu);\n\
                         const float c5 = static_cast<float>((cv.y >> 8u) & 0xffu);\n\
                         const float c6 = static_cast<float>((cv.y >> 16u) & 0xffu);\n\
                         const float c7 = static_cast<float>(cv.y >> 24u);\n\
                         const float n2 = c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3 + c4 * c4 + c5 * c5 + c6 * c6 + c7 * c7;\n\
                         s_nhn2[i] = __float2half_rn(1.0f - n2 * 0.0001220703125f);\n\
                     }}\n\
                     const uint32_t r_loc = tid >> 3u;\n\
                     const uint32_t sub = tid & 7u;\n\
                     const uint32_t g_row = row_base + r_loc;\n\
                     const bool r_valid = (g_row < rows);\n\
                     const uint32_t fid = (factor_idx != nullptr && r_valid) ? __ldg(factor_idx + g_row) : 0u;\n\
                     const float* l_256 = l_256_all + static_cast<uint64_t>(fid) * 65536ull;\n\
                     const float* l_inv = (l_inv_all != nullptr) ? (l_inv_all + static_cast<uint64_t>(fid) * 65536ull) : nullptr;\n\
                     const float* inv_d8 = inv_diag_all + static_cast<uint64_t>(fid) * 2048ull;\n\
                     const uint64_t ch_off = static_cast<uint64_t>(g_row) * static_cast<uint64_t>(in_dim) + static_cast<uint64_t>(chunk_idx) * 256ull;\n\
                     const bool has_rc = (r_cross != nullptr && l_inv != nullptr && e_orig_out != nullptr);\n\
                     const float* wt_ptr = has_rc ? (e_orig_out + static_cast<uint64_t>(g_row) * 256ull) : (w_orig + ch_off);\n\
                     if (has_rc && r_valid) {{\n\
                         for (uint32_t k = 0u; k < 32u; ++k) {{\n\
                             const uint32_t c = k * 8u + sub;\n\
                             s_r_acc[r_loc][c] = r_cross[ch_off + c];\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                     float local_sq = 0.0f;\n\
                     if (r_valid) {{\n\
                         for (uint32_t k = 0u; k < 32u; ++k) {{\n\
                             const uint32_t c = k * 8u + sub;\n\
                             float wv = w_orig[ch_off + c];\n\
                             if (has_rc) {{\n\
                                 for (uint32_t a = c; a < 256u; ++a) {{\n\
                                     wv = fmaf(-s_r_acc[r_loc][a], __ldg(l_inv + a * 256u + c), wv);\n\
                                 }}\n\
                                 e_orig_out[static_cast<uint64_t>(g_row) * 256ull + c] = wv;\n\
                             }}\n\
                             local_sq = fmaf(wv, wv, local_sq);\n\
                         }}\n\
                     }}\n\
                     local_sq += __shfl_xor_sync(0xffffffffu, local_sq, 1);\n\
                     local_sq += __shfl_xor_sync(0xffffffffu, local_sq, 2);\n\
                     local_sq += __shfl_xor_sync(0xffffffffu, local_sq, 4);\n\
                     if (sub == 0u) {{\n\
                         float rms = sqrtf(local_sq * (1.0f / 256.0f));\n\
                         if (rms < 1e-8f) rms = 1e-8f;\n\
                         s_rms[r_loc] = rms;\n\
                         s_best_err[r_loc] = 3.402823466e38f;\n\
                         s_best_sc[r_loc] = __half_as_ushort(__float2half_rn(rms));\n\
                     }}\n\
                     __syncthreads();\n\
                     if (r_valid) {{\n\
                         for (uint32_t k = 0u; k < 32u; ++k) {{\n\
                             const uint32_t c = k * 8u + sub;\n\
                             s_r_acc[r_loc][c] = __ldg(wt_ptr + c);\n\
                         }}\n\
                     }} else {{\n\
                         for (uint32_t k = 0u; k < 32u; ++k) s_r_acc[r_loc][k * 8u + sub] = 0.0f;\n\
                     }}\n\
                     __syncthreads();\n\
                     for (uint32_t k = 0u; k < 32u; ++k) {{\n\
                         const uint32_t c = k * 8u + sub;\n\
                         float acc = 0.0f;\n\
                         for (uint32_t a = c; a < 256u; ++a) {{\n\
                             acc = fmaf(s_r_acc[r_loc][a], __ldg(l_256 + a * 256u + c), acc);\n\
                         }}\n\
                         s_wl[r_loc][c] = acc;\n\
                     }}\n\
                     __syncthreads();\n\
                     const uint32_t gid = lane >> 2u;\n\
                     const uint32_t tig = lane & 3u;\n\
                     const uint16_t* cb_u16 = reinterpret_cast<const uint16_t*>(cb_u8);\n\
                     const __half2* s_nhn2_h2 = reinterpret_cast<const __half2*>(s_nhn2);\n\
                     const uint32_t c16_u32 = 0x4C004C00u;\n\
                     const __half2 c16_h2 = *reinterpret_cast<const __half2*>(&c16_u32);\n\
                     static constexpr float kGrid5[5] = {{0.84f, 0.92f, 1.00f, 1.08f, 1.18f}};\n\
                     for (uint32_t g = 0u; g < 5u; ++g) {{\n\
                         for (uint32_t k = 0u; k < 32u; ++k) s_r_acc[r_loc][k * 8u + sub] = 0.0f;\n\
                         __syncthreads();\n\
                         const float rms_r = s_rms[r_loc];\n\
                         const float s_val = __half2float(__float2half_rn(rms_r * kGrid5[g]));\n\
                         const float inv_s = (s_val > 1e-12f) ? (1.0f / s_val) : 0.0f;\n\
                         for (int j = 31; j >= 0; --j) {{\n\
                             const uint32_t c0 = static_cast<uint32_t>(j) * 8u;\n\
                             const float wt_v = r_valid ? __ldg(wt_ptr + c0 + sub) : 0.0f;\n\
                             float w_tgt = wt_v;\n\
                             if (j < 31) {{\n\
                                 const float* inv_j = inv_d8 + static_cast<uint32_t>(j) * 64u;\n\
                                 float corr = 0.0f;\n\
                                 for (uint32_t a = sub; a < 8u; ++a) {{\n\
                                     corr = fmaf(s_r_acc[r_loc][c0 + a], __ldg(inv_j + a * 8u + sub), corr);\n\
                                 }}\n\
                                 w_tgt -= corr;\n\
                             }}\n\
                             s_wtgt[r_loc][sub] = w_tgt;\n\
                             s_u[r_loc][sub] = __float2half_rn(fabsf(w_tgt) * inv_s);\n\
                             __syncthreads();\n\
                             const uint32_t a_r0 = *reinterpret_cast<const uint32_t*>(&s_u[gid][tig * 2u]);\n\
                             const uint32_t a_r1 = *reinterpret_cast<const uint32_t*>(&s_u[gid + 8u][tig * 2u]);\n\
                             __half best_h0 = __ushort_as_half(0xfbffu);\n\
                             __half best_h1 = __ushort_as_half(0xfbffu);\n\
                             uint32_t best_i0 = 0u;\n\
                             uint32_t best_i1 = 0u;\n\
                             const uint32_t k_start = warp * 1024u;\n\
                             const uint32_t k_end = k_start + 1024u;\n\
                             #pragma unroll 4\n\
                             for (uint32_t k_base = k_start; k_base < k_end; k_base += 16u) {{\n\
                                 const uint32_t b0_raw = __byte_perm(static_cast<uint32_t>(__ldg(cb_u16 + (k_base + gid) * 4u + tig)), 0x00004C4Cu, 0x5140u);\n\
                                 const uint32_t b1_raw = __byte_perm(static_cast<uint32_t>(__ldg(cb_u16 + (k_base + 8u + gid) * 4u + tig)), 0x00004C4Cu, 0x5140u);\n\
                                 const __half2 b0_h2 = __hsub2(*reinterpret_cast<const __half2*>(&b0_raw), c16_h2);\n\
                                 const __half2 b1_h2 = __hsub2(*reinterpret_cast<const __half2*>(&b1_raw), c16_h2);\n\
                                 const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&b0_h2);\n\
                                 const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&b1_h2);\n\
                                 uint32_t d0_a, d1_a, d0_b, d1_b;\n\
                                 asm(\"mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {{%0,%1}}, {{%2,%3}}, {{%4}}, {{%5,%6}};\"\n\
                                     : \"=r\"(d0_a), \"=r\"(d1_a) : \"r\"(a_r0), \"r\"(a_r1), \"r\"(b0), \"r\"(0u), \"r\"(0u));\n\
                                 asm(\"mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {{%0,%1}}, {{%2,%3}}, {{%4}}, {{%5,%6}};\"\n\
                                     : \"=r\"(d0_b), \"=r\"(d1_b) : \"r\"(a_r0), \"r\"(a_r1), \"r\"(b1), \"r\"(0u), \"r\"(0u));\n\
                                 const __half2 nh01 = s_nhn2_h2[(k_base >> 1u) + tig];\n\
                                 const __half2 nh23 = s_nhn2_h2[(k_base >> 1u) + 4u + tig];\n\
                                 const __half2 sc0a = __hadd2(*reinterpret_cast<const __half2*>(&d0_a), nh01);\n\
                                 const __half2 sc0b = __hadd2(*reinterpret_cast<const __half2*>(&d0_b), nh23);\n\
                                 const __half2 sc1a = __hadd2(*reinterpret_cast<const __half2*>(&d1_a), nh01);\n\
                                 const __half2 sc1b = __hadd2(*reinterpret_cast<const __half2*>(&d1_b), nh23);\n\
                                 const uint32_t i0 = k_base + (tig << 1u);\n\
                                 const uint32_t i2 = k_base + 8u + (tig << 1u);\n\
                                 const __half s00 = __low2half(sc0a), s01 = __high2half(sc0a);\n\
                                 const bool g0a = __hgt(s01, s00);\n\
                                 const __half m0a = g0a ? s01 : s00;\n\
                                 const uint32_t j0a = g0a ? (i0 + 1u) : i0;\n\
                                 const __half s02 = __low2half(sc0b), s03 = __high2half(sc0b);\n\
                                 const bool g0b = __hgt(s03, s02);\n\
                                 const __half m0b = g0b ? s03 : s02;\n\
                                 const uint32_t j0b = g0b ? (i2 + 1u) : i2;\n\
                                 const bool g0ab = __hgt(m0b, m0a);\n\
                                 const __half m0 = g0ab ? m0b : m0a;\n\
                                 const uint32_t j0 = g0ab ? j0b : j0a;\n\
                                 if (__hgt(m0, best_h0)) {{ best_h0 = m0; best_i0 = j0; }}\n\
                                 const __half s10 = __low2half(sc1a), s11 = __high2half(sc1a);\n\
                                 const bool g1a = __hgt(s11, s10);\n\
                                 const __half m1a = g1a ? s11 : s10;\n\
                                 const uint32_t j1a = g1a ? (i0 + 1u) : i0;\n\
                                 const __half s12 = __low2half(sc1b), s13 = __high2half(sc1b);\n\
                                 const bool g1b = __hgt(s13, s12);\n\
                                 const __half m1b = g1b ? s13 : s12;\n\
                                 const uint32_t j1b = g1b ? (i2 + 1u) : i2;\n\
                                 const bool g1ab = __hgt(m1b, m1a);\n\
                                 const __half m1 = g1ab ? m1b : m1a;\n\
                                 const uint32_t j1 = g1ab ? j1b : j1a;\n\
                                 if (__hgt(m1, best_h1)) {{ best_h1 = m1; best_i1 = j1; }}\n\
                             }}\n\
                             s_cand[gid][warp * 4u + tig] = static_cast<uint16_t>(best_i0);\n\
                             s_cand[gid + 8u][warp * 4u + tig] = static_cast<uint16_t>(best_i1);\n\
                             __syncthreads();\n\
                             float best_d_loc = 3.402823466e38f;\n\
                             uint32_t best_idx_loc = 0u;\n\
                             uint32_t best_sgn_loc = 0u;\n\
                             for (uint32_t slot = sub; slot < 16u; slot += 8u) {{\n\
                                 const uint32_t cand_i = s_cand[r_loc][slot];\n\
                                 const uint2 cv = __ldg(cb_u2 + cand_i);\n\
                                 float pv[8];\n\
                                 pv[0] = static_cast<float>(cv.x & 0xffu) * (1.0f / 64.0f);\n\
                                 pv[1] = static_cast<float>((cv.x >> 8u) & 0xffu) * (1.0f / 64.0f);\n\
                                 pv[2] = static_cast<float>((cv.x >> 16u) & 0xffu) * (1.0f / 64.0f);\n\
                                 pv[3] = static_cast<float>(cv.x >> 24u) * (1.0f / 64.0f);\n\
                                 pv[4] = static_cast<float>(cv.y & 0xffu) * (1.0f / 64.0f);\n\
                                 pv[5] = static_cast<float>((cv.y >> 8u) & 0xffu) * (1.0f / 64.0f);\n\
                                 pv[6] = static_cast<float>((cv.y >> 16u) & 0xffu) * (1.0f / 64.0f);\n\
                                 pv[7] = static_cast<float>(cv.y >> 24u) * (1.0f / 64.0f);\n\
                                 float ev[8];\n\
                                 float d_tot = 0.0f;\n\
                                 uint32_t sgn = 0u;\n\
                                 #pragma unroll\n\
                                 for (int col = 7; col >= 0; --col) {{\n\
                                     float rem = 0.0f;\n\
                                     #pragma unroll\n\
                                     for (int rr = col + 1; rr < 8; ++rr) {{\n\
                                         rem = fmaf(ev[rr], __ldg(l_256 + (c0 + static_cast<uint32_t>(rr)) * 256u + (c0 + static_cast<uint32_t>(col))), rem);\n\
                                     }}\n\
                                     const float diag = __ldg(l_256 + (c0 + static_cast<uint32_t>(col)) * 256u + (c0 + static_cast<uint32_t>(col)));\n\
                                     const float wt_c = s_wtgt[r_loc][col];\n\
                                     const float ps = pv[col] * s_val;\n\
                                     const float ep = ps - wt_c;\n\
                                     const float em = -ps - wt_c;\n\
                                     const float dp = fmaf(ep, diag, rem);\n\
                                     const float dm = fmaf(em, diag, rem);\n\
                                     if (dp * dp <= dm * dm) {{\n\
                                         ev[col] = ep;\n\
                                         d_tot = fmaf(dp, dp, d_tot);\n\
                                     }} else {{\n\
                                         sgn |= (1u << static_cast<uint32_t>(col));\n\
                                         ev[col] = em;\n\
                                         d_tot = fmaf(dm, dm, d_tot);\n\
                                     }}\n\
                                 }}\n\
                                 if (d_tot < best_d_loc || (d_tot == best_d_loc && cand_i < best_idx_loc)) {{\n\
                                     best_d_loc = d_tot;\n\
                                     best_idx_loc = cand_i;\n\
                                     best_sgn_loc = sgn;\n\
                                 }}\n\
                             }}\n\
                             for (int m = 4; m >= 1; m >>= 1) {{\n\
                                 const float o_d = __shfl_xor_sync(0xffffffffu, best_d_loc, m);\n\
                                 const uint32_t o_i = __shfl_xor_sync(0xffffffffu, best_idx_loc, m);\n\
                                 const uint32_t o_s = __shfl_xor_sync(0xffffffffu, best_sgn_loc, m);\n\
                                 if (o_d < best_d_loc || (o_d == best_d_loc && o_i < best_idx_loc)) {{\n\
                                     best_d_loc = o_d; best_idx_loc = o_i; best_sgn_loc = o_s;\n\
                                 }}\n\
                             }}\n\
                             if (sub == 0u) {{\n\
                                 s_cur_idx_all[r_loc][j] = static_cast<uint16_t>(best_idx_loc);\n\
                                 s_cur_sgn_all[r_loc][j] = static_cast<uint8_t>(best_sgn_loc);\n\
                             }}\n\
                             const float proto_v = static_cast<float>(__ldg(cb_u8 + best_idx_loc * 8u + sub)) * (1.0f / 64.0f);\n\
                             const float cs = ((best_sgn_loc >> sub) & 1u) ? -proto_v : proto_v;\n\
                             s_e_j[r_loc][sub] = fmaf(cs, s_val, -wt_v);\n\
                             __syncthreads();\n\
                             if (j > 0) {{\n\
                                 const float e0 = s_e_j[r_loc][0], e1 = s_e_j[r_loc][1];\n\
                                 const float e2 = s_e_j[r_loc][2], e3 = s_e_j[r_loc][3];\n\
                                 const float e4 = s_e_j[r_loc][4], e5 = s_e_j[r_loc][5];\n\
                                 const float e6 = s_e_j[r_loc][6], e7 = s_e_j[r_loc][7];\n\
                                 const float4* l4 = reinterpret_cast<const float4*>(l_256);\n\
                                 float4* r4 = reinterpret_cast<float4*>(s_r_acc[r_loc]);\n\
                                 const uint32_t n4 = static_cast<uint32_t>(j) * 2u;\n\
                                 for (uint32_t v = sub; v < n4; v += 8u) {{\n\
                                     float4 acc = r4[v];\n\
                                     const float4 a0 = __ldg(l4 + (c0 + 0u) * 64u + v);\n\
                                     const float4 a1 = __ldg(l4 + (c0 + 1u) * 64u + v);\n\
                                     const float4 a2 = __ldg(l4 + (c0 + 2u) * 64u + v);\n\
                                     const float4 a3 = __ldg(l4 + (c0 + 3u) * 64u + v);\n\
                                     const float4 a4 = __ldg(l4 + (c0 + 4u) * 64u + v);\n\
                                     const float4 a5 = __ldg(l4 + (c0 + 5u) * 64u + v);\n\
                                     const float4 a6 = __ldg(l4 + (c0 + 6u) * 64u + v);\n\
                                     const float4 a7 = __ldg(l4 + (c0 + 7u) * 64u + v);\n\
                                     acc.x = fmaf(e0, a0.x, fmaf(e1, a1.x, fmaf(e2, a2.x, fmaf(e3, a3.x, fmaf(e4, a4.x, fmaf(e5, a5.x, fmaf(e6, a6.x, fmaf(e7, a7.x, acc.x))))))));\n\
                                     acc.y = fmaf(e0, a0.y, fmaf(e1, a1.y, fmaf(e2, a2.y, fmaf(e3, a3.y, fmaf(e4, a4.y, fmaf(e5, a5.y, fmaf(e6, a6.y, fmaf(e7, a7.y, acc.y))))))));\n\
                                     acc.z = fmaf(e0, a0.z, fmaf(e1, a1.z, fmaf(e2, a2.z, fmaf(e3, a3.z, fmaf(e4, a4.z, fmaf(e5, a5.z, fmaf(e6, a6.z, fmaf(e7, a7.z, acc.z))))))));\n\
                                     acc.w = fmaf(e0, a0.w, fmaf(e1, a1.w, fmaf(e2, a2.w, fmaf(e3, a3.w, fmaf(e4, a4.w, fmaf(e5, a5.w, fmaf(e6, a6.w, fmaf(e7, a7.w, acc.w))))))));\n\
                                     r4[v] = acc;\n\
                                 }}\n\
                             }}\n\
                             {{\n\
                                 float d_diag = 0.0f;\n\
                                 for (uint32_t a = sub; a < 8u; ++a) {{\n\
                                     d_diag = fmaf(s_e_j[r_loc][a], __ldg(l_256 + (c0 + a) * 256u + (c0 + sub)), d_diag);\n\
                                 }}\n\
                                 s_r_acc[r_loc][c0 + sub] += d_diag;\n\
                             }}\n\
                             __syncthreads();\n\
                         }}\n\
                         float num_loc = 0.0f;\n\
                         float den_loc = 0.0f;\n\
                         for (uint32_t k = 0u; k < 32u; ++k) {{\n\
                             const uint32_t c = k * 8u + sub;\n\
                             const float wl_c = s_wl[r_loc][c];\n\
                             const float cl_c = (s_r_acc[r_loc][c] + wl_c) * inv_s;\n\
                             num_loc = fmaf(wl_c, cl_c, num_loc);\n\
                             den_loc = fmaf(cl_c, cl_c, den_loc);\n\
                         }}\n\
                         num_loc += __shfl_xor_sync(0xffffffffu, num_loc, 1);\n\
                         num_loc += __shfl_xor_sync(0xffffffffu, num_loc, 2);\n\
                         num_loc += __shfl_xor_sync(0xffffffffu, num_loc, 4);\n\
                         den_loc += __shfl_xor_sync(0xffffffffu, den_loc, 1);\n\
                         den_loc += __shfl_xor_sync(0xffffffffu, den_loc, 2);\n\
                         den_loc += __shfl_xor_sync(0xffffffffu, den_loc, 4);\n\
                         const float opt_s = (den_loc > 1e-24f) ? (num_loc / den_loc) : rms_r;\n\
                         const __half s_opt_h = __float2half_rn(opt_s);\n\
                         const float s_opt = __half2float(s_opt_h);\n\
                         const float err = s_opt * fmaf(s_opt, den_loc, -2.0f * num_loc);\n\
                         const bool improved = (err < s_best_err[r_loc]);\n\
                         __syncwarp();\n\
                         if (improved) {{\n\
                             if (sub == 0u) {{\n\
                                 s_best_err[r_loc] = err;\n\
                                 s_best_sc[r_loc] = __half_as_ushort(s_opt_h);\n\
                             }}\n\
                             for (uint32_t p = sub; p < 32u; p += 8u) {{\n\
                                 s_best_idx_all[r_loc][p] = s_cur_idx_all[r_loc][p];\n\
                                 s_best_sgn_all[r_loc][p] = s_cur_sgn_all[r_loc][p];\n\
                             }}\n\
                         }}\n\
                         __syncthreads();\n\
                     }}\n\
                     if (r_valid) {{\n\
                         const uint32_t n_chunks = in_dim >> 8u;\n\
                         if (sub == 0u) scales_out[static_cast<uint64_t>(g_row) * n_chunks + chunk_idx] = __ushort_as_half(s_best_sc[r_loc]);\n\
                         uint8_t* dst = codes_out + (static_cast<uint64_t>(g_row) * n_chunks + chunk_idx) * 80ull;\n\
                         for (uint32_t p = sub; p < 16u; p += 8u) {{\n\
                             const uint32_t a = s_best_idx_all[r_loc][2u * p];\n\
                             const uint32_t b = s_best_idx_all[r_loc][2u * p + 1u];\n\
                             dst[p * 3u] = static_cast<uint8_t>(a & 0xffu);\n\
                             dst[p * 3u + 1u] = static_cast<uint8_t>(((a >> 8u) & 0x0fu) | ((b & 0x0fu) << 4u));\n\
                             dst[p * 3u + 2u] = static_cast<uint8_t>((b >> 4u) & 0xffu);\n\
                         }}\n\
                         for (uint32_t p = sub; p < 32u; p += 8u) dst[48u + p] = s_best_sgn_all[r_loc][p];\n\
                         if (e_orig_out != nullptr) {{\n\
                             const float s_fin = __half2float(__ushort_as_half(s_best_sc[r_loc]));\n\
                             float* eo = e_orig_out + static_cast<uint64_t>(g_row) * 256ull;\n\
                             for (uint32_t k = 0u; k < 32u; ++k) {{\n\
                                 const uint32_t idx = s_best_idx_all[r_loc][k];\n\
                                 const uint8_t sgn = s_best_sgn_all[r_loc][k];\n\
                                 const float pv = static_cast<float>(__ldg(cb_u8 + idx * 8u + sub)) * (1.0f / 64.0f);\n\
                                 const float cs = ((sgn >> sub) & 1u) ? -pv : pv;\n\
                                 const uint32_t c = k * 8u + sub;\n\
                                 eo[c] = fmaf(cs, s_fin, -w_orig[ch_off + c]);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::LdlqChunkAbsvq8d256 | UtilityOp::LdlqChunkAbsvq8d16 => {
            let (cb_k, pack_epilogue, label) = match op {
                UtilityOp::LdlqChunkAbsvq8d256 => (
                    256u32,
                    "        uint8_t* dst = codes_out + (static_cast<uint64_t>(g_row) * n_chunks + chunk_idx) * 64ull;\n\
                             for (uint32_t p = sub; p < 32u; p += 8u) {{\n\
                                 dst[2u * p] = static_cast<uint8_t>(s_best_idx_all[r_loc][p] & 0xffu);\n\
                                 dst[2u * p + 1u] = s_best_sgn_all[r_loc][p];\n\
                             }}\n",
                    "AbsVQ-8D-256",
                ),
                _ => (
                    16u32,
                    "        uint8_t* dst = codes_out + (static_cast<uint64_t>(g_row) * n_chunks + chunk_idx) * 48ull;\n\
                             for (uint32_t p = sub; p < 16u; p += 8u) {{\n\
                                 const uint32_t a = s_best_idx_all[r_loc][2u * p] & 0x0fu;\n\
                                 const uint32_t b = s_best_idx_all[r_loc][2u * p + 1u] & 0x0fu;\n\
                                 dst[p] = static_cast<uint8_t>(a | (b << 4u));\n\
                             }}\n\
                             for (uint32_t p = sub; p < 32u; p += 8u) dst[16u + p] = s_best_sgn_all[r_loc][p];\n",
                    "AbsVQ-8D-16",
                ),
            };
            let pack_code = pack_epilogue.replace("{{", "{").replace("}}", "}");
            let _ = writeln!(
                out,
                "\n// Composable Utility IR (GPU Hybrid LDLQ Block-8 {label}: exact FP32 L_{{j,j}} sign/metric search + 0B stack/spills)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     __shared__ float s_r_acc[16][256];\n\
                     __shared__ float s_wl[16][256];\n\
                     __shared__ float s_wtgt[16][8];\n\
                     __shared__ float s_e_j[16][8];\n\
                     __shared__ uint16_t s_best_idx_all[16][32];\n\
                     __shared__ uint8_t s_best_sgn_all[16][32];\n\
                     __shared__ uint16_t s_cur_idx_all[16][32];\n\
                     __shared__ uint8_t s_cur_sgn_all[16][32];\n\
                     __shared__ float s_rms[16];\n\
                     __shared__ float s_best_err[16];\n\
                     __shared__ uint16_t s_best_sc[16];\n\
                     const uint32_t tid = threadIdx.x;\n\
                     const uint32_t row_base = blockIdx.x * 16u;\n\
                     if (row_base >= rows) return;\n\
                     const uint2* cb_u2 = reinterpret_cast<const uint2*>(cb_u8);\n\
                     const uint32_t r_loc = tid >> 3u;\n\
                     const uint32_t sub = tid & 7u;\n\
                     const uint32_t g_row = row_base + r_loc;\n\
                     const bool r_valid = (g_row < rows);\n\
                     const uint32_t fid = (factor_idx != nullptr && r_valid) ? __ldg(factor_idx + g_row) : 0u;\n\
                     const float* l_256 = l_256_all + static_cast<uint64_t>(fid) * 65536ull;\n\
                     const float* l_inv = (l_inv_all != nullptr) ? (l_inv_all + static_cast<uint64_t>(fid) * 65536ull) : nullptr;\n\
                     const float* inv_d8 = inv_diag_all + static_cast<uint64_t>(fid) * 2048ull;\n\
                     const uint64_t ch_off = static_cast<uint64_t>(g_row) * static_cast<uint64_t>(in_dim) + static_cast<uint64_t>(chunk_idx) * 256ull;\n\
                     const bool has_rc = (r_cross != nullptr && l_inv != nullptr && e_orig_out != nullptr);\n\
                     const float* wt_ptr = has_rc ? (e_orig_out + static_cast<uint64_t>(g_row) * 256ull) : (w_orig + ch_off);\n\
                     if (has_rc && r_valid) {{\n\
                         for (uint32_t k = 0u; k < 32u; ++k) {{\n\
                             const uint32_t c = k * 8u + sub;\n\
                             s_r_acc[r_loc][c] = r_cross[ch_off + c];\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                     float local_sq = 0.0f;\n\
                     if (r_valid) {{\n\
                         for (uint32_t k = 0u; k < 32u; ++k) {{\n\
                             const uint32_t c = k * 8u + sub;\n\
                             float wv = w_orig[ch_off + c];\n\
                             if (has_rc) {{\n\
                                 for (uint32_t a = c; a < 256u; ++a) {{\n\
                                     wv = fmaf(-s_r_acc[r_loc][a], __ldg(l_inv + a * 256u + c), wv);\n\
                                 }}\n\
                                 e_orig_out[static_cast<uint64_t>(g_row) * 256ull + c] = wv;\n\
                             }}\n\
                             local_sq = fmaf(wv, wv, local_sq);\n\
                         }}\n\
                     }}\n\
                     local_sq += __shfl_xor_sync(0xffffffffu, local_sq, 1);\n\
                     local_sq += __shfl_xor_sync(0xffffffffu, local_sq, 2);\n\
                     local_sq += __shfl_xor_sync(0xffffffffu, local_sq, 4);\n\
                     if (sub == 0u) {{\n\
                         float rms = sqrtf(local_sq * (1.0f / 256.0f));\n\
                         if (rms < 1e-8f) rms = 1e-8f;\n\
                         s_rms[r_loc] = rms;\n\
                         s_best_err[r_loc] = 3.402823466e38f;\n\
                         s_best_sc[r_loc] = __half_as_ushort(__float2half_rn(rms));\n\
                     }}\n\
                     __syncthreads();\n\
                     if (r_valid) {{\n\
                         for (uint32_t k = 0u; k < 32u; ++k) {{\n\
                             const uint32_t c = k * 8u + sub;\n\
                             s_r_acc[r_loc][c] = __ldg(wt_ptr + c);\n\
                         }}\n\
                     }} else {{\n\
                         for (uint32_t k = 0u; k < 32u; ++k) s_r_acc[r_loc][k * 8u + sub] = 0.0f;\n\
                     }}\n\
                     __syncthreads();\n\
                     for (uint32_t k = 0u; k < 32u; ++k) {{\n\
                         const uint32_t c = k * 8u + sub;\n\
                         float acc = 0.0f;\n\
                         for (uint32_t a = c; a < 256u; ++a) {{\n\
                             acc = fmaf(s_r_acc[r_loc][a], __ldg(l_256 + a * 256u + c), acc);\n\
                         }}\n\
                         s_wl[r_loc][c] = acc;\n\
                     }}\n\
                     __syncthreads();\n\
                     static constexpr float kGrid5[5] = {{0.84f, 0.92f, 1.00f, 1.08f, 1.18f}};\n\
                     for (uint32_t g = 0u; g < 5u; ++g) {{\n\
                         for (uint32_t k = 0u; k < 32u; ++k) s_r_acc[r_loc][k * 8u + sub] = 0.0f;\n\
                         __syncthreads();\n\
                         const float rms_r = s_rms[r_loc];\n\
                         const float s_val = __half2float(__float2half_rn(rms_r * kGrid5[g]));\n\
                         const float inv_s = (s_val > 1e-12f) ? (1.0f / s_val) : 0.0f;\n\
                         for (int j = 31; j >= 0; --j) {{\n\
                             const uint32_t c0 = static_cast<uint32_t>(j) * 8u;\n\
                             const float wt_v = r_valid ? __ldg(wt_ptr + c0 + sub) : 0.0f;\n\
                             float w_tgt = wt_v;\n\
                             if (j < 31) {{\n\
                                 const float* inv_j = inv_d8 + static_cast<uint32_t>(j) * 64u;\n\
                                 float corr = 0.0f;\n\
                                 for (uint32_t a = sub; a < 8u; ++a) {{\n\
                                     corr = fmaf(s_r_acc[r_loc][c0 + a], __ldg(inv_j + a * 8u + sub), corr);\n\
                                 }}\n\
                                 w_tgt -= corr;\n\
                             }}\n\
                             s_wtgt[r_loc][sub] = w_tgt;\n\
                             __syncwarp();\n\
                             float best_d_loc = 3.402823466e38f;\n\
                             uint32_t best_idx_loc = 0u;\n\
                             uint32_t best_sgn_loc = 0u;\n\
                             for (uint32_t cand_i = sub; cand_i < {cb_k}u; cand_i += 8u) {{\n\
                                 const uint2 cv = __ldg(cb_u2 + cand_i);\n\
                                 float pv[8];\n\
                                 pv[0] = static_cast<float>(cv.x & 0xffu) * (1.0f / 64.0f);\n\
                                 pv[1] = static_cast<float>((cv.x >> 8u) & 0xffu) * (1.0f / 64.0f);\n\
                                 pv[2] = static_cast<float>((cv.x >> 16u) & 0xffu) * (1.0f / 64.0f);\n\
                                 pv[3] = static_cast<float>(cv.x >> 24u) * (1.0f / 64.0f);\n\
                                 pv[4] = static_cast<float>(cv.y & 0xffu) * (1.0f / 64.0f);\n\
                                 pv[5] = static_cast<float>((cv.y >> 8u) & 0xffu) * (1.0f / 64.0f);\n\
                                 pv[6] = static_cast<float>((cv.y >> 16u) & 0xffu) * (1.0f / 64.0f);\n\
                                 pv[7] = static_cast<float>(cv.y >> 24u) * (1.0f / 64.0f);\n\
                                 float ev[8];\n\
                                 float d_tot = 0.0f;\n\
                                 uint32_t sgn = 0u;\n\
                                 #pragma unroll\n\
                                 for (int col = 7; col >= 0; --col) {{\n\
                                     float rem = 0.0f;\n\
                                     #pragma unroll\n\
                                     for (int rr = col + 1; rr < 8; ++rr) {{\n\
                                         rem = fmaf(ev[rr], __ldg(l_256 + (c0 + static_cast<uint32_t>(rr)) * 256u + (c0 + static_cast<uint32_t>(col))), rem);\n\
                                     }}\n\
                                     const float diag = __ldg(l_256 + (c0 + static_cast<uint32_t>(col)) * 256u + (c0 + static_cast<uint32_t>(col)));\n\
                                     const float wt_c = s_wtgt[r_loc][col];\n\
                                     const float ps = pv[col] * s_val;\n\
                                     const float ep = ps - wt_c;\n\
                                     const float em = -ps - wt_c;\n\
                                     const float dp = fmaf(ep, diag, rem);\n\
                                     const float dm = fmaf(em, diag, rem);\n\
                                     if (dp * dp <= dm * dm) {{\n\
                                         ev[col] = ep;\n\
                                         d_tot = fmaf(dp, dp, d_tot);\n\
                                     }} else {{\n\
                                         sgn |= (1u << static_cast<uint32_t>(col));\n\
                                         ev[col] = em;\n\
                                         d_tot = fmaf(dm, dm, d_tot);\n\
                                     }}\n\
                                 }}\n\
                                 if (d_tot < best_d_loc || (d_tot == best_d_loc && cand_i < best_idx_loc)) {{\n\
                                     best_d_loc = d_tot;\n\
                                     best_idx_loc = cand_i;\n\
                                     best_sgn_loc = sgn;\n\
                                 }}\n\
                             }}\n\
                             for (int m = 4; m >= 1; m >>= 1) {{\n\
                                 const float o_d = __shfl_xor_sync(0xffffffffu, best_d_loc, m);\n\
                                 const uint32_t o_i = __shfl_xor_sync(0xffffffffu, best_idx_loc, m);\n\
                                 const uint32_t o_s = __shfl_xor_sync(0xffffffffu, best_sgn_loc, m);\n\
                                 if (o_d < best_d_loc || (o_d == best_d_loc && o_i < best_idx_loc)) {{\n\
                                     best_d_loc = o_d; best_idx_loc = o_i; best_sgn_loc = o_s;\n\
                                 }}\n\
                             }}\n\
                             if (sub == 0u) {{\n\
                                 s_cur_idx_all[r_loc][j] = static_cast<uint16_t>(best_idx_loc);\n\
                                 s_cur_sgn_all[r_loc][j] = static_cast<uint8_t>(best_sgn_loc);\n\
                             }}\n\
                             const float proto_v = static_cast<float>(__ldg(cb_u8 + best_idx_loc * 8u + sub)) * (1.0f / 64.0f);\n\
                             const float cs = ((best_sgn_loc >> sub) & 1u) ? -proto_v : proto_v;\n\
                             s_e_j[r_loc][sub] = fmaf(cs, s_val, -wt_v);\n\
                             __syncwarp();\n\
                             if (j > 0) {{\n\
                                 const float e0 = s_e_j[r_loc][0], e1 = s_e_j[r_loc][1];\n\
                                 const float e2 = s_e_j[r_loc][2], e3 = s_e_j[r_loc][3];\n\
                                 const float e4 = s_e_j[r_loc][4], e5 = s_e_j[r_loc][5];\n\
                                 const float e6 = s_e_j[r_loc][6], e7 = s_e_j[r_loc][7];\n\
                                 const float4* l4 = reinterpret_cast<const float4*>(l_256);\n\
                                 float4* r4 = reinterpret_cast<float4*>(s_r_acc[r_loc]);\n\
                                 const uint32_t n4 = static_cast<uint32_t>(j) * 2u;\n\
                                 for (uint32_t v = sub; v < n4; v += 8u) {{\n\
                                     float4 acc = r4[v];\n\
                                     const float4 a0 = __ldg(l4 + (c0 + 0u) * 64u + v);\n\
                                     const float4 a1 = __ldg(l4 + (c0 + 1u) * 64u + v);\n\
                                     const float4 a2 = __ldg(l4 + (c0 + 2u) * 64u + v);\n\
                                     const float4 a3 = __ldg(l4 + (c0 + 3u) * 64u + v);\n\
                                     const float4 a4 = __ldg(l4 + (c0 + 4u) * 64u + v);\n\
                                     const float4 a5 = __ldg(l4 + (c0 + 5u) * 64u + v);\n\
                                     const float4 a6 = __ldg(l4 + (c0 + 6u) * 64u + v);\n\
                                     const float4 a7 = __ldg(l4 + (c0 + 7u) * 64u + v);\n\
                                     acc.x = fmaf(e0, a0.x, fmaf(e1, a1.x, fmaf(e2, a2.x, fmaf(e3, a3.x, fmaf(e4, a4.x, fmaf(e5, a5.x, fmaf(e6, a6.x, fmaf(e7, a7.x, acc.x))))))));\n\
                                     acc.y = fmaf(e0, a0.y, fmaf(e1, a1.y, fmaf(e2, a2.y, fmaf(e3, a3.y, fmaf(e4, a4.y, fmaf(e5, a5.y, fmaf(e6, a6.y, fmaf(e7, a7.y, acc.y))))))));\n\
                                     acc.z = fmaf(e0, a0.z, fmaf(e1, a1.z, fmaf(e2, a2.z, fmaf(e3, a3.z, fmaf(e4, a4.z, fmaf(e5, a5.z, fmaf(e6, a6.z, fmaf(e7, a7.z, acc.z))))))));\n\
                                     acc.w = fmaf(e0, a0.w, fmaf(e1, a1.w, fmaf(e2, a2.w, fmaf(e3, a3.w, fmaf(e4, a4.w, fmaf(e5, a5.w, fmaf(e6, a6.w, fmaf(e7, a7.w, acc.w))))))));\n\
                                     r4[v] = acc;\n\
                                 }}\n\
                             }}\n\
                             {{\n\
                                 float d_diag = 0.0f;\n\
                                 for (uint32_t a = sub; a < 8u; ++a) {{\n\
                                     d_diag = fmaf(s_e_j[r_loc][a], __ldg(l_256 + (c0 + a) * 256u + (c0 + sub)), d_diag);\n\
                                 }}\n\
                                 s_r_acc[r_loc][c0 + sub] += d_diag;\n\
                             }}\n\
                             __syncwarp();\n\
                         }}\n\
                         __syncthreads();\n\
                         float num_loc = 0.0f;\n\
                         float den_loc = 0.0f;\n\
                         for (uint32_t k = 0u; k < 32u; ++k) {{\n\
                             const uint32_t c = k * 8u + sub;\n\
                             const float wl_c = s_wl[r_loc][c];\n\
                             const float cl_c = (s_r_acc[r_loc][c] + wl_c) * inv_s;\n\
                             num_loc = fmaf(wl_c, cl_c, num_loc);\n\
                             den_loc = fmaf(cl_c, cl_c, den_loc);\n\
                         }}\n\
                         num_loc += __shfl_xor_sync(0xffffffffu, num_loc, 1);\n\
                         num_loc += __shfl_xor_sync(0xffffffffu, num_loc, 2);\n\
                         num_loc += __shfl_xor_sync(0xffffffffu, num_loc, 4);\n\
                         den_loc += __shfl_xor_sync(0xffffffffu, den_loc, 1);\n\
                         den_loc += __shfl_xor_sync(0xffffffffu, den_loc, 2);\n\
                         den_loc += __shfl_xor_sync(0xffffffffu, den_loc, 4);\n\
                         const float opt_s = (den_loc > 1e-24f) ? (num_loc / den_loc) : rms_r;\n\
                         const __half s_opt_h = __float2half_rn(opt_s);\n\
                         const float s_opt = __half2float(s_opt_h);\n\
                         const float err = s_opt * fmaf(s_opt, den_loc, -2.0f * num_loc);\n\
                         const bool improved = (err < s_best_err[r_loc]);\n\
                         __syncwarp();\n\
                         if (improved) {{\n\
                             if (sub == 0u) {{\n\
                                 s_best_err[r_loc] = err;\n\
                                 s_best_sc[r_loc] = __half_as_ushort(s_opt_h);\n\
                             }}\n\
                             for (uint32_t p = sub; p < 32u; p += 8u) {{\n\
                                 s_best_idx_all[r_loc][p] = s_cur_idx_all[r_loc][p];\n\
                                 s_best_sgn_all[r_loc][p] = s_cur_sgn_all[r_loc][p];\n\
                             }}\n\
                         }}\n\
                         __syncthreads();\n\
                     }}\n\
                     if (r_valid) {{\n\
                         const uint32_t n_chunks = in_dim >> 8u;\n\
                         if (sub == 0u) scales_out[static_cast<uint64_t>(g_row) * n_chunks + chunk_idx] = __ushort_as_half(s_best_sc[r_loc]);\n\
{pack_code}\
                         if (e_orig_out != nullptr) {{\n\
                             const float s_fin = __half2float(__ushort_as_half(s_best_sc[r_loc]));\n\
                             float* eo = e_orig_out + static_cast<uint64_t>(g_row) * 256ull;\n\
                             for (uint32_t k = 0u; k < 32u; ++k) {{\n\
                                 const uint32_t idx = s_best_idx_all[r_loc][k];\n\
                                 const uint8_t sgn = s_best_sgn_all[r_loc][k];\n\
                                 const float pv = static_cast<float>(__ldg(cb_u8 + idx * 8u + sub)) * (1.0f / 64.0f);\n\
                                 const float cs = ((sgn >> sub) & 1u) ? -pv : pv;\n\
                                 const uint32_t c = k * 8u + sub;\n\
                                 eo[c] = fmaf(cs, s_fin, -w_orig[ch_off + c]);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::LdlqChunkAbsvq4d256 => {
            let _ = writeln!(
                out,
                "\n// Composable Utility IR (GPU Hybrid LDLQ Block-4 AbsVQ-4D-256: exact FP32 + 0B stack/spills)\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     __shared__ float s_cb[256][4];\n\
                     __shared__ float s_r_acc[16][256];\n\
                     __shared__ float s_wl[16][256];\n\
                     __shared__ float s_u4[16][4];\n\
                     __shared__ float s_e4[16][4];\n\
                     __shared__ uint8_t s_best_idx[16][64];\n\
                     __shared__ uint8_t s_best_sgn[16][32];\n\
                     __shared__ uint8_t s_cur_idx[16][64];\n\
                     __shared__ uint8_t s_cur_sgn[16][32];\n\
                     __shared__ float s_rms[16];\n\
                     __shared__ float s_best_err[16];\n\
                     __shared__ uint16_t s_best_sc[16];\n\
                     const uint32_t tid = threadIdx.x;\n\
                     const uint32_t row_base = blockIdx.x * 16u;\n\
                     if (row_base >= rows) return;\n\
                     for (uint32_t i = tid; i < 256u; i += 128u) {{\n\
                         const float c0 = static_cast<float>(__ldg(cb_u8 + i * 4u + 0u)) * (1.0f / 64.0f);\n\
                         const float c1 = static_cast<float>(__ldg(cb_u8 + i * 4u + 1u)) * (1.0f / 64.0f);\n\
                         const float c2 = static_cast<float>(__ldg(cb_u8 + i * 4u + 2u)) * (1.0f / 64.0f);\n\
                         const float c3 = static_cast<float>(__ldg(cb_u8 + i * 4u + 3u)) * (1.0f / 64.0f);\n\
                         s_cb[i][0] = c0; s_cb[i][1] = c1; s_cb[i][2] = c2; s_cb[i][3] = c3;\n\
                     }}\n\
                     const uint32_t r_loc = tid >> 3u;\n\
                     const uint32_t sub = tid & 7u;\n\
                     const uint32_t g_row = row_base + r_loc;\n\
                     const bool r_valid = (g_row < rows);\n\
                     const uint32_t fid = (factor_idx != nullptr && r_valid) ? __ldg(factor_idx + g_row) : 0u;\n\
                     const float* l_256 = l_256_all + static_cast<uint64_t>(fid) * 65536ull;\n\
                     const float* l_inv = (l_inv_all != nullptr) ? (l_inv_all + static_cast<uint64_t>(fid) * 65536ull) : nullptr;\n\
                     const float* inv_d4 = inv_diag_all + static_cast<uint64_t>(fid) * 1024ull;\n\
                     const uint64_t ch_off = static_cast<uint64_t>(g_row) * static_cast<uint64_t>(in_dim) + static_cast<uint64_t>(chunk_idx) * 256ull;\n\
                     const bool has_rc = (r_cross != nullptr && l_inv != nullptr && e_orig_out != nullptr);\n\
                     const float* wt_ptr = has_rc ? (e_orig_out + static_cast<uint64_t>(g_row) * 256ull) : (w_orig + ch_off);\n\
                     if (has_rc && r_valid) {{\n\
                         for (uint32_t k = 0u; k < 32u; ++k) {{\n\
                             const uint32_t c = k * 8u + sub;\n\
                             s_r_acc[r_loc][c] = r_cross[ch_off + c];\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                     float local_sq = 0.0f;\n\
                     if (r_valid) {{\n\
                         for (uint32_t k = 0u; k < 32u; ++k) {{\n\
                             const uint32_t c = k * 8u + sub;\n\
                             float wv = w_orig[ch_off + c];\n\
                             if (has_rc) {{\n\
                                 for (uint32_t a = c; a < 256u; ++a) wv = fmaf(-s_r_acc[r_loc][a], __ldg(l_inv + a * 256u + c), wv);\n\
                                 e_orig_out[static_cast<uint64_t>(g_row) * 256ull + c] = wv;\n\
                             }}\n\
                             local_sq = fmaf(wv, wv, local_sq);\n\
                         }}\n\
                     }}\n\
                     local_sq += __shfl_xor_sync(0xffffffffu, local_sq, 1);\n\
                     local_sq += __shfl_xor_sync(0xffffffffu, local_sq, 2);\n\
                     local_sq += __shfl_xor_sync(0xffffffffu, local_sq, 4);\n\
                     if (sub == 0u) {{\n\
                         float rms = sqrtf(local_sq * (1.0f / 256.0f));\n\
                         if (rms < 1e-8f) rms = 1e-8f;\n\
                         s_rms[r_loc] = rms;\n\
                         s_best_err[r_loc] = 3.402823466e38f;\n\
                         s_best_sc[r_loc] = __half_as_ushort(__float2half_rn(rms));\n\
                     }}\n\
                     __syncthreads();\n\
                     if (r_valid) {{\n\
                         for (uint32_t k = 0u; k < 32u; ++k) s_r_acc[r_loc][k * 8u + sub] = __ldg(wt_ptr + k * 8u + sub);\n\
                     }} else {{\n\
                         for (uint32_t k = 0u; k < 32u; ++k) s_r_acc[r_loc][k * 8u + sub] = 0.0f;\n\
                     }}\n\
                     __syncthreads();\n\
                     for (uint32_t k = 0u; k < 32u; ++k) {{\n\
                         const uint32_t c = k * 8u + sub;\n\
                         float acc = 0.0f;\n\
                         for (uint32_t a = c; a < 256u; ++a) acc = fmaf(s_r_acc[r_loc][a], __ldg(l_256 + a * 256u + c), acc);\n\
                         s_wl[r_loc][c] = acc;\n\
                     }}\n\
                     __syncthreads();\n\
                     static constexpr float kGrid5[5] = {{0.84f, 0.92f, 1.00f, 1.08f, 1.18f}};\n\
                     for (uint32_t g = 0u; g < 5u; ++g) {{\n\
                         for (uint32_t k = 0u; k < 32u; ++k) s_r_acc[r_loc][k * 8u + sub] = 0.0f;\n\
                         for (uint32_t p = sub; p < 32u; p += 8u) s_cur_sgn[r_loc][p] = 0u;\n\
                         __syncthreads();\n\
                         const float rms_r = s_rms[r_loc];\n\
                         const float s_val = __half2float(__float2half_rn(rms_r * kGrid5[g]));\n\
                         const float inv_s = (s_val > 1e-12f) ? (1.0f / s_val) : 0.0f;\n\
                         for (int j = 63; j >= 0; --j) {{\n\
                             const uint32_t c0 = static_cast<uint32_t>(j) * 4u;\n\
                             float wt_v = 0.0f;\n\
                             if (sub < 4u) {{\n\
                                 wt_v = r_valid ? __ldg(wt_ptr + c0 + sub) : 0.0f;\n\
                                 float w_tgt = wt_v;\n\
                                 if (j < 63) {{\n\
                                     const float* inv_j = inv_d4 + static_cast<uint32_t>(j) * 16u;\n\
                                     float corr = 0.0f;\n\
                                     for (uint32_t a = sub; a < 4u; ++a) corr = fmaf(s_r_acc[r_loc][c0 + a], __ldg(inv_j + a * 4u + sub), corr);\n\
                                     w_tgt -= corr;\n\
                                 }}\n\
                                 s_u4[r_loc][sub] = w_tgt;\n\
                             }}\n\
                             __syncwarp();\n\
                             const float w0 = s_u4[r_loc][0], w1 = s_u4[r_loc][1], w2 = s_u4[r_loc][2], w3 = s_u4[r_loc][3];\n\
                             const float l00 = __ldg(l_256 + (c0 + 0u) * 256u + (c0 + 0u));\n\
                             const float l10 = __ldg(l_256 + (c0 + 1u) * 256u + (c0 + 0u));\n\
                             const float l11 = __ldg(l_256 + (c0 + 1u) * 256u + (c0 + 1u));\n\
                             const float l20 = __ldg(l_256 + (c0 + 2u) * 256u + (c0 + 0u));\n\
                             const float l21 = __ldg(l_256 + (c0 + 2u) * 256u + (c0 + 1u));\n\
                             const float l22 = __ldg(l_256 + (c0 + 2u) * 256u + (c0 + 2u));\n\
                             const float l30 = __ldg(l_256 + (c0 + 3u) * 256u + (c0 + 0u));\n\
                             const float l31 = __ldg(l_256 + (c0 + 3u) * 256u + (c0 + 1u));\n\
                             const float l32 = __ldg(l_256 + (c0 + 3u) * 256u + (c0 + 2u));\n\
                             const float l33 = __ldg(l_256 + (c0 + 3u) * 256u + (c0 + 3u));\n\
                             float best_d_loc = 3.402823466e38f;\n\
                             uint32_t best_ci = 0u;\n\
                             uint32_t best_sgn = 0u;\n\
                             for (uint32_t ci = sub; ci < 256u; ci += 8u) {{\n\
                                 uint32_t sgn = 0u;\n\
                                 const float p3 = s_cb[ci][3] * s_val;\n\
                                 const float e3p = p3 - w3, e3m = -p3 - w3;\n\
                                 const float d3p = e3p * l33, d3m = e3m * l33;\n\
                                 float e3, d_tot;\n\
                                 if (d3p * d3p <= d3m * d3m) {{ e3 = e3p; d_tot = d3p * d3p; }} else {{ sgn |= 8u; e3 = e3m; d_tot = d3m * d3m; }}\n\
                                 const float p2 = s_cb[ci][2] * s_val;\n\
                                 const float rem2 = e3 * l32;\n\
                                 const float e2p = p2 - w2, e2m = -p2 - w2;\n\
                                 const float d2p = fmaf(e2p, l22, rem2), d2m = fmaf(e2m, l22, rem2);\n\
                                 float e2;\n\
                                 if (d2p * d2p <= d2m * d2m) {{ e2 = e2p; d_tot = fmaf(d2p, d2p, d_tot); }} else {{ sgn |= 4u; e2 = e2m; d_tot = fmaf(d2m, d2m, d_tot); }}\n\
                                 const float p1 = s_cb[ci][1] * s_val;\n\
                                 const float rem1 = fmaf(e3, l31, e2 * l21);\n\
                                 const float e1p = p1 - w1, e1m = -p1 - w1;\n\
                                 const float d1p = fmaf(e1p, l11, rem1), d1m = fmaf(e1m, l11, rem1);\n\
                                 float e1;\n\
                                 if (d1p * d1p <= d1m * d1m) {{ e1 = e1p; d_tot = fmaf(d1p, d1p, d_tot); }} else {{ sgn |= 2u; e1 = e1m; d_tot = fmaf(d1m, d1m, d_tot); }}\n\
                                 const float p0 = s_cb[ci][0] * s_val;\n\
                                 const float rem0 = fmaf(e3, l30, fmaf(e2, l20, e1 * l10));\n\
                                 const float e0p = p0 - w0, e0m = -p0 - w0;\n\
                                 const float d0p = fmaf(e0p, l00, rem0), d0m = fmaf(e0m, l00, rem0);\n\
                                 if (d0p * d0p <= d0m * d0m) {{ d_tot = fmaf(d0p, d0p, d_tot); }} else {{ sgn |= 1u; d_tot = fmaf(d0m, d0m, d_tot); }}\n\
                                 if (d_tot < best_d_loc || (d_tot == best_d_loc && ci < best_ci)) {{ best_d_loc = d_tot; best_ci = ci; best_sgn = sgn; }}\n\
                             }}\n\
                             for (int m = 4; m >= 1; m >>= 1) {{\n\
                                 const float o_d = __shfl_xor_sync(0xffffffffu, best_d_loc, m);\n\
                                 const uint32_t o_ci = __shfl_xor_sync(0xffffffffu, best_ci, m);\n\
                                 const uint32_t o_s = __shfl_xor_sync(0xffffffffu, best_sgn, m);\n\
                                 if (o_d < best_d_loc || (o_d == best_d_loc && o_ci < best_ci)) {{\n\
                                     best_d_loc = o_d; best_ci = o_ci; best_sgn = o_s;\n\
                                 }}\n\
                             }}\n\
                             if (sub == 0u) {{\n\
                                 s_cur_idx[r_loc][j] = static_cast<uint8_t>(best_ci);\n\
                                 const uint32_t b_lane = static_cast<uint32_t>(j) >> 1u;\n\
                                 if ((j & 1) == 0) s_cur_sgn[r_loc][b_lane] |= static_cast<uint8_t>(best_sgn);\n\
                                 else s_cur_sgn[r_loc][b_lane] |= static_cast<uint8_t>(best_sgn << 4u);\n\
                             }}\n\
                             if (sub < 4u) {{\n\
                                 const float pv = s_cb[best_ci][sub];\n\
                                 const float cs = ((best_sgn >> sub) & 1u) ? -pv : pv;\n\
                                 s_e4[r_loc][sub] = fmaf(cs, s_val, -wt_v);\n\
                             }}\n\
                             __syncwarp();\n\
                             if (j > 0) {{\n\
                                 const float e0 = s_e4[r_loc][0], e1 = s_e4[r_loc][1], e2 = s_e4[r_loc][2], e3 = s_e4[r_loc][3];\n\
                                 const float4* l4 = reinterpret_cast<const float4*>(l_256);\n\
                                 float4* r4 = reinterpret_cast<float4*>(s_r_acc[r_loc]);\n\
                                 for (uint32_t v = sub; v < static_cast<uint32_t>(j); v += 8u) {{\n\
                                     float4 acc = r4[v];\n\
                                     const float4 a0 = __ldg(l4 + (c0 + 0u) * 64u + v);\n\
                                     const float4 a1 = __ldg(l4 + (c0 + 1u) * 64u + v);\n\
                                     const float4 a2 = __ldg(l4 + (c0 + 2u) * 64u + v);\n\
                                     const float4 a3 = __ldg(l4 + (c0 + 3u) * 64u + v);\n\
                                     acc.x = fmaf(e0, a0.x, fmaf(e1, a1.x, fmaf(e2, a2.x, fmaf(e3, a3.x, acc.x))));\n\
                                     acc.y = fmaf(e0, a0.y, fmaf(e1, a1.y, fmaf(e2, a2.y, fmaf(e3, a3.y, acc.y))));\n\
                                     acc.z = fmaf(e0, a0.z, fmaf(e1, a1.z, fmaf(e2, a2.z, fmaf(e3, a3.z, acc.z))));\n\
                                     acc.w = fmaf(e0, a0.w, fmaf(e1, a1.w, fmaf(e2, a2.w, fmaf(e3, a3.w, acc.w))));\n\
                                     r4[v] = acc;\n\
                                 }}\n\
                             }}\n\
                             if (sub < 4u) {{\n\
                                 float d_diag = 0.0f;\n\
                                 for (uint32_t a = sub; a < 4u; ++a) {{\n\
                                     d_diag = fmaf(s_e4[r_loc][a], __ldg(l_256 + (c0 + a) * 256u + (c0 + sub)), d_diag);\n\
                                 }}\n\
                                 s_r_acc[r_loc][c0 + sub] += d_diag;\n\
                             }}\n\
                             __syncwarp();\n\
                         }}\n\
                         __syncthreads();\n\
                         float num_loc = 0.0f, den_loc = 0.0f;\n\
                         for (uint32_t k = 0u; k < 32u; ++k) {{\n\
                             const uint32_t c = k * 8u + sub;\n\
                             const float wl_c = s_wl[r_loc][c];\n\
                             const float cl_c = (s_r_acc[r_loc][c] + wl_c) * inv_s;\n\
                             num_loc = fmaf(wl_c, cl_c, num_loc);\n\
                             den_loc = fmaf(cl_c, cl_c, den_loc);\n\
                         }}\n\
                         num_loc += __shfl_xor_sync(0xffffffffu, num_loc, 1);\n\
                         num_loc += __shfl_xor_sync(0xffffffffu, num_loc, 2);\n\
                         num_loc += __shfl_xor_sync(0xffffffffu, num_loc, 4);\n\
                         den_loc += __shfl_xor_sync(0xffffffffu, den_loc, 1);\n\
                         den_loc += __shfl_xor_sync(0xffffffffu, den_loc, 2);\n\
                         den_loc += __shfl_xor_sync(0xffffffffu, den_loc, 4);\n\
                         const float opt_s = (den_loc > 1e-24f) ? (num_loc / den_loc) : rms_r;\n\
                         const __half s_opt_h = __float2half_rn(opt_s);\n\
                         const float s_opt = __half2float(s_opt_h);\n\
                         const float err = s_opt * fmaf(s_opt, den_loc, -2.0f * num_loc);\n\
                         const bool improved = (err < s_best_err[r_loc]);\n\
                         __syncwarp();\n\
                         if (improved) {{\n\
                             if (sub == 0u) {{\n\
                                 s_best_err[r_loc] = err;\n\
                                 s_best_sc[r_loc] = __half_as_ushort(s_opt_h);\n\
                             }}\n\
                             for (uint32_t p = sub; p < 64u; p += 8u) s_best_idx[r_loc][p] = s_cur_idx[r_loc][p];\n\
                             for (uint32_t p = sub; p < 32u; p += 8u) s_best_sgn[r_loc][p] = s_cur_sgn[r_loc][p];\n\
                         }}\n\
                         __syncthreads();\n\
                     }}\n\
                     if (r_valid) {{\n\
                         const uint32_t n_chunks = in_dim >> 8u;\n\
                         if (sub == 0u) scales_out[static_cast<uint64_t>(g_row) * n_chunks + chunk_idx] = __ushort_as_half(s_best_sc[r_loc]);\n\
                         uint8_t* dst = codes_out + (static_cast<uint64_t>(g_row) * n_chunks + chunk_idx) * 96ull;\n\
                         for (uint32_t p = sub; p < 64u; p += 8u) dst[p] = s_best_idx[r_loc][p];\n\
                         for (uint32_t p = sub; p < 32u; p += 8u) dst[64u + p] = s_best_sgn[r_loc][p];\n\
                         if (e_orig_out != nullptr) {{\n\
                             const float s_fin = __half2float(__ushort_as_half(s_best_sc[r_loc]));\n\
                             float* eo = e_orig_out + static_cast<uint64_t>(g_row) * 256ull;\n\
                             for (uint32_t k = 0u; k < 32u; ++k) {{\n\
                                 const uint32_t c = k * 8u + sub;\n\
                                 const uint32_t j = c >> 2u;\n\
                                 const uint32_t q = c & 3u;\n\
                                 const uint32_t idx = s_best_idx[r_loc][j];\n\
                                 const uint8_t sgn_b = s_best_sgn[r_loc][j >> 1u];\n\
                                 const uint8_t sgn4 = ((j & 1u) == 0u) ? (sgn_b & 0x0fu) : (sgn_b >> 4u);\n\
                                 const float pv = s_cb[idx][q];\n\
                                 const float cs = ((sgn4 >> q) & 1u) ? -pv : pv;\n\
                                 eo[c] = fmaf(cs, s_fin, -w_orig[ch_off + c]);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        UtilityOp::LdlqCrossChunkGemmF32 => {
            let _ = writeln!(
                out,
                "\n// Composable Utility IR (GPU Hybrid LDLQ cross-chunk TF32 TC GEMM 64x128: r_cross[rows, b0] += e_orig[rows, 256] @ l_off[256, b0])\n\
                 extern \"C\" __global__ {attrs} void {sym}(\n\
                     {sig}\n\
                 ) {{\n\
                     __shared__ float sA[64][36];\n\
                     __shared__ float sB[32][132];\n\
                     const uint32_t tid = threadIdx.x;\n\
                     const uint32_t warp = tid >> 5u;\n\
                     const uint32_t lane = tid & 31u;\n\
                     const uint32_t wm = (warp >> 2u) * 32u;\n\
                     const uint32_t wn = (warp & 3u) * 32u;\n\
                     const uint32_t gid = lane >> 2u;\n\
                     const uint32_t tig = lane & 3u;\n\
                     const uint32_t blk_m = blockIdx.y * 64u;\n\
                     const uint32_t blk_n = blockIdx.x * 128u;\n\
                     float acc[2][4][4];\n\
                     #pragma unroll\n\
                     for (int m = 0; m < 2; ++m)\n\
                         #pragma unroll\n\
                         for (int n = 0; n < 4; ++n)\n\
                             #pragma unroll\n\
                             for (int c = 0; c < 4; ++c) acc[m][n][c] = 0.0f;\n\
                     for (uint32_t k0 = 0u; k0 < 256u; k0 += 32u) {{\n\
                         #pragma unroll\n\
                         for (uint32_t ld = 0u; ld < 2u; ++ld) {{\n\
                             const uint32_t idx4 = tid + ld * 256u;\n\
                             const uint32_t r = idx4 >> 3u;\n\
                             const uint32_t c4 = (idx4 & 7u) << 2u;\n\
                             const uint32_t gr = blk_m + r;\n\
                             float4 v = (gr < rows)\n\
                                 ? *reinterpret_cast<const float4*>(e_orig + static_cast<uint64_t>(gr) * 256ull + k0 + c4)\n\
                                 : make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n\
                             sA[r][c4 + 0u] = v.x; sA[r][c4 + 1u] = v.y; sA[r][c4 + 2u] = v.z; sA[r][c4 + 3u] = v.w;\n\
                         }}\n\
                         #pragma unroll\n\
                         for (uint32_t ld = 0u; ld < 4u; ++ld) {{\n\
                             const uint32_t idx4 = tid + ld * 256u;\n\
                             const uint32_t r = idx4 >> 5u;\n\
                             const uint32_t c4 = (idx4 & 31u) << 2u;\n\
                             const uint32_t gc = blk_n + c4;\n\
                             float4 v = (((b0 & 3u) == 0u) && gc + 3u < b0)\n\
                                 ? *reinterpret_cast<const float4*>(l_off + static_cast<uint64_t>(k0 + r) * static_cast<uint64_t>(b0) + gc)\n\
                                 : make_float4(\n\
                                     (gc + 0u < b0) ? l_off[static_cast<uint64_t>(k0 + r) * static_cast<uint64_t>(b0) + gc + 0u] : 0.0f,\n\
                                     (gc + 1u < b0) ? l_off[static_cast<uint64_t>(k0 + r) * static_cast<uint64_t>(b0) + gc + 1u] : 0.0f,\n\
                                     (gc + 2u < b0) ? l_off[static_cast<uint64_t>(k0 + r) * static_cast<uint64_t>(b0) + gc + 2u] : 0.0f,\n\
                                     (gc + 3u < b0) ? l_off[static_cast<uint64_t>(k0 + r) * static_cast<uint64_t>(b0) + gc + 3u] : 0.0f);\n\
                             sB[r][c4 + 0u] = v.x; sB[r][c4 + 1u] = v.y; sB[r][c4 + 2u] = v.z; sB[r][c4 + 3u] = v.w;\n\
                         }}\n\
                         __syncthreads();\n\
                         #pragma unroll\n\
                         for (uint32_t ks = 0u; ks < 32u; ks += 8u) {{\n\
                             uint32_t a0[2], a1[2], a2[2], a3[2];\n\
                             #pragma unroll\n\
                             for (int m = 0; m < 2; ++m) {{\n\
                                 const uint32_t mr = wm + m * 16u;\n\
                                 a0[m] = __float_as_uint(sA[mr + gid][ks + tig]);\n\
                                 a1[m] = __float_as_uint(sA[mr + gid + 8u][ks + tig]);\n\
                                 a2[m] = __float_as_uint(sA[mr + gid][ks + tig + 4u]);\n\
                                 a3[m] = __float_as_uint(sA[mr + gid + 8u][ks + tig + 4u]);\n\
                             }}\n\
                             #pragma unroll\n\
                             for (int n = 0; n < 4; ++n) {{\n\
                                 const uint32_t nc = wn + n * 8u + gid;\n\
                                 const uint32_t b0v = __float_as_uint(sB[ks + tig][nc]);\n\
                                 const uint32_t b1v = __float_as_uint(sB[ks + tig + 4u][nc]);\n\
                                 #pragma unroll\n\
                                 for (int m = 0; m < 2; ++m) {{\n\
                                     asm(\"mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 \"\n\
                                         \"{{%0,%1,%2,%3}}, {{%4,%5,%6,%7}}, {{%8,%9}}, {{%0,%1,%2,%3}};\"\n\
                                         : \"+f\"(acc[m][n][0]), \"+f\"(acc[m][n][1]), \"+f\"(acc[m][n][2]), \"+f\"(acc[m][n][3])\n\
                                         : \"r\"(a0[m]), \"r\"(a1[m]), \"r\"(a2[m]), \"r\"(a3[m]), \"r\"(b0v), \"r\"(b1v));\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                         __syncthreads();\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int m = 0; m < 2; ++m) {{\n\
                         const uint32_t gr0 = blk_m + wm + m * 16u + gid;\n\
                         const uint32_t gr1 = gr0 + 8u;\n\
                         #pragma unroll\n\
                         for (int n = 0; n < 4; ++n) {{\n\
                             const uint32_t gc = blk_n + wn + n * 8u + tig * 2u;\n\
                             if (gr0 < rows) {{\n\
                                 if (gc < b0) r_cross[static_cast<uint64_t>(gr0) * static_cast<uint64_t>(in_dim) + gc] += acc[m][n][0];\n\
                                 if (gc + 1u < b0) r_cross[static_cast<uint64_t>(gr0) * static_cast<uint64_t>(in_dim) + gc + 1u] += acc[m][n][1];\n\
                             }}\n\
                             if (gr1 < rows) {{\n\
                                 if (gc < b0) r_cross[static_cast<uint64_t>(gr1) * static_cast<uint64_t>(in_dim) + gc] += acc[m][n][2];\n\
                                 if (gc + 1u < b0) r_cross[static_cast<uint64_t>(gr1) * static_cast<uint64_t>(in_dim) + gc + 1u] += acc[m][n][3];\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
        other => unreachable!("emit_ldlq_utility_cuda only handles Ldlq* ops, got {other:?}"),
    }
}
