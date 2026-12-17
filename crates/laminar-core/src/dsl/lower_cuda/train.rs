//! Backward pass, loss, optimizer, and gradient clipping CUDA codegen.

use std::fmt::Write as _;

use crate::dsl::{
    epilogue::EpilogueRequirements,
    spec::{ArgRole, KernelProgram, QuantEncoding},
};

use super::{cuda_from_f32, cuda_to_f32, gemm::swizzle_expr_for_chunks, ptr_param};

#[expect(
    clippy::too_many_lines,
    reason = "Emits 2-pass online-softmax uint4 vectorized BF16 fast path plus general scalar fallback for CrossEntropyLoss."
)]
pub(super) fn emit_cross_entropy_loss(
    out: &mut String,
    sym: &str,
    vocab_size: usize,
    act_enc: QuantEncoding,
    backward: bool,
    program: &KernelProgram,
    pdl_enabled: bool,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let warps = threads.div_ceil(32);
    let logits_p = ptr_param(
        act_enc.cuda_storage_type(),
        "logits",
        ArgRole::ActivationIn,
        true,
        pdl_enabled,
    );
    let tgt_p = ptr_param("uint32_t", "targets", ArgRole::Metadata, true, pdl_enabled);
    let loss_p = ptr_param("float", "loss_out", ArgRole::Output, false, pdl_enabled);
    let dl_p = ptr_param(
        act_enc.cuda_storage_type(),
        "d_logits",
        ArgRole::Output,
        false,
        pdl_enabled,
    );
    let load_l = cuda_to_f32(act_enc, "lrow[c]");
    let load_tgt = cuda_to_f32(act_enc, "lrow[tgt]");
    let store_dl = cuda_from_f32(act_enc, "g");
    let bwd_lit = if backward { "true" } else { "false" };
    let bf16_fast = if act_enc == QuantEncoding::Bf16 {
        format!(
            "    // Native sm_89 2-pass online softmax (uint4 8x BF16 + MUFU.EX2 + cache-streaming d_logits store):\n\
                 // Cuts HBM reads by 33% (Fwd+Bwd) / 50% (Fwd-only) vs 3-pass scalar expf.\n\
                 if ((vocab_size & 7) == 0) {{\n\
                     constexpr float kLog2E = 1.4426950408889634f;\n\
                     constexpr float kLn2 = 0.6931471805599453f;\n\
                     const int vecs = vocab_size >> 3;\n\
                     const uint4* l_v = reinterpret_cast<const uint4*>(lrow);\n\
                     if (tgt == ignore_index || static_cast<int>(tgt) >= vocab_size) {{\n\
                         if (tid == 0) loss_out[row] = 0.f;\n\
                         if (kBackward) {{\n\
                             uint4* d_v = reinterpret_cast<uint4*>(d_logits + static_cast<size_t>(row) * vocab_size);\n\
                             const uint4 z = make_uint4(0u, 0u, 0u, 0u);\n\
                             for (int v = tid; v < vecs; v += blockDim.x) siphon_dsl::st_global_cs_u4(&d_v[v], z);\n\
                         }}\n\
                         return;\n\
                     }}\n\
                     float m_loc = -1.0e30f;\n\
                     float d_loc = 0.0f;\n\
                     for (int v = tid; v < vecs; v += blockDim.x) {{\n\
                         const uint4 lv = l_v[v];\n\
                         const float x0 = siphon_dsl::bf16_lo(lv.x), x1 = siphon_dsl::bf16_hi(lv.x);\n\
                         const float x2 = siphon_dsl::bf16_lo(lv.y), x3 = siphon_dsl::bf16_hi(lv.y);\n\
                         const float x4 = siphon_dsl::bf16_lo(lv.z), x5 = siphon_dsl::bf16_hi(lv.z);\n\
                         const float x6 = siphon_dsl::bf16_lo(lv.w), x7 = siphon_dsl::bf16_hi(lv.w);\n\
                         const float v_max = fmaxf(fmaxf(fmaxf(x0, x1), fmaxf(x2, x3)), fmaxf(fmaxf(x4, x5), fmaxf(x6, x7)));\n\
                         const float m_new = fmaxf(m_loc, v_max);\n\
                         const float neg_m_log2 = -m_new * kLog2E;\n\
                         const float sc = siphon_dsl::ex2_approx_ftz(fmaf(m_loc, kLog2E, neg_m_log2));\n\
                         float s8 = siphon_dsl::ex2_approx_ftz(fmaf(x0, kLog2E, neg_m_log2))\n\
                                  + siphon_dsl::ex2_approx_ftz(fmaf(x1, kLog2E, neg_m_log2))\n\
                                  + siphon_dsl::ex2_approx_ftz(fmaf(x2, kLog2E, neg_m_log2))\n\
                                  + siphon_dsl::ex2_approx_ftz(fmaf(x3, kLog2E, neg_m_log2))\n\
                                  + siphon_dsl::ex2_approx_ftz(fmaf(x4, kLog2E, neg_m_log2))\n\
                                  + siphon_dsl::ex2_approx_ftz(fmaf(x5, kLog2E, neg_m_log2))\n\
                                  + siphon_dsl::ex2_approx_ftz(fmaf(x6, kLog2E, neg_m_log2))\n\
                                  + siphon_dsl::ex2_approx_ftz(fmaf(x7, kLog2E, neg_m_log2));\n\
                         d_loc = fmaf(d_loc, sc, s8);\n\
                         m_loc = m_new;\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int off = 16; off > 0; off >>= 1) {{\n\
                         const float om = __shfl_xor_sync(0xffffffffu, m_loc, off);\n\
                         const float od = __shfl_xor_sync(0xffffffffu, d_loc, off);\n\
                         const float mn = fmaxf(m_loc, om);\n\
                         d_loc = d_loc * siphon_dsl::ex2_approx_ftz((m_loc - mn) * kLog2E)\n\
                               + od    * siphon_dsl::ex2_approx_ftz((om    - mn) * kLog2E);\n\
                         m_loc = mn;\n\
                     }}\n\
                     if (lane == 0) {{ s_max[wid] = m_loc; s_sum[wid] = d_loc; }}\n\
                     __syncthreads();\n\
                     float rmax = (lane < {warps}) ? s_max[lane] : -1.0e30f;\n\
                     float rsum = (lane < {warps}) ? s_sum[lane] : 0.0f;\n\
                     #pragma unroll\n\
                     for (int off = 16; off > 0; off >>= 1) {{\n\
                         const float om = __shfl_xor_sync(0xffffffffu, rmax, off);\n\
                         const float od = __shfl_xor_sync(0xffffffffu, rsum, off);\n\
                         const float mn = fmaxf(rmax, om);\n\
                         rsum = rsum * siphon_dsl::ex2_approx_ftz((rmax - mn) * kLog2E)\n\
                              + od   * siphon_dsl::ex2_approx_ftz((om   - mn) * kLog2E);\n\
                         rmax = mn;\n\
                     }}\n\
                     const float lse_log2 = fmaf(rmax, kLog2E, log2f(rsum));\n\
                     if (tid == 0) loss_out[row] = lse_log2 * kLn2 - __bfloat162float(lrow[tgt]);\n\
                     if (kBackward) {{\n\
                         auto pack_bf16x2 = [](float a, float b) -> uint32_t {{\n\
                             const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);\n\
                             return *reinterpret_cast<const uint32_t*>(&p);\n\
                         }};\n\
                         uint4* d_v = reinterpret_cast<uint4*>(d_logits + static_cast<size_t>(row) * vocab_size);\n\
                         const int tgt_i = static_cast<int>(tgt);\n\
                         const int tgt_vec = tgt_i >> 3;\n\
                         for (int v = tid; v < vecs; v += blockDim.x) {{\n\
                             const uint4 lv = l_v[v];\n\
                             float p0 = siphon_dsl::ex2_approx_ftz(fmaf(siphon_dsl::bf16_lo(lv.x), kLog2E, -lse_log2));\n\
                             float p1 = siphon_dsl::ex2_approx_ftz(fmaf(siphon_dsl::bf16_hi(lv.x), kLog2E, -lse_log2));\n\
                             float p2 = siphon_dsl::ex2_approx_ftz(fmaf(siphon_dsl::bf16_lo(lv.y), kLog2E, -lse_log2));\n\
                             float p3 = siphon_dsl::ex2_approx_ftz(fmaf(siphon_dsl::bf16_hi(lv.y), kLog2E, -lse_log2));\n\
                             float p4 = siphon_dsl::ex2_approx_ftz(fmaf(siphon_dsl::bf16_lo(lv.z), kLog2E, -lse_log2));\n\
                             float p5 = siphon_dsl::ex2_approx_ftz(fmaf(siphon_dsl::bf16_hi(lv.z), kLog2E, -lse_log2));\n\
                             float p6 = siphon_dsl::ex2_approx_ftz(fmaf(siphon_dsl::bf16_lo(lv.w), kLog2E, -lse_log2));\n\
                             float p7 = siphon_dsl::ex2_approx_ftz(fmaf(siphon_dsl::bf16_hi(lv.w), kLog2E, -lse_log2));\n\
                             if (v == tgt_vec) {{\n\
                                 const int lane_t = tgt_i & 7;\n\
                                 if (lane_t == 0) p0 -= 1.0f; else if (lane_t == 1) p1 -= 1.0f;\n\
                                 else if (lane_t == 2) p2 -= 1.0f; else if (lane_t == 3) p3 -= 1.0f;\n\
                                 else if (lane_t == 4) p4 -= 1.0f; else if (lane_t == 5) p5 -= 1.0f;\n\
                                 else if (lane_t == 6) p6 -= 1.0f; else p7 -= 1.0f;\n\
                             }}\n\
                             const uint4 out_v = make_uint4(\n\
                                 pack_bf16x2(p0 * grad_scale, p1 * grad_scale),\n\
                                 pack_bf16x2(p2 * grad_scale, p3 * grad_scale),\n\
                                 pack_bf16x2(p4 * grad_scale, p5 * grad_scale),\n\
                                 pack_bf16x2(p6 * grad_scale, p7 * grad_scale));\n\
                             siphon_dsl::st_global_cs_u4(&d_v[v], out_v);\n\
                         }}\n\
                     }}\n\
                     return;\n\
                 }}\n"
        )
    } else {
        String::new()
    };
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}(\n\
             {logits_p}, {tgt_p}, {loss_p}, {dl_p},\n\
             int num_rows, int vocab_size, uint32_t ignore_index, float grad_scale\n\
         ) {{\n\
             constexpr bool kBackward = {bwd_lit};\n\
             (void)sizeof(int[{vocab_size}]);\n\
             int row = static_cast<int>(blockIdx.x);\n\
             if (row >= num_rows) return;\n\
             int tid = static_cast<int>(threadIdx.x);\n\
             int lane = tid & 31, wid = tid >> 5;\n\
             uint32_t tgt = targets[row];\n\
             const {ty}* lrow = logits + static_cast<size_t>(row) * vocab_size;\n\
             __shared__ float s_max[{warps}], s_sum[{warps}];\n\
{bf16_fast}\
             if (tgt == ignore_index || static_cast<int>(tgt) >= vocab_size) {{\n\
                 if (tid == 0) loss_out[row] = 0.f;\n\
                 if (kBackward) {{\n\
                     {ty}* drow = d_logits + static_cast<size_t>(row) * vocab_size;\n\
                     float g = 0.f;\n\
                     for (int c = tid; c < vocab_size; c += blockDim.x) drow[c] = {store_dl};\n\
                 }}\n\
                 return;\n\
             }}\n\
             float lmax = -1e30f;\n\
             for (int c = tid; c < vocab_size; c += blockDim.x) lmax = fmaxf(lmax, {load_l});\n\
             for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));\n\
             if (lane == 0) s_max[wid] = lmax;\n\
             __syncthreads();\n\
             float rmax = -1e30f;\n\
             for (int w = 0; w < {warps}; ++w) rmax = fmaxf(rmax, s_max[w]);\n\
             float lsum = 0.f;\n\
             for (int c = tid; c < vocab_size; c += blockDim.x) lsum += expf({load_l} - rmax);\n\
             for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);\n\
             if (lane == 0) s_sum[wid] = lsum;\n\
             __syncthreads();\n\
             float sum_exp = 0.f;\n\
             for (int w = 0; w < {warps}; ++w) sum_exp += s_sum[w];\n\
             if (tid == 0) loss_out[row] = rmax + logf(sum_exp) - {load_tgt};\n\
             if (kBackward) {{\n\
                 float inv_s = 1.f / sum_exp;\n\
                 {ty}* drow = d_logits + static_cast<size_t>(row) * vocab_size;\n\
                 for (int c = tid; c < vocab_size; c += blockDim.x) {{\n\
                     float p = expf({load_l} - rmax) * inv_s;\n\
                     float g = (c == static_cast<int>(tgt) ? (p - 1.f) : p) * grad_scale;\n\
                     drow[c] = {store_dl};\n\
                 }}\n\
             }}\n\
         }}",
        ty = act_enc.cuda_storage_type(),
    );
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Passes unpacked KernelBody::RmsNormBwd fields and standard ML gradient names (d_y, d_x, d_w) for vectorized CUDA codegen."
)]
pub(super) fn emit_rms_norm_bwd(
    out: &mut String,
    sym: &str,
    hidden: usize,
    eps: f32,
    one_plus_weight: bool,
    act_enc: QuantEncoding,
    program: &KernelProgram,
    pdl_enabled: bool,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let warps = threads.div_ceil(32);
    let ty = act_enc.cuda_storage_type();
    let dy_p = ptr_param(ty, "d_y", ArgRole::ActivationIn, true, pdl_enabled);
    let x_p = ptr_param(ty, "x", ArgRole::ActivationIn, true, pdl_enabled);
    let w_p = ptr_param(ty, "weight", ArgRole::ReadOnlyWeight, true, pdl_enabled);
    let dx_p = ptr_param(ty, "d_x", ArgRole::Output, false, pdl_enabled);
    let dw_p = ptr_param("float", "d_w", ArgRole::Output, false, pdl_enabled);
    let lx = cuda_to_f32(act_enc, "xr[c]");
    let ldy = cuda_to_f32(act_enc, "dyr[c]");
    let lw = cuda_to_f32(act_enc, "weight[c]");
    let sdx = cuda_from_f32(act_enc, "dxv");
    let opw_lit = if one_plus_weight { "true" } else { "false" };
    let w_bias = if one_plus_weight { "1.0f + " } else { "" };

    let max_reg_vecs = ((hidden as u32).div_ceil(threads * 8)).clamp(1, 4);
    let bf16_fast = if act_enc == QuantEncoding::Bf16 {
        format!(
            "    // Vectorized uint4 (8x BF16) persistent multi-row fast path:\n\
                 // Caches x & d_y in registers (L1 __ldg on weight), accumulates d_w across all rows per CTA (1 atomicAdd/col/CTA).\n\
                 constexpr int kMaxRegVecs = {max_reg_vecs};\n\
                 if ((hidden & 7) == 0 && (hidden >> 3) <= kBlockThreads * kMaxRegVecs) {{\n\
                     auto pack_bf16x2 = [](float a, float b) -> uint32_t {{\n\
                         const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);\n\
                         return *reinterpret_cast<const uint32_t*>(&p);\n\
                     }};\n\
                     const int vecs = hidden >> 3;\n\
                     const uint4* w_v = reinterpret_cast<const uint4*>(weight);\n\
                     float dw_acc[kMaxRegVecs][8];\n\
                     #pragma unroll\n\
                     for (int it = 0; it < kMaxRegVecs; ++it) {{\n\
                         #pragma unroll\n\
                         for (int j = 0; j < 8; ++j) dw_acc[it][j] = 0.0f;\n\
                     }}\n\
                     const float inv_h = 1.0f / static_cast<float>(hidden);\n\
                     int row_iter = 0;\n\
                     for (int row = static_cast<int>(blockIdx.x); row < num_rows; row += static_cast<int>(gridDim.x), ++row_iter) {{\n\
                         const int buf = row_iter & 1;\n\
                         const size_t base_v = (static_cast<size_t>(row) * static_cast<size_t>(hidden)) >> 3;\n\
                         const uint4* x_v = reinterpret_cast<const uint4*>(x) + base_v;\n\
                         const uint4* dy_v = reinterpret_cast<const uint4*>(d_y) + base_v;\n\
                         uint4* dx_v = reinterpret_cast<uint4*>(d_x) + base_v;\n\
                         uint4 x_c[kMaxRegVecs];\n\
                         uint4 dy_c[kMaxRegVecs];\n\
                         float lsq = 0.0f, ldot = 0.0f;\n\
                         #pragma unroll\n\
                         for (int it = 0; it < kMaxRegVecs; ++it) {{\n\
                             const int v = tid + it * kBlockThreads;\n\
                             if (v < vecs) {{\n\
                                 const uint4 xv = x_v[v];\n\
                                 const uint4 dyv = dy_v[v];\n\
                                 const uint4 wv = __ldg(w_v + v);\n\
                                 x_c[it] = xv; dy_c[it] = dyv;\n\
                                 const float x0 = siphon_dsl::bf16_lo(xv.x), x1 = siphon_dsl::bf16_hi(xv.x);\n\
                                 const float x2 = siphon_dsl::bf16_lo(xv.y), x3 = siphon_dsl::bf16_hi(xv.y);\n\
                                 const float x4 = siphon_dsl::bf16_lo(xv.z), x5 = siphon_dsl::bf16_hi(xv.z);\n\
                                 const float x6 = siphon_dsl::bf16_lo(xv.w), x7 = siphon_dsl::bf16_hi(xv.w);\n\
                                 lsq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, lsq))));\n\
                                 lsq = fmaf(x4, x4, fmaf(x5, x5, fmaf(x6, x6, fmaf(x7, x7, lsq))));\n\
                                 ldot = fmaf(siphon_dsl::bf16_lo(dyv.x) * ({w_bias}siphon_dsl::bf16_lo(wv.x)), x0, ldot);\n\
                                 ldot = fmaf(siphon_dsl::bf16_hi(dyv.x) * ({w_bias}siphon_dsl::bf16_hi(wv.x)), x1, ldot);\n\
                                 ldot = fmaf(siphon_dsl::bf16_lo(dyv.y) * ({w_bias}siphon_dsl::bf16_lo(wv.y)), x2, ldot);\n\
                                 ldot = fmaf(siphon_dsl::bf16_hi(dyv.y) * ({w_bias}siphon_dsl::bf16_hi(wv.y)), x3, ldot);\n\
                                 ldot = fmaf(siphon_dsl::bf16_lo(dyv.z) * ({w_bias}siphon_dsl::bf16_lo(wv.z)), x4, ldot);\n\
                                 ldot = fmaf(siphon_dsl::bf16_hi(dyv.z) * ({w_bias}siphon_dsl::bf16_hi(wv.z)), x5, ldot);\n\
                                 ldot = fmaf(siphon_dsl::bf16_lo(dyv.w) * ({w_bias}siphon_dsl::bf16_lo(wv.w)), x6, ldot);\n\
                                 ldot = fmaf(siphon_dsl::bf16_hi(dyv.w) * ({w_bias}siphon_dsl::bf16_hi(wv.w)), x7, ldot);\n\
                             }}\n\
                         }}\n\
                         lsq = siphon_dsl::warp_reduce_sum(lsq);\n\
                         ldot = siphon_dsl::warp_reduce_sum(ldot);\n\
                         if (lane == 0) {{ s_sq[buf][wid] = lsq; s_dot[buf][wid] = ldot; }}\n\
                         __syncthreads();\n\
                         float tsq = (lane < kWarps) ? s_sq[buf][lane] : 0.0f;\n\
                         float tdot = (lane < kWarps) ? s_dot[buf][lane] : 0.0f;\n\
                         tsq = siphon_dsl::warp_reduce_sum(tsq);\n\
                         tdot = siphon_dsl::warp_reduce_sum(tdot);\n\
                         const float inv_rms = rsqrtf(tsq * inv_h + eps);\n\
                         const float coeff = tdot * inv_rms * inv_rms * inv_rms * inv_h;\n\
                         #pragma unroll\n\
                         for (int it = 0; it < kMaxRegVecs; ++it) {{\n\
                             const int v = tid + it * kBlockThreads;\n\
                             if (v < vecs) {{\n\
                                 const uint4 xv = x_c[it];\n\
                                 const uint4 dyv = dy_c[it];\n\
                                 const uint4 wv = __ldg(w_v + v);\n\
                                 const float x0 = siphon_dsl::bf16_lo(xv.x), x1 = siphon_dsl::bf16_hi(xv.x);\n\
                                 const float x2 = siphon_dsl::bf16_lo(xv.y), x3 = siphon_dsl::bf16_hi(xv.y);\n\
                                 const float x4 = siphon_dsl::bf16_lo(xv.z), x5 = siphon_dsl::bf16_hi(xv.z);\n\
                                 const float x6 = siphon_dsl::bf16_lo(xv.w), x7 = siphon_dsl::bf16_hi(xv.w);\n\
                                 const float d0 = siphon_dsl::bf16_lo(dyv.x), d1 = siphon_dsl::bf16_hi(dyv.x);\n\
                                 const float d2 = siphon_dsl::bf16_lo(dyv.y), d3 = siphon_dsl::bf16_hi(dyv.y);\n\
                                 const float d4 = siphon_dsl::bf16_lo(dyv.z), d5 = siphon_dsl::bf16_hi(dyv.z);\n\
                                 const float d6 = siphon_dsl::bf16_lo(dyv.w), d7 = siphon_dsl::bf16_hi(dyv.w);\n\
                                 const float dx0 = fmaf(d0 * ({w_bias}siphon_dsl::bf16_lo(wv.x)), inv_rms, -x0 * coeff);\n\
                                 const float dx1 = fmaf(d1 * ({w_bias}siphon_dsl::bf16_hi(wv.x)), inv_rms, -x1 * coeff);\n\
                                 const float dx2 = fmaf(d2 * ({w_bias}siphon_dsl::bf16_lo(wv.y)), inv_rms, -x2 * coeff);\n\
                                 const float dx3 = fmaf(d3 * ({w_bias}siphon_dsl::bf16_hi(wv.y)), inv_rms, -x3 * coeff);\n\
                                 const float dx4 = fmaf(d4 * ({w_bias}siphon_dsl::bf16_lo(wv.z)), inv_rms, -x4 * coeff);\n\
                                 const float dx5 = fmaf(d5 * ({w_bias}siphon_dsl::bf16_hi(wv.z)), inv_rms, -x5 * coeff);\n\
                                 const float dx6 = fmaf(d6 * ({w_bias}siphon_dsl::bf16_lo(wv.w)), inv_rms, -x6 * coeff);\n\
                                 const float dx7 = fmaf(d7 * ({w_bias}siphon_dsl::bf16_hi(wv.w)), inv_rms, -x7 * coeff);\n\
                                 siphon_dsl::st_global_cs_u4(&dx_v[v], make_uint4(pack_bf16x2(dx0, dx1), pack_bf16x2(dx2, dx3), pack_bf16x2(dx4, dx5), pack_bf16x2(dx6, dx7)));\n\
                                 dw_acc[it][0] = fmaf(d0 * x0, inv_rms, dw_acc[it][0]);\n\
                                 dw_acc[it][1] = fmaf(d1 * x1, inv_rms, dw_acc[it][1]);\n\
                                 dw_acc[it][2] = fmaf(d2 * x2, inv_rms, dw_acc[it][2]);\n\
                                 dw_acc[it][3] = fmaf(d3 * x3, inv_rms, dw_acc[it][3]);\n\
                                 dw_acc[it][4] = fmaf(d4 * x4, inv_rms, dw_acc[it][4]);\n\
                                 dw_acc[it][5] = fmaf(d5 * x5, inv_rms, dw_acc[it][5]);\n\
                                 dw_acc[it][6] = fmaf(d6 * x6, inv_rms, dw_acc[it][6]);\n\
                                 dw_acc[it][7] = fmaf(d7 * x7, inv_rms, dw_acc[it][7]);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int it = 0; it < kMaxRegVecs; ++it) {{\n\
                         const int v = tid + it * kBlockThreads;\n\
                         if (v < vecs) {{\n\
                             const int c0 = v << 3;\n\
                             #pragma unroll\n\
                             for (int j = 0; j < 8; ++j) {{\n\
                                 atomicAdd(&d_w[c0 + j], dw_acc[it][j]);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     return;\n\
                 }}\n"
        )
    } else {
        String::new()
    };

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}(\n\
             {dy_p}, {x_p}, {w_p}, {dx_p}, {dw_p},\n\
             int num_rows, int hidden, float eps\n\
         ) {{\n\
             constexpr bool kOnePlusWeight = {opw_lit};\n\
             constexpr int kBlockThreads = {threads};\n\
             constexpr int kWarps = {warps};\n\
             (void)sizeof(int[{hidden}]); (void){eps:?}f;\n\
             int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wid = tid >> 5;\n\
             __shared__ float s_sq[2][{warps}], s_dot[2][{warps}];\n\
{bf16_fast}\
             for (int row = static_cast<int>(blockIdx.x); row < num_rows; row += static_cast<int>(gridDim.x)) {{\n\
                 const {ty}* xr = x + static_cast<size_t>(row) * hidden;\n\
                 const {ty}* dyr = d_y + static_cast<size_t>(row) * hidden;\n\
                 {ty}* dxr = d_x + static_cast<size_t>(row) * hidden;\n\
                 float lsq = 0.f, ldot = 0.f;\n\
                 for (int c = tid; c < hidden; c += blockDim.x) {{\n\
                     float xv = {lx}, dyv = {ldy}, wv = {lw};\n\
                     float ew = kOnePlusWeight ? (1.f + wv) : wv;\n\
                     lsq += xv * xv;\n\
                     ldot += dyv * ew * xv;\n\
                 }}\n\
                 for (int off = 16; off > 0; off >>= 1) {{\n\
                     lsq += __shfl_xor_sync(0xffffffffu, lsq, off);\n\
                     ldot += __shfl_xor_sync(0xffffffffu, ldot, off);\n\
                 }}\n\
                 if (lane == 0) {{ s_sq[0][wid] = lsq; s_dot[0][wid] = ldot; }}\n\
                 __syncthreads();\n\
                 float tsq = 0.f, tdot = 0.f;\n\
                 for (int w = 0; w < {warps}; ++w) {{ tsq += s_sq[0][w]; tdot += s_dot[0][w]; }}\n\
                 float inv_rms = rsqrtf(tsq / static_cast<float>(hidden) + eps);\n\
                 float coeff = tdot * inv_rms * inv_rms * inv_rms / static_cast<float>(hidden);\n\
                 for (int c = tid; c < hidden; c += blockDim.x) {{\n\
                     float xv = {lx}, dyv = {ldy}, wv = {lw};\n\
                     float ew = kOnePlusWeight ? (1.f + wv) : wv;\n\
                     float dxv = dyv * ew * inv_rms - xv * coeff;\n\
                     dxr[c] = {sdx};\n\
                     atomicAdd(&d_w[c], dyv * xv * inv_rms);\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
         }}"
    );
    [128, 1, 1]
}

#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Standard ML gradient parameter names (d_y, d_gate, d_up) and vectorized BF16/F32 CUDA codegen."
)]
pub(super) fn emit_silu_mul_bwd(
    out: &mut String,
    sym: &str,
    hidden: usize,
    act_enc: QuantEncoding,
    program: &KernelProgram,
    pdl_enabled: bool,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let ty = act_enc.cuda_storage_type();
    let dy_p = ptr_param(ty, "d_y", ArgRole::ActivationIn, true, pdl_enabled);
    let g_p = ptr_param(ty, "gate", ArgRole::ActivationIn, true, pdl_enabled);
    let u_p = ptr_param(ty, "up", ArgRole::ActivationIn, true, pdl_enabled);
    let dg_p = ptr_param(ty, "d_gate", ArgRole::Output, false, pdl_enabled);
    let du_p = ptr_param(ty, "d_up", ArgRole::Output, false, pdl_enabled);
    if act_enc == QuantEncoding::Bf16 {
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
             void {sym}({dy_p}, {g_p}, {u_p}, {dg_p}, {du_p}, int num_elems) {{\n\
                 (void)sizeof(int[{hidden}]);\n\
                 const int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);\n\
                 const int stride = static_cast<int>(gridDim.x * blockDim.x);\n\
                 const int vec_n = num_elems >> 3;\n\
                 const uint4* dy_v = reinterpret_cast<const uint4*>(d_y);\n\
                 const uint4* g_v  = reinterpret_cast<const uint4*>(gate);\n\
                 const uint4* u_v  = reinterpret_cast<const uint4*>(up);\n\
                 uint4* dg_v = reinterpret_cast<uint4*>(d_gate);\n\
                 uint4* du_v = reinterpret_cast<uint4*>(d_up);\n\
                 auto eval_pair = [](uint32_t dyp, uint32_t gp, uint32_t up_, uint32_t& dgp, uint32_t& dup) {{\n\
                     constexpr float kNegLog2E = -1.4426950408889634f;\n\
                     const float dy0 = siphon_dsl::bf16_lo(dyp), dy1 = siphon_dsl::bf16_hi(dyp);\n\
                     const float g0  = siphon_dsl::bf16_lo(gp),  g1  = siphon_dsl::bf16_hi(gp);\n\
                     const float u0  = siphon_dsl::bf16_lo(up_), u1  = siphon_dsl::bf16_hi(up_);\n\
                     const float sig0 = __frcp_rn(1.0f + siphon_dsl::ex2_approx_ftz(g0 * kNegLog2E));\n\
                     const float sig1 = __frcp_rn(1.0f + siphon_dsl::ex2_approx_ftz(g1 * kNegLog2E));\n\
                     const float dg0 = dy0 * u0 * sig0 * fmaf(g0, 1.0f - sig0, 1.0f);\n\
                     const float dg1 = dy1 * u1 * sig1 * fmaf(g1, 1.0f - sig1, 1.0f);\n\
                     const float du0 = dy0 * g0 * sig0;\n\
                     const float du1 = dy1 * g1 * sig1;\n\
                     const __nv_bfloat162 pg = __floats2bfloat162_rn(dg0, dg1);\n\
                     const __nv_bfloat162 pu = __floats2bfloat162_rn(du0, du1);\n\
                     dgp = *reinterpret_cast<const uint32_t*>(&pg);\n\
                     dup = *reinterpret_cast<const uint32_t*>(&pu);\n\
                 }};\n\
                 for (int idx = gid; idx < vec_n; idx += stride) {{\n\
                     const uint4 dv = dy_v[idx], gv = g_v[idx], uv = u_v[idx];\n\
                     uint4 og, ou;\n\
                     eval_pair(dv.x, gv.x, uv.x, og.x, ou.x);\n\
                     eval_pair(dv.y, gv.y, uv.y, og.y, ou.y);\n\
                     eval_pair(dv.z, gv.z, uv.z, og.z, ou.z);\n\
                     eval_pair(dv.w, gv.w, uv.w, og.w, ou.w);\n\
                     siphon_dsl::st_global_cs_u4(&dg_v[idx], og);\n\
                     siphon_dsl::st_global_cs_u4(&du_v[idx], ou);\n\
                 }}\n\
                 for (int i = (vec_n << 3) + gid; i < num_elems; i += stride) {{\n\
                     const float dy = __bfloat162float(d_y[i]);\n\
                     const float g = __bfloat162float(gate[i]);\n\
                     const float u = __bfloat162float(up[i]);\n\
                     const float sig = 1.0f / (1.0f + expf(-g));\n\
                     d_gate[i] = __float2bfloat16_rn(dy * u * sig * fmaf(g, 1.0f - sig, 1.0f));\n\
                     d_up[i] = __float2bfloat16_rn(dy * g * sig);\n\
                 }}\n\
             }}"
        );
        return [(hidden as u32).div_ceil(threads * 8).max(1), 1, 1];
    }
    if act_enc == QuantEncoding::F32 {
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
             void {sym}({dy_p}, {g_p}, {u_p}, {dg_p}, {du_p}, int num_elems) {{\n\
                 (void)sizeof(int[{hidden}]);\n\
                 const int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);\n\
                 const int stride = static_cast<int>(gridDim.x * blockDim.x);\n\
                 const int vec_n = num_elems >> 2;\n\
                 const float4* dy_v = reinterpret_cast<const float4*>(d_y);\n\
                 const float4* g_v  = reinterpret_cast<const float4*>(gate);\n\
                 const float4* u_v  = reinterpret_cast<const float4*>(up);\n\
                 float4* dg_v = reinterpret_cast<float4*>(d_gate);\n\
                 float4* du_v = reinterpret_cast<float4*>(d_up);\n\
                 auto eval1 = [](float dy, float g, float u, float& dg, float& du) {{\n\
                     const float sig = 1.0f / (1.0f + expf(-g));\n\
                     dg = dy * u * sig * fmaf(g, 1.0f - sig, 1.0f);\n\
                     du = dy * g * sig;\n\
                 }};\n\
                 for (int idx = gid; idx < vec_n; idx += stride) {{\n\
                     const float4 dv = dy_v[idx], gv = g_v[idx], uv = u_v[idx];\n\
                     float4 og, ou;\n\
                     eval1(dv.x, gv.x, uv.x, og.x, ou.x);\n\
                     eval1(dv.y, gv.y, uv.y, og.y, ou.y);\n\
                     eval1(dv.z, gv.z, uv.z, og.z, ou.z);\n\
                     eval1(dv.w, gv.w, uv.w, og.w, ou.w);\n\
                     dg_v[idx] = og;\n\
                     du_v[idx] = ou;\n\
                 }}\n\
                 for (int i = (vec_n << 2) + gid; i < num_elems; i += stride) {{\n\
                     const float dy = d_y[i], g = gate[i], u = up[i];\n\
                     const float sig = 1.0f / (1.0f + expf(-g));\n\
                     d_gate[i] = dy * u * sig * fmaf(g, 1.0f - sig, 1.0f);\n\
                     d_up[i] = dy * g * sig;\n\
                 }}\n\
             }}"
        );
        return [(hidden as u32).div_ceil(threads * 4).max(1), 1, 1];
    }
    let ldy = cuda_to_f32(act_enc, "d_y[gid]");
    let lg = cuda_to_f32(act_enc, "gate[gid]");
    let lu = cuda_to_f32(act_enc, "up[gid]");
    let sdg = cuda_from_f32(act_enc, "dg");
    let sdu = cuda_from_f32(act_enc, "du");
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}({dy_p}, {g_p}, {u_p}, {dg_p}, {du_p}, int num_elems) {{\n\
             (void)sizeof(int[{hidden}]);\n\
             int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);\n\
             if (gid >= num_elems) return;\n\
             float dy = {ldy}, g = {lg}, u = {lu};\n\
             float sig = 1.f / (1.f + expf(-g));\n\
             float s = g * sig;\n\
             float dg = dy * u * sig * (1.f + g * (1.f - sig));\n\
             float du = dy * s;\n\
             d_gate[gid] = {sdg};\n\
             d_up[gid] = {sdu};\n\
         }}"
    );
    [(hidden as u32).div_ceil(threads).max(1), 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "Passes unpacked KernelBody::RopeBwd fields and standard ML gradient names (d_q, d_k) for CUDA codegen."
)]
pub(super) fn emit_rope_bwd(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    rot_dim: usize,
    rope_theta: f32,
    act_enc: QuantEncoding,
    program: &KernelProgram,
    pdl_enabled: bool,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let ty = act_enc.cuda_storage_type();
    let dq_p = ptr_param(ty, "d_q", ArgRole::ActivationIn, true, pdl_enabled);
    let dk_p = ptr_param(ty, "d_k", ArgRole::ActivationIn, true, pdl_enabled);
    let dqi_p = ptr_param(ty, "d_q_in", ArgRole::Output, false, pdl_enabled);
    let dki_p = ptr_param(ty, "d_k_in", ArgRole::Output, false, pdl_enabled);
    let l0 = cuda_to_f32(act_enc, "src[tid]");
    let l1 = cuda_to_f32(act_enc, "src[tid + half_r]");
    let s0 = cuda_from_f32(act_enc, "o0");
    let s1 = cuda_from_f32(act_enc, "o1");
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}(\n\
             {dq_p}, {dk_p}, {dqi_p}, {dki_p},\n\
             int batch, int seq_len, int num_q_heads, int num_kv_heads, int head_dim, int rot_dim, float rope_theta\n\
         ) {{\n\
             (void)sizeof(int[{head_dim}]); (void)sizeof(int[{rot_dim}]); (void){rope_theta:?}f;\n\
             int head_idx = static_cast<int>(blockIdx.x);\n\
             int row = static_cast<int>(blockIdx.y);\n\
             if (row >= batch * seq_len) return;\n\
             int pos = row % seq_len;\n\
             bool is_q = head_idx < num_q_heads;\n\
             int h = is_q ? head_idx : (head_idx - num_q_heads);\n\
             if (!is_q && h >= num_kv_heads) return;\n\
             int heads = is_q ? num_q_heads : num_kv_heads;\n\
             size_t off = (static_cast<size_t>(row) * heads + h) * head_dim;\n\
             const {ty}* src = (is_q ? d_q : d_k) + off;\n\
             {ty}* dst = (is_q ? d_q_in : d_k_in) + off;\n\
             int tid = static_cast<int>(threadIdx.x), half_r = rot_dim / 2;\n\
             if (tid < half_r) {{\n\
                 float freq = __expf(-__logf(rope_theta) * (static_cast<float>(2 * tid) / static_cast<float>(rot_dim)));\n\
                 float angle = static_cast<float>(pos) * freq;\n\
                 float sa = __sinf(angle), ca = __cosf(angle);\n\
                 float dy0 = {l0}, dy1 = {l1};\n\
                 float o0 = dy0 * ca + dy1 * sa;\n\
                 float o1 = -dy0 * sa + dy1 * ca;\n\
                 dst[tid] = {s0}; dst[tid + half_r] = {s1};\n\
             }} else if (tid >= rot_dim && tid < head_dim) {{\n\
                 dst[tid] = src[tid];\n\
             }}\n\
         }}"
    );
    [(num_q_heads + num_kv_heads) as u32, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Passes unpacked KernelBody::AttentionBwd fields and standard ML gradient names (d_out, d_q, d_k, d_v) for FlashAttention-2 Tensor Core CUDA codegen."
)]
pub(super) fn emit_attention_bwd(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    causal: bool,
    sliding_window: Option<usize>,
    act_enc: QuantEncoding,
    use_lse: bool,
    out_enc: Option<QuantEncoding>,
    program: &KernelProgram,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    if use_lse && act_enc == QuantEncoding::Bf16 && (head_dim == 64 || head_dim == 128) {
        let br: usize = 64;
        let bc: usize = 64;
        let chunks_d = head_dim / 8;
        let d_tiles = head_dim / 8;
        let k_tile_bytes = bc * head_dim * 2;
        let q_tile_bytes = br * head_dim * 2;
        let ds_tile_bytes = bc * br * 2;
        let use_dyn_smem = head_dim == 128;
        let causal_lit = if causal { "true" } else { "false" };
        let sw = sliding_window.unwrap_or(0);
        let kv_out_enc = out_enc.or(req.quantize_out).unwrap_or(QuantEncoding::F32);
        let kv_out_ty = kv_out_enc.cuda_storage_type();
        let do_p = ptr_param(
            "__nv_bfloat16",
            "d_out",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        );
        let q_p = ptr_param(
            "__nv_bfloat16",
            "q",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        );
        let k_p = ptr_param(
            "__nv_bfloat16",
            "k",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        );
        let v_p = ptr_param(
            "__nv_bfloat16",
            "v",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        );
        let lse_p = ptr_param("float", "lse", ArgRole::ActivationIn, true, pdl_enabled);
        let delta_p = ptr_param("float", "d_delta", ArgRole::ActivationIn, true, pdl_enabled);
        let dqa_p = ptr_param("float", "d_q_accum", ArgRole::Output, false, pdl_enabled);
        let dk_p = ptr_param(kv_out_ty, "d_k", ArgRole::Output, false, pdl_enabled);
        let dv_p = ptr_param(kv_out_ty, "d_v", ArgRole::Output, false, pdl_enabled);
        let dk_store = match kv_out_enc {
            QuantEncoding::Bf16 => {
                "*reinterpret_cast<__nv_bfloat162*>(&d_k[kv_off + d0]) = __floats2bfloat162_rn(\n\
                 (dk_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0])     * scale,\n\
                 (dk_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]) * scale);"
            }
            QuantEncoding::F16 => {
                "*reinterpret_cast<__half2*>(&d_k[kv_off + d0]) = __floats2half2_rn(\n\
                 (dk_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0])     * scale,\n\
                 (dk_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]) * scale);"
            }
            _ => {
                "*reinterpret_cast<float2*>(&d_k[kv_off + d0]) = make_float2(\n\
                 (dk_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0])     * scale,\n\
                 (dk_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]) * scale);"
            }
        };
        let dv_store = match kv_out_enc {
            QuantEncoding::Bf16 => {
                "*reinterpret_cast<__nv_bfloat162*>(&d_v[kv_off + d0]) = __floats2bfloat162_rn(\n\
                 dv_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0],\n\
                 dv_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]);"
            }
            QuantEncoding::F16 => {
                "*reinterpret_cast<__half2*>(&d_v[kv_off + d0]) = __floats2half2_rn(\n\
                 dv_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0],\n\
                 dv_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]);"
            }
            _ => {
                "*reinterpret_cast<float2*>(&d_v[kv_off + d0]) = make_float2(\n\
                 dv_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0],\n\
                 dv_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]);"
            }
        };
        let smem_decl = if use_dyn_smem {
            format!(
                "extern __shared__ __align__(128) uint8_t dyn_smem[];\n\
                 uint16_t* kv_smem  = reinterpret_cast<uint16_t*>(dyn_smem);\n\
                 uint16_t* qdo_smem = reinterpret_cast<uint16_t*>(dyn_smem + {});\n\
                 uint16_t* ds_smem  = reinterpret_cast<uint16_t*>(dyn_smem + {});",
                2 * k_tile_bytes,
                2 * k_tile_bytes + 2 * q_tile_bytes
            )
        } else {
            "__shared__ alignas(128) uint16_t kv_smem[2 * kBc * kHeadDim];\n\
             __shared__ alignas(128) uint16_t qdo_smem[2 * kBr * kHeadDim];\n\
             __shared__ alignas(128) uint16_t ds_smem[kBc * kBr];"
                .to_owned()
        };
        let dyn_note = if use_dyn_smem {
            format!(
                "dynamic smem = {} B",
                2 * k_tile_bytes + 2 * q_tile_bytes + ds_tile_bytes
            )
        } else {
            "static smem = 41472 B (dyn=0)".to_owned()
        };

        // 1. Companion prep kernel: D_i = dot(dO_i, O_i) + zero d_q_accum in one fused pass.
        let _ = writeln!(
            out,
            "\n// FlashAttention-2 Backward Prep: computes d_delta[b, qh, qp] = dot(dO, O) and zeroes d_q_accum.\n\
             // Dispatch grid: [ceil(seq_len / 8), num_q_heads, batch], block: [256, 1, 1].\n\
             extern \"C\" __global__ __launch_bounds__(256, 2)\n\
             void {sym}_prep(\n\
                 const __nv_bfloat16* __restrict__ d_out,\n\
                 const __nv_bfloat16* __restrict__ fwd_out,\n\
                 float* __restrict__ d_delta,\n\
                 float* __restrict__ d_q_accum,\n\
                 int batch, int seq_len, int num_q_heads, int head_dim\n\
             ) {{\n\
                 constexpr int kHeadDim = {head_dim};\n\
                 (void)head_dim;\n\
                 const int tid = static_cast<int>(threadIdx.x);\n\
                 const int warp = tid >> 5;\n\
                 const int lane = tid & 31;\n\
                 const int qp = static_cast<int>(blockIdx.x) * 8 + warp;\n\
                 const int qh = static_cast<int>(blockIdx.y);\n\
                 const int b = static_cast<int>(blockIdx.z);\n\
                 if (b >= batch || qh >= num_q_heads || qp >= seq_len) return;\n\
                 const size_t row_off = (static_cast<size_t>(b * seq_len + qp) * num_q_heads + qh) * kHeadDim;\n\
                 const size_t dqa_row_off = ((static_cast<size_t>(b) * num_q_heads + qh) * seq_len + qp) * kHeadDim;\n\
                 const __nv_bfloat162* do2 = reinterpret_cast<const __nv_bfloat162*>(d_out + row_off);\n\
                 const __nv_bfloat162* o2  = reinterpret_cast<const __nv_bfloat162*>(fwd_out + row_off);\n\
                 float2* dqa2 = reinterpret_cast<float2*>(d_q_accum + dqa_row_off);\n\
                 float acc = 0.0f;\n\
                 #pragma unroll\n\
                 for (int i = lane; i < kHeadDim / 2; i += 32) {{\n\
                     const float2 df = __bfloat1622float2(do2[i]);\n\
                     const float2 of = __bfloat1622float2(o2[i]);\n\
                     acc = fmaf(df.x, of.x, fmaf(df.y, of.y, acc));\n\
                     dqa2[i] = make_float2(0.0f, 0.0f);\n\
                 }}\n\
                 #pragma unroll\n\
                 for (int off = 16; off > 0; off >>= 1) {{\n\
                     acc += __shfl_xor_sync(0xffffffffu, acc, off);\n\
                 }}\n\
                 if (lane == 0) {{\n\
                     d_delta[(static_cast<size_t>(b) * num_q_heads + qh) * seq_len + qp] = acc;\n\
                 }}\n\
             }}"
        );

        // 2. Main KV-Outer 8-warp FlashAttention-2 Tensor Core Backward kernel.
        let _ = writeln!(
            out,
            "\n// FlashAttention-2 KV-Outer Tensor Core Backward (Br={br}, Bc={bc}, 8 warps = 256 threads, {dyn_note}).\n\
             // Zero Pass-1 recompute, zero dK/dV atomics, zero P SMEM, overlapped Q/dO cp.async behind dQ MMA.\n\
             // Dispatch grid: [num_kv_heads, ceil(seq_len / {bc}), batch], block: [256, 1, 1].\n\
             extern \"C\" __global__ __launch_bounds__(256, 1)\n\
             void {sym}(\n\
                 {do_p}, {q_p}, {k_p}, {v_p}, {lse_p}, {delta_p}, {dqa_p}, {dk_p}, {dv_p},\n\
                 int batch, int seq_len, int num_q_heads, int num_kv_heads, int head_dim, int sliding_window\n\
             ) {{\n\
                 constexpr bool kCausal = {causal_lit};\n\
                 constexpr int kHeadDim = {head_dim};\n\
                 constexpr int kBr = {br};\n\
                 constexpr int kBc = {bc};\n\
                 constexpr int kChunksD = {chunks_d};\n\
                 constexpr int kDTiles = {d_tiles};\n\
                 constexpr uint32_t kKvTileBytes = {k_tile_bytes}u;\n\
                 constexpr uint32_t kQTileBytes = {q_tile_bytes}u;\n\
                 constexpr float kLog2E = 1.4426950408889634f;\n\
                 (void)head_dim; (void){sw};\n\
                 // Hybrid L2/LPT CTA schedule: use L2-resident kvh-outer when Q+dO exceeds L2 sweet spot (>=32K kv*S),
                 // and LPT kv_blk-outer when Q+dO fits in L2 so longest causal tiles launch first across all heads.
                 const bool l2_outer = (static_cast<size_t>(num_kv_heads) * static_cast<size_t>(seq_len) >= 32768u)
                     || (static_cast<size_t>(batch) * static_cast<size_t>(num_kv_heads) * static_cast<size_t>(seq_len) >= 65536u);
                 int kvh, kv_blk;
                 if (l2_outer) {{\n\
                     const int linear_cta = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);\n\
                     kv_blk = linear_cta % static_cast<int>(gridDim.y);\n\
                     kvh = linear_cta / static_cast<int>(gridDim.y);\n\
                 }} else {{\n\
                     kvh = static_cast<int>(blockIdx.x);\n\
                     kv_blk = static_cast<int>(blockIdx.y);\n\
                 }}\n\
                 const int kv0 = kv_blk * kBc;\n\
                 const int b = static_cast<int>(blockIdx.z);\n\
                 if (b >= batch || kv0 >= seq_len || kvh >= num_kv_heads) return;\n\
                 const int gqa_ratio = num_q_heads / num_kv_heads;\n\
                 const int tid = static_cast<int>(threadIdx.x);\n\
                 const int warp = tid >> 5;\n\
                 const int lane = tid & 31;\n\
                 const int kv_warp = warp >> 1;\n\
                 const int q_half = warp & 1;\n\
                 const int kv_m0 = kv_warp * 16;\n\
                 const int q_w0 = q_half * 32;\n\
                 const int row_in_warp0 = lane >> 2;\n\
                 const int col_in_tile0 = (lane & 3) * 2;\n\
                 const float scale = rsqrtf(static_cast<float>(kHeadDim));\n\
                 const float scale_log2 = scale * kLog2E;\n\
                 {smem_decl}\n\
                 __shared__ float lse_smem[kBr];\n\
                 __shared__ float d_smem[kBr];\n\
                 uint16_t* k_smem = kv_smem;\n\
                 uint16_t* v_smem = kv_smem + kBc * kHeadDim;\n\
                 uint16_t* q_smem = qdo_smem;\n\
                 uint16_t* do_smem = qdo_smem + kBr * kHeadDim;\n\
                 const uint32_t k_base = siphon_dsl::smem_addr(k_smem);\n\
                 const uint32_t v_base = k_base + kKvTileBytes;\n\
                 const uint32_t q_base = siphon_dsl::smem_addr(q_smem);\n\
                 const uint32_t do_base = q_base + kQTileBytes;\n\
                 const uint32_t ds_base = siphon_dsl::smem_addr(ds_smem);\n\
                 auto pack_bf16x2 = [](float a, float b_) -> uint32_t {{\n\
                     const __nv_bfloat162 p = __floats2bfloat162_rn(a, b_);\n\
                     return *reinterpret_cast<const uint32_t*>(&p);\n\
                 }};\n\
                 // Load K and V [64, D] ONCE per CTA via cp.async16 into XOR-swizzled SMEM.\n\
                 {{\n\
                     constexpr int kKvVecs = (kBc * kHeadDim) / 8;\n\
                     #pragma unroll\n\
                     for (int v_idx = tid; v_idx < kKvVecs; v_idx += 256) {{\n\
                         const int r = v_idx / kChunksD;\n\
                         const int d8 = v_idx % kChunksD;\n\
                         const int sd8 = d8 ^ (r & 7);\n\
                         const int kp = kv0 + r;\n\
                         const uint32_t sm_off = static_cast<uint32_t>((r * kChunksD + sd8) * 16);\n\
                         if (kp < seq_len) {{\n\
                             const size_t off = (static_cast<size_t>(b * seq_len + kp) * num_kv_heads + kvh) * kHeadDim + d8 * 8;\n\
                             siphon_dsl::cp_async16_cg_smem(k_base + sm_off, reinterpret_cast<const uint16_t*>(k) + off);\n\
                             siphon_dsl::cp_async16_cg_smem(v_base + sm_off, reinterpret_cast<const uint16_t*>(v) + off);\n\
                         }} else {{\n\
                             *reinterpret_cast<uint4*>(&k_smem[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                             *reinterpret_cast<uint4*>(&v_smem[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_commit();\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                 }}\n\
                 const int q_block_start = kCausal ? ((kv0 / kBr) * kBr) : 0;\n\
                 const int q_block_end = (sliding_window > 0 && (kv0 + kBc + sliding_window - 1) < seq_len)\n\
                     ? (kv0 + kBc + sliding_window - 1) : seq_len;\n\
                 const int num_q_tiles = (q_block_end > q_block_start) ? ((q_block_end - q_block_start + kBr - 1) / kBr) : 0;\n\
                 const int q_phase = (num_q_tiles > 4) ? (kv_blk & 3) : 0;\n\
                 const int total_iters = gqa_ratio * num_q_tiles;\n\
                 auto iter_coords = [&](int iter, int& qh_out, int& q0_out) {{\n\
                     qh_out = kvh * gqa_ratio + (iter / num_q_tiles);\n\
                     int qt = q_phase + (iter % num_q_tiles);\n\
                     if (qt >= num_q_tiles) qt -= num_q_tiles;\n\
                     q0_out = q_block_start + qt * kBr;\n\
                 }};\n\
                 auto issue_q_do = [&](int qh_cur, int q0_cur) {{\n\
                     constexpr int kQVecs = (kBr * kHeadDim) / 8;\n\
                     const bool full_q = (q0_cur + kBr <= seq_len);\n\
                     if (full_q) {{\n\
                         #pragma unroll\n\
                         for (int v_idx = tid; v_idx < kQVecs; v_idx += 256) {{\n\
                             const int r = v_idx / kChunksD;\n\
                             const int d8 = v_idx % kChunksD;\n\
                             const int sd8 = d8 ^ (r & 7);\n\
                             const uint32_t sm_off = static_cast<uint32_t>((r * kChunksD + sd8) * 16);\n\
                             const size_t off = (static_cast<size_t>(b * seq_len + (q0_cur + r)) * num_q_heads + qh_cur) * kHeadDim + d8 * 8;\n\
                             siphon_dsl::cp_async16_cg_smem(q_base + sm_off, reinterpret_cast<const uint16_t*>(q) + off);\n\
                             siphon_dsl::cp_async16_cg_smem(do_base + sm_off, reinterpret_cast<const uint16_t*>(d_out) + off);\n\
                         }}\n\
                     }} else {{\n\
                         #pragma unroll\n\
                         for (int v_idx = tid; v_idx < kQVecs; v_idx += 256) {{\n\
                             const int r = v_idx / kChunksD;\n\
                             const int d8 = v_idx % kChunksD;\n\
                             const int sd8 = d8 ^ (r & 7);\n\
                             const int qp = q0_cur + r;\n\
                             const uint32_t sm_off = static_cast<uint32_t>((r * kChunksD + sd8) * 16);\n\
                             if (qp < seq_len) {{\n\
                                 const size_t off = (static_cast<size_t>(b * seq_len + qp) * num_q_heads + qh_cur) * kHeadDim + d8 * 8;\n\
                                 siphon_dsl::cp_async16_cg_smem(q_base + sm_off, reinterpret_cast<const uint16_t*>(q) + off);\n\
                                 siphon_dsl::cp_async16_cg_smem(do_base + sm_off, reinterpret_cast<const uint16_t*>(d_out) + off);\n\
                             }} else {{\n\
                                 *reinterpret_cast<uint4*>(&q_smem[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                                 *reinterpret_cast<uint4*>(&do_smem[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_commit();\n\
                 }};\n\
                 // Precompute ldmatrix base addresses (shared offsets for K/V and Q/dO save 11 regs).\n\
                 const int kr_a = kv_m0 + (lane & 15);\n\
                 const int kd8_a = lane >> 4;\n\
                 const uint32_t k_a_ld_base = k_base + static_cast<uint32_t>((kr_a * kChunksD + (kd8_a ^ (kr_a & 7))) * 16);\n\
                 const int qr_b_off = ((lane >> 4) * 8) + (lane & 7);\n\
                 const int qd8_b = (lane >> 3) & 1;\n\
                 uint32_t q_b_ld_base[2];\n\
                 #pragma unroll\n\
                 for (int bi = 0; bi < 2; ++bi) {{\n\
                     const int qr = q_w0 + bi * 16 + qr_b_off;\n\
                     q_b_ld_base[bi] = q_base + static_cast<uint32_t>((qr * kChunksD + (qd8_b ^ (qr & 7))) * 16);\n\
                 }}\n\
                 const int qt_row = q_w0 + (lane & 15);\n\
                 const int qt_d8 = lane >> 4;\n\
                 uint32_t q_t_ld_base[kDTiles / 2];\n\
                 #pragma unroll\n\
                 for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {{\n\
                     const int d8 = dbi * 2 + qt_d8;\n\
                     q_t_ld_base[dbi] = q_base + static_cast<uint32_t>((qt_row * kChunksD + (d8 ^ (qt_row & 7))) * 16);\n\
                 }}\n\
                 const int dq_m0 = kv_warp * 16;\n\
                 const int dq_d_half = q_half;\n\
                 const int kt_row = lane & 15;\n\
                 const int kt_d8 = lane >> 4;\n\
                 uint32_t k_t_ld_base[kDTiles / 4];\n\
                 #pragma unroll\n\
                 for (int dbi = 0; dbi < kDTiles / 4; ++dbi) {{\n\
                     const int d8 = dq_d_half * (kChunksD / 2) + dbi * 2 + kt_d8;\n\
                     k_t_ld_base[dbi] = k_base + static_cast<uint32_t>((kt_row * kChunksD + (d8 ^ (kt_row & 7))) * 16);\n\
                 }}\n\
                 const int ds_rk0 = ((lane >> 4) * 8) + (lane & 7);\n\
                 const int ds_cm8 = (dq_m0 >> 3) + ((lane >> 3) & 1);\n\
                 const uint32_t ds_ld_base = ds_base + static_cast<uint32_t>((ds_rk0 * 8 + (ds_cm8 ^ (ds_rk0 & 7))) * 16);\n\
                 float dk_acc[kDTiles][4];\n\
                 float dv_acc[kDTiles][4];\n\
                 #pragma unroll\n\
                 for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                     dk_acc[dt][0] = 0.0f; dk_acc[dt][1] = 0.0f; dk_acc[dt][2] = 0.0f; dk_acc[dt][3] = 0.0f;\n\
                     dv_acc[dt][0] = 0.0f; dv_acc[dt][1] = 0.0f; dv_acc[dt][2] = 0.0f; dv_acc[dt][3] = 0.0f;\n\
                 }}\n\
                 if (total_iters > 0) {{\n\
                     int qh0, q0_init;\n\
                     iter_coords(0, qh0, q0_init);\n\
                     issue_q_do(qh0, q0_init);\n\
                 }}\n\
                 for (int iter = 0; iter < total_iters; ++iter) {{\n\
                     int qh, q0;\n\
                     iter_coords(iter, qh, q0);\n\
                     // Load LSE * log2(e) and D = dot(dO, O) for this Q block (hidden behind cp.async wait).\n\
                     if (tid < kBr) {{\n\
                         const int qp = q0 + tid;\n\
                         if (qp < seq_len) {{\n\
                             const size_t lse_idx = (static_cast<size_t>(b) * num_q_heads + qh) * seq_len + qp;\n\
                             lse_smem[tid] = lse[lse_idx] * kLog2E;\n\
                             d_smem[tid] = d_delta[lse_idx];\n\
                         }} else {{\n\
                             lse_smem[tid] = 0.0f;\n\
                             d_smem[tid] = 0.0f;\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                     // 1. S^T = K @ Q^T and dP^T = V @ dO^T ([16 KV, 32 Q] per warp on mma.m16n8k16).\n\
                     float s_acc[4][4];\n\
                     float dp_acc[4][4];\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < 4; ++ni) {{\n\
                         s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;\n\
                         dp_acc[ni][0] = 0.0f; dp_acc[ni][1] = 0.0f; dp_acc[ni][2] = 0.0f; dp_acc[ni][3] = 0.0f;\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int ks = 0; ks < kHeadDim / 16; ++ks) {{\n\
                         const uint32_t k_hi = static_cast<uint32_t>((ks >> 2) * 128);\n\
                         const uint32_t k_lo = static_cast<uint32_t>((ks & 3) * 32);\n\
                         uint32_t ka[4], va[4];\n\
                         siphon_dsl::ldmatrix_x4_smem(ka, (k_a_ld_base + k_hi) ^ k_lo);\n\
                         siphon_dsl::ldmatrix_x4_smem(va, ((k_a_ld_base + kKvTileBytes) + k_hi) ^ k_lo);\n\
                         #pragma unroll\n\
                         for (int bi = 0; bi < 2; ++bi) {{\n\
                             uint32_t qb4[4], dob4[4];\n\
                             siphon_dsl::ldmatrix_x4_smem(qb4,  (q_b_ld_base[bi] + k_hi) ^ k_lo);\n\
                             siphon_dsl::ldmatrix_x4_smem(dob4, ((q_b_ld_base[bi] + kQTileBytes) + k_hi) ^ k_lo);\n\
                             siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2],      ka[0], ka[1], ka[2], ka[3], qb4[0],  qb4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2 + 1],  ka[0], ka[1], ka[2], ka[3], qb4[2],  qb4[3]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dp_acc[bi * 2],     va[0], va[1], va[2], va[3], dob4[0], dob4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dp_acc[bi * 2 + 1], va[0], va[1], va[2], va[3], dob4[2], dob4[3]);\n\
                         }}\n\
                     }}\n\
                     // 2. Pointwise P^T and unscaled dS^T in registers (branchless ex2.approx.ftz on interior tiles; * scale hoisted out!).\n\
                     const bool need_mask = (q0 + kBr > seq_len) || (kv0 + kBc > seq_len) || (sliding_window > 0)\n\
                         || (kCausal && (q0 + q_w0 < kv0 + kv_m0 + 16));\n\
                     if (need_mask) {{\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < 4; ++ni) {{\n\
                             #pragma unroll\n\
                             for (int ci = 0; ci < 2; ++ci) {{\n\
                                 const int q_local = q_w0 + ni * 8 + col_in_tile0 + ci;\n\
                                 const float lse_v = lse_smem[q_local];\n\
                                 const float d_v = d_smem[q_local];\n\
                                 const int qp = q0 + q_local;\n\
                                 #pragma unroll\n\
                                 for (int ri = 0; ri < 2; ++ri) {{\n\
                                     const int kp = kv0 + kv_m0 + row_in_warp0 + ri * 8;\n\
                                     const bool valid = (qp < seq_len) && (kp < seq_len) && (!kCausal || kp <= qp) && (sliding_window <= 0 || kp + sliding_window > qp);\n\
                                     const float pv = valid ? siphon_dsl::ex2_approx_ftz(fmaf(s_acc[ni][ri * 2 + ci], scale_log2, -lse_v)) : 0.0f;\n\
                                     s_acc[ni][ri * 2 + ci] = pv;\n\
                                     dp_acc[ni][ri * 2 + ci] = pv * (dp_acc[ni][ri * 2 + ci] - d_v);\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }} else {{\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < 4; ++ni) {{\n\
                             #pragma unroll\n\
                             for (int ci = 0; ci < 2; ++ci) {{\n\
                                 const int q_local = q_w0 + ni * 8 + col_in_tile0 + ci;\n\
                                 const float lse_v = lse_smem[q_local];\n\
                                 const float d_v = d_smem[q_local];\n\
                                 const float pv0 = siphon_dsl::ex2_approx_ftz(fmaf(s_acc[ni][ci],     scale_log2, -lse_v));\n\
                                 const float pv1 = siphon_dsl::ex2_approx_ftz(fmaf(s_acc[ni][2 + ci], scale_log2, -lse_v));\n\
                                 s_acc[ni][ci]      = pv0;\n\
                                 s_acc[ni][2 + ci]  = pv1;\n\
                                 dp_acc[ni][ci]     = pv0 * (dp_acc[ni][ci]     - d_v);\n\
                                 dp_acc[ni][2 + ci] = pv1 * (dp_acc[ni][2 + ci] - d_v);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     // 3. In-register dV += P^T @ dO, dK += dS^T @ Q, and single-pack store of dS^T into XOR-swizzled ds_smem.\n\
                     {{\n\
                         const int r0 = kv_m0 + row_in_warp0;\n\
                         const int r1 = r0 + 8;\n\
                         #pragma unroll\n\
                         for (int kp_step = 0; kp_step < 2; ++kp_step) {{\n\
                             uint32_t pa[4], dsa[4];\n\
                             pa[0]  = pack_bf16x2(s_acc[kp_step * 2][0],      s_acc[kp_step * 2][1]);\n\
                             pa[1]  = pack_bf16x2(s_acc[kp_step * 2][2],      s_acc[kp_step * 2][3]);\n\
                             pa[2]  = pack_bf16x2(s_acc[kp_step * 2 + 1][0],  s_acc[kp_step * 2 + 1][1]);\n\
                             pa[3]  = pack_bf16x2(s_acc[kp_step * 2 + 1][2],  s_acc[kp_step * 2 + 1][3]);\n\
                             dsa[0] = pack_bf16x2(dp_acc[kp_step * 2][0],     dp_acc[kp_step * 2][1]);\n\
                             dsa[1] = pack_bf16x2(dp_acc[kp_step * 2][2],     dp_acc[kp_step * 2][3]);\n\
                             dsa[2] = pack_bf16x2(dp_acc[kp_step * 2 + 1][0], dp_acc[kp_step * 2 + 1][1]);\n\
                             dsa[3] = pack_bf16x2(dp_acc[kp_step * 2 + 1][2], dp_acc[kp_step * 2 + 1][3]);\n\
                             const int c8_0 = (q_w0 >> 3) + kp_step * 2;\n\
                             const int c8_1 = c8_0 + 1;\n\
                             *reinterpret_cast<uint32_t*>(&ds_smem[(r0 * 8 + (c8_0 ^ (r0 & 7))) * 8 + col_in_tile0]) = dsa[0];\n\
                             *reinterpret_cast<uint32_t*>(&ds_smem[(r1 * 8 + (c8_0 ^ (r1 & 7))) * 8 + col_in_tile0]) = dsa[1];\n\
                             *reinterpret_cast<uint32_t*>(&ds_smem[(r0 * 8 + (c8_1 ^ (r0 & 7))) * 8 + col_in_tile0]) = dsa[2];\n\
                             *reinterpret_cast<uint32_t*>(&ds_smem[(r1 * 8 + (c8_1 ^ (r1 & 7))) * 8 + col_in_tile0]) = dsa[3];\n\
                             const uint32_t q_row_off = static_cast<uint32_t>(kp_step * 16 * kHeadDim * 2);\n\
                             #pragma unroll\n\
                             for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {{\n\
                                 uint32_t dob4[4], qb4[4];\n\
                                 siphon_dsl::ldmatrix_x4_trans_smem(dob4, (q_t_ld_base[dbi] + kQTileBytes) + q_row_off);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(dv_acc[dbi * 2],     pa[0],  pa[1],  pa[2],  pa[3],  dob4[0], dob4[1]);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(dv_acc[dbi * 2 + 1], pa[0],  pa[1],  pa[2],  pa[3],  dob4[2], dob4[3]);\n\
                                 siphon_dsl::ldmatrix_x4_trans_smem(qb4,  q_t_ld_base[dbi] + q_row_off);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(dk_acc[dbi * 2],     dsa[0], dsa[1], dsa[2], dsa[3], qb4[0],  qb4[1]);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(dk_acc[dbi * 2 + 1], dsa[0], dsa[1], dsa[2], dsa[3], qb4[2],  qb4[3]);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                     // 5. Overlap next Q & dO cp.async16 behind dQ = dS @ K (q_smem/do_smem are dead now!).\n\
                     if (iter + 1 < total_iters) {{\n\
                         int qh_next, q0_next;\n\
                         iter_coords(iter + 1, qh_next, q0_next);\n\
                         issue_q_do(qh_next, q0_next);\n\
                     }}\n\
                     // 6. dQ [64 Q, D] = dS [64 Q, 64 KV] @ K [64 KV, D] (each warp computes [16 Q, D/2]).\n\
                     float dq_acc[kDTiles / 2][4];\n\
                     #pragma unroll\n\
                     for (int dt = 0; dt < kDTiles / 2; ++dt) {{\n\
                         dq_acc[dt][0] = 0.0f; dq_acc[dt][1] = 0.0f; dq_acc[dt][2] = 0.0f; dq_acc[dt][3] = 0.0f;\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int ks = 0; ks < 4; ++ks) {{\n\
                         uint32_t dsa[4];\n\
                         siphon_dsl::ldmatrix_x4_trans_smem(dsa, ds_ld_base + static_cast<uint32_t>(ks * 16 * kBr * 2));\n\
                         const uint32_t k_row_off = static_cast<uint32_t>(ks * 16 * kHeadDim * 2);\n\
                         #pragma unroll\n\
                         for (int dbi = 0; dbi < kDTiles / 4; ++dbi) {{\n\
                             uint32_t kb4[4];\n\
                             siphon_dsl::ldmatrix_x4_trans_smem(kb4, k_t_ld_base[dbi] + k_row_off);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dq_acc[dbi * 2],     dsa[0], dsa[1], dsa[2], dsa[3], kb4[0], kb4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dq_acc[dbi * 2 + 1], dsa[0], dsa[1], dsa[2], dsa[3], kb4[2], kb4[3]);\n\
                         }}\n\
                     }}\n\
                     // 8x-coalesced dQ accumulation: transpose 8x32 float tiles per warp in dead ds_smem (1 KB/warp) and fire-and-forget RED.E.ADD.F32.\n\
                     __syncthreads();\n\
                     float* warp_dq_smem = reinterpret_cast<float*>(ds_smem) + warp * 256;\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         #pragma unroll\n\
                         for (int chk = 0; chk < kDTiles / 8; ++chk) {{\n\
                             #pragma unroll\n\
                             for (int t = 0; t < 4; ++t) {{\n\
                                 const int dt = chk * 4 + t;\n\
                                 const int c = t * 8 + col_in_tile0;\n\
                                 warp_dq_smem[row_in_warp0 * 32 + c]     = dq_acc[dt][ri * 2]     * scale;\n\
                                 warp_dq_smem[row_in_warp0 * 32 + c + 1] = dq_acc[dt][ri * 2 + 1] * scale;\n\
                             }}\n\
                             __syncwarp();\n\
                             const int d_col = dq_d_half * (kHeadDim / 2) + chk * 32 + lane;\n\
                             #pragma unroll\n\
                             for (int r = 0; r < 8; ++r) {{\n\
                                 const int qp = q0 + dq_m0 + ri * 8 + r;\n\
                                 if (qp < seq_len) {{\n\
                                     const size_t q_off = ((static_cast<size_t>(b) * num_q_heads + qh) * seq_len + qp) * kHeadDim + d_col;\n\
                                     siphon_dsl::red_global_add_f32(&d_q_accum[q_off], warp_dq_smem[r * 32 + lane]);\n\
                                 }}\n\
                             }}\n\
                             __syncwarp();\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 // 7. Final warp-pair reduction of dK and dV into dead qdo_smem, then direct non-atomic stores.\n\
                 float* red_buf = reinterpret_cast<float*>(qdo_smem);\n\
                 __syncthreads();\n\
                 if (q_half == 1) {{\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int r = kv_m0 + row_in_warp0 + ri * 8;\n\
                         #pragma unroll\n\
                         for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                             const int d0 = dt * 8 + col_in_tile0;\n\
                             red_buf[r * kHeadDim + d0]     = dk_acc[dt][ri * 2];\n\
                             red_buf[r * kHeadDim + d0 + 1] = dk_acc[dt][ri * 2 + 1];\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
                 if (q_half == 0) {{\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int r = kv_m0 + row_in_warp0 + ri * 8;\n\
                         const int kp = kv0 + r;\n\
                         if (kp < seq_len) {{\n\
                             const size_t kv_off = (static_cast<size_t>(b * seq_len + kp) * num_kv_heads + kvh) * kHeadDim;\n\
                             #pragma unroll\n\
                             for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                                 const int d0 = dt * 8 + col_in_tile0;\n\
                                 {dk_store}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
                 if (q_half == 1) {{\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int r = kv_m0 + row_in_warp0 + ri * 8;\n\
                         #pragma unroll\n\
                         for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                             const int d0 = dt * 8 + col_in_tile0;\n\
                             red_buf[r * kHeadDim + d0]     = dv_acc[dt][ri * 2];\n\
                             red_buf[r * kHeadDim + d0 + 1] = dv_acc[dt][ri * 2 + 1];\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
                 if (q_half == 0) {{\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int r = kv_m0 + row_in_warp0 + ri * 8;\n\
                         const int kp = kv0 + r;\n\
                         if (kp < seq_len) {{\n\
                             const size_t kv_off = (static_cast<size_t>(b * seq_len + kp) * num_kv_heads + kvh) * kHeadDim;\n\
                             #pragma unroll\n\
                             for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                                 const int d0 = dt * 8 + col_in_tile0;\n\
                                 {dv_store}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}"
        );

        // 3. Companion dQ cast kernel: converts head-contiguous [B, Hq, S, D] FP32 d_q_accum to [B, S, Hq, D] BF16 d_q.
        let _ = writeln!(
            out,
            "\n// FlashAttention-2 Backward dQ Cast: converts [B, Hq, S, D] FP32 d_q_accum to [B, S, Hq, D] BF16 d_q.\n\
             // Dispatch grid: [ceil(seq_len / 8), num_q_heads, batch], block: [256, 1, 1].\n\
             extern \"C\" __global__ __launch_bounds__(256, 2)\n\
             void {sym}_dq_cast(\n\
                 const float* __restrict__ d_q_accum,\n\
                 __nv_bfloat16* __restrict__ d_q,\n\
                 int batch, int seq_len, int num_q_heads, int head_dim\n\
             ) {{\n\
                 constexpr int kHeadDim = {head_dim};\n\
                 (void)head_dim;\n\
                 const int tid = static_cast<int>(threadIdx.x);\n\
                 const int warp = tid >> 5;\n\
                 const int lane = tid & 31;\n\
                 const int qp = static_cast<int>(blockIdx.x) * 8 + warp;\n\
                 const int qh = static_cast<int>(blockIdx.y);\n\
                 const int b = static_cast<int>(blockIdx.z);\n\
                 if (b >= batch || qh >= num_q_heads || qp >= seq_len) return;\n\
                 const size_t src_off = ((static_cast<size_t>(b) * num_q_heads + qh) * seq_len + qp) * kHeadDim;\n\
                 const size_t dst_off = (static_cast<size_t>(b * seq_len + qp) * num_q_heads + qh) * kHeadDim;\n\
                 const float2* src2 = reinterpret_cast<const float2*>(d_q_accum + src_off);\n\
                 __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(d_q + dst_off);\n\
                 #pragma unroll\n\
                 for (int i = lane; i < kHeadDim / 2; i += 32) {{\n\
                     const float2 v = src2[i];\n\
                     dst2[i] = __floats2bfloat162_rn(v.x, v.y);\n\
                 }}\n\
             }}"
        );
        return [num_kv_heads as u32, 1, 1];
    }

    let use_fa2_bwd = act_enc == QuantEncoding::Bf16 && (head_dim == 64 || head_dim == 128);
    if use_fa2_bwd {
        let br: usize = 64;
        let bc: usize = if head_dim == 64 { 64 } else { 32 };
        let chunks_d = head_dim / 8;
        let chunks_bc = bc / 8;
        let d_tiles = head_dim / 8;
        let bc_tiles = bc / 8;
        let bc_ksteps = bc / 16;
        let swizzle_bc = swizzle_expr_for_chunks(chunks_bc as u32);
        let ty = act_enc.cuda_storage_type();
        let do_p = ptr_param(ty, "d_out", ArgRole::ActivationIn, true, pdl_enabled);
        let q_p = ptr_param(ty, "q", ArgRole::ActivationIn, true, pdl_enabled);
        let k_p = ptr_param(ty, "k", ArgRole::ActivationIn, true, pdl_enabled);
        let v_p = ptr_param(ty, "v", ArgRole::ActivationIn, true, pdl_enabled);
        let o_p = ptr_param(ty, "fwd_out", ArgRole::ActivationIn, true, pdl_enabled);
        let dq_p = ptr_param(ty, "d_q", ArgRole::Output, false, pdl_enabled);
        let dk_p = ptr_param("float", "d_k", ArgRole::Output, false, pdl_enabled);
        let dv_p = ptr_param("float", "d_v", ArgRole::Output, false, pdl_enabled);
        let causal_lit = if causal { "true" } else { "false" };
        let sw = sliding_window.unwrap_or(0);
        let dv_dk_body = if bc == 32 {
            // Parallel warp split: warps 0..1 compute dV = P^T @ dO, warps 2..3 compute dK = dS^T @ Q simultaneously.
            "        {\n\
                 const bool is_dk_warp = (warp >= 2);\n\
                 const int kv_m0 = (warp & 1) * 16;\n\
                 const uint32_t lhs_base = is_dk_warp ? k_base : v_base;\n\
                 const uint32_t rhs_base = is_dk_warp ? q_base : do_base;\n\
                 float* g_dst = is_dk_warp ? d_k : d_v;\n\
                 float g_acc[kDTiles][4];\n\
                 #pragma unroll\n\
                 for (int dt = 0; dt < kDTiles; ++dt) {\n\
                     g_acc[dt][0] = 0.0f; g_acc[dt][1] = 0.0f; g_acc[dt][2] = 0.0f; g_acc[dt][3] = 0.0f;\n\
                 }\n\
                 const int p_km_row = ((lane >> 4) * 8) + (lane & 7);\n\
                 const int p_km_m8 = (kv_m0 >> 3) + ((lane >> 3) & 1);\n\
                 const int rhs_kn_row = lane & 15;\n\
                 const int rhs_kn_d8 = lane >> 4;\n\
                 #pragma unroll\n\
                 for (int ks = 0; ks < 4; ++ks) {\n\
                     const int rk_p = ks * 16 + p_km_row;\n\
                     const int sm8 = swizzle_bc(rk_p, p_km_m8);\n\
                     uint32_t pa[4];\n\
                     siphon_dsl::ldmatrix_x4_trans_smem(pa, lhs_base + static_cast<uint32_t>((rk_p * kChunksBc + sm8) * 16));\n\
                     const int rk_r = ks * 16 + rhs_kn_row;\n\
                     #pragma unroll\n\
                     for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {\n\
                         const int d8 = dbi * 2 + rhs_kn_d8;\n\
                         uint32_t rb4[4];\n\
                         siphon_dsl::ldmatrix_x4_trans_smem(rb4, rhs_base + static_cast<uint32_t>((rk_r * kChunksD + (d8 ^ (rk_r & 7))) * 16));\n\
                         siphon_dsl::mma_bf16_m16n8k16(g_acc[dbi * 2],     pa[0], pa[1], pa[2], pa[3], rb4[0], rb4[1]);\n\
                         siphon_dsl::mma_bf16_m16n8k16(g_acc[dbi * 2 + 1], pa[0], pa[1], pa[2], pa[3], rb4[2], rb4[3]);\n\
                     }\n\
                 }\n\
                 #pragma unroll\n\
                 for (int ri = 0; ri < 2; ++ri) {\n\
                     const int kv_pos = kv0 + kv_m0 + row_in_warp0 + ri * 8;\n\
                     if (kv_pos < k_block_end) {\n\
                         const size_t kv_off = (static_cast<size_t>(b * seq_len + kv_pos) * num_kv_heads + kvh) * kHeadDim;\n\
                         #pragma unroll\n\
                         for (int dt = 0; dt < kDTiles; ++dt) {\n\
                             const int d0 = dt * 8 + col_in_tile0;\n\
                             atomicAdd(&g_dst[kv_off + d0],     g_acc[dt][ri * 2]);\n\
                             atomicAdd(&g_dst[kv_off + d0 + 1], g_acc[dt][ri * 2 + 1]);\n\
                         }\n\
                     }\n\
                 }\n\
             }"
        } else {
            // Bc=64 (D=64): all 4 warps compute dV (4x16=64 KV rows), then all 4 warps compute dK (4x16=64 KV rows).
            "        #pragma unroll\n\
             for (int pass = 0; pass < 2; ++pass) {\n\
                 const int kv_m0 = warp * 16;\n\
                 const uint32_t lhs_base = (pass == 0) ? v_base : k_base;\n\
                 const uint32_t rhs_base = (pass == 0) ? do_base : q_base;\n\
                 float* g_dst = (pass == 0) ? d_v : d_k;\n\
                 float g_acc[kDTiles][4];\n\
                 #pragma unroll\n\
                 for (int dt = 0; dt < kDTiles; ++dt) {\n\
                     g_acc[dt][0] = 0.0f; g_acc[dt][1] = 0.0f; g_acc[dt][2] = 0.0f; g_acc[dt][3] = 0.0f;\n\
                 }\n\
                 const int p_km_row = ((lane >> 4) * 8) + (lane & 7);\n\
                 const int p_km_m8 = (kv_m0 >> 3) + ((lane >> 3) & 1);\n\
                 const int rhs_kn_row = lane & 15;\n\
                 const int rhs_kn_d8 = lane >> 4;\n\
                 #pragma unroll\n\
                 for (int ks = 0; ks < 4; ++ks) {\n\
                     const int rk_p = ks * 16 + p_km_row;\n\
                     const int sm8 = swizzle_bc(rk_p, p_km_m8);\n\
                     uint32_t pa[4];\n\
                     siphon_dsl::ldmatrix_x4_trans_smem(pa, lhs_base + static_cast<uint32_t>((rk_p * kChunksBc + sm8) * 16));\n\
                     const int rk_r = ks * 16 + rhs_kn_row;\n\
                     #pragma unroll\n\
                     for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {\n\
                         const int d8 = dbi * 2 + rhs_kn_d8;\n\
                         uint32_t rb4[4];\n\
                         siphon_dsl::ldmatrix_x4_trans_smem(rb4, rhs_base + static_cast<uint32_t>((rk_r * kChunksD + (d8 ^ (rk_r & 7))) * 16));\n\
                         siphon_dsl::mma_bf16_m16n8k16(g_acc[dbi * 2],     pa[0], pa[1], pa[2], pa[3], rb4[0], rb4[1]);\n\
                         siphon_dsl::mma_bf16_m16n8k16(g_acc[dbi * 2 + 1], pa[0], pa[1], pa[2], pa[3], rb4[2], rb4[3]);\n\
                     }\n\
                 }\n\
                 #pragma unroll\n\
                 for (int ri = 0; ri < 2; ++ri) {\n\
                     const int kv_pos = kv0 + kv_m0 + row_in_warp0 + ri * 8;\n\
                     if (kv_pos < k_block_end) {\n\
                         const size_t kv_off = (static_cast<size_t>(b * seq_len + kv_pos) * num_kv_heads + kvh) * kHeadDim;\n\
                         #pragma unroll\n\
                         for (int dt = 0; dt < kDTiles; ++dt) {\n\
                             const int d0 = dt * 8 + col_in_tile0;\n\
                             atomicAdd(&g_dst[kv_off + d0],     g_acc[dt][ri * 2]);\n\
                             atomicAdd(&g_dst[kv_off + d0 + 1], g_acc[dt][ri * 2 + 1]);\n\
                         }\n\
                     }\n\
                 }\n\
             }"
        };

        let _ = writeln!(
            out,
            "\n// FlashAttention-2 Tensor Core Backward (Br={br}, Bc={bc}, 4 warps = 128 threads, all 5 matmuls on mma.m16n8k16).\n\
             // Dispatch grid: [ceil(seq_len / {br}), num_q_heads, batch], block: [128, 1, 1], static smem <= 48 KiB.\n\
             extern \"C\" __global__ __launch_bounds__(128, 2)\n\
             void {sym}(\n\
                 {do_p}, {q_p}, {k_p}, {v_p}, {o_p}, {dq_p}, {dk_p}, {dv_p},\n\
                 int batch, int seq_len, int num_q_heads, int num_kv_heads, int head_dim, int sliding_window\n\
             ) {{\n\
                 constexpr bool kCausal = {causal_lit};\n\
                 constexpr int kHeadDim = {head_dim};\n\
                 constexpr int kBr = {br};\n\
                 constexpr int kBc = {bc};\n\
                 constexpr int kChunksD = {chunks_d};\n\
                 constexpr int kChunksBc = {chunks_bc};\n\
                 constexpr int kDTiles = {d_tiles};\n\
                 constexpr int kBcTiles = {bc_tiles};\n\
                 constexpr int kBcKSteps = {bc_ksteps};\n\
                 constexpr float kLog2E = 1.4426950408889634f;\n\
                 (void)head_dim; (void){sw};\n\
                 const int q0 = static_cast<int>(blockIdx.x) * kBr;\n\
                 const int qh = static_cast<int>(blockIdx.y);\n\
                 const int b = static_cast<int>(blockIdx.z);\n\
                 if (b >= batch || q0 >= seq_len || qh >= num_q_heads) return;\n\
                 const int kvh = qh / (num_q_heads / num_kv_heads);\n\
                 const int tid = static_cast<int>(threadIdx.x);\n\
                 const int warp = tid >> 5;\n\
                 const int lane = tid & 31;\n\
                 const int warp_q0 = warp * 16;\n\
                 const int row_in_warp0 = lane >> 2;\n\
                 const int col_in_tile0 = (lane & 3) * 2;\n\
                 const float scale = rsqrtf(static_cast<float>(kHeadDim));\n\
                 const float scale_log2 = scale * kLog2E;\n\
                 __shared__ alignas(128) uint16_t q_smem[kBr * kHeadDim];\n\
                 __shared__ alignas(128) uint16_t do_smem[kBr * kHeadDim];\n\
                 __shared__ alignas(128) uint16_t k_smem[kBc * kHeadDim];\n\
                 __shared__ alignas(128) uint16_t v_smem[kBc * kHeadDim];\n\
                 const uint32_t q_base = siphon_dsl::smem_addr(q_smem);\n\
                 const uint32_t do_base = siphon_dsl::smem_addr(do_smem);\n\
                 const uint32_t k_base = siphon_dsl::smem_addr(k_smem);\n\
                 const uint32_t v_base = siphon_dsl::smem_addr(v_smem);\n\
                 auto swizzle_bc = [](int r, int c8) -> int {{ return {swizzle_bc}; }};\n\
                 auto pack_bf16x2 = [](float a, float b_) -> uint32_t {{\n\
                     const __nv_bfloat162 p = __floats2bfloat162_rn(a, b_);\n\
                     return *reinterpret_cast<const uint32_t*>(&p);\n\
                 }};\n\
                 // Load Q and dO [64, D] once via cp.async16 into XOR-swizzled SMEM.\n\
                 {{\n\
                     constexpr int kQVecs = (kBr * kHeadDim) / 8;\n\
                     #pragma unroll\n\
                     for (int v_idx = tid; v_idx < kQVecs; v_idx += 128) {{\n\
                         const int r = v_idx / kChunksD;\n\
                         const int d8 = v_idx % kChunksD;\n\
                         const int sd8 = d8 ^ (r & 7);\n\
                         const int qp = q0 + r;\n\
                         const uint32_t sm_off = static_cast<uint32_t>((r * kChunksD + sd8) * 16);\n\
                         if (qp < seq_len) {{\n\
                             const size_t off = (static_cast<size_t>(b * seq_len + qp) * num_q_heads + qh) * kHeadDim + d8 * 8;\n\
                             siphon_dsl::cp_async16_cg_smem(q_base + sm_off, reinterpret_cast<const uint16_t*>(q) + off);\n\
                             siphon_dsl::cp_async16_cg_smem(do_base + sm_off, reinterpret_cast<const uint16_t*>(d_out) + off);\n\
                         }} else {{\n\
                             *reinterpret_cast<uint4*>(&q_smem[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                             *reinterpret_cast<uint4*>(&do_smem[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_commit();\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                 }}\n\
                 // Compute D_i = dot(dO_i, O_i) in warp registers (vectorized bf162, zero SMEM).\n\
                 float d_row[2] = {{0.0f, 0.0f}};\n\
                 #pragma unroll\n\
                 for (int ri = 0; ri < 2; ++ri) {{\n\
                     const int qp = q0 + warp_q0 + row_in_warp0 + ri * 8;\n\
                     float acc_d = 0.0f;\n\
                     if (qp < seq_len) {{\n\
                         const size_t off = (static_cast<size_t>(b * seq_len + qp) * num_q_heads + qh) * kHeadDim;\n\
                         const __nv_bfloat162* do2 = reinterpret_cast<const __nv_bfloat162*>(d_out + off);\n\
                         const __nv_bfloat162* o2  = reinterpret_cast<const __nv_bfloat162*>(fwd_out + off);\n\
                         #pragma unroll\n\
                         for (int d2 = (lane & 3); d2 < kHeadDim / 2; d2 += 4) {{\n\
                             const float2 df = __bfloat1622float2(do2[d2]);\n\
                             const float2 of = __bfloat1622float2(o2[d2]);\n\
                             acc_d = fmaf(df.x, of.x, fmaf(df.y, of.y, acc_d));\n\
                         }}\n\
                     }}\n\
                     acc_d += __shfl_xor_sync(0xffffffffu, acc_d, 1);\n\
                     acc_d += __shfl_xor_sync(0xffffffffu, acc_d, 2);\n\
                     d_row[ri] = acc_d;\n\
                 }}\n\
                 const int k_block_end = kCausal ? (((q0 + kBr) < seq_len) ? (q0 + kBr) : seq_len) : seq_len;\n\
                 const int k_block_start = (sliding_window > 0 && q0 + 1 > sliding_window) ? (q0 + 1 - sliding_window) : 0;\n\
                 auto load_kv_tile = [&](uint16_t* dst_ptr, uint32_t dst_base, const __nv_bfloat16* src_g, int kv0) {{\n\
                     constexpr int kKvVecs = (kBc * kHeadDim) / 8;\n\
                     #pragma unroll\n\
                     for (int v_idx = tid; v_idx < kKvVecs; v_idx += 128) {{\n\
                         const int r = v_idx / kChunksD;\n\
                         const int d8 = v_idx % kChunksD;\n\
                         const int sd8 = d8 ^ (r & 7);\n\
                         const int kp = kv0 + r;\n\
                         if (kp < k_block_end) {{\n\
                             const size_t off = (static_cast<size_t>(b * seq_len + kp) * num_kv_heads + kvh) * kHeadDim + d8 * 8;\n\
                             siphon_dsl::cp_async16_cg_smem(dst_base + static_cast<uint32_t>((r * kChunksD + sd8) * 16), reinterpret_cast<const uint16_t*>(src_g) + off);\n\
                         }} else {{\n\
                             *reinterpret_cast<uint4*>(&dst_ptr[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_commit();\n\
                 }};\n\
                 const int qr_lane = warp_q0 + (lane & 15);\n\
                 const int qd8_lane = lane >> 4;\n\
                 const int kr_lane4 = ((lane >> 4) * 8) + (lane & 7);\n\
                 const int kd8_lane = (lane >> 3) & 1;\n\
                 const uint32_t q_ld_base = q_base + static_cast<uint32_t>((qr_lane * kChunksD + (qd8_lane ^ (qr_lane & 7))) * 16);\n\
                 const uint32_t do_ld_base = do_base + static_cast<uint32_t>((qr_lane * kChunksD + (qd8_lane ^ (qr_lane & 7))) * 16);\n\
                 uint32_t k_ld_base[kBcTiles / 2];\n\
                 uint32_t v_ld_base[kBcTiles / 2];\n\
                 #pragma unroll\n\
                 for (int bi = 0; bi < kBcTiles / 2; ++bi) {{\n\
                     const int kr = bi * 16 + kr_lane4;\n\
                     const uint32_t off = static_cast<uint32_t>((kr * kChunksD + (kd8_lane ^ (kr & 7))) * 16);\n\
                     k_ld_base[bi] = k_base + off;\n\
                     v_ld_base[bi] = v_base + off;\n\
                 }}\n\
                 // Pass 1: Tensor Core online softmax stats (m_row, l_row) in warp registers.\n\
                 float m_row[2] = {{-1.0e30f, -1.0e30f}};\n\
                 float l_row[2] = {{0.0f, 0.0f}};\n\
                 const int num_kv_tiles = (k_block_end - k_block_start + kBc - 1) / kBc;\n\
                 const int kv_phase = (num_kv_tiles > 0) ? (static_cast<int>(blockIdx.x) % num_kv_tiles) : 0;\n\
                 for (int kv_step = 0; kv_step < num_kv_tiles; ++kv_step) {{\n\
                     int kv_t = kv_phase + kv_step;\n\
                     if (kv_t >= num_kv_tiles) kv_t -= num_kv_tiles;\n\
                     const int kv0 = k_block_start + kv_t * kBc;\n\
                     load_kv_tile(k_smem, k_base, k, kv0);\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                     float s_acc[kBcTiles][4];\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kBcTiles; ++ni) {{\n\
                         s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int ks = 0; ks < kHeadDim / 16; ++ks) {{\n\
                         uint32_t qa[4];\n\
                         siphon_dsl::ldmatrix_x4_smem(qa, (q_ld_base + static_cast<uint32_t>((ks >> 2) * 128)) ^ static_cast<uint32_t>((ks & 3) * 32));\n\
                         #pragma unroll\n\
                         for (int bi = 0; bi < kBcTiles / 2; ++bi) {{\n\
                             uint32_t kb4[4];\n\
                             siphon_dsl::ldmatrix_x4_smem(kb4, (k_ld_base[bi] + static_cast<uint32_t>((ks >> 2) * 128)) ^ static_cast<uint32_t>((ks & 3) * 32));\n\
                             siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2],     qa[0], qa[1], qa[2], qa[3], kb4[0], kb4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2 + 1], qa[0], qa[1], qa[2], qa[3], kb4[2], kb4[3]);\n\
                         }}\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int qp = q0 + warp_q0 + row_in_warp0 + ri * 8;\n\
                         float m_tile = -1.0e30f;\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < kBcTiles; ++ni) {{\n\
                             #pragma unroll\n\
                             for (int ci = 0; ci < 2; ++ci) {{\n\
                                 const int kp = kv0 + ni * 8 + col_in_tile0 + ci;\n\
                                 const bool valid = (qp < seq_len) && (kp < k_block_end) && (!kCausal || kp <= qp) && (sliding_window <= 0 || kp + sliding_window > qp);\n\
                                 const float sv = valid ? (s_acc[ni][ri * 2 + ci] * scale_log2) : -1.0e30f;\n\
                                 s_acc[ni][ri * 2 + ci] = sv;\n\
                                 m_tile = fmaxf(m_tile, sv);\n\
                             }}\n\
                         }}\n\
                         m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 1));\n\
                         m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 2));\n\
                         const bool has_valid = (m_tile > -1.0e29f);\n\
                         const float m_new = has_valid ? fmaxf(m_row[ri], m_tile) : m_row[ri];\n\
                         const float alpha = (has_valid && l_row[ri] > 0.0f) ? exp2f(m_row[ri] - m_new) : 0.0f;\n\
                         float l_tile = 0.0f;\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < kBcTiles; ++ni) {{\n\
                             const float s0 = s_acc[ni][ri * 2];\n\
                             const float s1 = s_acc[ni][ri * 2 + 1];\n\
                             l_tile += ((has_valid && s0 > -1.0e29f) ? exp2f(s0 - m_new) : 0.0f) + ((has_valid && s1 > -1.0e29f) ? exp2f(s1 - m_new) : 0.0f);\n\
                         }}\n\
                         l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 1);\n\
                         l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 2);\n\
                         if (has_valid) {{\n\
                             l_row[ri] = l_row[ri] * alpha + l_tile;\n\
                             m_row[ri] = m_new;\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                 }}\n\
                 const float inv_l[2] = {{(l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f, (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f}};\n\
                 // Pass 2: Tensor Core dQ, dV, dK sweep (all 5 matmuls on mma.m16n8k16).\n\
                 float dq_acc[kDTiles][4];\n\
                 #pragma unroll\n\
                 for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                     dq_acc[dt][0] = 0.0f; dq_acc[dt][1] = 0.0f; dq_acc[dt][2] = 0.0f; dq_acc[dt][3] = 0.0f;\n\
                 }}\n\
                 const int kt_lane_row = lane & 15;\n\
                 const int kt_lane_d8 = lane >> 4;\n\
                 uint32_t kt_ld_base[kDTiles / 2];\n\
                 #pragma unroll\n\
                 for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {{\n\
                     const int d8 = dbi * 2 + kt_lane_d8;\n\
                     kt_ld_base[dbi] = k_base + static_cast<uint32_t>((kt_lane_row * kChunksD + (d8 ^ (kt_lane_row & 7))) * 16);\n\
                 }}\n\
                 for (int kv_step = 0; kv_step < num_kv_tiles; ++kv_step) {{\n\
                     int kv_t = kv_phase + kv_step;\n\
                     if (kv_t >= num_kv_tiles) kv_t -= num_kv_tiles;\n\
                     const int kv0 = k_block_start + kv_t * kBc;\n\
                     load_kv_tile(k_smem, k_base, k, kv0);\n\
                     load_kv_tile(v_smem, v_base, v, kv0);\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                     float s_acc[kBcTiles][4];\n\
                     float dp_acc[kBcTiles][4];\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kBcTiles; ++ni) {{\n\
                         s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;\n\
                         dp_acc[ni][0] = 0.0f; dp_acc[ni][1] = 0.0f; dp_acc[ni][2] = 0.0f; dp_acc[ni][3] = 0.0f;\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int ks = 0; ks < kHeadDim / 16; ++ks) {{\n\
                         uint32_t qa[4], doa[4];\n\
                         siphon_dsl::ldmatrix_x4_smem(qa,  (q_ld_base  + static_cast<uint32_t>((ks >> 2) * 128)) ^ static_cast<uint32_t>((ks & 3) * 32));\n\
                         siphon_dsl::ldmatrix_x4_smem(doa, (do_ld_base + static_cast<uint32_t>((ks >> 2) * 128)) ^ static_cast<uint32_t>((ks & 3) * 32));\n\
                         #pragma unroll\n\
                         for (int bi = 0; bi < kBcTiles / 2; ++bi) {{\n\
                             uint32_t kb4[4], vb4[4];\n\
                             siphon_dsl::ldmatrix_x4_smem(kb4, (k_ld_base[bi] + static_cast<uint32_t>((ks >> 2) * 128)) ^ static_cast<uint32_t>((ks & 3) * 32));\n\
                             siphon_dsl::ldmatrix_x4_smem(vb4, (v_ld_base[bi] + static_cast<uint32_t>((ks >> 2) * 128)) ^ static_cast<uint32_t>((ks & 3) * 32));\n\
                             siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2],      qa[0],  qa[1],  qa[2],  qa[3],  kb4[0], kb4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2 + 1],  qa[0],  qa[1],  qa[2],  qa[3],  kb4[2], kb4[3]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dp_acc[bi * 2],     doa[0], doa[1], doa[2], doa[3], vb4[0], vb4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dp_acc[bi * 2 + 1], doa[0], doa[1], doa[2], doa[3], vb4[2], vb4[3]);\n\
                         }}\n\
                     }}\n\
                     // Compute P and dS in registers.\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int qp = q0 + warp_q0 + row_in_warp0 + ri * 8;\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < kBcTiles; ++ni) {{\n\
                             #pragma unroll\n\
                             for (int ci = 0; ci < 2; ++ci) {{\n\
                                 const int kp = kv0 + ni * 8 + col_in_tile0 + ci;\n\
                                 const bool valid = (qp < seq_len) && (kp < k_block_end) && (!kCausal || kp <= qp) && (sliding_window <= 0 || kp + sliding_window > qp);\n\
                                 const float pv = valid ? (exp2f(s_acc[ni][ri * 2 + ci] * scale_log2 - m_row[ri]) * inv_l[ri]) : 0.0f;\n\
                                 const float dsv = pv * (dp_acc[ni][ri * 2 + ci] - d_row[ri]) * scale;\n\
                                 s_acc[ni][ri * 2 + ci] = pv;\n\
                                 dp_acc[ni][ri * 2 + ci] = dsv;\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     // dQ += dS @ K on Tensor Cores directly in registers.\n\
                     #pragma unroll\n\
                     for (int kp = 0; kp < kBcKSteps; ++kp) {{\n\
                         uint32_t ds_frag[4];\n\
                         ds_frag[0] = pack_bf16x2(dp_acc[kp * 2][0],     dp_acc[kp * 2][1]);\n\
                         ds_frag[1] = pack_bf16x2(dp_acc[kp * 2][2],     dp_acc[kp * 2][3]);\n\
                         ds_frag[2] = pack_bf16x2(dp_acc[kp * 2 + 1][0], dp_acc[kp * 2 + 1][1]);\n\
                         ds_frag[3] = pack_bf16x2(dp_acc[kp * 2 + 1][2], dp_acc[kp * 2 + 1][3]);\n\
                         const uint32_t k_row_off = static_cast<uint32_t>(kp * 16 * kHeadDim * 2);\n\
                         #pragma unroll\n\
                         for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {{\n\
                             uint32_t kb4[4];\n\
                             siphon_dsl::ldmatrix_x4_trans_smem(kb4, kt_ld_base[dbi] + k_row_off);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dq_acc[dbi * 2],     ds_frag[0], ds_frag[1], ds_frag[2], ds_frag[3], kb4[0], kb4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dq_acc[dbi * 2 + 1], ds_frag[0], ds_frag[1], ds_frag[2], ds_frag[3], kb4[2], kb4[3]);\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                     // Alias v_smem -> P [64, kBc] and k_smem -> dS [64, kBc] (XOR-swizzled) for Tensor Core dV and dK.\n\
                     {{\n\
                         const int r0 = warp_q0 + row_in_warp0;\n\
                         const int r1 = r0 + 8;\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < kBcTiles; ++ni) {{\n\
                             const int sc0 = swizzle_bc(r0, ni);\n\
                             const int sc1 = swizzle_bc(r1, ni);\n\
                             *reinterpret_cast<uint32_t*>(&v_smem[(r0 * kChunksBc + sc0) * 8 + col_in_tile0]) = pack_bf16x2(s_acc[ni][0], s_acc[ni][1]);\n\
                             *reinterpret_cast<uint32_t*>(&v_smem[(r1 * kChunksBc + sc1) * 8 + col_in_tile0]) = pack_bf16x2(s_acc[ni][2], s_acc[ni][3]);\n\
                             *reinterpret_cast<uint32_t*>(&k_smem[(r0 * kChunksBc + sc0) * 8 + col_in_tile0]) = pack_bf16x2(dp_acc[ni][0], dp_acc[ni][1]);\n\
                             *reinterpret_cast<uint32_t*>(&k_smem[(r1 * kChunksBc + sc1) * 8 + col_in_tile0]) = pack_bf16x2(dp_acc[ni][2], dp_acc[ni][3]);\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
{dv_dk_body}\n\
                     __syncthreads();\n\
                 }}\n\
                 // Store dQ [64, D] directly from registers (vectorized bf162, zero atomics).\n\
                 #pragma unroll\n\
                 for (int ri = 0; ri < 2; ++ri) {{\n\
                     const int qp = q0 + warp_q0 + row_in_warp0 + ri * 8;\n\
                     if (qp >= seq_len) continue;\n\
                     const size_t q_off = (static_cast<size_t>(b * seq_len + qp) * num_q_heads + qh) * kHeadDim;\n\
                     #pragma unroll\n\
                     for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                         const int d0 = dt * 8 + col_in_tile0;\n\
                         *reinterpret_cast<__nv_bfloat162*>(&d_q[q_off + d0]) = __floats2bfloat162_rn(dq_acc[dt][ri * 2], dq_acc[dt][ri * 2 + 1]);\n\
                     }}\n\
                 }}\n\
             }}"
        );
        return [1, num_q_heads as u32, 1];
    }

    let threads = program.schedule.block_threads.max(head_dim as u32);
    let ty = act_enc.cuda_storage_type();
    let do_p = ptr_param(ty, "d_out", ArgRole::ActivationIn, true, pdl_enabled);
    let q_p = ptr_param(ty, "q", ArgRole::ActivationIn, true, pdl_enabled);
    let k_p = ptr_param(ty, "k", ArgRole::ActivationIn, true, pdl_enabled);
    let v_p = ptr_param(ty, "v", ArgRole::ActivationIn, true, pdl_enabled);
    let o_p = ptr_param(ty, "fwd_out", ArgRole::ActivationIn, true, pdl_enabled);
    let dq_p = ptr_param(ty, "d_q", ArgRole::Output, false, pdl_enabled);
    let dk_p = ptr_param("float", "d_k", ArgRole::Output, false, pdl_enabled);
    let dv_p = ptr_param("float", "d_v", ArgRole::Output, false, pdl_enabled);
    let lq = cuda_to_f32(act_enc, "q[q_off + tid]");
    let ldo = cuda_to_f32(act_enc, "d_out[q_off + tid]");
    let lo = cuda_to_f32(act_enc, "fwd_out[q_off + tid]");
    let lk = cuda_to_f32(act_enc, "k[kv_off + tid]");
    let lv = cuda_to_f32(act_enc, "v[kv_off + tid]");
    let sdq = cuda_from_f32(act_enc, "dq_acc");
    let causal_lit = if causal { "true" } else { "false" };
    let sw = sliding_window.unwrap_or(0);
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}(\n\
             {do_p}, {q_p}, {k_p}, {v_p}, {o_p}, {dq_p}, {dk_p}, {dv_p},\n\
             int batch, int seq_len, int num_q_heads, int num_kv_heads, int head_dim, int sliding_window\n\
         ) {{\n\
             constexpr bool kCausal = {causal_lit};\n\
             (void)sizeof(int[{head_dim}]); (void){sw};\n\
             int q_pos = static_cast<int>(blockIdx.x);\n\
             int qh = static_cast<int>(blockIdx.y);\n\
             int b = static_cast<int>(blockIdx.z);\n\
             if (b >= batch || q_pos >= seq_len || qh >= num_q_heads) return;\n\
             int tid = static_cast<int>(threadIdx.x);\n\
             bool active = tid < head_dim;\n\
             int kvh = qh / (num_q_heads / num_kv_heads);\n\
             size_t q_off = (static_cast<size_t>(b * seq_len + q_pos) * num_q_heads + qh) * head_dim;\n\
             float qv = active ? {lq} : 0.f, dov = active ? {ldo} : 0.f, ov = active ? {lo} : 0.f;\n\
             float scale = rsqrtf(static_cast<float>(head_dim));\n\
             __shared__ float s_red[256];\n\
             if (active) s_red[tid] = dov * ov;\n\
             __syncthreads();\n\
             float d_scalar = 0.f;\n\
             for (int i = 0; i < head_dim; ++i) d_scalar += s_red[i];\n\
             int k_end = kCausal ? (q_pos + 1) : seq_len;\n\
             int k_start = (sliding_window > 0 && k_end > sliding_window) ? (k_end - sliding_window) : 0;\n\
             float max_s = -1e30f;\n\
             for (int kp = k_start; kp < k_end; ++kp) {{\n\
                 size_t kv_off = (static_cast<size_t>(b * seq_len + kp) * num_kv_heads + kvh) * head_dim;\n\
                 if (active) s_red[tid] = qv * {lk};\n\
                 __syncthreads();\n\
                 float dot = 0.f; for (int i = 0; i < head_dim; ++i) dot += s_red[i];\n\
                 max_s = fmaxf(max_s, dot * scale);\n\
             }}\n\
             float sum_exp = 0.f;\n\
             for (int kp = k_start; kp < k_end; ++kp) {{\n\
                 size_t kv_off = (static_cast<size_t>(b * seq_len + kp) * num_kv_heads + kvh) * head_dim;\n\
                 if (active) s_red[tid] = qv * {lk};\n\
                 __syncthreads();\n\
                 float dot = 0.f; for (int i = 0; i < head_dim; ++i) dot += s_red[i];\n\
                 sum_exp += expf(dot * scale - max_s);\n\
             }}\n\
             float dq_acc = 0.f;\n\
             for (int kp = k_start; kp < k_end; ++kp) {{\n\
                 size_t kv_off = (static_cast<size_t>(b * seq_len + kp) * num_kv_heads + kvh) * head_dim;\n\
                 float kv_k = active ? {lk} : 0.f, kv_v = active ? {lv} : 0.f;\n\
                 if (active) s_red[tid] = qv * kv_k;\n\
                 __syncthreads();\n\
                 float dot = 0.f; for (int i = 0; i < head_dim; ++i) dot += s_red[i];\n\
                 float prob = expf(dot * scale - max_s) / sum_exp;\n\
                 if (active) s_red[tid] = dov * kv_v;\n\
                 __syncthreads();\n\
                 float dp = 0.f; for (int i = 0; i < head_dim; ++i) dp += s_red[i];\n\
                 float ds = prob * (dp - d_scalar) * scale;\n\
                 if (active) {{\n\
                     dq_acc += ds * kv_k;\n\
                     atomicAdd(&d_k[kv_off + tid], ds * qv);\n\
                     atomicAdd(&d_v[kv_off + tid], prob * dov);\n\
                 }}\n\
             }}\n\
             if (active) d_q[q_off + tid] = {sdq};\n\
         }}"
    );
    [1, num_q_heads as u32, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::AdamWStep fields and emits vectorized F32/F32, BF16/F32, BF16/BF16 CUDA paths."
)]
pub(super) fn emit_adamw_step(
    out: &mut String,
    sym: &str,
    num_elems: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    param_enc: QuantEncoding,
    state_enc: QuantEncoding,
    program: &KernelProgram,
    pdl_enabled: bool,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let p_ty = param_enc.cuda_storage_type();
    let s_ty = state_enc.cuda_storage_type();
    let p_p = ptr_param(p_ty, "param", ArgRole::State, false, pdl_enabled);
    let g_p = ptr_param(p_ty, "grad", ArgRole::ActivationIn, true, pdl_enabled);
    let m_p = ptr_param(s_ty, "exp_avg", ArgRole::State, false, pdl_enabled);
    let v_p = ptr_param(s_ty, "exp_avg_sq", ArgRole::State, false, pdl_enabled);
    let lp = cuda_to_f32(param_enc, "param[gid]");
    let lg = cuda_to_f32(param_enc, "grad[gid]");
    let lm = cuda_to_f32(state_enc, "exp_avg[gid]");
    let lv = cuda_to_f32(state_enc, "exp_avg_sq[gid]");
    let sp = cuda_from_f32(param_enc, "w");
    let sm = cuda_from_f32(state_enc, "m");
    let sv = cuda_from_f32(state_enc, "v");
    if param_enc == QuantEncoding::F32 && state_enc == QuantEncoding::F32 {
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
             void {sym}(\n\
                 {p_p}, {g_p}, {m_p}, {v_p},\n\
                 int num_elems, float lr, float beta1, float beta2, float eps, float weight_decay, float inv_bc1, float inv_bc2\n\
             ) {{\n\
                 (void)sizeof(int[{num_elems}]); (void){lr:?}f; (void){beta1:?}f; (void){beta2:?}f; (void){eps:?}f; (void){weight_decay:?}f;\n\
                 const int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);\n\
                 const int stride = static_cast<int>(gridDim.x * blockDim.x);\n\
                 const float decay = 1.0f - lr * weight_decay;\n\
                 const float one_m_b1 = 1.0f - beta1;\n\
                 const float one_m_b2 = 1.0f - beta2;\n\
                 const float step_size = -lr * inv_bc1;\n\
                 const float sqrt_inv_bc2 = sqrtf(inv_bc2);\n\
                 const int vec_n = num_elems >> 2;\n\
                 float4* p4 = reinterpret_cast<float4*>(param);\n\
                 const float4* g4 = reinterpret_cast<const float4*>(grad);\n\
                 float4* m4 = reinterpret_cast<float4*>(exp_avg);\n\
                 float4* v4 = reinterpret_cast<float4*>(exp_avg_sq);\n\
                 for (int idx = gid; idx < vec_n; idx += stride) {{\n\
                     float4 w = p4[idx], g = g4[idx], m = m4[idx], v = v4[idx];\n\
                     m.x = fmaf(beta1, m.x, one_m_b1 * g.x); v.x = fmaf(beta2, v.x, one_m_b2 * g.x * g.x);\n\
                     m.y = fmaf(beta1, m.y, one_m_b1 * g.y); v.y = fmaf(beta2, v.y, one_m_b2 * g.y * g.y);\n\
                     m.z = fmaf(beta1, m.z, one_m_b1 * g.z); v.z = fmaf(beta2, v.z, one_m_b2 * g.z * g.z);\n\
                     m.w = fmaf(beta1, m.w, one_m_b1 * g.w); v.w = fmaf(beta2, v.w, one_m_b2 * g.w * g.w);\n\
                     w.x = fmaf(w.x, decay, step_size * m.x * __frcp_rn(fmaf(sqrtf(v.x), sqrt_inv_bc2, eps)));\n\
                     w.y = fmaf(w.y, decay, step_size * m.y * __frcp_rn(fmaf(sqrtf(v.y), sqrt_inv_bc2, eps)));\n\
                     w.z = fmaf(w.z, decay, step_size * m.z * __frcp_rn(fmaf(sqrtf(v.z), sqrt_inv_bc2, eps)));\n\
                     w.w = fmaf(w.w, decay, step_size * m.w * __frcp_rn(fmaf(sqrtf(v.w), sqrt_inv_bc2, eps)));\n\
                     p4[idx] = w; m4[idx] = m; v4[idx] = v;\n\
                 }}\n\
                 for (int i = (vec_n << 2) + gid; i < num_elems; i += stride) {{\n\
                     float w = param[i], g = grad[i];\n\
                     float m = fmaf(beta1, exp_avg[i], one_m_b1 * g);\n\
                     float v = fmaf(beta2, exp_avg_sq[i], one_m_b2 * g * g);\n\
                     w = fmaf(w, decay, step_size * m * __frcp_rn(fmaf(sqrtf(v), sqrt_inv_bc2, eps)));\n\
                     param[i] = w; exp_avg[i] = m; exp_avg_sq[i] = v;\n\
                 }}\n\
             }}"
        );
        return [(num_elems as u32).div_ceil(threads * 4).max(1), 1, 1];
    }
    if param_enc == QuantEncoding::Bf16 && state_enc == QuantEncoding::F32 {
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
             void {sym}(\n\
                 {p_p}, {g_p}, {m_p}, {v_p},\n\
                 int num_elems, float lr, float beta1, float beta2, float eps, float weight_decay, float inv_bc1, float inv_bc2\n\
             ) {{\n\
                 (void)sizeof(int[{num_elems}]); (void){lr:?}f; (void){beta1:?}f; (void){beta2:?}f; (void){eps:?}f; (void){weight_decay:?}f;\n\
                 const int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);\n\
                 const int stride = static_cast<int>(gridDim.x * blockDim.x);\n\
                 const float decay = 1.0f - lr * weight_decay;\n\
                 const float one_m_b1 = 1.0f - beta1;\n\
                 const float one_m_b2 = 1.0f - beta2;\n\
                 const float step_size = -lr * inv_bc1;\n\
                 const float sqrt_inv_bc2 = sqrtf(inv_bc2);\n\
                 const int vec_n = num_elems >> 3;\n\
                 uint4* p_v = reinterpret_cast<uint4*>(param);\n\
                 const uint4* g_v = reinterpret_cast<const uint4*>(grad);\n\
                 float4* m_v = reinterpret_cast<float4*>(exp_avg);\n\
                 float4* v_v = reinterpret_cast<float4*>(exp_avg_sq);\n\
                 auto upd2 = [&](uint32_t pp, uint32_t gp, float& m0, float& m1, float& v0, float& v1) -> uint32_t {{\n\
                     const float g0 = siphon_dsl::bf16_lo(gp), g1 = siphon_dsl::bf16_hi(gp);\n\
                     m0 = fmaf(beta1, m0, one_m_b1 * g0); v0 = fmaf(beta2, v0, one_m_b2 * g0 * g0);\n\
                     m1 = fmaf(beta1, m1, one_m_b1 * g1); v1 = fmaf(beta2, v1, one_m_b2 * g1 * g1);\n\
                     const float w0 = fmaf(siphon_dsl::bf16_lo(pp), decay, step_size * m0 * __frcp_rn(fmaf(sqrtf(v0), sqrt_inv_bc2, eps)));\n\
                     const float w1 = fmaf(siphon_dsl::bf16_hi(pp), decay, step_size * m1 * __frcp_rn(fmaf(sqrtf(v1), sqrt_inv_bc2, eps)));\n\
                     const __nv_bfloat162 r = __floats2bfloat162_rn(w0, w1);\n\
                     return *reinterpret_cast<const uint32_t*>(&r);\n\
                 }};\n\
                 for (int idx = gid; idx < vec_n; idx += stride) {{\n\
                     uint4 pv = p_v[idx];\n\
                     const uint4 gv = g_v[idx];\n\
                     float4 m0 = m_v[idx * 2],     m1 = m_v[idx * 2 + 1];\n\
                     float4 v0 = v_v[idx * 2],     v1 = v_v[idx * 2 + 1];\n\
                     pv.x = upd2(pv.x, gv.x, m0.x, m0.y, v0.x, v0.y);\n\
                     pv.y = upd2(pv.y, gv.y, m0.z, m0.w, v0.z, v0.w);\n\
                     pv.z = upd2(pv.z, gv.z, m1.x, m1.y, v1.x, v1.y);\n\
                     pv.w = upd2(pv.w, gv.w, m1.z, m1.w, v1.z, v1.w);\n\
                     p_v[idx] = pv;\n\
                     m_v[idx * 2] = m0; m_v[idx * 2 + 1] = m1;\n\
                     v_v[idx * 2] = v0; v_v[idx * 2 + 1] = v1;\n\
                 }}\n\
                 for (int i = (vec_n << 3) + gid; i < num_elems; i += stride) {{\n\
                     float w = __bfloat162float(param[i]), g = __bfloat162float(grad[i]);\n\
                     float m = fmaf(beta1, exp_avg[i], one_m_b1 * g);\n\
                     float v = fmaf(beta2, exp_avg_sq[i], one_m_b2 * g * g);\n\
                     w = fmaf(w, decay, step_size * m * __frcp_rn(fmaf(sqrtf(v), sqrt_inv_bc2, eps)));\n\
                     param[i] = __float2bfloat16_rn(w); exp_avg[i] = m; exp_avg_sq[i] = v;\n\
                 }}\n\
             }}"
        );
        return [(num_elems as u32).div_ceil(threads * 8).max(1), 1, 1];
    }
    if param_enc == QuantEncoding::Bf16 && state_enc == QuantEncoding::Bf16 {
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
             void {sym}(\n\
                 {p_p}, {g_p}, {m_p}, {v_p},\n\
                 int num_elems, float lr, float beta1, float beta2, float eps, float weight_decay, float inv_bc1, float inv_bc2\n\
             ) {{\n\
                 (void)sizeof(int[{num_elems}]); (void){lr:?}f; (void){beta1:?}f; (void){beta2:?}f; (void){eps:?}f; (void){weight_decay:?}f;\n\
                 const int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);\n\
                 const int stride = static_cast<int>(gridDim.x * blockDim.x);\n\
                 const float decay = 1.0f - lr * weight_decay;\n\
                 const float one_m_b1 = 1.0f - beta1;\n\
                 const float one_m_b2 = 1.0f - beta2;\n\
                 const float step_size = -lr * inv_bc1;\n\
                 const float sqrt_inv_bc2 = sqrtf(inv_bc2);\n\
                 const int vec_n = num_elems >> 3;\n\
                 uint4* p_v = reinterpret_cast<uint4*>(param);\n\
                 const uint4* g_v = reinterpret_cast<const uint4*>(grad);\n\
                 uint4* m_v = reinterpret_cast<uint4*>(exp_avg);\n\
                 uint4* v_v = reinterpret_cast<uint4*>(exp_avg_sq);\n\
                 auto upd2 = [&](uint32_t& pp, uint32_t gp, uint32_t& mp, uint32_t& vp) {{\n\
                     const float g0 = siphon_dsl::bf16_lo(gp), g1 = siphon_dsl::bf16_hi(gp);\n\
                     const float m0 = fmaf(beta1, siphon_dsl::bf16_lo(mp), one_m_b1 * g0);\n\
                     const float m1 = fmaf(beta1, siphon_dsl::bf16_hi(mp), one_m_b1 * g1);\n\
                     const float v0 = fmaf(beta2, siphon_dsl::bf16_lo(vp), one_m_b2 * g0 * g0);\n\
                     const float v1 = fmaf(beta2, siphon_dsl::bf16_hi(vp), one_m_b2 * g1 * g1);\n\
                     const float w0 = fmaf(siphon_dsl::bf16_lo(pp), decay, step_size * m0 * __frcp_rn(fmaf(sqrtf(v0), sqrt_inv_bc2, eps)));\n\
                     const float w1 = fmaf(siphon_dsl::bf16_hi(pp), decay, step_size * m1 * __frcp_rn(fmaf(sqrtf(v1), sqrt_inv_bc2, eps)));\n\
                     const __nv_bfloat162 rp = __floats2bfloat162_rn(w0, w1);\n\
                     const __nv_bfloat162 rm = __floats2bfloat162_rn(m0, m1);\n\
                     const __nv_bfloat162 rv = __floats2bfloat162_rn(v0, v1);\n\
                     pp = *reinterpret_cast<const uint32_t*>(&rp);\n\
                     mp = *reinterpret_cast<const uint32_t*>(&rm);\n\
                     vp = *reinterpret_cast<const uint32_t*>(&rv);\n\
                 }};\n\
                 for (int idx = gid; idx < vec_n; idx += stride) {{\n\
                     uint4 pv = p_v[idx], mv = m_v[idx], vv = v_v[idx];\n\
                     const uint4 gv = g_v[idx];\n\
                     upd2(pv.x, gv.x, mv.x, vv.x); upd2(pv.y, gv.y, mv.y, vv.y);\n\
                     upd2(pv.z, gv.z, mv.z, vv.z); upd2(pv.w, gv.w, mv.w, vv.w);\n\
                     p_v[idx] = pv; m_v[idx] = mv; v_v[idx] = vv;\n\
                 }}\n\
                 for (int i = (vec_n << 3) + gid; i < num_elems; i += stride) {{\n\
                     float w = __bfloat162float(param[i]), g = __bfloat162float(grad[i]);\n\
                     float m = fmaf(beta1, __bfloat162float(exp_avg[i]), one_m_b1 * g);\n\
                     float v = fmaf(beta2, __bfloat162float(exp_avg_sq[i]), one_m_b2 * g * g);\n\
                     w = fmaf(w, decay, step_size * m * __frcp_rn(fmaf(sqrtf(v), sqrt_inv_bc2, eps)));\n\
                     param[i] = __float2bfloat16_rn(w);\n\
                     exp_avg[i] = __float2bfloat16_rn(m);\n\
                     exp_avg_sq[i] = __float2bfloat16_rn(v);\n\
                 }}\n\
             }}"
        );
        return [(num_elems as u32).div_ceil(threads * 8).max(1), 1, 1];
    }
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}(\n\
             {p_p}, {g_p}, {m_p}, {v_p},\n\
             int num_elems, float lr, float beta1, float beta2, float eps, float weight_decay, float inv_bc1, float inv_bc2\n\
         ) {{\n\
             (void)sizeof(int[{num_elems}]); (void){lr:?}f; (void){beta1:?}f; (void){beta2:?}f; (void){eps:?}f; (void){weight_decay:?}f;\n\
             int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);\n\
             if (gid >= num_elems) return;\n\
             float w = {lp}, g = {lg};\n\
             float m = beta1 * {lm} + (1.f - beta1) * g;\n\
             float v = beta2 * {lv} + (1.f - beta2) * g * g;\n\
             float m_hat = m * inv_bc1;\n\
             float v_hat = v * inv_bc2;\n\
             w = w * (1.f - lr * weight_decay) - lr * m_hat / (sqrtf(v_hat) + eps);\n\
             param[gid] = {sp};\n\
             exp_avg[gid] = {sm};\n\
             exp_avg_sq[gid] = {sv};\n\
         }}"
    );
    [(num_elems as u32).div_ceil(threads).max(1), 1, 1]
}

#[expect(
    clippy::similar_names,
    reason = "dy_p/dw_p follow standard gradient pointer naming"
)]
pub(super) fn emit_embed_bwd(
    out: &mut String,
    sym: &str,
    vocab_size: usize,
    hidden: usize,
    act_enc: QuantEncoding,
    program: &KernelProgram,
    pdl_enabled: bool,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let ty = act_enc.cuda_storage_type();
    let dy_p = ptr_param(ty, "d_out", ArgRole::ActivationIn, true, pdl_enabled);
    let tok_p = ptr_param(
        "uint32_t",
        "token_ids",
        ArgRole::Metadata,
        true,
        pdl_enabled,
    );
    let dw_p = ptr_param("float", "d_weight", ArgRole::Output, false, pdl_enabled);
    let load = cuda_to_f32(act_enc, "d_out[static_cast<size_t>(row) * hidden + d]");
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}(\n\
             {dy_p}, {tok_p}, {dw_p}, int num_tokens, int hidden, int vocab_size\n\
         ) {{\n\
             (void)sizeof(int[{vocab_size}]); (void)sizeof(int[{hidden}]);\n\
             const int row = static_cast<int>(blockIdx.x);\n\
             if (row >= num_tokens) return;\n\
             const uint32_t tok = token_ids[row];\n\
             if (static_cast<int>(tok) >= vocab_size) return;\n\
             for (int d = static_cast<int>(threadIdx.x); d < hidden; d += static_cast<int>(blockDim.x)) {{\n\
                 siphon_dsl::red_global_add_f32(&d_weight[static_cast<size_t>(tok) * hidden + d], {load});\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

pub(super) fn emit_grad_clip_norm(
    out: &mut String,
    sym: &str,
    num_elems: usize,
    max_norm: f32,
    act_enc: QuantEncoding,
    program: &KernelProgram,
    pdl_enabled: bool,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let warps = (threads / 32).max(1);
    let ty = act_enc.cuda_storage_type();
    let g_in = ptr_param(ty, "grad", ArgRole::ActivationIn, true, pdl_enabled);
    let g_out = ptr_param(ty, "out_grad", ArgRole::Output, false, pdl_enabled);
    let load = cuda_to_f32(act_enc, "grad[i]");
    let store = cuda_from_f32(act_enc, "val");
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}_norm_sq({g_in}, float* norm_sq_acc, int num_elems) {{\n\
             (void)sizeof(int[{num_elems}]);\n\
             float acc = 0.0f;\n\
             const int stride = static_cast<int>(gridDim.x * blockDim.x);\n\
             for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < num_elems; i += stride) {{\n\
                 float v = {load};\n\
                 acc = fmaf(v, v, acc);\n\
             }}\n\
             for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);\n\
             __shared__ float smem[{warps}];\n\
             const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;\n\
             if (lane == 0) smem[wid] = acc;\n\
             __syncthreads();\n\
             if (wid == 0) {{\n\
                 float s = (lane < {warps}) ? smem[lane] : 0.0f;\n\
                 for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);\n\
                 if (lane == 0) siphon_dsl::red_global_add_f32(norm_sq_acc, s);\n\
             }}\n\
         }}\n\
         \n\
         extern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}({g_in}, {g_out}, const float* norm_sq_acc, int num_elems, float max_norm) {{\n\
             (void){max_norm:?}f;\n\
             const float norm = sqrtf(fmaxf(*norm_sq_acc, 0.0f));\n\
             const float scale = (norm > max_norm && norm > 1e-6f) ? (max_norm / (norm + 1e-6f)) : 1.0f;\n\
             const int stride = static_cast<int>(gridDim.x * blockDim.x);\n\
             for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < num_elems; i += stride) {{\n\
                 float val = {load} * scale;\n\
                 out_grad[i] = {store};\n\
             }}\n\
         }}"
    );
    [(num_elems as u32).div_ceil(threads).clamp(1, 256), 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "Passes unpacked KernelBody::LayerNormBwd fields and standard dy/dx/dw/db naming."
)]
pub(super) fn emit_layer_norm_bwd(
    out: &mut String,
    sym: &str,
    hidden: usize,
    eps: f32,
    has_bias: bool,
    act_enc: QuantEncoding,
    program: &KernelProgram,
    pdl_enabled: bool,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let warps = (threads / 32).max(1);
    let ty = act_enc.cuda_storage_type();
    let dy_p = ptr_param(ty, "d_y", ArgRole::ActivationIn, true, pdl_enabled);
    let x_p = ptr_param(ty, "x", ArgRole::ActivationIn, true, pdl_enabled);
    let w_p = ptr_param(ty, "weight", ArgRole::ReadOnlyWeight, true, pdl_enabled);
    let dx_p = ptr_param(ty, "d_x", ArgRole::Output, false, pdl_enabled);
    let dw_p = ptr_param("float", "d_w", ArgRole::Output, false, pdl_enabled);
    let db_p = if has_bias {
        format!(
            ", {}",
            ptr_param("float", "d_b", ArgRole::Output, false, pdl_enabled)
        )
    } else {
        String::new()
    };
    let db_accum = if has_bias {
        "siphon_dsl::red_global_add_f32(&d_b[d], dy_v);\n"
    } else {
        ""
    };
    let lx = cuda_to_f32(act_enc, "row_x[d]");
    let ldy = cuda_to_f32(act_enc, "row_dy[d]");
    let lw = cuda_to_f32(act_enc, "weight[d]");
    let sdx = cuda_from_f32(act_enc, "dx_v");
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}({dy_p}, {x_p}, {w_p}, {dx_p}, {dw_p}{db_p}, int num_rows, int hidden, float eps) {{\n\
             (void)sizeof(int[{hidden}]); (void){eps:?}f;\n\
             const int row = static_cast<int>(blockIdx.x);\n\
             if (row >= num_rows) return;\n\
             const {ty}* row_x = x + static_cast<size_t>(row) * hidden;\n\
             const {ty}* row_dy = d_y + static_cast<size_t>(row) * hidden;\n\
             {ty}* row_dx = d_x + static_cast<size_t>(row) * hidden;\n\
             float sum = 0.0f, sq = 0.0f;\n\
             for (int d = static_cast<int>(threadIdx.x); d < hidden; d += static_cast<int>(blockDim.x)) {{\n\
                 float v = {lx}; sum += v; sq = fmaf(v, v, sq);\n\
             }}\n\
             for (int off = 16; off > 0; off >>= 1) {{\n\
                 sum += __shfl_xor_sync(0xffffffffu, sum, off);\n\
                 sq  += __shfl_xor_sync(0xffffffffu, sq, off);\n\
             }}\n\
             __shared__ float sm_a[{warps}], sm_b[{warps}];\n\
             const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;\n\
             if (lane == 0) {{ sm_a[wid] = sum; sm_b[wid] = sq; }}\n\
             __syncthreads();\n\
             if (wid == 0) {{\n\
                 float s = (lane < {warps}) ? sm_a[lane] : 0.0f;\n\
                 float q = (lane < {warps}) ? sm_b[lane] : 0.0f;\n\
                 for (int off = 16; off > 0; off >>= 1) {{\n\
                     s += __shfl_xor_sync(0xffffffffu, s, off);\n\
                     q += __shfl_xor_sync(0xffffffffu, q, off);\n\
                 }}\n\
                 if (lane == 0) {{ sm_a[0] = s; sm_b[0] = q; }}\n\
             }}\n\
             __syncthreads();\n\
             const float inv_h = 1.0f / static_cast<float>(hidden);\n\
             const float mean = sm_a[0] * inv_h;\n\
             const float inv = rsqrtf(fmaxf(sm_b[0] * inv_h - mean * mean, 0.0f) + eps);\n\
             float s1 = 0.0f, s2 = 0.0f;\n\
             for (int d = static_cast<int>(threadIdx.x); d < hidden; d += static_cast<int>(blockDim.x)) {{\n\
                 float xh = ({lx} - mean) * inv;\n\
                 float dy_v = {ldy};\n\
                 float dyw = dy_v * {lw};\n\
                 s1 += dyw; s2 = fmaf(dyw, xh, s2);\n\
                 siphon_dsl::red_global_add_f32(&d_w[d], dy_v * xh);\n\
                 {db_accum}\
             }}\n\
             for (int off = 16; off > 0; off >>= 1) {{\n\
                 s1 += __shfl_xor_sync(0xffffffffu, s1, off);\n\
                 s2 += __shfl_xor_sync(0xffffffffu, s2, off);\n\
             }}\n\
             if (lane == 0) {{ sm_a[wid] = s1; sm_b[wid] = s2; }}\n\
             __syncthreads();\n\
             if (wid == 0) {{\n\
                 float a = (lane < {warps}) ? sm_a[lane] : 0.0f;\n\
                 float b = (lane < {warps}) ? sm_b[lane] : 0.0f;\n\
                 for (int off = 16; off > 0; off >>= 1) {{\n\
                     a += __shfl_xor_sync(0xffffffffu, a, off);\n\
                     b += __shfl_xor_sync(0xffffffffu, b, off);\n\
                 }}\n\
                 if (lane == 0) {{ sm_a[0] = a * inv_h; sm_b[0] = b * inv_h; }}\n\
             }}\n\
             __syncthreads();\n\
             const float m1 = sm_a[0], m2 = sm_b[0];\n\
             for (int d = static_cast<int>(threadIdx.x); d < hidden; d += static_cast<int>(blockDim.x)) {{\n\
                 float xh = ({lx} - mean) * inv;\n\
                 float dx_v = inv * ({ldy} * {lw} - m1 - xh * m2);\n\
                 row_dx[d] = {sdx};\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Varlen packed FlashAttention-2 backward kernel emitter (Tensor Core KV-outer + scalar fallback)."
)]
pub(super) fn emit_attention_bwd_varlen(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    causal: bool,
    sliding_window: Option<usize>,
    act_enc: QuantEncoding,
    use_lse: bool,
    out_enc: Option<QuantEncoding>,
    program: &KernelProgram,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    if use_lse && act_enc == QuantEncoding::Bf16 && (head_dim == 64 || head_dim == 128) {
        let br: usize = 64;
        let bc: usize = 64;
        let chunks_d = head_dim / 8;
        let d_tiles = head_dim / 8;
        let k_tile_bytes = bc * head_dim * 2;
        let q_tile_bytes = br * head_dim * 2;
        let ds_tile_bytes = bc * br * 2;
        let use_dyn_smem = head_dim == 128;
        let causal_lit = if causal { "true" } else { "false" };
        let sw = sliding_window.unwrap_or(0);
        let kv_out_enc = out_enc.or(req.quantize_out).unwrap_or(QuantEncoding::F32);
        let kv_out_ty = kv_out_enc.cuda_storage_type();
        let do_p = ptr_param(
            "__nv_bfloat16",
            "d_out",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        );
        let q_p = ptr_param(
            "__nv_bfloat16",
            "q",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        );
        let k_p = ptr_param(
            "__nv_bfloat16",
            "k",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        );
        let v_p = ptr_param(
            "__nv_bfloat16",
            "v",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        );
        let cu_p = ptr_param(
            "uint32_t",
            "cu_seqlens",
            ArgRole::Metadata,
            true,
            pdl_enabled,
        );
        let lse_p = ptr_param("float", "lse", ArgRole::ActivationIn, true, pdl_enabled);
        let delta_p = ptr_param("float", "d_delta", ArgRole::ActivationIn, true, pdl_enabled);
        let dqa_p = ptr_param("float", "d_q_accum", ArgRole::Output, false, pdl_enabled);
        let dk_p = ptr_param(kv_out_ty, "d_k", ArgRole::Output, false, pdl_enabled);
        let dv_p = ptr_param(kv_out_ty, "d_v", ArgRole::Output, false, pdl_enabled);
        let dk_store = match kv_out_enc {
            QuantEncoding::Bf16 => {
                "*reinterpret_cast<__nv_bfloat162*>(&d_k[kv_off + d0]) = __floats2bfloat162_rn(\n\
                 (dk_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0])     * scale,\n\
                 (dk_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]) * scale);"
            }
            QuantEncoding::F16 => {
                "*reinterpret_cast<__half2*>(&d_k[kv_off + d0]) = __floats2half2_rn(\n\
                 (dk_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0])     * scale,\n\
                 (dk_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]) * scale);"
            }
            _ => {
                "*reinterpret_cast<float2*>(&d_k[kv_off + d0]) = make_float2(\n\
                 (dk_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0])     * scale,\n\
                 (dk_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]) * scale);"
            }
        };
        let dv_store = match kv_out_enc {
            QuantEncoding::Bf16 => {
                "*reinterpret_cast<__nv_bfloat162*>(&d_v[kv_off + d0]) = __floats2bfloat162_rn(\n\
                 dv_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0],\n\
                 dv_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]);"
            }
            QuantEncoding::F16 => {
                "*reinterpret_cast<__half2*>(&d_v[kv_off + d0]) = __floats2half2_rn(\n\
                 dv_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0],\n\
                 dv_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]);"
            }
            _ => {
                "*reinterpret_cast<float2*>(&d_v[kv_off + d0]) = make_float2(\n\
                 dv_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0],\n\
                 dv_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]);"
            }
        };
        let smem_decl = if use_dyn_smem {
            format!(
                "extern __shared__ __align__(128) uint8_t dyn_smem[];\n\
                 uint16_t* kv_smem  = reinterpret_cast<uint16_t*>(dyn_smem);\n\
                 uint16_t* qdo_smem = reinterpret_cast<uint16_t*>(dyn_smem + {});\n\
                 uint16_t* ds_smem  = reinterpret_cast<uint16_t*>(dyn_smem + {});",
                2 * k_tile_bytes,
                2 * k_tile_bytes + 2 * q_tile_bytes
            )
        } else {
            "__shared__ alignas(128) uint16_t kv_smem[2 * kBc * kHeadDim];\n\
             __shared__ alignas(128) uint16_t qdo_smem[2 * kBr * kHeadDim];\n\
             __shared__ alignas(128) uint16_t ds_smem[kBc * kBr];"
                .to_owned()
        };
        let dyn_note = if use_dyn_smem {
            format!(
                "dynamic smem = {} B",
                2 * k_tile_bytes + 2 * q_tile_bytes + ds_tile_bytes
            )
        } else {
            "static smem = 41472 B (dyn=0)".to_owned()
        };

        // 1. Companion varlen prep kernel: D_i = dot(dO_i, O_i) + zero [total_tokens, Hq, D] d_q_accum.
        let _ = writeln!(
            out,
            "\n// Varlen FlashAttention-2 Backward Prep: computes d_delta[tok, qh] = dot(dO, O) and zeroes d_q_accum[tok, qh, :].\n\
             // Dispatch grid: [ceil(max_seqlen / 8), num_q_heads, batch], block: [256, 1, 1].\n\
             extern \"C\" __global__ __launch_bounds__(256, 2)\n\
             void {sym}_prep(\n\
                 const __nv_bfloat16* __restrict__ d_out,\n\
                 const __nv_bfloat16* __restrict__ fwd_out,\n\
                 const uint32_t* __restrict__ cu_seqlens,\n\
                 float* __restrict__ d_delta,\n\
                 float* __restrict__ d_q_accum,\n\
                 int batch, int max_seqlen, int num_q_heads, int head_dim\n\
             ) {{\n\
                 constexpr int kHeadDim = {head_dim};\n\
                 (void)head_dim;\n\
                 const int tid = static_cast<int>(threadIdx.x);\n\
                 const int warp = tid >> 5;\n\
                 const int lane = tid & 31;\n\
                 const int qp = static_cast<int>(blockIdx.x) * 8 + warp;\n\
                 const int qh = static_cast<int>(blockIdx.y);\n\
                 const int b = static_cast<int>(blockIdx.z);\n\
                 if (b >= batch || qh >= num_q_heads || qp >= max_seqlen) return;\n\
                 const int s0 = static_cast<int>(cu_seqlens[b]);\n\
                 const int s1 = static_cast<int>(cu_seqlens[b + 1]);\n\
                 const int slen = s1 - s0;\n\
                 if (qp >= slen) return;\n\
                 const size_t tok = static_cast<size_t>(s0 + qp);\n\
                 const size_t row_off = (tok * num_q_heads + qh) * kHeadDim;\n\
                 const __nv_bfloat162* do2 = reinterpret_cast<const __nv_bfloat162*>(d_out + row_off);\n\
                 const __nv_bfloat162* o2  = reinterpret_cast<const __nv_bfloat162*>(fwd_out + row_off);\n\
                 float2* dqa2 = reinterpret_cast<float2*>(d_q_accum + row_off);\n\
                 float acc = 0.0f;\n\
                 #pragma unroll\n\
                 for (int i = lane; i < kHeadDim / 2; i += 32) {{\n\
                     const float2 df = __bfloat1622float2(do2[i]);\n\
                     const float2 of = __bfloat1622float2(o2[i]);\n\
                     acc = fmaf(df.x, of.x, fmaf(df.y, of.y, acc));\n\
                     dqa2[i] = make_float2(0.0f, 0.0f);\n\
                 }}\n\
                 #pragma unroll\n\
                 for (int off = 16; off > 0; off >>= 1) {{\n\
                     acc += __shfl_xor_sync(0xffffffffu, acc, off);\n\
                 }}\n\
                 if (lane == 0) {{\n\
                     d_delta[tok * num_q_heads + qh] = acc;\n\
                 }}\n\
             }}"
        );

        // 2. Main Varlen KV-Outer 8-warp FlashAttention-2 Tensor Core Backward kernel.
        let _ = writeln!(
            out,
            "\n// Varlen FlashAttention-2 KV-Outer Tensor Core Backward (Br={br}, Bc={bc}, 8 warps = 256 threads, {dyn_note}).\n\
             // Zero Pass-1 recompute, zero dK/dV atomics, 8x-coalesced ds_smem RED.E.ADD, direct {kv_out_ty} dK/dV stores.\n\
             // Dispatch grid: [num_kv_heads, ceil(max_seqlen / {bc}), batch], block: [256, 1, 1].\n\
             extern \"C\" __global__ __launch_bounds__(256, 1)\n\
             void {sym}(\n\
                 {do_p}, {q_p}, {k_p}, {v_p}, {cu_p}, {lse_p}, {delta_p}, {dqa_p}, {dk_p}, {dv_p},\n\
                 int batch, int max_seqlen, int num_q_heads, int num_kv_heads, int head_dim, int sliding_window\n\
             ) {{\n\
                 constexpr bool kCausal = {causal_lit};\n\
                 constexpr int kHeadDim = {head_dim};\n\
                 constexpr int kBr = {br};\n\
                 constexpr int kBc = {bc};\n\
                 constexpr int kChunksD = {chunks_d};\n\
                 constexpr int kDTiles = {d_tiles};\n\
                 constexpr uint32_t kKvTileBytes = {k_tile_bytes}u;\n\
                 constexpr uint32_t kQTileBytes = {q_tile_bytes}u;\n\
                 constexpr float kLog2E = 1.4426950408889634f;\n\
                 (void)head_dim; (void){sw}; (void)sizeof(int[{num_q_heads}]); (void)sizeof(int[{num_kv_heads}]);\n\
                 const bool l2_outer = (static_cast<size_t>(num_kv_heads) * static_cast<size_t>(max_seqlen) >= 32768u)\n\
                     || (static_cast<size_t>(batch) * static_cast<size_t>(num_kv_heads) * static_cast<size_t>(max_seqlen) >= 65536u);\n\
                 int kvh, kv_blk;\n\
                 if (l2_outer) {{\n\
                     const int linear_cta = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);\n\
                     kv_blk = linear_cta % static_cast<int>(gridDim.y);\n\
                     kvh = linear_cta / static_cast<int>(gridDim.y);\n\
                 }} else {{\n\
                     kvh = static_cast<int>(blockIdx.x);\n\
                     kv_blk = static_cast<int>(blockIdx.y);\n\
                 }}\n\
                 const int b = static_cast<int>(blockIdx.z);\n\
                 if (b >= batch || kvh >= num_kv_heads) return;\n\
                 const int s0 = static_cast<int>(cu_seqlens[b]);\n\
                 const int s1 = static_cast<int>(cu_seqlens[b + 1]);\n\
                 const int seq_len = s1 - s0;\n\
                 const int kv0 = kv_blk * kBc;\n\
                 if (seq_len <= 0 || kv0 >= seq_len) return;\n\
                 const int gqa_ratio = num_q_heads / num_kv_heads;\n\
                 const int tid = static_cast<int>(threadIdx.x);\n\
                 const int warp = tid >> 5;\n\
                 const int lane = tid & 31;\n\
                 const int kv_warp = warp >> 1;\n\
                 const int q_half = warp & 1;\n\
                 const int kv_m0 = kv_warp * 16;\n\
                 const int q_w0 = q_half * 32;\n\
                 const int row_in_warp0 = lane >> 2;\n\
                 const int col_in_tile0 = (lane & 3) * 2;\n\
                 const float scale = rsqrtf(static_cast<float>(kHeadDim));\n\
                 const float scale_log2 = scale * kLog2E;\n\
                 {smem_decl}\n\
                 __shared__ float lse_smem[kBr];\n\
                 __shared__ float d_smem[kBr];\n\
                 uint16_t* k_smem = kv_smem;\n\
                 uint16_t* v_smem = kv_smem + kBc * kHeadDim;\n\
                 uint16_t* q_smem = qdo_smem;\n\
                 uint16_t* do_smem = qdo_smem + kBr * kHeadDim;\n\
                 const uint32_t k_base = siphon_dsl::smem_addr(k_smem);\n\
                 const uint32_t v_base = k_base + kKvTileBytes;\n\
                 const uint32_t q_base = siphon_dsl::smem_addr(q_smem);\n\
                 const uint32_t do_base = q_base + kQTileBytes;\n\
                 const uint32_t ds_base = siphon_dsl::smem_addr(ds_smem);\n\
                 auto pack_bf16x2 = [](float a, float b_) -> uint32_t {{\n\
                     const __nv_bfloat162 p = __floats2bfloat162_rn(a, b_);\n\
                     return *reinterpret_cast<const uint32_t*>(&p);\n\
                 }};\n\
                 {{\n\
                     constexpr int kKvVecs = (kBc * kHeadDim) / 8;\n\
                     #pragma unroll\n\
                     for (int v_idx = tid; v_idx < kKvVecs; v_idx += 256) {{\n\
                         const int r = v_idx / kChunksD;\n\
                         const int d8 = v_idx % kChunksD;\n\
                         const int sd8 = d8 ^ (r & 7);\n\
                         const int kp = kv0 + r;\n\
                         const uint32_t sm_off = static_cast<uint32_t>((r * kChunksD + sd8) * 16);\n\
                         if (kp < seq_len) {{\n\
                             const size_t off = (static_cast<size_t>(s0 + kp) * num_kv_heads + kvh) * kHeadDim + d8 * 8;\n\
                             siphon_dsl::cp_async16_cg_smem(k_base + sm_off, reinterpret_cast<const uint16_t*>(k) + off);\n\
                             siphon_dsl::cp_async16_cg_smem(v_base + sm_off, reinterpret_cast<const uint16_t*>(v) + off);\n\
                         }} else {{\n\
                             *reinterpret_cast<uint4*>(&k_smem[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                             *reinterpret_cast<uint4*>(&v_smem[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_commit();\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                 }}\n\
                 const int q_block_start = kCausal ? ((kv0 / kBr) * kBr) : 0;\n\
                 const int q_block_end = (sliding_window > 0 && (kv0 + kBc + sliding_window - 1) < seq_len)\n\
                     ? (kv0 + kBc + sliding_window - 1) : seq_len;\n\
                 const int num_q_tiles = (q_block_end > q_block_start) ? ((q_block_end - q_block_start + kBr - 1) / kBr) : 0;\n\
                 const int q_phase = (num_q_tiles > 4) ? (kv_blk & 3) : 0;\n\
                 const int total_iters = gqa_ratio * num_q_tiles;\n\
                 auto iter_coords = [&](int iter, int& qh_out, int& q0_out) {{\n\
                     qh_out = kvh * gqa_ratio + (iter / num_q_tiles);\n\
                     int qt = q_phase + (iter % num_q_tiles);\n\
                     if (qt >= num_q_tiles) qt -= num_q_tiles;\n\
                     q0_out = q_block_start + qt * kBr;\n\
                 }};\n\
                 auto issue_q_do = [&](int qh_cur, int q0_cur) {{\n\
                     constexpr int kQVecs = (kBr * kHeadDim) / 8;\n\
                     const bool full_q = (q0_cur + kBr <= seq_len);\n\
                     if (full_q) {{\n\
                         #pragma unroll\n\
                         for (int v_idx = tid; v_idx < kQVecs; v_idx += 256) {{\n\
                             const int r = v_idx / kChunksD;\n\
                             const int d8 = v_idx % kChunksD;\n\
                             const int sd8 = d8 ^ (r & 7);\n\
                             const uint32_t sm_off = static_cast<uint32_t>((r * kChunksD + sd8) * 16);\n\
                             const size_t off = (static_cast<size_t>(s0 + q0_cur + r) * num_q_heads + qh_cur) * kHeadDim + d8 * 8;\n\
                             siphon_dsl::cp_async16_cg_smem(q_base + sm_off, reinterpret_cast<const uint16_t*>(q) + off);\n\
                             siphon_dsl::cp_async16_cg_smem(do_base + sm_off, reinterpret_cast<const uint16_t*>(d_out) + off);\n\
                         }}\n\
                     }} else {{\n\
                         #pragma unroll\n\
                         for (int v_idx = tid; v_idx < kQVecs; v_idx += 256) {{\n\
                             const int r = v_idx / kChunksD;\n\
                             const int d8 = v_idx % kChunksD;\n\
                             const int sd8 = d8 ^ (r & 7);\n\
                             const int qp = q0_cur + r;\n\
                             const uint32_t sm_off = static_cast<uint32_t>((r * kChunksD + sd8) * 16);\n\
                             if (qp < seq_len) {{\n\
                                 const size_t off = (static_cast<size_t>(s0 + qp) * num_q_heads + qh_cur) * kHeadDim + d8 * 8;\n\
                                 siphon_dsl::cp_async16_cg_smem(q_base + sm_off, reinterpret_cast<const uint16_t*>(q) + off);\n\
                                 siphon_dsl::cp_async16_cg_smem(do_base + sm_off, reinterpret_cast<const uint16_t*>(d_out) + off);\n\
                             }} else {{\n\
                                 *reinterpret_cast<uint4*>(&q_smem[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                                 *reinterpret_cast<uint4*>(&do_smem[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_commit();\n\
                 }};\n\
                 const int kr_a = kv_m0 + (lane & 15);\n\
                 const int kd8_a = lane >> 4;\n\
                 const uint32_t k_a_ld_base = k_base + static_cast<uint32_t>((kr_a * kChunksD + (kd8_a ^ (kr_a & 7))) * 16);\n\
                 const int qr_b_off = ((lane >> 4) * 8) + (lane & 7);\n\
                 const int qd8_b = (lane >> 3) & 1;\n\
                 uint32_t q_b_ld_base[2];\n\
                 #pragma unroll\n\
                 for (int bi = 0; bi < 2; ++bi) {{\n\
                     const int qr = q_w0 + bi * 16 + qr_b_off;\n\
                     q_b_ld_base[bi] = q_base + static_cast<uint32_t>((qr * kChunksD + (qd8_b ^ (qr & 7))) * 16);\n\
                 }}\n\
                 const int qt_row = q_w0 + (lane & 15);\n\
                 const int qt_d8 = lane >> 4;\n\
                 uint32_t q_t_ld_base[kDTiles / 2];\n\
                 #pragma unroll\n\
                 for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {{\n\
                     const int d8 = dbi * 2 + qt_d8;\n\
                     q_t_ld_base[dbi] = q_base + static_cast<uint32_t>((qt_row * kChunksD + (d8 ^ (qt_row & 7))) * 16);\n\
                 }}\n\
                 const int dq_m0 = kv_warp * 16;\n\
                 const int dq_d_half = q_half;\n\
                 const int kt_row = lane & 15;\n\
                 const int kt_d8 = lane >> 4;\n\
                 uint32_t k_t_ld_base[kDTiles / 4];\n\
                 #pragma unroll\n\
                 for (int dbi = 0; dbi < kDTiles / 4; ++dbi) {{\n\
                     const int d8 = dq_d_half * (kChunksD / 2) + dbi * 2 + kt_d8;\n\
                     k_t_ld_base[dbi] = k_base + static_cast<uint32_t>((kt_row * kChunksD + (d8 ^ (kt_row & 7))) * 16);\n\
                 }}\n\
                 const int ds_rk0 = ((lane >> 4) * 8) + (lane & 7);\n\
                 const int ds_cm8 = (dq_m0 >> 3) + ((lane >> 3) & 1);\n\
                 const uint32_t ds_ld_base = ds_base + static_cast<uint32_t>((ds_rk0 * 8 + (ds_cm8 ^ (ds_rk0 & 7))) * 16);\n\
                 float dk_acc[kDTiles][4];\n\
                 float dv_acc[kDTiles][4];\n\
                 #pragma unroll\n\
                 for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                     dk_acc[dt][0] = 0.0f; dk_acc[dt][1] = 0.0f; dk_acc[dt][2] = 0.0f; dk_acc[dt][3] = 0.0f;\n\
                     dv_acc[dt][0] = 0.0f; dv_acc[dt][1] = 0.0f; dv_acc[dt][2] = 0.0f; dv_acc[dt][3] = 0.0f;\n\
                 }}\n\
                 if (total_iters > 0) {{\n\
                     int qh0, q0_init;\n\
                     iter_coords(0, qh0, q0_init);\n\
                     issue_q_do(qh0, q0_init);\n\
                 }}\n\
                 for (int iter = 0; iter < total_iters; ++iter) {{\n\
                     int qh, q0;\n\
                     iter_coords(iter, qh, q0);\n\
                     if (tid < kBr) {{\n\
                         const int qp = q0 + tid;\n\
                         if (qp < seq_len) {{\n\
                             const size_t lse_idx = static_cast<size_t>(s0 + qp) * num_q_heads + qh;\n\
                             lse_smem[tid] = lse[lse_idx] * kLog2E;\n\
                             d_smem[tid] = d_delta[lse_idx];\n\
                         }} else {{\n\
                             lse_smem[tid] = 0.0f;\n\
                             d_smem[tid] = 0.0f;\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                     float s_acc[4][4];\n\
                     float dp_acc[4][4];\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < 4; ++ni) {{\n\
                         s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;\n\
                         dp_acc[ni][0] = 0.0f; dp_acc[ni][1] = 0.0f; dp_acc[ni][2] = 0.0f; dp_acc[ni][3] = 0.0f;\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int ks = 0; ks < kHeadDim / 16; ++ks) {{\n\
                         const uint32_t k_hi = static_cast<uint32_t>((ks >> 2) * 128);\n\
                         const uint32_t k_lo = static_cast<uint32_t>((ks & 3) * 32);\n\
                         uint32_t ka[4], va[4];\n\
                         siphon_dsl::ldmatrix_x4_smem(ka, (k_a_ld_base + k_hi) ^ k_lo);\n\
                         siphon_dsl::ldmatrix_x4_smem(va, ((k_a_ld_base + kKvTileBytes) + k_hi) ^ k_lo);\n\
                         #pragma unroll\n\
                         for (int bi = 0; bi < 2; ++bi) {{\n\
                             uint32_t qb4[4], dob4[4];\n\
                             siphon_dsl::ldmatrix_x4_smem(qb4,  (q_b_ld_base[bi] + k_hi) ^ k_lo);\n\
                             siphon_dsl::ldmatrix_x4_smem(dob4, ((q_b_ld_base[bi] + kQTileBytes) + k_hi) ^ k_lo);\n\
                             siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2],      ka[0], ka[1], ka[2], ka[3], qb4[0],  qb4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2 + 1],  ka[0], ka[1], ka[2], ka[3], qb4[2],  qb4[3]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dp_acc[bi * 2],     va[0], va[1], va[2], va[3], dob4[0], dob4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dp_acc[bi * 2 + 1], va[0], va[1], va[2], va[3], dob4[2], dob4[3]);\n\
                         }}\n\
                     }}\n\
                     const bool need_mask = (q0 + kBr > seq_len) || (kv0 + kBc > seq_len) || (sliding_window > 0)\n\
                         || (kCausal && (q0 + q_w0 < kv0 + kv_m0 + 16));\n\
                     if (need_mask) {{\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < 4; ++ni) {{\n\
                             #pragma unroll\n\
                             for (int ci = 0; ci < 2; ++ci) {{\n\
                                 const int q_local = q_w0 + ni * 8 + col_in_tile0 + ci;\n\
                                 const float lse_v = lse_smem[q_local];\n\
                                 const float d_v = d_smem[q_local];\n\
                                 const int qp = q0 + q_local;\n\
                                 #pragma unroll\n\
                                 for (int ri = 0; ri < 2; ++ri) {{\n\
                                     const int kp = kv0 + kv_m0 + row_in_warp0 + ri * 8;\n\
                                     const bool valid = (qp < seq_len) && (kp < seq_len) && (!kCausal || kp <= qp) && (sliding_window <= 0 || kp + sliding_window > qp);\n\
                                     const float pv = valid ? siphon_dsl::ex2_approx_ftz(fmaf(s_acc[ni][ri * 2 + ci], scale_log2, -lse_v)) : 0.0f;\n\
                                     s_acc[ni][ri * 2 + ci] = pv;\n\
                                     dp_acc[ni][ri * 2 + ci] = pv * (dp_acc[ni][ri * 2 + ci] - d_v);\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }} else {{\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < 4; ++ni) {{\n\
                             #pragma unroll\n\
                             for (int ci = 0; ci < 2; ++ci) {{\n\
                                 const int q_local = q_w0 + ni * 8 + col_in_tile0 + ci;\n\
                                 const float lse_v = lse_smem[q_local];\n\
                                 const float d_v = d_smem[q_local];\n\
                                 const float pv0 = siphon_dsl::ex2_approx_ftz(fmaf(s_acc[ni][ci],     scale_log2, -lse_v));\n\
                                 const float pv1 = siphon_dsl::ex2_approx_ftz(fmaf(s_acc[ni][2 + ci], scale_log2, -lse_v));\n\
                                 s_acc[ni][ci]      = pv0;\n\
                                 s_acc[ni][2 + ci]  = pv1;\n\
                                 dp_acc[ni][ci]     = pv0 * (dp_acc[ni][ci]     - d_v);\n\
                                 dp_acc[ni][2 + ci] = pv1 * (dp_acc[ni][2 + ci] - d_v);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     {{\n\
                         const int r0 = kv_m0 + row_in_warp0;\n\
                         const int r1 = r0 + 8;\n\
                         #pragma unroll\n\
                         for (int kp_step = 0; kp_step < 2; ++kp_step) {{\n\
                             uint32_t pa[4], dsa[4];\n\
                             pa[0]  = pack_bf16x2(s_acc[kp_step * 2][0],      s_acc[kp_step * 2][1]);\n\
                             pa[1]  = pack_bf16x2(s_acc[kp_step * 2][2],      s_acc[kp_step * 2][3]);\n\
                             pa[2]  = pack_bf16x2(s_acc[kp_step * 2 + 1][0],  s_acc[kp_step * 2 + 1][1]);\n\
                             pa[3]  = pack_bf16x2(s_acc[kp_step * 2 + 1][2],  s_acc[kp_step * 2 + 1][3]);\n\
                             dsa[0] = pack_bf16x2(dp_acc[kp_step * 2][0],     dp_acc[kp_step * 2][1]);\n\
                             dsa[1] = pack_bf16x2(dp_acc[kp_step * 2][2],     dp_acc[kp_step * 2][3]);\n\
                             dsa[2] = pack_bf16x2(dp_acc[kp_step * 2 + 1][0], dp_acc[kp_step * 2 + 1][1]);\n\
                             dsa[3] = pack_bf16x2(dp_acc[kp_step * 2 + 1][2], dp_acc[kp_step * 2 + 1][3]);\n\
                             const int c8_0 = (q_w0 >> 3) + kp_step * 2;\n\
                             const int c8_1 = c8_0 + 1;\n\
                             *reinterpret_cast<uint32_t*>(&ds_smem[(r0 * 8 + (c8_0 ^ (r0 & 7))) * 8 + col_in_tile0]) = dsa[0];\n\
                             *reinterpret_cast<uint32_t*>(&ds_smem[(r1 * 8 + (c8_0 ^ (r1 & 7))) * 8 + col_in_tile0]) = dsa[1];\n\
                             *reinterpret_cast<uint32_t*>(&ds_smem[(r0 * 8 + (c8_1 ^ (r0 & 7))) * 8 + col_in_tile0]) = dsa[2];\n\
                             *reinterpret_cast<uint32_t*>(&ds_smem[(r1 * 8 + (c8_1 ^ (r1 & 7))) * 8 + col_in_tile0]) = dsa[3];\n\
                             const uint32_t q_row_off = static_cast<uint32_t>(kp_step * 16 * kHeadDim * 2);\n\
                             #pragma unroll\n\
                             for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {{\n\
                                 uint32_t dob4[4], qb4[4];\n\
                                 siphon_dsl::ldmatrix_x4_trans_smem(dob4, (q_t_ld_base[dbi] + kQTileBytes) + q_row_off);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(dv_acc[dbi * 2],     pa[0],  pa[1],  pa[2],  pa[3],  dob4[0], dob4[1]);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(dv_acc[dbi * 2 + 1], pa[0],  pa[1],  pa[2],  pa[3],  dob4[2], dob4[3]);\n\
                                 siphon_dsl::ldmatrix_x4_trans_smem(qb4,  q_t_ld_base[dbi] + q_row_off);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(dk_acc[dbi * 2],     dsa[0], dsa[1], dsa[2], dsa[3], qb4[0],  qb4[1]);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(dk_acc[dbi * 2 + 1], dsa[0], dsa[1], dsa[2], dsa[3], qb4[2],  qb4[3]);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                     if (iter + 1 < total_iters) {{\n\
                         int qh_next, q0_next;\n\
                         iter_coords(iter + 1, qh_next, q0_next);\n\
                         issue_q_do(qh_next, q0_next);\n\
                     }}\n\
                     float dq_acc[kDTiles / 2][4];\n\
                     #pragma unroll\n\
                     for (int dt = 0; dt < kDTiles / 2; ++dt) {{\n\
                         dq_acc[dt][0] = 0.0f; dq_acc[dt][1] = 0.0f; dq_acc[dt][2] = 0.0f; dq_acc[dt][3] = 0.0f;\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int ks = 0; ks < 4; ++ks) {{\n\
                         uint32_t dsa[4];\n\
                         siphon_dsl::ldmatrix_x4_trans_smem(dsa, ds_ld_base + static_cast<uint32_t>(ks * 16 * kBr * 2));\n\
                         const uint32_t k_row_off = static_cast<uint32_t>(ks * 16 * kHeadDim * 2);\n\
                         #pragma unroll\n\
                         for (int dbi = 0; dbi < kDTiles / 4; ++dbi) {{\n\
                             uint32_t kb4[4];\n\
                             siphon_dsl::ldmatrix_x4_trans_smem(kb4, k_t_ld_base[dbi] + k_row_off);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dq_acc[dbi * 2],     dsa[0], dsa[1], dsa[2], dsa[3], kb4[0], kb4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dq_acc[dbi * 2 + 1], dsa[0], dsa[1], dsa[2], dsa[3], kb4[2], kb4[3]);\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                     float* warp_dq_smem = reinterpret_cast<float*>(ds_smem) + warp * 256;\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         #pragma unroll\n\
                         for (int chk = 0; chk < kDTiles / 8; ++chk) {{\n\
                             #pragma unroll\n\
                             for (int t = 0; t < 4; ++t) {{\n\
                                 const int dt = chk * 4 + t;\n\
                                 const int c = t * 8 + col_in_tile0;\n\
                                 warp_dq_smem[row_in_warp0 * 32 + c]     = dq_acc[dt][ri * 2]     * scale;\n\
                                 warp_dq_smem[row_in_warp0 * 32 + c + 1] = dq_acc[dt][ri * 2 + 1] * scale;\n\
                             }}\n\
                             __syncwarp();\n\
                             const int d_col = dq_d_half * (kHeadDim / 2) + chk * 32 + lane;\n\
                             #pragma unroll\n\
                             for (int r = 0; r < 8; ++r) {{\n\
                                 const int qp = q0 + dq_m0 + ri * 8 + r;\n\
                                 if (qp < seq_len) {{\n\
                                     const size_t q_off = (static_cast<size_t>(s0 + qp) * num_q_heads + qh) * kHeadDim + d_col;\n\
                                     siphon_dsl::red_global_add_f32(&d_q_accum[q_off], warp_dq_smem[r * 32 + lane]);\n\
                                 }}\n\
                             }}\n\
                             __syncwarp();\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 float* red_buf = reinterpret_cast<float*>(qdo_smem);\n\
                 __syncthreads();\n\
                 if (q_half == 1) {{\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int r = kv_m0 + row_in_warp0 + ri * 8;\n\
                         #pragma unroll\n\
                         for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                             const int d0 = dt * 8 + col_in_tile0;\n\
                             red_buf[r * kHeadDim + d0]     = dk_acc[dt][ri * 2];\n\
                             red_buf[r * kHeadDim + d0 + 1] = dk_acc[dt][ri * 2 + 1];\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
                 if (q_half == 0) {{\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int r = kv_m0 + row_in_warp0 + ri * 8;\n\
                         const int kp = kv0 + r;\n\
                         if (kp < seq_len) {{\n\
                             const size_t kv_off = (static_cast<size_t>(s0 + kp) * num_kv_heads + kvh) * kHeadDim;\n\
                             #pragma unroll\n\
                             for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                                 const int d0 = dt * 8 + col_in_tile0;\n\
                                 {dk_store}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
                 if (q_half == 1) {{\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int r = kv_m0 + row_in_warp0 + ri * 8;\n\
                         #pragma unroll\n\
                         for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                             const int d0 = dt * 8 + col_in_tile0;\n\
                             red_buf[r * kHeadDim + d0]     = dv_acc[dt][ri * 2];\n\
                             red_buf[r * kHeadDim + d0 + 1] = dv_acc[dt][ri * 2 + 1];\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
                 if (q_half == 0) {{\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int r = kv_m0 + row_in_warp0 + ri * 8;\n\
                         const int kp = kv0 + r;\n\
                         if (kp < seq_len) {{\n\
                             const size_t kv_off = (static_cast<size_t>(s0 + kp) * num_kv_heads + kvh) * kHeadDim;\n\
                             #pragma unroll\n\
                             for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                                 const int d0 = dt * 8 + col_in_tile0;\n\
                                 {dv_store}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}"
        );

        // 3. Companion varlen dQ cast kernel: [total_tokens, Hq, D] FP32 -> BF16.
        let _ = writeln!(
            out,
            "\n// Varlen FlashAttention-2 Backward dQ Cast: converts [total_tokens, Hq, D] FP32 d_q_accum to BF16 d_q.\n\
             // Dispatch grid: [ceil(max_seqlen / 8), num_q_heads, batch], block: [256, 1, 1].\n\
             extern \"C\" __global__ __launch_bounds__(256, 2)\n\
             void {sym}_dq_cast(\n\
                 const float* __restrict__ d_q_accum,\n\
                 const uint32_t* __restrict__ cu_seqlens,\n\
                 __nv_bfloat16* __restrict__ d_q,\n\
                 int batch, int max_seqlen, int num_q_heads, int head_dim\n\
             ) {{\n\
                 constexpr int kHeadDim = {head_dim};\n\
                 (void)head_dim;\n\
                 const int tid = static_cast<int>(threadIdx.x);\n\
                 const int warp = tid >> 5;\n\
                 const int lane = tid & 31;\n\
                 const int qp = static_cast<int>(blockIdx.x) * 8 + warp;\n\
                 const int qh = static_cast<int>(blockIdx.y);\n\
                 const int b = static_cast<int>(blockIdx.z);\n\
                 if (b >= batch || qh >= num_q_heads || qp >= max_seqlen) return;\n\
                 const int s0 = static_cast<int>(cu_seqlens[b]);\n\
                 const int s1 = static_cast<int>(cu_seqlens[b + 1]);\n\
                 const int slen = s1 - s0;\n\
                 if (qp >= slen) return;\n\
                 const size_t off = (static_cast<size_t>(s0 + qp) * num_q_heads + qh) * kHeadDim;\n\
                 const float2* src2 = reinterpret_cast<const float2*>(d_q_accum + off);\n\
                 __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(d_q + off);\n\
                 #pragma unroll\n\
                 for (int i = lane; i < kHeadDim / 2; i += 32) {{\n\
                     const float2 v = src2[i];\n\
                     dst2[i] = __floats2bfloat162_rn(v.x, v.y);\n\
                 }}\n\
             }}"
        );
        return [num_kv_heads as u32, 1, 1];
    }

    let threads = program.schedule.block_threads.clamp(32, 256);
    let warps = (threads / 32).max(1);
    let group = (num_q_heads / num_kv_heads.max(1)).max(1);
    let sw = sliding_window.unwrap_or(0);
    let ty = act_enc.cuda_storage_type();
    let do_p = ptr_param(ty, "d_out", ArgRole::ActivationIn, true, pdl_enabled);
    let q_p = ptr_param(ty, "q", ArgRole::ActivationIn, true, pdl_enabled);
    let k_p = ptr_param(ty, "k", ArgRole::ActivationIn, true, pdl_enabled);
    let v_p = ptr_param(ty, "v", ArgRole::ActivationIn, true, pdl_enabled);
    let o_p = ptr_param(ty, "o", ArgRole::ActivationIn, true, pdl_enabled);
    let cu_p = ptr_param(
        "uint32_t",
        "cu_seqlens",
        ArgRole::Metadata,
        true,
        pdl_enabled,
    );
    let dq_p = ptr_param("float", "d_q", ArgRole::Output, false, pdl_enabled);
    let dk_p = ptr_param("float", "d_k", ArgRole::Output, false, pdl_enabled);
    let dv_p = ptr_param("float", "d_v", ArgRole::Output, false, pdl_enabled);
    let lq = cuda_to_f32(act_enc, "q_row[d]");
    let ldo = cuda_to_f32(act_enc, "do_row[d]");
    let lo = cuda_to_f32(act_enc, "o_row[d]");
    let lk = cuda_to_f32(act_enc, "k_row[d]");
    let lv = cuda_to_f32(act_enc, "v_row[d]");
    let causal_flag = i32::from(causal);
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}(\n\
             {do_p}, {q_p}, {k_p}, {v_p}, {o_p}, {cu_p}, {dq_p}, {dk_p}, {dv_p},\n\
             int batch, int max_seqlen, int num_q_heads, int num_kv_heads, float scale\n\
         ) {{\n\
             (void)sizeof(int[{head_dim}]); (void)sizeof(int[{num_q_heads}]); (void)sizeof(int[{num_kv_heads}]);\n\
             const int b = static_cast<int>(blockIdx.z);\n\
             const int qh = static_cast<int>(blockIdx.y);\n\
             if (b >= batch || qh >= num_q_heads) return;\n\
             const int s0 = static_cast<int>(cu_seqlens[b]);\n\
             const int s1 = static_cast<int>(cu_seqlens[b + 1]);\n\
             const int slen = s1 - s0;\n\
             const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;\n\
             const int q_local = static_cast<int>(blockIdx.x) * {warps} + wid;\n\
             if (q_local >= slen || q_local >= max_seqlen) return;\n\
             const int q_tok = s0 + q_local;\n\
             const int kvh = qh / {group};\n\
             const size_t q_base = (static_cast<size_t>(q_tok) * num_q_heads + qh) * {head_dim};\n\
             const {ty}* q_row = q + q_base;\n\
             const {ty}* do_row = d_out + q_base;\n\
             const {ty}* o_row = o + q_base;\n\
             float q_reg[4] = {{0,0,0,0}}, do_reg[4] = {{0,0,0,0}}, dq_reg[4] = {{0,0,0,0}};\n\
             const int elems_per_lane = ({head_dim} + 31) / 32;\n\
             float D_i = 0.0f;\n\
             for (int e = 0; e < elems_per_lane; ++e) {{\n\
                 int d = e * 32 + lane;\n\
                 if (d < {head_dim}) {{\n\
                     q_reg[e] = {lq};\n\
                     do_reg[e] = {ldo};\n\
                     D_i = fmaf(do_reg[e], {lo}, D_i);\n\
                 }}\n\
             }}\n\
             for (int off = 16; off > 0; off >>= 1) D_i += __shfl_xor_sync(0xffffffffu, D_i, off);\n\
             const int k_end = {causal_flag} ? (q_local + 1) : slen;\n\
             const int k_start = ({sw} > 0 && q_local + 1 > {sw}) ? (q_local + 1 - {sw}) : 0;\n\
             float m_i = -3.402823466e+38f, l_i = 0.0f;\n\
             for (int kp = k_start; kp < k_end; ++kp) {{\n\
                 const {ty}* k_row = k + (static_cast<size_t>(s0 + kp) * num_kv_heads + kvh) * {head_dim};\n\
                 float dot = 0.0f;\n\
                 for (int e = 0; e < elems_per_lane; ++e) {{\n\
                     int d = e * 32 + lane;\n\
                     if (d < {head_dim}) dot = fmaf(q_reg[e], {lk}, dot);\n\
                 }}\n\
                 for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);\n\
                 dot *= scale;\n\
                 float m_new = fmaxf(m_i, dot);\n\
                 l_i = l_i * expf(m_i - m_new) + expf(dot - m_new);\n\
                 m_i = m_new;\n\
             }}\n\
             const float inv_l = 1.0f / fmaxf(l_i, 1e-30f);\n\
             for (int kp = k_start; kp < k_end; ++kp) {{\n\
                 const size_t kv_base = (static_cast<size_t>(s0 + kp) * num_kv_heads + kvh) * {head_dim};\n\
                 const {ty}* k_row = k + kv_base;\n\
                 const {ty}* v_row = v + kv_base;\n\
                 float dot = 0.0f, dp = 0.0f;\n\
                 for (int e = 0; e < elems_per_lane; ++e) {{\n\
                     int d = e * 32 + lane;\n\
                     if (d < {head_dim}) {{\n\
                         dot = fmaf(q_reg[e], {lk}, dot);\n\
                         dp  = fmaf(do_reg[e], {lv}, dp);\n\
                     }}\n\
                 }}\n\
                 for (int off = 16; off > 0; off >>= 1) {{\n\
                     dot += __shfl_xor_sync(0xffffffffu, dot, off);\n\
                     dp  += __shfl_xor_sync(0xffffffffu, dp, off);\n\
                 }}\n\
                 float p = expf(dot * scale - m_i) * inv_l;\n\
                 float ds = p * (dp - D_i) * scale;\n\
                 for (int e = 0; e < elems_per_lane; ++e) {{\n\
                     int d = e * 32 + lane;\n\
                     if (d < {head_dim}) {{\n\
                         dq_reg[e] = fmaf(ds, {lk}, dq_reg[e]);\n\
                         siphon_dsl::red_global_add_f32(&d_k[kv_base + d], ds * q_reg[e]);\n\
                         siphon_dsl::red_global_add_f32(&d_v[kv_base + d], p * do_reg[e]);\n\
                     }}\n\
                 }}\n\
             }}\n\
             for (int e = 0; e < elems_per_lane; ++e) {{\n\
                 int d = e * 32 + lane;\n\
                 if (d < {head_dim}) d_q[q_base + d] = dq_reg[e];\n\
             }}\n\
         }}"
    );
    [1, num_q_heads as u32, 1]
}
