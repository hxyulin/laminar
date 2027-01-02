//! High-throughput CUDA emitters for Hy4.1-flash-INT4 (`FP8-B128` dequant for cuBLAS Tensor Core
//! prefill and `INT4-G128` CSR MoE with `T_TILE=8` vectorized `uint4` decode/verify + `m16n8k16`
//! BF16 Tensor Core MMA prefill).

use std::fmt::Write as _;

/// Emits companion `laminar_dequant_fp8_b128_to_bf16` alongside `laminar_gemm_fp8_b128_bf16`
/// so `m >= 16` prefill linear projections can dequantize weights once into BF16 scratch and
/// execute on cuBLAS BF16 Tensor Cores (`~20x` faster on GB10).
pub(super) fn emit_dequant_fp8_b128_to_bf16_cuda(out: &mut String) {
    out.push_str(
        r#"
// Vectorized 4-elem/thread OCP FP8 E4M3fn block-128x128 -> BF16 weight dequantization
extern "C" __global__ __launch_bounds__(256, 4) void laminar_dequant_fp8_b128_to_bf16(
    const uint8_t* __restrict__ w,
    const float* __restrict__ scales,
    __nv_bfloat16* __restrict__ out,
    uint32_t n,
    uint32_t k
) {
    const uint64_t idx4 = static_cast<uint64_t>(blockIdx.x) * 256ull + static_cast<uint64_t>(threadIdx.x);
    const uint64_t elem0 = idx4 * 4ull;
    const uint64_t total = static_cast<uint64_t>(n) * static_cast<uint64_t>(k);
    if (elem0 >= total) return;
    const uint32_t k_blocks = (k + 127u) >> 7u;
    auto e4m3 = [](uint8_t b) -> float {
        const uint32_t s = (static_cast<uint32_t>(b) >> 7u) << 31u;
        const uint32_t e = (static_cast<uint32_t>(b) >> 3u) & 0xfu;
        const uint32_t m = static_cast<uint32_t>(b) & 0x7u;
        if (e == 0u) {
            const float sub = static_cast<float>(m) * 0.001953125f;
            return s ? -sub : sub;
        }
        if (e == 15u && m == 7u) return 0.0f;
        return __uint_as_float(s | ((e + 120u) << 23u) | (m << 20u));
    };
    if ((k & 3u) == 0u && elem0 + 4ull <= total) {
        const uint32_t row = static_cast<uint32_t>(elem0 / static_cast<uint64_t>(k));
        const uint32_t col = static_cast<uint32_t>(elem0 - static_cast<uint64_t>(row) * static_cast<uint64_t>(k));
        const float sc = __ldg(scales + static_cast<uint64_t>(row >> 7u) * static_cast<uint64_t>(k_blocks) + static_cast<uint64_t>(col >> 7u));
        const uchar4 w4 = __ldg(reinterpret_cast<const uchar4*>(w + elem0));
        __nv_bfloat162 b01 = __floats2bfloat162_rn(e4m3(w4.x) * sc, e4m3(w4.y) * sc);
        __nv_bfloat162 b23 = __floats2bfloat162_rn(e4m3(w4.z) * sc, e4m3(w4.w) * sc);
        uint2 dst;
        dst.x = *reinterpret_cast<const uint32_t*>(&b01);
        dst.y = *reinterpret_cast<const uint32_t*>(&b23);
        *reinterpret_cast<uint2*>(out + elem0) = dst;
    } else {
        for (uint64_t i = 0ull; i < 4ull && elem0 + i < total; ++i) {
            const uint64_t e = elem0 + i;
            const uint32_t row = static_cast<uint32_t>(e / static_cast<uint64_t>(k));
            const uint32_t col = static_cast<uint32_t>(e - static_cast<uint64_t>(row) * static_cast<uint64_t>(k));
            const float sc = __ldg(scales + static_cast<uint64_t>(row >> 7u) * static_cast<uint64_t>(k_blocks) + static_cast<uint64_t>(col >> 7u));
            out[e] = __float2bfloat16_rn(e4m3(__ldg(w + e)) * sc);
        }
    }
}
"#,
    );
}

/// Emits CUDA-optimized `laminar_moe_int4_g128_gate_up_swiglu_csr_bf16` (`T_TILE=8` vectorized
/// `uint4` loads for decode & speculative verify) plus companion `..._mma` (`m16n8k16` BF16
/// Tensor Core MMA for `num_tokens >= 16` prefill).
#[expect(
    clippy::too_many_lines,
    reason = "Self-contained zero-spill CUDA T_TILE=8 + BF16 Tensor Core MMA INT4-G128 CSR Gate+Up+SwiGLU."
)]
pub(super) fn emit_moe_int4_g128_gate_up_swiglu_csr_cuda(out: &mut String, sym: &str) -> [u32; 3] {
    let _ = writeln!(
        out,
        "\n// INT4-G128 CSR Gate+Up+SwiGLU (T_TILE=8 vectorized uint4 decode/verify)\n\
         extern \"C\" __global__ __launch_bounds__(128, 4) void {sym}(\n\
             const __nv_bfloat16* x,\n\
             const uint32_t* __restrict__ gate_up_packed,\n\
             const __nv_bfloat16* __restrict__ gate_up_scales,\n\
             const uint32_t* unique_expert_ids,\n\
             const uint32_t* csr_offsets,\n\
             const uint32_t* sorted_tok_slot,\n\
             const uint32_t* num_unique_out,\n\
             __nv_bfloat16* y,\n\
             uint32_t num_tokens,\n\
             uint32_t topk,\n\
             uint32_t hidden_dim,\n\
             uint32_t inter_dim,\n\
             uint32_t num_experts,\n\
             float swiglu_limit\n\
         ) {{\n\
             (void)num_tokens;\n\
             const uint32_t u = blockIdx.y;\n\
             if (u >= num_unique_out[0] || topk == 0u) return;\n\
             const uint32_t eid = unique_expert_ids[u];\n\
             if (eid >= num_experts) return;\n\
             const uint32_t lo = csr_offsets[u], hi = csr_offsets[u + 1u];\n\
             if (lo >= hi) return;\n\
             const uint32_t w_id = threadIdx.x >> 5u, lane = threadIdx.x & 31u;\n\
             const uint32_t col = blockIdx.x * 4u + w_id;\n\
             const bool col_ok = col < inter_dim;\n\
             const uint32_t k_words = (hidden_dim + 7u) >> 3u;\n\
             const uint32_t k_groups = (hidden_dim + 127u) >> 7u;\n\
             const uint64_t two_inter = static_cast<uint64_t>(inter_dim) * 2ull;\n\
             const uint64_t g_row = static_cast<uint64_t>(eid) * two_inter + static_cast<uint64_t>(col);\n\
             const uint64_t u_row = g_row + static_cast<uint64_t>(inter_dim);\n\
             const uint32_t* gw_ptr = gate_up_packed + g_row * static_cast<uint64_t>(k_words);\n\
             const uint32_t* uw_ptr = gate_up_packed + u_row * static_cast<uint64_t>(k_words);\n\
             const __nv_bfloat16* gs_ptr = gate_up_scales + g_row * static_cast<uint64_t>(k_groups);\n\
             const __nv_bfloat16* us_ptr = gate_up_scales + u_row * static_cast<uint64_t>(k_groups);\n\
             const bool aligned8 = ((hidden_dim & 7u) == 0u);\n\
             for (uint32_t base = lo; base < hi; base += 8u) {{\n\
                 const uint32_t tc = (hi - base < 8u) ? (hi - base) : 8u;\n\
                 uint32_t slots[8]; uint64_t xoff[8];\n\
                 #pragma unroll\n\
                 for (uint32_t t = 0u; t < 8u; ++t) {{\n\
                     const uint32_t s = sorted_tok_slot[base + (t < tc ? t : 0u)];\n\
                     slots[t] = s;\n\
                     xoff[t] = static_cast<uint64_t>(s / topk) * static_cast<uint64_t>(hidden_dim);\n\
                 }}\n\
                 float g_acc[8] = {{0,0,0,0,0,0,0,0}}, u_acc[8] = {{0,0,0,0,0,0,0,0}};\n\
                 if (col_ok) {{\n\
                     if (tc == 1u && aligned8) {{\n\
                         const __nv_bfloat16* xb = x + xoff[0];\n\
                         float ga = 0.0f, ua = 0.0f;\n\
                         for (uint32_t wi = lane; wi < k_words; wi += 32u) {{\n\
                             const uint32_t gw = __ldg(gw_ptr + wi), uw = __ldg(uw_ptr + wi);\n\
                             const float gsc = __bfloat162float(__ldg(gs_ptr + (wi >> 4u)));\n\
                             const float usc = __bfloat162float(__ldg(us_ptr + (wi >> 4u)));\n\
                             const uint4 xv = *reinterpret_cast<const uint4*>(xb + (wi << 3u));\n\
                             const float x0 = siphon_dsl::bf16_lo(xv.x), x1 = siphon_dsl::bf16_hi(xv.x);\n\
                             const float x2 = siphon_dsl::bf16_lo(xv.y), x3 = siphon_dsl::bf16_hi(xv.y);\n\
                             const float x4 = siphon_dsl::bf16_lo(xv.z), x5 = siphon_dsl::bf16_hi(xv.z);\n\
                             const float x6 = siphon_dsl::bf16_lo(xv.w), x7 = siphon_dsl::bf16_hi(xv.w);\n\
                             float gs = fmaf(x0, static_cast<float>(gw & 15u) - 8.0f, x1 * (static_cast<float>((gw >> 4u) & 15u) - 8.0f));\n\
                             gs += fmaf(x2, static_cast<float>((gw >> 8u) & 15u) - 8.0f, x3 * (static_cast<float>((gw >> 12u) & 15u) - 8.0f));\n\
                             gs += fmaf(x4, static_cast<float>((gw >> 16u) & 15u) - 8.0f, x5 * (static_cast<float>((gw >> 20u) & 15u) - 8.0f));\n\
                             gs += fmaf(x6, static_cast<float>((gw >> 24u) & 15u) - 8.0f, x7 * (static_cast<float>((gw >> 28u) & 15u) - 8.0f));\n\
                             float us = fmaf(x0, static_cast<float>(uw & 15u) - 8.0f, x1 * (static_cast<float>((uw >> 4u) & 15u) - 8.0f));\n\
                             us += fmaf(x2, static_cast<float>((uw >> 8u) & 15u) - 8.0f, x3 * (static_cast<float>((uw >> 12u) & 15u) - 8.0f));\n\
                             us += fmaf(x4, static_cast<float>((uw >> 16u) & 15u) - 8.0f, x5 * (static_cast<float>((uw >> 20u) & 15u) - 8.0f));\n\
                             us += fmaf(x6, static_cast<float>((uw >> 24u) & 15u) - 8.0f, x7 * (static_cast<float>((uw >> 28u) & 15u) - 8.0f));\n\
                             ga = fmaf(gs, gsc, ga);\n\
                             ua = fmaf(us, usc, ua);\n\
                         }}\n\
                         g_acc[0] = ga; u_acc[0] = ua;\n\
                     }} else if (aligned8) {{\n\
                         for (uint32_t wi = lane; wi < k_words; wi += 32u) {{\n\
                             const uint32_t gw = __ldg(gw_ptr + wi), uw = __ldg(uw_ptr + wi);\n\
                             const float gsc = __bfloat162float(__ldg(gs_ptr + (wi >> 4u)));\n\
                             const float usc = __bfloat162float(__ldg(us_ptr + (wi >> 4u)));\n\
                             const float gq0 = (static_cast<float>(gw & 15u) - 8.0f) * gsc;\n\
                             const float gq1 = (static_cast<float>((gw >> 4u) & 15u) - 8.0f) * gsc;\n\
                             const float gq2 = (static_cast<float>((gw >> 8u) & 15u) - 8.0f) * gsc;\n\
                             const float gq3 = (static_cast<float>((gw >> 12u) & 15u) - 8.0f) * gsc;\n\
                             const float gq4 = (static_cast<float>((gw >> 16u) & 15u) - 8.0f) * gsc;\n\
                             const float gq5 = (static_cast<float>((gw >> 20u) & 15u) - 8.0f) * gsc;\n\
                             const float gq6 = (static_cast<float>((gw >> 24u) & 15u) - 8.0f) * gsc;\n\
                             const float gq7 = (static_cast<float>((gw >> 28u) & 15u) - 8.0f) * gsc;\n\
                             const float uq0 = (static_cast<float>(uw & 15u) - 8.0f) * usc;\n\
                             const float uq1 = (static_cast<float>((uw >> 4u) & 15u) - 8.0f) * usc;\n\
                             const float uq2 = (static_cast<float>((uw >> 8u) & 15u) - 8.0f) * usc;\n\
                             const float uq3 = (static_cast<float>((uw >> 12u) & 15u) - 8.0f) * usc;\n\
                             const float uq4 = (static_cast<float>((uw >> 16u) & 15u) - 8.0f) * usc;\n\
                             const float uq5 = (static_cast<float>((uw >> 20u) & 15u) - 8.0f) * usc;\n\
                             const float uq6 = (static_cast<float>((uw >> 24u) & 15u) - 8.0f) * usc;\n\
                             const float uq7 = (static_cast<float>((uw >> 28u) & 15u) - 8.0f) * usc;\n\
                             const uint32_t k0 = wi << 3u;\n\
                             #pragma unroll\n\
                             for (uint32_t t = 0u; t < 8u; ++t) {{\n\
                                 if (t < tc) {{\n\
                                     const uint4 xv = *reinterpret_cast<const uint4*>(x + xoff[t] + k0);\n\
                                     const float x0 = siphon_dsl::bf16_lo(xv.x), x1 = siphon_dsl::bf16_hi(xv.x);\n\
                                     const float x2 = siphon_dsl::bf16_lo(xv.y), x3 = siphon_dsl::bf16_hi(xv.y);\n\
                                     const float x4 = siphon_dsl::bf16_lo(xv.z), x5 = siphon_dsl::bf16_hi(xv.z);\n\
                                     const float x6 = siphon_dsl::bf16_lo(xv.w), x7 = siphon_dsl::bf16_hi(xv.w);\n\
                                     g_acc[t] = fmaf(x0, gq0, fmaf(x1, gq1, fmaf(x2, gq2, fmaf(x3, gq3, fmaf(x4, gq4, fmaf(x5, gq5, fmaf(x6, gq6, fmaf(x7, gq7, g_acc[t]))))))));\n\
                                     u_acc[t] = fmaf(x0, uq0, fmaf(x1, uq1, fmaf(x2, uq2, fmaf(x3, uq3, fmaf(x4, uq4, fmaf(x5, uq5, fmaf(x6, uq6, fmaf(x7, uq7, u_acc[t]))))))));\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }} else {{\n\
                         for (uint32_t wi = lane; wi < k_words; wi += 32u) {{\n\
                             const uint32_t gw = __ldg(gw_ptr + wi), uw = __ldg(uw_ptr + wi);\n\
                             const float gsc = __bfloat162float(__ldg(gs_ptr + (wi >> 4u)));\n\
                             const float usc = __bfloat162float(__ldg(us_ptr + (wi >> 4u)));\n\
                             const uint32_t k0 = wi << 3u;\n\
                             for (uint32_t nib = 0u; nib < 8u && k0 + nib < hidden_dim; ++nib) {{\n\
                                 const float gq = (static_cast<float>((gw >> (nib << 2u)) & 15u) - 8.0f) * gsc;\n\
                                 const float uq = (static_cast<float>((uw >> (nib << 2u)) & 15u) - 8.0f) * usc;\n\
                                 for (uint32_t t = 0u; t < tc; ++t) {{\n\
                                     const float xv = __bfloat162float(x[xoff[t] + k0 + nib]);\n\
                                     g_acc[t] = fmaf(xv, gq, g_acc[t]);\n\
                                     u_acc[t] = fmaf(xv, uq, u_acc[t]);\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 #pragma unroll\n\
                 for (uint32_t t = 0u; t < 8u; ++t) {{\n\
                     if (t < tc) {{\n\
                         float gt = siphon_dsl::warp_sum_f32(g_acc[t]);\n\
                         float ut = siphon_dsl::warp_sum_f32(u_acc[t]);\n\
                         if (col_ok && lane == 0u) {{\n\
                             if (swiglu_limit > 0.0f) {{ gt = fminf(gt, swiglu_limit); ut = fminf(fmaxf(ut, -swiglu_limit), swiglu_limit); }}\n\
                             y[static_cast<uint64_t>(slots[t]) * static_cast<uint64_t>(inter_dim) + col] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(gt) * ut);\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n\
         }}\n\
         \n\
         // INT4-G128 CSR Gate+Up+SwiGLU BF16 Tensor Core MMA (m16n8k16, 16 tokens x 32 rows/CTA)\n\
         // Grid: ((inter_dim + 31)/32, max_unique, 1). Requires hidden_dim % 128 == 0.\n\
         extern \"C\" __global__ __launch_bounds__(128, 4) void {sym}_mma(\n\
             const __nv_bfloat16* x,\n\
             const uint32_t* __restrict__ gate_up_packed,\n\
             const __nv_bfloat16* __restrict__ gate_up_scales,\n\
             const uint32_t* unique_expert_ids,\n\
             const uint32_t* csr_offsets,\n\
             const uint32_t* sorted_tok_slot,\n\
             const uint32_t* num_unique_out,\n\
             __nv_bfloat16* y,\n\
             uint32_t num_tokens,\n\
             uint32_t topk,\n\
             uint32_t hidden_dim,\n\
             uint32_t inter_dim,\n\
             uint32_t num_experts,\n\
             float swiglu_limit\n\
         ) {{\n\
             (void)num_tokens;\n\
             #if __CUDA_ARCH__ >= 800\n\
             const uint32_t u = blockIdx.y;\n\
             if (u >= num_unique_out[0] || topk == 0u) return;\n\
             const uint32_t eid = unique_expert_ids[u];\n\
             if (eid >= num_experts) return;\n\
             const uint32_t lo = csr_offsets[u], hi = csr_offsets[u + 1u];\n\
             if (lo >= hi) return;\n\
             const uint32_t tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;\n\
             const uint32_t n_base = blockIdx.x * 32u + wid * 8u;\n\
             const uint32_t gid = lane >> 2u, tig = lane & 3u;\n\
             const uint32_t k_words = hidden_dim >> 3u, k_groups = hidden_dim >> 7u;\n\
             const uint64_t two_inter = static_cast<uint64_t>(inter_dim) * 2ull;\n\
             const uint64_t exp_row_base = static_cast<uint64_t>(eid) * two_inter;\n\
             __shared__ __nv_bfloat16 s_x[16][128];\n\
             __shared__ uint32_t s_w[4][8][16];\n\
             __shared__ float s_sc[4][8];\n\
             __shared__ uint32_t s_slots[16];\n\
             __shared__ uint64_t s_xoff[16];\n\
             __shared__ uint16_t s_i4[16];\n\
             static constexpr uint16_t kI4Bf16[16] = {{\n\
                 0xc100u, 0xc0e0u, 0xc0c0u, 0xc0a0u, 0xc080u, 0xc040u, 0xc000u, 0xbf80u,\n\
                 0x0000u, 0x3f80u, 0x4000u, 0x4040u, 0x4080u, 0x40a0u, 0x40c0u, 0x40e0u\n\
             }};\n\
             if (tid < 16u) s_i4[tid] = kI4Bf16[tid];\n\
             __syncthreads();\n\
             auto unpack2 = [&](uint32_t byte_val) -> uint32_t {{\n\
                 return static_cast<uint32_t>(s_i4[byte_val & 15u]) | (static_cast<uint32_t>(s_i4[(byte_val >> 4u) & 15u]) << 16u);\n\
             }};\n\
             auto run_half = [&](uint64_t row_off, uint32_t g, float& c0, float& c1, float& c2, float& c3) {{\n\
                 {{\n\
                     const uint32_t rr = lane >> 2u, cc = lane & 3u;\n\
                     const uint32_t gr = (n_base + rr < inter_dim) ? (n_base + rr) : (inter_dim - 1u);\n\
                     *reinterpret_cast<uint4*>(&s_w[wid][rr][cc * 4u]) = __ldg(reinterpret_cast<const uint4*>(\n\
                         gate_up_packed + (exp_row_base + row_off + gr) * static_cast<uint64_t>(k_words) + g * 16u + cc * 4u));\n\
                 }}\n\
                 if (lane < 8u) {{\n\
                     const uint32_t gr = (n_base + lane < inter_dim) ? (n_base + lane) : (inter_dim - 1u);\n\
                     s_sc[wid][lane] = __bfloat162float(__ldg(gate_up_scales + (exp_row_base + row_off + gr) * static_cast<uint64_t>(k_groups) + g));\n\
                 }}\n\
                 __syncwarp();\n\
                 float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;\n\
                 #pragma unroll\n\
                 for (uint32_t ks = 0u; ks < 8u; ++ks) {{\n\
                     const uint32_t k0 = ks * 16u;\n\
                     const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[gid][k0 + tig * 2u]);\n\
                     const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[gid + 8u][k0 + tig * 2u]);\n\
                     const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[gid][k0 + 8u + tig * 2u]);\n\
                     const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[gid + 8u][k0 + 8u + tig * 2u]);\n\
                     const uint32_t b0 = unpack2(s_w[wid][gid][ks * 2u] >> (tig * 8u));\n\
                     const uint32_t b1 = unpack2(s_w[wid][gid][ks * 2u + 1u] >> (tig * 8u));\n\
                     asm volatile(\n\
                         \"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 \"\n\
                         \"{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\\n\"\n\
                         : \"+f\"(g0), \"+f\"(g1), \"+f\"(g2), \"+f\"(g3)\n\
                         : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1)\n\
                     );\n\
                 }}\n\
                 const float sc0 = s_sc[wid][tig * 2u], sc1 = s_sc[wid][tig * 2u + 1u];\n\
                 c0 = fmaf(g0, sc0, c0); c1 = fmaf(g1, sc1, c1);\n\
                 c2 = fmaf(g2, sc0, c2); c3 = fmaf(g3, sc1, c3);\n\
                 __syncwarp();\n\
             }};\n\
             for (uint32_t base = lo; base < hi; base += 16u) {{\n\
                 const uint32_t tc = (hi - base < 16u) ? (hi - base) : 16u;\n\
                 if (tid < 16u) {{\n\
                     const uint32_t s = sorted_tok_slot[base + (tid < tc ? tid : 0u)];\n\
                     s_slots[tid] = s;\n\
                     s_xoff[tid] = static_cast<uint64_t>(s / topk) * static_cast<uint64_t>(hidden_dim);\n\
                 }}\n\
                 __syncthreads();\n\
                 float ga0 = 0.0f, ga1 = 0.0f, ga2 = 0.0f, ga3 = 0.0f;\n\
                 float ua0 = 0.0f, ua1 = 0.0f, ua2 = 0.0f, ua3 = 0.0f;\n\
                 for (uint32_t g = 0u; g < k_groups; ++g) {{\n\
                     #pragma unroll\n\
                     for (uint32_t i = 0u; i < 2u; ++i) {{\n\
                         const uint32_t idx = tid + i * 128u;\n\
                         const uint32_t tm = idx >> 4u, tk = (idx & 15u) << 3u;\n\
                         *reinterpret_cast<uint4*>(&s_x[tm][tk]) = *reinterpret_cast<const uint4*>(x + s_xoff[tm] + g * 128u + tk);\n\
                     }}\n\
                     __syncthreads();\n\
                     if (n_base < inter_dim) {{\n\
                         run_half(0ull, g, ga0, ga1, ga2, ga3);\n\
                         run_half(static_cast<uint64_t>(inter_dim), g, ua0, ua1, ua2, ua3);\n\
                     }}\n\
                     __syncthreads();\n\
                 }}\n\
                 auto store_act = [&](uint32_t r, uint32_t col, float gv, float uv) {{\n\
                     if (r < tc && col < inter_dim) {{\n\
                         if (swiglu_limit > 0.0f) {{ gv = fminf(gv, swiglu_limit); uv = fminf(fmaxf(uv, -swiglu_limit), swiglu_limit); }}\n\
                         y[static_cast<uint64_t>(s_slots[r]) * static_cast<uint64_t>(inter_dim) + col] = __float2bfloat16_rn(siphon_dsl::fast_silu_f32(gv) * uv);\n\
                     }}\n\
                 }};\n\
                 store_act(gid, n_base + tig * 2u, ga0, ua0);\n\
                 store_act(gid, n_base + tig * 2u + 1u, ga1, ua1);\n\
                 store_act(gid + 8u, n_base + tig * 2u, ga2, ua2);\n\
                 store_act(gid + 8u, n_base + tig * 2u + 1u, ga3, ua3);\n\
                 __syncthreads();\n\
             }}\n\
             #endif\n\
         }}"
    );
    [1, 1, 1]
}

/// Emits CUDA-optimized `laminar_moe_int4_g128_down_csr_bf16` (`T_TILE=8` vectorized `uint4`
/// loads for decode & speculative verify) plus companion `..._mma` (`m16n8k16` BF16 Tensor Core
/// MMA for `num_tokens >= 16` prefill).
#[expect(
    clippy::too_many_lines,
    reason = "Self-contained zero-spill CUDA T_TILE=8 + BF16 Tensor Core MMA INT4-G128 CSR Down."
)]
pub(super) fn emit_moe_int4_g128_down_csr_cuda(out: &mut String, sym: &str) -> [u32; 3] {
    let _ = writeln!(
        out,
        "\n// INT4-G128 CSR Down (T_TILE=8 vectorized uint4 decode/verify)\n\
         extern \"C\" __global__ __launch_bounds__(128, 4) void {sym}(\n\
             const __nv_bfloat16* h,\n\
             const uint32_t* __restrict__ down_packed,\n\
             const __nv_bfloat16* __restrict__ down_scales,\n\
             const uint32_t* unique_expert_ids,\n\
             const uint32_t* csr_offsets,\n\
             const uint32_t* sorted_tok_slot,\n\
             const uint32_t* num_unique_out,\n\
             __nv_bfloat16* down_out,\n\
             uint32_t num_tokens,\n\
             uint32_t topk,\n\
             uint32_t hidden_dim,\n\
             uint32_t inter_dim,\n\
             uint32_t num_experts\n\
         ) {{\n\
             (void)num_tokens; (void)topk;\n\
             const uint32_t u = blockIdx.y;\n\
             if (u >= num_unique_out[0]) return;\n\
             const uint32_t eid = unique_expert_ids[u];\n\
             if (eid >= num_experts) return;\n\
             const uint32_t lo = csr_offsets[u], hi = csr_offsets[u + 1u];\n\
             if (lo >= hi) return;\n\
             const uint32_t w_id = threadIdx.x >> 5u, lane = threadIdx.x & 31u;\n\
             const uint32_t col = blockIdx.x * 4u + w_id;\n\
             const bool col_ok = col < hidden_dim;\n\
             const uint32_t i_words = (inter_dim + 7u) >> 3u;\n\
             const uint32_t i_groups = (inter_dim + 127u) >> 7u;\n\
             const uint64_t row_id = static_cast<uint64_t>(eid) * static_cast<uint64_t>(hidden_dim) + static_cast<uint64_t>(col);\n\
             const uint32_t* w_ptr = down_packed + row_id * static_cast<uint64_t>(i_words);\n\
             const __nv_bfloat16* s_ptr = down_scales + row_id * static_cast<uint64_t>(i_groups);\n\
             const bool aligned8 = ((inter_dim & 7u) == 0u);\n\
             for (uint32_t base = lo; base < hi; base += 8u) {{\n\
                 const uint32_t tc = (hi - base < 8u) ? (hi - base) : 8u;\n\
                 uint32_t slots[8]; uint64_t hoff[8];\n\
                 #pragma unroll\n\
                 for (uint32_t t = 0u; t < 8u; ++t) {{\n\
                     const uint32_t s = sorted_tok_slot[base + (t < tc ? t : 0u)];\n\
                     slots[t] = s;\n\
                     hoff[t] = static_cast<uint64_t>(s) * static_cast<uint64_t>(inter_dim);\n\
                 }}\n\
                 float acc[8] = {{0,0,0,0,0,0,0,0}};\n\
                 if (col_ok) {{\n\
                     if (tc == 1u && aligned8) {{\n\
                         const __nv_bfloat16* hb = h + hoff[0];\n\
                         float a = 0.0f;\n\
                         for (uint32_t wi = lane; wi < i_words; wi += 32u) {{\n\
                             const uint32_t word = __ldg(w_ptr + wi);\n\
                             const float sc = __bfloat162float(__ldg(s_ptr + (wi >> 4u)));\n\
                             const uint4 hv = *reinterpret_cast<const uint4*>(hb + (wi << 3u));\n\
                             float s0 = fmaf(siphon_dsl::bf16_lo(hv.x), static_cast<float>(word & 15u) - 8.0f, siphon_dsl::bf16_hi(hv.x) * (static_cast<float>((word >> 4u) & 15u) - 8.0f));\n\
                             s0 += fmaf(siphon_dsl::bf16_lo(hv.y), static_cast<float>((word >> 8u) & 15u) - 8.0f, siphon_dsl::bf16_hi(hv.y) * (static_cast<float>((word >> 12u) & 15u) - 8.0f));\n\
                             s0 += fmaf(siphon_dsl::bf16_lo(hv.z), static_cast<float>((word >> 16u) & 15u) - 8.0f, siphon_dsl::bf16_hi(hv.z) * (static_cast<float>((word >> 20u) & 15u) - 8.0f));\n\
                             s0 += fmaf(siphon_dsl::bf16_lo(hv.w), static_cast<float>((word >> 24u) & 15u) - 8.0f, siphon_dsl::bf16_hi(hv.w) * (static_cast<float>((word >> 28u) & 15u) - 8.0f));\n\
                             a = fmaf(s0, sc, a);\n\
                         }}\n\
                         acc[0] = a;\n\
                     }} else if (aligned8) {{\n\
                         for (uint32_t wi = lane; wi < i_words; wi += 32u) {{\n\
                             const uint32_t word = __ldg(w_ptr + wi);\n\
                             const float sc = __bfloat162float(__ldg(s_ptr + (wi >> 4u)));\n\
                             const float q0 = (static_cast<float>(word & 15u) - 8.0f) * sc;\n\
                             const float q1 = (static_cast<float>((word >> 4u) & 15u) - 8.0f) * sc;\n\
                             const float q2 = (static_cast<float>((word >> 8u) & 15u) - 8.0f) * sc;\n\
                             const float q3 = (static_cast<float>((word >> 12u) & 15u) - 8.0f) * sc;\n\
                             const float q4 = (static_cast<float>((word >> 16u) & 15u) - 8.0f) * sc;\n\
                             const float q5 = (static_cast<float>((word >> 20u) & 15u) - 8.0f) * sc;\n\
                             const float q6 = (static_cast<float>((word >> 24u) & 15u) - 8.0f) * sc;\n\
                             const float q7 = (static_cast<float>((word >> 28u) & 15u) - 8.0f) * sc;\n\
                             const uint32_t k0 = wi << 3u;\n\
                             #pragma unroll\n\
                             for (uint32_t t = 0u; t < 8u; ++t) {{\n\
                                 if (t < tc) {{\n\
                                     const uint4 hv = *reinterpret_cast<const uint4*>(h + hoff[t] + k0);\n\
                                     acc[t] = fmaf(siphon_dsl::bf16_lo(hv.x), q0, fmaf(siphon_dsl::bf16_hi(hv.x), q1,\n\
                                         fmaf(siphon_dsl::bf16_lo(hv.y), q2, fmaf(siphon_dsl::bf16_hi(hv.y), q3,\n\
                                         fmaf(siphon_dsl::bf16_lo(hv.z), q4, fmaf(siphon_dsl::bf16_hi(hv.z), q5,\n\
                                         fmaf(siphon_dsl::bf16_lo(hv.w), q6, fmaf(siphon_dsl::bf16_hi(hv.w), q7, acc[t]))))))));\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }} else {{\n\
                         for (uint32_t wi = lane; wi < i_words; wi += 32u) {{\n\
                             const uint32_t word = __ldg(w_ptr + wi);\n\
                             const float sc = __bfloat162float(__ldg(s_ptr + (wi >> 4u)));\n\
                             const uint32_t k0 = wi << 3u;\n\
                             for (uint32_t nib = 0u; nib < 8u && k0 + nib < inter_dim; ++nib) {{\n\
                                 const float qv = (static_cast<float>((word >> (nib << 2u)) & 15u) - 8.0f) * sc;\n\
                                 for (uint32_t t = 0u; t < tc; ++t) {{\n\
                                     acc[t] = fmaf(__bfloat162float(h[hoff[t] + k0 + nib]), qv, acc[t]);\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 #pragma unroll\n\
                 for (uint32_t t = 0u; t < 8u; ++t) {{\n\
                     if (t < tc) {{\n\
                         const float tot = siphon_dsl::warp_sum_f32(acc[t]);\n\
                         if (col_ok && lane == 0u) {{\n\
                             down_out[static_cast<uint64_t>(slots[t]) * static_cast<uint64_t>(hidden_dim) + col] = __float2bfloat16_rn(tot);\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n\
         }}\n\
         \n\
         // INT4-G128 CSR Down BF16 Tensor Core MMA (m16n8k16, 16 tokens x 32 rows/CTA)\n\
         // Grid: ((hidden_dim + 31)/32, max_unique, 1). Requires inter_dim % 128 == 0.\n\
         extern \"C\" __global__ __launch_bounds__(128, 4) void {sym}_mma(\n\
             const __nv_bfloat16* h,\n\
             const uint32_t* __restrict__ down_packed,\n\
             const __nv_bfloat16* __restrict__ down_scales,\n\
             const uint32_t* unique_expert_ids,\n\
             const uint32_t* csr_offsets,\n\
             const uint32_t* sorted_tok_slot,\n\
             const uint32_t* num_unique_out,\n\
             __nv_bfloat16* down_out,\n\
             uint32_t num_tokens,\n\
             uint32_t topk,\n\
             uint32_t hidden_dim,\n\
             uint32_t inter_dim,\n\
             uint32_t num_experts\n\
         ) {{\n\
             (void)num_tokens; (void)topk;\n\
             #if __CUDA_ARCH__ >= 800\n\
             const uint32_t u = blockIdx.y;\n\
             if (u >= num_unique_out[0]) return;\n\
             const uint32_t eid = unique_expert_ids[u];\n\
             if (eid >= num_experts) return;\n\
             const uint32_t lo = csr_offsets[u], hi = csr_offsets[u + 1u];\n\
             if (lo >= hi) return;\n\
             const uint32_t tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;\n\
             const uint32_t n_base = blockIdx.x * 32u + wid * 8u;\n\
             const uint32_t gid = lane >> 2u, tig = lane & 3u;\n\
             const uint32_t i_words = inter_dim >> 3u, i_groups = inter_dim >> 7u;\n\
             const uint64_t exp_row_base = static_cast<uint64_t>(eid) * static_cast<uint64_t>(hidden_dim);\n\
             __shared__ __nv_bfloat16 s_h[16][128];\n\
             __shared__ uint32_t s_w[4][8][16];\n\
             __shared__ float s_sc[4][8];\n\
             __shared__ uint32_t s_slots[16];\n\
             __shared__ uint64_t s_hoff[16];\n\
             __shared__ uint16_t s_i4[16];\n\
             static constexpr uint16_t kI4Bf16[16] = {{\n\
                 0xc100u, 0xc0e0u, 0xc0c0u, 0xc0a0u, 0xc080u, 0xc040u, 0xc000u, 0xbf80u,\n\
                 0x0000u, 0x3f80u, 0x4000u, 0x4040u, 0x4080u, 0x40a0u, 0x40c0u, 0x40e0u\n\
             }};\n\
             if (tid < 16u) s_i4[tid] = kI4Bf16[tid];\n\
             __syncthreads();\n\
             auto unpack2 = [&](uint32_t byte_val) -> uint32_t {{\n\
                 return static_cast<uint32_t>(s_i4[byte_val & 15u]) | (static_cast<uint32_t>(s_i4[(byte_val >> 4u) & 15u]) << 16u);\n\
             }};\n\
             for (uint32_t base = lo; base < hi; base += 16u) {{\n\
                 const uint32_t tc = (hi - base < 16u) ? (hi - base) : 16u;\n\
                 if (tid < 16u) {{\n\
                     const uint32_t s = sorted_tok_slot[base + (tid < tc ? tid : 0u)];\n\
                     s_slots[tid] = s;\n\
                     s_hoff[tid] = static_cast<uint64_t>(s) * static_cast<uint64_t>(inter_dim);\n\
                 }}\n\
                 __syncthreads();\n\
                 float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;\n\
                 for (uint32_t g = 0u; g < i_groups; ++g) {{\n\
                     #pragma unroll\n\
                     for (uint32_t i = 0u; i < 2u; ++i) {{\n\
                         const uint32_t idx = tid + i * 128u;\n\
                         const uint32_t tm = idx >> 4u, tk = (idx & 15u) << 3u;\n\
                         *reinterpret_cast<uint4*>(&s_h[tm][tk]) = *reinterpret_cast<const uint4*>(h + s_hoff[tm] + g * 128u + tk);\n\
                     }}\n\
                     if (n_base < hidden_dim) {{\n\
                         const uint32_t rr = lane >> 2u, cc = lane & 3u;\n\
                         const uint32_t gr = (n_base + rr < hidden_dim) ? (n_base + rr) : (hidden_dim - 1u);\n\
                         *reinterpret_cast<uint4*>(&s_w[wid][rr][cc * 4u]) = __ldg(reinterpret_cast<const uint4*>(\n\
                             down_packed + (exp_row_base + gr) * static_cast<uint64_t>(i_words) + g * 16u + cc * 4u));\n\
                         if (lane < 8u) {{\n\
                             const uint32_t gs_r = (n_base + lane < hidden_dim) ? (n_base + lane) : (hidden_dim - 1u);\n\
                             s_sc[wid][lane] = __bfloat162float(__ldg(down_scales + (exp_row_base + gs_r) * static_cast<uint64_t>(i_groups) + g));\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                     if (n_base < hidden_dim) {{\n\
                         float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;\n\
                         #pragma unroll\n\
                         for (uint32_t ks = 0u; ks < 8u; ++ks) {{\n\
                             const uint32_t k0 = ks * 16u;\n\
                             const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_h[gid][k0 + tig * 2u]);\n\
                             const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_h[gid + 8u][k0 + tig * 2u]);\n\
                             const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_h[gid][k0 + 8u + tig * 2u]);\n\
                             const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_h[gid + 8u][k0 + 8u + tig * 2u]);\n\
                             const uint32_t b0 = unpack2(s_w[wid][gid][ks * 2u] >> (tig * 8u));\n\
                             const uint32_t b1 = unpack2(s_w[wid][gid][ks * 2u + 1u] >> (tig * 8u));\n\
                             asm volatile(\n\
                                 \"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 \"\n\
                                 \"{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\\n\"\n\
                                 : \"+f\"(g0), \"+f\"(g1), \"+f\"(g2), \"+f\"(g3)\n\
                                 : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1)\n\
                             );\n\
                         }}\n\
                         const float sc0 = s_sc[wid][tig * 2u], sc1 = s_sc[wid][tig * 2u + 1u];\n\
                         c0 = fmaf(g0, sc0, c0); c1 = fmaf(g1, sc1, c1);\n\
                         c2 = fmaf(g2, sc0, c2); c3 = fmaf(g3, sc1, c3);\n\
                     }}\n\
                     __syncthreads();\n\
                 }}\n\
                 auto store_out = [&](uint32_t r, uint32_t col, float val) {{\n\
                     if (r < tc && col < hidden_dim) {{\n\
                         down_out[static_cast<uint64_t>(s_slots[r]) * static_cast<uint64_t>(hidden_dim) + col] = __float2bfloat16_rn(val);\n\
                     }}\n\
                 }};\n\
                 store_out(gid, n_base + tig * 2u, c0);\n\
                 store_out(gid, n_base + tig * 2u + 1u, c1);\n\
                 store_out(gid + 8u, n_base + tig * 2u, c2);\n\
                 store_out(gid + 8u, n_base + tig * 2u + 1u, c3);\n\
                 __syncthreads();\n\
             }}\n\
             #endif\n\
         }}"
    );
    [1, 1, 1]
}

/// Emits vectorized `uint2` (`4` bf16 = `8 B`/lane, `128` elems/warp -> 100% active lanes for
/// `k=128` and `k=512`) CUDA fast kernel for `laminar_bmm_strided_bf16` (`m == 1..8`).
pub(super) fn emit_bmm_strided_bf16_cuda(out: &mut String, sym: &str) -> [u32; 3] {
    let _ = writeln!(
        out,
        "\n// Vectorized uint2 (4 bf16/lane, 128 elems/warp) Strided Multi-Head Batched BF16 GEMV/GEMM\n\
         extern \"C\" __global__ __launch_bounds__(128, 8) void {sym}(\n\
             const __nv_bfloat16* x,\n\
             const __nv_bfloat16* __restrict__ w,\n\
             __nv_bfloat16* y,\n\
             uint32_t m,\n\
             uint32_t n_heads,\n\
             uint32_t n,\n\
             uint32_t k,\n\
             uint32_t x_head_stride,\n\
             uint32_t y_head_stride\n\
         ) {{\n\
             const uint32_t h = blockIdx.y;\n\
             const uint32_t m0 = blockIdx.z * 8u;\n\
             if (h >= n_heads || m0 >= m) return;\n\
             const uint32_t w_id = threadIdx.x >> 5u, lane = threadIdx.x & 31u;\n\
             const uint32_t col = blockIdx.x * 4u + w_id;\n\
             const bool col_ok = col < n;\n\
             const uint32_t tc = (m - m0 < 8u) ? (m - m0) : 8u;\n\
             const uint64_t w_base = (static_cast<uint64_t>(h) * static_cast<uint64_t>(n) + static_cast<uint64_t>(col)) * static_cast<uint64_t>(k);\n\
             const uint64_t x_tok_stride = static_cast<uint64_t>(n_heads) * static_cast<uint64_t>(x_head_stride);\n\
             const uint64_t y_tok_stride = static_cast<uint64_t>(n_heads) * static_cast<uint64_t>(y_head_stride);\n\
             const uint64_t x_h_off = static_cast<uint64_t>(h) * static_cast<uint64_t>(x_head_stride);\n\
             const uint64_t y_h_off = static_cast<uint64_t>(h) * static_cast<uint64_t>(y_head_stride);\n\
             if (tc == 1u) {{\n\
                 float acc = 0.0f;\n\
                 if (col_ok) {{\n\
                     const __nv_bfloat16* xp = x + static_cast<uint64_t>(m0) * x_tok_stride + x_h_off;\n\
                     const __nv_bfloat16* wp = w + w_base;\n\
                     if ((k & 3u) == 0u && ((reinterpret_cast<uintptr_t>(xp) & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(wp) & 7u) == 0u)) {{\n\
                         const uint32_t k4 = k >> 2u;\n\
                         const uint2* x4 = reinterpret_cast<const uint2*>(xp);\n\
                         const uint2* w4 = reinterpret_cast<const uint2*>(wp);\n\
                         for (uint32_t c = lane; c < k4; c += 32u) {{\n\
                             const uint2 xv = x4[c];\n\
                             const uint2 wv = __ldg(w4 + c);\n\
                             acc = fmaf(siphon_dsl::bf16_lo(xv.x), siphon_dsl::bf16_lo(wv.x), acc);\n\
                             acc = fmaf(siphon_dsl::bf16_hi(xv.x), siphon_dsl::bf16_hi(wv.x), acc);\n\
                             acc = fmaf(siphon_dsl::bf16_lo(xv.y), siphon_dsl::bf16_lo(wv.y), acc);\n\
                             acc = fmaf(siphon_dsl::bf16_hi(xv.y), siphon_dsl::bf16_hi(wv.y), acc);\n\
                         }}\n\
                     }} else {{\n\
                         for (uint32_t c = lane; c < k; c += 32u) {{\n\
                             acc = fmaf(__bfloat162float(xp[c]), __bfloat162float(__ldg(wp + c)), acc);\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 acc = siphon_dsl::warp_sum_f32(acc);\n\
                 if (col_ok && lane == 0u) {{\n\
                     y[static_cast<uint64_t>(m0) * y_tok_stride + y_h_off + col] = __float2bfloat16_rn(acc);\n\
                 }}\n\
             }} else {{\n\
                 float a[8] = {{0,0,0,0,0,0,0,0}};\n\
                 if (col_ok) {{\n\
                     const __nv_bfloat16* wp = w + w_base;\n\
                     if ((k & 3u) == 0u && (x_head_stride & 3u) == 0u) {{\n\
                         const uint32_t k4 = k >> 2u;\n\
                         const uint2* w4 = reinterpret_cast<const uint2*>(wp);\n\
                         for (uint32_t c = lane; c < k4; c += 32u) {{\n\
                             const uint2 wv = __ldg(w4 + c);\n\
                             const float wf0 = siphon_dsl::bf16_lo(wv.x), wf1 = siphon_dsl::bf16_hi(wv.x);\n\
                             const float wf2 = siphon_dsl::bf16_lo(wv.y), wf3 = siphon_dsl::bf16_hi(wv.y);\n\
                             #pragma unroll\n\
                             for (uint32_t t = 0u; t < 8u; ++t) {{\n\
                                 if (t < tc) {{\n\
                                     const uint2 xv = *reinterpret_cast<const uint2*>(x + static_cast<uint64_t>(m0 + t) * x_tok_stride + x_h_off + (c << 2u));\n\
                                     a[t] = fmaf(siphon_dsl::bf16_lo(xv.x), wf0, fmaf(siphon_dsl::bf16_hi(xv.x), wf1,\n\
                                         fmaf(siphon_dsl::bf16_lo(xv.y), wf2, fmaf(siphon_dsl::bf16_hi(xv.y), wf3, a[t]))));\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }} else {{\n\
                         for (uint32_t c = lane; c < k; c += 32u) {{\n\
                             const float wf = __bfloat162float(__ldg(wp + c));\n\
                             for (uint32_t t = 0u; t < tc; ++t) {{\n\
                                 a[t] = fmaf(__bfloat162float(x[static_cast<uint64_t>(m0 + t) * x_tok_stride + x_h_off + c]), wf, a[t]);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 #pragma unroll\n\
                 for (uint32_t t = 0u; t < 8u; ++t) {{\n\
                     if (t < tc) {{\n\
                         const float tot = siphon_dsl::warp_sum_f32(a[t]);\n\
                         if (col_ok && lane == 0u) {{\n\
                             y[static_cast<uint64_t>(m0 + t) * y_tok_stride + y_h_off + col] = __float2bfloat16_rn(tot);\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

/// Emits device-position (`_devpos`) CUDA companions for the 5 position-dependent Hy4.1 MLA /
/// compressed-indexer kernels so the entire 42-layer decode & DFly2.1 verify pipeline captures
/// into persistent CUDA Graphs without rebuilding as `pos0` / `kv_len` advance.
///
/// Control buffer layout: `ctrl[0] = pos0`, `ctrl[1] = global_base`, `ctrl[2] = kv_len`.
#[expect(
    clippy::too_many_lines,
    reason = "Five compact zero-spill CUDA _devpos companions for Hy4.1 CUDA Graph capture."
)]
pub(super) fn emit_hy41_devpos_companions_cuda(out: &mut String) {
    let _ = writeln!(
        out,
        "\n// Hy4.1 CUDA Graph _devpos companion: MLA KV RMSNorm + interleaved RoPE\n\
         extern \"C\" __global__ __launch_bounds__(128, 4) void laminar_mla_kv_rope_prep_bf16_devpos(\n\
             const __nv_bfloat16* q_buf,\n\
             const __nv_bfloat16* kv_a,\n\
             const __nv_bfloat16* kv_a_norm_w,\n\
             __nv_bfloat16* kv_cache,\n\
             __nv_bfloat16* q_abs,\n\
             const uint32_t* ctrl,\n\
             uint32_t n_toks,\n\
             uint32_t n_q,\n\
             uint32_t kv_lora,\n\
             uint32_t qk_nope,\n\
             uint32_t qk_rope,\n\
             float rms_eps,\n\
             float rope_theta\n\
         ) {{\n\
             const uint32_t b = blockIdx.x, t = blockIdx.y;\n\
             if (b > n_q || t >= n_toks) return;\n\
             const uint32_t tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;\n\
             const uint32_t pos0 = ctrl[0];\n\
             const uint32_t kv_dst_base = ctrl[1] + pos0;\n\
             const uint32_t pos = pos0 + t;\n\
             const uint32_t latent_dim = kv_lora + qk_rope;\n\
             const uint32_t half_rope = qk_rope >> 1u;\n\
             __shared__ float s_red[4];\n\
             if (b == n_q) {{\n\
                 const uint64_t src_base = static_cast<uint64_t>(t) * static_cast<uint64_t>(latent_dim);\n\
                 const uint64_t dst_base = static_cast<uint64_t>(kv_dst_base + t) * static_cast<uint64_t>(latent_dim);\n\
                 float sum_sq = 0.0f;\n\
                 for (uint32_t d = tid; d < kv_lora; d += 128u) {{\n\
                     const float v = __bfloat162float(kv_a[src_base + d]);\n\
                     sum_sq = fmaf(v, v, sum_sq);\n\
                 }}\n\
                 const float ws = siphon_dsl::warp_sum_f32(sum_sq);\n\
                 if (lane == 0u) s_red[wid] = ws;\n\
                 __syncthreads();\n\
                 const float total_sq = s_red[0] + s_red[1] + s_red[2] + s_red[3];\n\
                 const float inv_rms = rsqrtf(total_sq / static_cast<float>(kv_lora) + rms_eps);\n\
                 for (uint32_t d = tid; d < kv_lora; d += 128u) {{\n\
                     const float v = __bfloat162float(kv_a[src_base + d]);\n\
                     const float w = __bfloat162float(kv_a_norm_w[d]);\n\
                     kv_cache[dst_base + d] = __float2bfloat16_rn(v * inv_rms * w);\n\
                 }}\n\
                 for (uint32_t i = tid; i < half_rope; i += 128u) {{\n\
                     const float freq = static_cast<float>(pos) * expf((-static_cast<float>(i << 1u) / static_cast<float>(qk_rope)) * logf(rope_theta));\n\
                     const float cs = cosf(freq), sn = sinf(freq);\n\
                     const uint64_t r_off = static_cast<uint64_t>(kv_lora) + static_cast<uint64_t>(i << 1u);\n\
                     const float x0 = __bfloat162float(kv_a[src_base + r_off]);\n\
                     const float x1 = __bfloat162float(kv_a[src_base + r_off + 1ull]);\n\
                     kv_cache[dst_base + r_off] = __float2bfloat16_rn(x0 * cs - x1 * sn);\n\
                     kv_cache[dst_base + r_off + 1ull] = __float2bfloat16_rn(fmaf(x0, sn, x1 * cs));\n\
                 }}\n\
             }} else {{\n\
                 const uint32_t qk_dim = qk_nope + qk_rope;\n\
                 const uint64_t q_src_base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_q) + static_cast<uint64_t>(b)) * static_cast<uint64_t>(qk_dim) + static_cast<uint64_t>(qk_nope);\n\
                 const uint64_t q_dst_base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_q) + static_cast<uint64_t>(b)) * static_cast<uint64_t>(latent_dim) + static_cast<uint64_t>(kv_lora);\n\
                 for (uint32_t i = tid; i < half_rope; i += 128u) {{\n\
                     const float freq = static_cast<float>(pos) * expf((-static_cast<float>(i << 1u) / static_cast<float>(qk_rope)) * logf(rope_theta));\n\
                     const float cs = cosf(freq), sn = sinf(freq);\n\
                     const uint64_t off = static_cast<uint64_t>(i << 1u);\n\
                     const float x0 = __bfloat162float(q_buf[q_src_base + off]);\n\
                     const float x1 = __bfloat162float(q_buf[q_src_base + off + 1ull]);\n\
                     q_abs[q_dst_base + off] = __float2bfloat16_rn(x0 * cs - x1 * sn);\n\
                     q_abs[q_dst_base + off + 1ull] = __float2bfloat16_rn(fmaf(x0, sn, x1 * cs));\n\
                 }}\n\
             }}\n\
         }}\n\
         \n\
         // Hy4.1 CUDA Graph _devpos companion: compressed indexer token-key append\n\
         extern \"C\" __global__ __launch_bounds__(128, 4) void laminar_indexer_tok_k_append_f32_devpos(\n\
             const __nv_bfloat16* src_bf16,\n\
             float* dst_f32,\n\
             const uint32_t* ctrl,\n\
             uint32_t n_toks,\n\
             uint32_t dim\n\
         ) {{\n\
             const uint32_t t = blockIdx.x;\n\
             if (t >= n_toks) return;\n\
             const uint32_t dst_row_base = ctrl[1] + ctrl[0];\n\
             const uint64_t src_base = static_cast<uint64_t>(t) * static_cast<uint64_t>(dim);\n\
             const uint64_t dst_base = static_cast<uint64_t>(dst_row_base + t) * static_cast<uint64_t>(dim);\n\
             for (uint32_t d = threadIdx.x; d < dim; d += 128u) {{\n\
                 dst_f32[dst_base + d] = __bfloat162float(src_bf16[src_base + d]);\n\
             }}\n\
         }}\n\
         \n\
         // Hy4.1 CUDA Graph _devpos companion: compressed indexer gated group-pooling + RoPE\n\
         extern \"C\" __global__ __launch_bounds__(128, 4) void laminar_compressed_indexer_key_pool_rope_f32_devpos(\n\
             const float* tok_keys,\n\
             const float* w_v,\n\
             const float* w_g,\n\
             const float* pos_bias,\n\
             const float* norm_w,\n\
             float* grp_keys,\n\
             const uint32_t* ctrl,\n\
             uint32_t n_toks,\n\
             uint32_t group_size,\n\
             uint32_t head_dim,\n\
             uint32_t rope_offset,\n\
             uint32_t rope_dim,\n\
             float eps,\n\
             float rope_theta\n\
         ) {{\n\
             const uint32_t pos0 = ctrl[0], global_base = ctrl[1];\n\
             const uint32_t first_g = pos0 / group_size;\n\
             const uint32_t total_g = (pos0 + n_toks) / group_size;\n\
             const uint32_t n_groups = (total_g > first_g) ? (total_g - first_g) : 0u;\n\
             const uint32_t gi = blockIdx.x;\n\
             if (gi >= n_groups) return;\n\
             const uint32_t tok_row_base = global_base + first_g * group_size;\n\
             const uint32_t grp_row_base = global_base + first_g;\n\
             const uint32_t tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;\n\
             __shared__ float s_buf[256];\n\
             __shared__ float s_red[4];\n\
             float sum_sq = 0.0f;\n\
             for (uint32_t d = tid; d < head_dim; d += 128u) {{\n\
                 const uint64_t w_row = static_cast<uint64_t>(d) * static_cast<uint64_t>(head_dim);\n\
                 float max_g = 0.0f, sum_e = 0.0f, acc_v = 0.0f;\n\
                 for (uint32_t r = 0u; r < group_size; ++r) {{\n\
                     const uint64_t k_base = static_cast<uint64_t>(tok_row_base + gi * group_size + r) * static_cast<uint64_t>(head_dim);\n\
                     float v_dot = 0.0f;\n\
                     float g_dot = pos_bias[static_cast<uint64_t>(r) * static_cast<uint64_t>(head_dim) + d];\n\
                     for (uint32_t k = 0u; k < head_dim; ++k) {{\n\
                         const float kv = tok_keys[k_base + k];\n\
                         v_dot = fmaf(w_v[w_row + k], kv, v_dot);\n\
                         g_dot = fmaf(w_g[w_row + k], kv, g_dot);\n\
                     }}\n\
                     const float new_max = (r == 0u) ? g_dot : fmaxf(max_g, g_dot);\n\
                     const float rescale = (r == 0u) ? 0.0f : expf(max_g - new_max);\n\
                     const float e_val = expf(g_dot - new_max);\n\
                     sum_e = fmaf(sum_e, rescale, e_val);\n\
                     acc_v = fmaf(acc_v, rescale, e_val * v_dot);\n\
                     max_g = new_max;\n\
                 }}\n\
                 const float pooled = acc_v / sum_e;\n\
                 s_buf[d] = pooled;\n\
                 sum_sq = fmaf(pooled, pooled, sum_sq);\n\
             }}\n\
             const float ws = siphon_dsl::warp_sum_f32(sum_sq);\n\
             if (lane == 0u) s_red[wid] = ws;\n\
             __syncthreads();\n\
             const float total_sq = s_red[0] + s_red[1] + s_red[2] + s_red[3];\n\
             const float inv_rms = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);\n\
             for (uint32_t d = tid; d < head_dim; d += 128u) {{\n\
                 const float normed = s_buf[d] * inv_rms * norm_w[d];\n\
                 s_buf[d] = __bfloat162float(__float2bfloat16_rn(normed));\n\
             }}\n\
             __syncthreads();\n\
             const uint64_t out_base = static_cast<uint64_t>(grp_row_base + gi) * static_cast<uint64_t>(head_dim);\n\
             for (uint32_t d = tid; d < rope_offset; d += 128u) {{\n\
                 grp_keys[out_base + d] = s_buf[d];\n\
             }}\n\
             const uint32_t half_rope = rope_dim >> 1u;\n\
             const uint32_t pos = (first_g + gi) * group_size;\n\
             for (uint32_t i = tid; i < half_rope; i += 128u) {{\n\
                 const float freq = static_cast<float>(pos) * expf((-static_cast<float>(i << 1u) / static_cast<float>(rope_dim)) * logf(rope_theta));\n\
                 const float cs = cosf(freq), sn = sinf(freq);\n\
                 const uint32_t idx0 = rope_offset + (i << 1u);\n\
                 const float x0 = s_buf[idx0], x1 = s_buf[idx0 + 1u];\n\
                 grp_keys[out_base + idx0] = x0 * cs - x1 * sn;\n\
                 grp_keys[out_base + idx0 + 1u] = fmaf(x0, sn, x1 * cs);\n\
             }}\n\
         }}\n\
         \n\
         // Hy4.1 CUDA Graph _devpos companion: SWA / full-causal MLA top-K index builder\n\
         extern \"C\" __global__ __launch_bounds__(128, 4) void laminar_mla_swa_topk_i32_devpos(\n\
             int32_t* topk_indices,\n\
             const uint32_t* ctrl,\n\
             uint32_t n_toks,\n\
             uint32_t topk_stride,\n\
             uint32_t window\n\
         ) {{\n\
             const uint32_t t = blockIdx.y;\n\
             if (t >= n_toks) return;\n\
             const uint32_t j = blockIdx.x * 128u + threadIdx.x;\n\
             if (j >= topk_stride) return;\n\
             const uint32_t pos0 = ctrl[0], kv_len = ctrl[2];\n\
             const uint32_t eff_win = (window == 0u) ? kv_len : window;\n\
             uint32_t eff_w = (kv_len < eff_win) ? kv_len : eff_win;\n\
             if (eff_w == 0u) eff_w = 1u;\n\
             int32_t val = -1;\n\
             if (j < eff_w) {{\n\
                 const uint32_t pos = pos0 + t;\n\
                 const uint32_t start = (pos + 1u > eff_win) ? (pos + 1u - eff_win) : 0u;\n\
                 const uint32_t cand = start + j;\n\
                 val = (cand <= pos) ? static_cast<int32_t>(cand) : -1;\n\
             }}\n\
             topk_indices[static_cast<uint64_t>(t) * static_cast<uint64_t>(topk_stride) + j] = val;\n\
         }}\n\
         \n\
         // Hy4.1 CUDA Graph _devpos companion: Sparse/SWA MLA attention with attention sink\n\
         extern \"C\" __global__ __launch_bounds__(128, 4) void laminar_mla_sparse_kv_share_attn_sink_bf16_devpos(\n\
             const __nv_bfloat16* q,\n\
             const __nv_bfloat16* kv_cache,\n\
             const int32_t* topk_indices,\n\
             const float* attn_sink,\n\
             __nv_bfloat16* out,\n\
             const uint32_t* ctrl,\n\
             uint32_t n_tokens,\n\
             uint32_t n_heads,\n\
             uint32_t qk_dim,\n\
             uint32_t v_dim,\n\
             uint32_t topk_stride,\n\
             uint32_t window,\n\
             uint32_t causal,\n\
             float softmax_scale\n\
         ) {{\n\
             const uint32_t h = blockIdx.x, t = blockIdx.y;\n\
             if (h >= n_heads || t >= n_tokens) return;\n\
             const uint32_t tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;\n\
             const uint32_t q_pos0 = ctrl[0], global_base = ctrl[1], kv_len = ctrl[2];\n\
             const uint32_t eff_win = (window == 0u) ? kv_len : window;\n\
             uint32_t eff_topk = (kv_len < eff_win) ? kv_len : eff_win;\n\
             if (eff_topk == 0u) eff_topk = 1u;\n\
             if (eff_topk > topk_stride) eff_topk = topk_stride;\n\
             const __nv_bfloat16* kv_slot = kv_cache + static_cast<uint64_t>(global_base) * static_cast<uint64_t>(qk_dim);\n\
             const uint64_t q_base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) + static_cast<uint64_t>(h)) * static_cast<uint64_t>(qk_dim);\n\
             const uint64_t out_base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) + static_cast<uint64_t>(h)) * static_cast<uint64_t>(v_dim);\n\
             const uint64_t idx_row_base = static_cast<uint64_t>(t) * static_cast<uint64_t>(topk_stride);\n\
             const uint32_t max_valid_pos = q_pos0 + t;\n\
             __shared__ float s_red[4];\n\
             float max_score = -1e30f, sum_exp = 0.0f;\n\
             uint32_t valid_cnt = 0u;\n\
             const uint32_t d0 = tid, d1 = tid + 128u, d2 = tid + 256u, d3 = tid + 384u, d4 = tid + 512u;\n\
             const float q0 = (d0 < qk_dim) ? __bfloat162float(q[q_base + d0]) : 0.0f;\n\
             const float q1 = (d1 < qk_dim) ? __bfloat162float(q[q_base + d1]) : 0.0f;\n\
             const float q2 = (d2 < qk_dim) ? __bfloat162float(q[q_base + d2]) : 0.0f;\n\
             const float q3 = (d3 < qk_dim) ? __bfloat162float(q[q_base + d3]) : 0.0f;\n\
             const float q4 = (d4 < qk_dim) ? __bfloat162float(q[q_base + d4]) : 0.0f;\n\
             float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n\
             for (uint32_t j = 0u; j < eff_topk; ++j) {{\n\
                 const int32_t raw_idx = topk_indices[idx_row_base + j];\n\
                 const bool idx_ok = (raw_idx >= 0) && (static_cast<uint32_t>(raw_idx) < kv_len) && ((causal == 0u) || (static_cast<uint32_t>(raw_idx) <= max_valid_pos));\n\
                 if (idx_ok) {{\n\
                     valid_cnt += 1u;\n\
                     const uint64_t kv_base = static_cast<uint64_t>(static_cast<uint32_t>(raw_idx)) * static_cast<uint64_t>(qk_dim);\n\
                     const float k0 = (d0 < qk_dim) ? __bfloat162float(__ldg(kv_slot + kv_base + d0)) : 0.0f;\n\
                     const float k1 = (d1 < qk_dim) ? __bfloat162float(__ldg(kv_slot + kv_base + d1)) : 0.0f;\n\
                     const float k2 = (d2 < qk_dim) ? __bfloat162float(__ldg(kv_slot + kv_base + d2)) : 0.0f;\n\
                     const float k3 = (d3 < qk_dim) ? __bfloat162float(__ldg(kv_slot + kv_base + d3)) : 0.0f;\n\
                     const float k4 = (d4 < qk_dim) ? __bfloat162float(__ldg(kv_slot + kv_base + d4)) : 0.0f;\n\
                     const float pdot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, fmaf(q3, k3, q4 * k4))));\n\
                     const float ws = siphon_dsl::warp_sum_f32(pdot);\n\
                     if (lane == 0u) s_red[wid] = ws;\n\
                     __syncthreads();\n\
                     const float dot = s_red[0] + s_red[1] + s_red[2] + s_red[3];\n\
                     __syncthreads();\n\
                     const float score = dot * softmax_scale;\n\
                     const float new_max = fmaxf(max_score, score);\n\
                     const bool need_rescale = (new_max > max_score) && (sum_exp > 0.0f);\n\
                     const float alpha = need_rescale ? siphon_dsl::fast_exp2_f32((max_score - new_max) * 1.44269504f) : 1.0f;\n\
                     const float prob = (new_max > max_score) ? 1.0f : siphon_dsl::fast_exp2_f32((score - new_max) * 1.44269504f);\n\
                     sum_exp = need_rescale ? fmaf(sum_exp, alpha, prob) : (sum_exp + prob);\n\
                     max_score = new_max;\n\
                     acc0 = fmaf(prob, k0, acc0 * alpha);\n\
                     acc1 = fmaf(prob, k1, acc1 * alpha);\n\
                     acc2 = fmaf(prob, k2, acc2 * alpha);\n\
                     acc3 = fmaf(prob, k3, acc3 * alpha);\n\
                 }}\n\
             }}\n\
             const float sink_val = attn_sink[h];\n\
             const float m_final = fmaxf(max_score, sink_val);\n\
             const float scale_prev = siphon_dsl::fast_exp2_f32((max_score - m_final) * 1.44269504f);\n\
             const float sink_exp = siphon_dsl::fast_exp2_f32((sink_val - m_final) * 1.44269504f);\n\
             const float denom = fmaf(sum_exp, scale_prev, sink_exp);\n\
             const float inv_denom = (valid_cnt > 0u) ? (scale_prev / denom) : 0.0f;\n\
             if (d0 < v_dim) out[out_base + d0] = __float2bfloat16_rn(acc0 * inv_denom);\n\
             if (d1 < v_dim) out[out_base + d1] = __float2bfloat16_rn(acc1 * inv_denom);\n\
             if (d2 < v_dim) out[out_base + d2] = __float2bfloat16_rn(acc2 * inv_denom);\n\
             if (d3 < v_dim) out[out_base + d3] = __float2bfloat16_rn(acc3 * inv_denom);\n\
         }}"
    );
}

/// Emits a zero-spill parallel CUDA fast path for `laminar_moe_csr_group_u32` (<=512 experts).
///
/// Uses a barrier-free 1-warp bitonic sort for `total_slots <= 32` (`B=1` decode & small verify,
/// `0 B` SMEM, `< 1.0 us`) and falls back to 256-thread shared-memory histogram + parallel atomic
/// scatter + `O(k log k)` gap-halving Shell sort for larger prefill batches.
#[expect(
    clippy::too_many_lines,
    reason = "Self-contained zero-spill CUDA kernel emitter for 1-warp bitonic + 256-thread MoE CSR grouping."
)]
pub(super) fn emit_moe_csr_group_u32_cuda(out: &mut String, sym: &str) -> [u32; 3] {
    let _ = writeln!(
        out,
        "\n// Parallel Deterministic MoE CSR Grouping (1-warp bitonic for <=32 slots, 256t Shell sort otherwise)\n\
         extern \"C\" __global__ __launch_bounds__(256, 2) void {sym}(\n\
             const uint32_t* __restrict__ topk_ids,\n\
             uint32_t* __restrict__ unique_expert_ids,\n\
             uint32_t* __restrict__ csr_offsets,\n\
             uint32_t* __restrict__ sorted_tok_slot,\n\
             uint32_t* __restrict__ num_unique_out,\n\
             uint32_t total_slots,\n\
             uint32_t num_experts\n\
         ) {{\n\
             const uint32_t tid = threadIdx.x;\n\
             const uint32_t n_exp = (num_experts <= 512u) ? num_experts : 512u;\n\
             if (total_slots <= 32u) {{\n\
                 if (tid < 32u) {{\n\
                     uint32_t e = (tid < total_slots) ? topk_ids[tid] : 0xffffffffu;\n\
                     if (e >= n_exp) e = 0xffffffffu;\n\
                     uint64_t key = (static_cast<uint64_t>(e) << 32u) | static_cast<uint64_t>(tid);\n\
                     auto bstep = [&](uint32_t j, uint32_t k) {{\n\
                         const uint64_t other = __shfl_xor_sync(0xffffffffu, key, j);\n\
                         const bool asc = ((tid & k) == 0u);\n\
                         const bool swap = ((tid & j) == 0u) ? (asc ? (key > other) : (key < other))\n\
                                                             : (asc ? (key < other) : (key > other));\n\
                         if (swap) key = other;\n\
                     }};\n\
                     bstep(1u, 2u);\n\
                     bstep(2u, 4u); bstep(1u, 4u);\n\
                     bstep(4u, 8u); bstep(2u, 8u); bstep(1u, 8u);\n\
                     bstep(8u, 16u); bstep(4u, 16u); bstep(2u, 16u); bstep(1u, 16u);\n\
                     bstep(16u, 32u); bstep(8u, 32u); bstep(4u, 32u); bstep(2u, 32u); bstep(1u, 32u);\n\
                     const uint32_t se = static_cast<uint32_t>(key >> 32u);\n\
                     const uint32_t sl = static_cast<uint32_t>(key & 0xffffffffu);\n\
                     const bool valid = (se < n_exp);\n\
                     const uint32_t prev_e = __shfl_up_sync(0xffffffffu, se, 1u);\n\
                     const bool is_new = valid && (tid == 0u || se != prev_e);\n\
                     const uint32_t valid_mask = __ballot_sync(0xffffffffu, valid);\n\
                     const uint32_t new_mask = __ballot_sync(0xffffffffu, is_new);\n\
                     if (valid) sorted_tok_slot[tid] = sl;\n\
                     if (is_new) {{\n\
                         const uint32_t u = __popc(new_mask & ((1u << tid) - 1u));\n\
                         unique_expert_ids[u] = se;\n\
                         csr_offsets[u] = tid;\n\
                     }}\n\
                     if (tid == 0u) {{\n\
                         const uint32_t nu = __popc(new_mask);\n\
                         csr_offsets[nu] = __popc(valid_mask);\n\
                         num_unique_out[0] = nu;\n\
                     }}\n\
                 }}\n\
                 return;\n\
             }}\n\
             __shared__ uint32_t s_counts[512];\n\
             __shared__ uint32_t s_offsets[512];\n\
             __shared__ uint32_t s_num_unique;\n\
             s_counts[tid] = 0u;\n\
             s_counts[tid + 256u] = 0u;\n\
             __syncthreads();\n\
             for (uint32_t i = tid; i < total_slots; i += 256u) {{\n\
                 const uint32_t e = __ldg(topk_ids + i);\n\
                 if (e < n_exp) atomicAdd(&s_counts[e], 1u);\n\
             }}\n\
             __syncthreads();\n\
             if (tid == 0u) {{\n\
                 uint32_t u = 0u, off = 0u;\n\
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
                 return;\n\
             }}\n\
             for (uint32_t i = tid; i < total_slots; i += 256u) {{\n\
                 const uint32_t e = __ldg(topk_ids + i);\n\
                 if (e < n_exp) {{\n\
                     const uint32_t pos = atomicAdd(&s_offsets[e], 1u);\n\
                     sorted_tok_slot[pos] = i;\n\
                 }}\n\
             }}\n\
             __syncthreads();\n\
             const uint32_t nu = s_num_unique;\n\
             for (uint32_t u = tid; u < nu; u += 256u) {{\n\
                 const uint32_t lo = csr_offsets[u];\n\
                 const uint32_t hi = csr_offsets[u + 1u];\n\
                 const uint32_t len = hi - lo;\n\
                 if (len > 1u) {{\n\
                     uint32_t* seg = sorted_tok_slot + lo;\n\
                     for (uint32_t gap = len >> 1u; gap > 0u; gap >>= 1u) {{\n\
                         for (uint32_t i = gap; i < len; ++i) {{\n\
                             const uint32_t v = seg[i];\n\
                             uint32_t j = i;\n\
                             while (j >= gap && seg[j - gap] > v) {{\n\
                                 seg[j] = seg[j - gap];\n\
                                 j -= gap;\n\
                             }}\n\
                             seg[j] = v;\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

/// Emits a zero-spill CUDA fast path for `laminar_moe_router_group_topk`.
///
/// Uses a barrier-free 1-warp register-resident fast path for `num_experts <= 256 && top_k <= 16 && n_group <= 32`
/// (`0` `__syncthreads()`, `~1.6 us` vs `6.8 us` BlockIR), with an exact 256-thread fallback for larger shapes.
#[expect(
    clippy::too_many_lines,
    reason = "Self-contained zero-spill CUDA kernel emitter for 1-warp + 256-thread grouped MoE router."
)]
pub(super) fn emit_moe_router_group_topk_cuda(out: &mut String, sym: &str) -> [u32; 3] {
    let _ = writeln!(
        out,
        "\n// Fast Unified Grouped Top-K MoE Router (1-warp zero-barrier fast path for <=256 experts)\n\
         extern \"C\" __global__ __launch_bounds__(256, 2) void {sym}(\n\
             const float* __restrict__ logits,\n\
             const float* __restrict__ bias,\n\
             uint32_t* __restrict__ topk_ids,\n\
             float* __restrict__ topk_weights,\n\
             uint32_t n_tokens,\n\
             uint32_t num_experts,\n\
             uint32_t top_k,\n\
             uint32_t n_group,\n\
             uint32_t topk_group,\n\
             uint32_t scoring_mode,\n\
             uint32_t has_bias,\n\
             uint32_t renorm,\n\
             float routed_scaling_factor\n\
         ) {{\n\
             const uint32_t tok = blockIdx.x;\n\
             if (tok >= n_tokens) return;\n\
             const uint32_t tid = threadIdx.x;\n\
             const uint64_t row_base = static_cast<uint64_t>(tok) * static_cast<uint64_t>(num_experts);\n\
             const uint64_t out_base = static_cast<uint64_t>(tok) * static_cast<uint64_t>(top_k);\n\
             __shared__ float s_scores[512];\n\
             __shared__ float s_sel[512];\n\
             if (num_experts <= 256u && top_k <= 16u && (n_group <= 1u || topk_group >= n_group || (n_group <= 8u && num_experts == n_group * 32u))) {{\n\
                 if (tid < 32u) {{\n\
                     const uint32_t lane = tid;\n\
                     float sc[8];\n\
                     float sel[8];\n\
                     if (scoring_mode == 0u) {{\n\
                         float lmax = -3.4028234663852886e38f;\n\
                         #pragma unroll\n\
                         for (uint32_t i = 0u; i < 8u; ++i) {{\n\
                             const uint32_t e = i * 32u + lane;\n\
                             if (e < num_experts) {{\n\
                                 const float lv = logits[row_base + e];\n\
                                 sc[i] = lv;\n\
                                 lmax = fmaxf(lmax, lv);\n\
                             }} else {{\n\
                                 sc[i] = 0.0f;\n\
                             }}\n\
                         }}\n\
                         #pragma unroll\n\
                         for (int off = 16; off >= 1; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));\n\
                         float lsum = 0.0f;\n\
                         #pragma unroll\n\
                         for (uint32_t i = 0u; i < 8u; ++i) {{\n\
                             const uint32_t e = i * 32u + lane;\n\
                             if (e < num_experts) {{\n\
                                 const float ex = expf(sc[i] - lmax);\n\
                                 sc[i] = ex;\n\
                                 lsum += ex;\n\
                             }}\n\
                         }}\n\
                         lsum = siphon_dsl::warp_sum_f32(lsum);\n\
                         const float inv_sum = 1.0f / (lsum + 9.999999682655225e-21f);\n\
                         #pragma unroll\n\
                         for (uint32_t i = 0u; i < 8u; ++i) sc[i] *= inv_sum;\n\
                     }} else {{\n\
                         #pragma unroll\n\
                         for (uint32_t i = 0u; i < 8u; ++i) {{\n\
                             const uint32_t e = i * 32u + lane;\n\
                             if (e < num_experts) {{\n\
                                 const float lv = logits[row_base + e];\n\
                                 if (scoring_mode == 1u) {{\n\
                                     sc[i] = 1.0f / (1.0f + expf(-lv));\n\
                                 }} else {{\n\
                                     const float sp = (lv > 20.0f) ? lv : logf(1.0f + expf(lv));\n\
                                     sc[i] = sqrtf(fmaxf(sp, 0.0f));\n\
                                 }}\n\
                             }} else {{\n\
                                 sc[i] = 0.0f;\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     #pragma unroll\n\
                     for (uint32_t i = 0u; i < 8u; ++i) {{\n\
                         const uint32_t e = i * 32u + lane;\n\
                         if (e < num_experts) {{\n\
                             sel[i] = (has_bias != 0u) ? (sc[i] + __ldg(bias + e)) : sc[i];\n\
                         }} else {{\n\
                             sel[i] = -3.4028234663852886e38f;\n\
                         }}\n\
                     }}\n\
                     if (n_group > 1u && topk_group < n_group) {{\n\
                         float gsc = -3.4028234663852886e38f;\n\
                         #pragma unroll\n\
                         for (uint32_t g = 0u; g < 8u; ++g) {{\n\
                             if (g < n_group) {{\n\
                                 float b1 = sel[g]; uint32_t l1 = lane;\n\
                                 #pragma unroll\n\
                                 for (int off = 16; off >= 1; off >>= 1) {{\n\
                                     const float ov = __shfl_xor_sync(0xffffffffu, b1, off);\n\
                                     const uint32_t ol = __shfl_xor_sync(0xffffffffu, l1, off);\n\
                                     if (ov > b1 || (ov == b1 && ol < l1)) {{ b1 = ov; l1 = ol; }}\n\
                                 }}\n\
                                 float b2 = (lane == l1) ? -1.0000000150474662e30f : sel[g];\n\
                                 #pragma unroll\n\
                                 for (int off = 16; off >= 1; off >>= 1) b2 = fmaxf(b2, __shfl_xor_sync(0xffffffffu, b2, off));\n\
                                 if (lane == g) gsc = b1 + b2;\n\
                             }}\n\
                         }}\n\
                         uint32_t grp_ok_mask = 0u;\n\
                         for (uint32_t gk = 0u; gk < topk_group; ++gk) {{\n\
                             float gv = ((grp_ok_mask & (1u << lane)) == 0u && lane < n_group) ? gsc : -3.4028234663852886e38f;\n\
                             uint32_t gi = lane;\n\
                             #pragma unroll\n\
                             for (int off = 16; off >= 1; off >>= 1) {{\n\
                                 const float ov = __shfl_xor_sync(0xffffffffu, gv, off);\n\
                                 const uint32_t oi = __shfl_xor_sync(0xffffffffu, gi, off);\n\
                                 if (ov > gv || (ov == gv && oi < gi)) {{ gv = ov; gi = oi; }}\n\
                             }}\n\
                             grp_ok_mask |= (1u << gi);\n\
                         }}\n\
                         #pragma unroll\n\
                         for (uint32_t g = 0u; g < 8u; ++g) {{\n\
                             if (g < n_group && ((grp_ok_mask & (1u << g)) == 0u)) {{\n\
                                 sel[g] = -1.0000000150474662e30f;\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     float w_sum = 0.0f;\n\
                     #pragma unroll 1\n\
                     for (uint32_t k = 0u; k < top_k; ++k) {{\n\
                         float lv = -3.4028234663852886e38f;\n\
                         uint32_t le = 0xffffffffu;\n\
                         #pragma unroll\n\
                         for (uint32_t i = 0u; i < 8u; ++i) {{\n\
                             const uint32_t e = i * 32u + lane;\n\
                             if (e < num_experts && sel[i] > lv) {{\n\
                                 lv = sel[i];\n\
                                 le = e;\n\
                             }}\n\
                         }}\n\
                         #pragma unroll\n\
                         for (int off = 16; off >= 1; off >>= 1) {{\n\
                             const float ov = __shfl_xor_sync(0xffffffffu, lv, off);\n\
                             const uint32_t oe = __shfl_xor_sync(0xffffffffu, le, off);\n\
                             if (ov > lv || (ov == lv && oe < le)) {{ lv = ov; le = oe; }}\n\
                         }}\n\
                         const uint32_t best_e = __shfl_sync(0xffffffffu, le, 0);\n\
                         const uint32_t owner_lane = best_e & 31u;\n\
                         const uint32_t owner_slot = best_e >> 5u;\n\
                         float my_w = 0.0f;\n\
                         if (lane == owner_lane) {{\n\
                             #pragma unroll\n\
                             for (uint32_t i = 0u; i < 8u; ++i) {{\n\
                                 if (i == owner_slot) {{\n\
                                     my_w = sc[i];\n\
                                     sel[i] = -1.0000000150474662e30f;\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                         const float w_val = __shfl_sync(0xffffffffu, my_w, owner_lane);\n\
                         if (lane == 0u) {{\n\
                             topk_ids[out_base + k] = best_e;\n\
                             s_scores[k] = w_val;\n\
                             w_sum += w_val;\n\
                         }}\n\
                     }}\n\
                     if (lane == 0u) {{\n\
                         const float scale = (renorm != 0u)\n\
                             ? (routed_scaling_factor / (w_sum + 9.999999682655225e-21f))\n\
                             : routed_scaling_factor;\n\
                         for (uint32_t k = 0u; k < top_k; ++k) {{\n\
                             topk_weights[out_base + k] = s_scores[k] * scale;\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 return;\n\
             }}\n\
             __shared__ float s_grp[64];\n\
             __shared__ uint32_t s_grp_ok[64];\n\
             __shared__ float s_red[256];\n\
             __shared__ uint32_t s_red_idx[256];\n\
             if (scoring_mode == 0u) {{\n\
                 float lmax = -3.4028234663852886e38f;\n\
                 for (uint32_t e = tid; e < num_experts; e += 256u) lmax = fmaxf(lmax, logits[row_base + e]);\n\
                 s_red[tid] = lmax;\n\
                 __syncthreads();\n\
                 if (tid < 32u) {{\n\
                     float mv = s_red[tid];\n\
                     for (uint32_t w = 1u; w < 8u; ++w) mv = fmaxf(mv, s_red[tid + (w << 5u)]);\n\
                     for (int off = 16; off >= 1; off >>= 1) mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, off));\n\
                     if (tid == 0u) s_red[0] = mv;\n\
                 }}\n\
                 __syncthreads();\n\
                 const float row_max = s_red[0];\n\
                 float lsum = 0.0f;\n\
                 for (uint32_t e = tid; e < num_experts; e += 256u) {{\n\
                     const float ex = expf(logits[row_base + e] - row_max);\n\
                     s_scores[e] = ex;\n\
                     lsum += ex;\n\
                 }}\n\
                 s_red[tid] = lsum;\n\
                 __syncthreads();\n\
                 if (tid < 32u) {{\n\
                     float sv = s_red[tid];\n\
                     for (uint32_t w = 1u; w < 8u; ++w) sv += s_red[tid + (w << 5u)];\n\
                     sv = siphon_dsl::warp_sum_f32(sv);\n\
                     if (tid == 0u) s_red[0] = sv;\n\
                 }}\n\
                 __syncthreads();\n\
                 const float inv_sum = 1.0f / (s_red[0] + 9.999999682655225e-21f);\n\
                 for (uint32_t e = tid; e < num_experts; e += 256u) s_scores[e] *= inv_sum;\n\
             }} else {{\n\
                 for (uint32_t e = tid; e < num_experts; e += 256u) {{\n\
                     const float lv = logits[row_base + e];\n\
                     if (scoring_mode == 1u) s_scores[e] = 1.0f / (1.0f + expf(-lv));\n\
                     else {{\n\
                         const float sp = (lv > 20.0f) ? lv : logf(1.0f + expf(lv));\n\
                         s_scores[e] = sqrtf(fmaxf(sp, 0.0f));\n\
                     }}\n\
                 }}\n\
             }}\n\
             for (uint32_t e = tid; e < num_experts; e += 256u) {{\n\
                 const float s = s_scores[e];\n\
                 s_sel[e] = (has_bias != 0u) ? (s + __ldg(bias + e)) : s;\n\
             }}\n\
             __syncthreads();\n\
             if (n_group > 1u && topk_group < n_group) {{\n\
                 const uint32_t gs = num_experts / n_group;\n\
                 if (tid < n_group) {{\n\
                     float b1 = -1.0000000150474662e30f, b2 = -1.0000000150474662e30f;\n\
                     const uint32_t g_base = tid * gs;\n\
                     for (uint32_t j = 0u; j < gs; ++j) {{\n\
                         const float sv = s_sel[g_base + j];\n\
                         if (sv > b1) {{ b2 = b1; b1 = sv; }} else if (sv > b2) {{ b2 = sv; }}\n\
                     }}\n\
                     s_grp[tid] = (gs >= 2u) ? (b1 + b2) : b1;\n\
                     s_grp_ok[tid] = 0u;\n\
                 }}\n\
                 __syncthreads();\n\
                 if (tid == 0u) {{\n\
                     for (uint32_t gk = 0u; gk < topk_group; ++gk) {{\n\
                         float bgv = -3.4028234663852886e38f; uint32_t bgi = 0u;\n\
                         for (uint32_t g = 0u; g < n_group; ++g) {{\n\
                             if (s_grp_ok[g] == 0u && s_grp[g] > bgv) {{ bgv = s_grp[g]; bgi = g; }}\n\
                         }}\n\
                         s_grp_ok[bgi] = 1u;\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
                 for (uint32_t e = tid; e < num_experts; e += 256u) {{\n\
                     if (s_grp_ok[e / gs] == 0u) s_sel[e] = -1.0000000150474662e30f;\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
             float w_sum = 0.0f;\n\
             for (uint32_t k = 0u; k < top_k; ++k) {{\n\
                 float lv = -3.4028234663852886e38f; uint32_t le = 0xffffffffu;\n\
                 for (uint32_t e = tid; e < num_experts; e += 256u) {{\n\
                     const float sv = s_sel[e];\n\
                     if (sv > lv) {{ lv = sv; le = e; }}\n\
                 }}\n\
                 #pragma unroll\n\
                 for (int off = 16; off >= 1; off >>= 1) {{\n\
                     const float ov = __shfl_xor_sync(0xffffffffu, lv, off);\n\
                     const uint32_t oe = __shfl_xor_sync(0xffffffffu, le, off);\n\
                     if (ov > lv || (ov == lv && oe < le)) {{ lv = ov; le = oe; }}\n\
                 }}\n\
                 if ((tid & 31u) == 0u) {{ s_red[tid >> 5u] = lv; s_red_idx[tid >> 5u] = le; }}\n\
                 __syncthreads();\n\
                 if (tid == 0u) {{\n\
                     float bv = s_red[0]; uint32_t be = s_red_idx[0];\n\
                     for (uint32_t w = 1u; w < 8u; ++w) {{\n\
                         const float ov = s_red[w]; const uint32_t oe = s_red_idx[w];\n\
                         if (ov > bv || (ov == bv && oe < be)) {{ bv = ov; be = oe; }}\n\
                     }}\n\
                     const float w_val = s_scores[be];\n\
                     s_sel[be] = -1.0000000150474662e30f;\n\
                     topk_ids[out_base + k] = be;\n\
                     topk_weights[out_base + k] = w_val;\n\
                     w_sum += w_val;\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
             if (tid == 0u) {{\n\
                 const float scale = (renorm != 0u)\n\
                     ? (routed_scaling_factor / (w_sum + 9.999999682655225e-21f))\n\
                     : routed_scaling_factor;\n\
                 for (uint32_t k = 0u; k < top_k; ++k) topk_weights[out_base + k] *= scale;\n\
             }}\n\
         }}\n\
         \n\
         // Fused BF16 4-warp 1-barrier MoE Top-K Router (<= 512 experts, top_k <= 8, n_group == 1)\n\
         // Eliminates separate bf16_to_f32_scale launch and runs 384-expert sqrtsoftplus in ~4.6us (30 regs, 0B spills).\n\
         // Grid: (n_tokens, 1, 1), Block: (128, 1, 1).\n\
         extern \"C\" __global__ __launch_bounds__(128, 4) void laminar_moe_router_group_topk_bf16(\n\
             const __nv_bfloat16* logits,\n\
             const float* __restrict__ bias,\n\
             uint32_t* topk_ids,\n\
             float* topk_weights,\n\
             uint32_t n_tokens,\n\
             uint32_t num_experts,\n\
             uint32_t top_k,\n\
             uint32_t scoring_mode,\n\
             uint32_t has_bias,\n\
             uint32_t renorm,\n\
             float routed_scaling_factor,\n\
             float inv_temp\n\
         ) {{\n\
             const uint32_t tok = blockIdx.x;\n\
             if (tok >= n_tokens || num_experts > 512u || top_k > 8u) return;\n\
             const uint32_t tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;\n\
             const uint64_t row_base = static_cast<uint64_t>(tok) * static_cast<uint64_t>(num_experts);\n\
             const uint64_t out_base = static_cast<uint64_t>(tok) * static_cast<uint64_t>(top_k);\n\
             __shared__ float s_wred[4];\n\
             __shared__ float s_cand_sel[32];\n\
             __shared__ float s_cand_sc[32];\n\
             __shared__ uint32_t s_cand_id[32];\n\
             __shared__ float s_out_w[8];\n\
             float sc[4], sel[4];\n\
             if (scoring_mode == 0u) {{\n\
                 float lmax = -3.4028234663852886e38f;\n\
                 #pragma unroll\n\
                 for (uint32_t i = 0u; i < 4u; ++i) {{\n\
                     const uint32_t e = (wid << 7u) + (i << 5u) + lane;\n\
                     if (e < num_experts) {{\n\
                         const float lv = __bfloat162float(logits[row_base + e]) * inv_temp;\n\
                         sc[i] = lv; lmax = fmaxf(lmax, lv);\n\
                     }} else {{ sc[i] = 0.0f; }}\n\
                 }}\n\
                 #pragma unroll\n\
                 for (int off = 16; off >= 1; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));\n\
                 if (lane == 0u) s_wred[wid] = lmax;\n\
                 __syncthreads();\n\
                 const float row_max = fmaxf(fmaxf(s_wred[0], s_wred[1]), fmaxf(s_wred[2], s_wred[3]));\n\
                 float lsum = 0.0f;\n\
                 #pragma unroll\n\
                 for (uint32_t i = 0u; i < 4u; ++i) {{\n\
                     const uint32_t e = (wid << 7u) + (i << 5u) + lane;\n\
                     if (e < num_experts) {{ sc[i] = expf(sc[i] - row_max); lsum += sc[i]; }}\n\
                 }}\n\
                 lsum = siphon_dsl::warp_sum_f32(lsum);\n\
                 if (lane == 0u) s_wred[wid] = lsum;\n\
                 __syncthreads();\n\
                 const float inv_sum = 1.0f / (s_wred[0] + s_wred[1] + s_wred[2] + s_wred[3] + 9.999999682655225e-21f);\n\
                 #pragma unroll\n\
                 for (uint32_t i = 0u; i < 4u; ++i) {{\n\
                     const uint32_t e = (wid << 7u) + (i << 5u) + lane;\n\
                     if (e < num_experts) {{\n\
                         sc[i] *= inv_sum;\n\
                         sel[i] = (has_bias != 0u) ? (sc[i] + __ldg(bias + e)) : sc[i];\n\
                     }} else {{ sel[i] = -3.4028234663852886e38f; }}\n\
                 }}\n\
             }} else {{\n\
                 #pragma unroll\n\
                 for (uint32_t i = 0u; i < 4u; ++i) {{\n\
                     const uint32_t e = (wid << 7u) + (i << 5u) + lane;\n\
                     if (e < num_experts) {{\n\
                         const float lv = __bfloat162float(logits[row_base + e]) * inv_temp;\n\
                         if (scoring_mode == 1u) {{\n\
                             sc[i] = 1.0f / (1.0f + __expf(-lv));\n\
                         }} else {{\n\
                             const float sp = (lv > 20.0f) ? lv : __logf(1.0f + __expf(lv));\n\
                             sc[i] = sqrtf(fmaxf(sp, 0.0f));\n\
                         }}\n\
                         sel[i] = (has_bias != 0u) ? (sc[i] + __ldg(bias + e)) : sc[i];\n\
                     }} else {{ sc[i] = 0.0f; sel[i] = -3.4028234663852886e38f; }}\n\
                 }}\n\
             }}\n\
             #pragma unroll 1\n\
             for (uint32_t k = 0u; k < top_k; ++k) {{\n\
                 float lv = -3.4028234663852886e38f; uint32_t le = 0xffffffffu;\n\
                 #pragma unroll\n\
                 for (uint32_t i = 0u; i < 4u; ++i) {{\n\
                     const uint32_t e = (wid << 7u) + (i << 5u) + lane;\n\
                     if (e < num_experts && sel[i] > lv) {{ lv = sel[i]; le = e; }}\n\
                 }}\n\
                 #pragma unroll\n\
                 for (int off = 16; off >= 1; off >>= 1) {{\n\
                     const float ov = __shfl_xor_sync(0xffffffffu, lv, off);\n\
                     const uint32_t oe = __shfl_xor_sync(0xffffffffu, le, off);\n\
                     if (ov > lv || (ov == lv && oe < le)) {{ lv = ov; le = oe; }}\n\
                 }}\n\
                 const uint32_t best_e = __shfl_sync(0xffffffffu, le, 0);\n\
                 const float best_sel = __shfl_sync(0xffffffffu, lv, 0);\n\
                 const uint32_t owner_lane = best_e & 31u;\n\
                 const uint32_t owner_slot = (best_e >> 5u) & 3u;\n\
                 float my_w = 0.0f;\n\
                 if (lane == owner_lane && best_e != 0xffffffffu) {{\n\
                     #pragma unroll\n\
                     for (uint32_t i = 0u; i < 4u; ++i) {{\n\
                         if (i == owner_slot) {{ my_w = sc[i]; sel[i] = -3.4028234663852886e38f; }}\n\
                     }}\n\
                 }}\n\
                 const float w_val = __shfl_sync(0xffffffffu, my_w, owner_lane);\n\
                 if (lane == 0u) {{\n\
                     const uint32_t ci = wid * top_k + k;\n\
                     s_cand_sel[ci] = best_sel;\n\
                     s_cand_sc[ci] = w_val;\n\
                     s_cand_id[ci] = best_e;\n\
                 }}\n\
             }}\n\
             __syncthreads();\n\
             if (wid == 0u) {{\n\
                 const uint32_t n_cand = 4u * top_k;\n\
                 float c_sel = (lane < n_cand) ? s_cand_sel[lane] : -3.4028234663852886e38f;\n\
                 const float c_sc = (lane < n_cand) ? s_cand_sc[lane] : 0.0f;\n\
                 const uint32_t c_id = (lane < n_cand) ? s_cand_id[lane] : 0xffffffffu;\n\
                 float w_sum = 0.0f;\n\
                 #pragma unroll 1\n\
                 for (uint32_t k = 0u; k < top_k; ++k) {{\n\
                     float lv = c_sel; uint32_t le = c_id; uint32_t ll = lane;\n\
                     #pragma unroll\n\
                     for (int off = 16; off >= 1; off >>= 1) {{\n\
                         const float ov = __shfl_xor_sync(0xffffffffu, lv, off);\n\
                         const uint32_t oe = __shfl_xor_sync(0xffffffffu, le, off);\n\
                         const uint32_t ol = __shfl_xor_sync(0xffffffffu, ll, off);\n\
                         if (ov > lv || (ov == lv && oe < le)) {{ lv = ov; le = oe; ll = ol; }}\n\
                     }}\n\
                     const uint32_t win_lane = __shfl_sync(0xffffffffu, ll, 0);\n\
                     const uint32_t win_id = __shfl_sync(0xffffffffu, le, 0);\n\
                     const float win_w = __shfl_sync(0xffffffffu, c_sc, win_lane);\n\
                     if (lane == win_lane) c_sel = -3.4028234663852886e38f;\n\
                     if (lane == 0u) {{\n\
                         topk_ids[out_base + k] = win_id;\n\
                         s_out_w[k] = win_w;\n\
                         w_sum += win_w;\n\
                     }}\n\
                 }}\n\
                 if (lane == 0u) {{\n\
                     const float scale = (renorm != 0u)\n\
                         ? (routed_scaling_factor / (w_sum + 9.999999682655225e-21f))\n\
                         : routed_scaling_factor;\n\
                     for (uint32_t k = 0u; k < top_k; ++k) topk_weights[out_base + k] = s_out_w[k] * scale;\n\
                 }}\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

/// Emits companion `laminar_indexer_score_bf16_mma`: fused BF16 Tensor Core (`m16n8k16`)
/// ReLU-weighted sparse indexer scoring (`16` queries x `32` keys/CTA, `128` threads).
///
/// Grid: `(kv_len.div_ceil(32), n_tokens.div_ceil(16), 1)`, Block: `(128, 1, 1)`.
/// Requires `head_dim <= 128 && head_dim % 16 == 0`.
pub(super) fn emit_indexer_score_bf16_mma_cuda(out: &mut String) {
    let _ = writeln!(
        out,
        "\n// Fused BF16 Tensor Core (m16n8k16) Sparse Indexer Scoring (16q x 32k per CTA)\n\
         extern \"C\" __global__ __launch_bounds__(128, 4) void laminar_indexer_score_bf16_mma(\n\
             const __nv_bfloat16* __restrict__ q,\n\
             const __nv_bfloat16* __restrict__ k,\n\
             const float* __restrict__ weights,\n\
             float* __restrict__ scores_out,\n\
             uint32_t n_tokens,\n\
             uint32_t n_heads,\n\
             uint32_t head_dim,\n\
             uint32_t kv_len\n\
         ) {{\n\
             #if __CUDA_ARCH__ >= 800\n\
             const uint32_t s0 = blockIdx.x * 32u;\n\
             const uint32_t t0 = blockIdx.y * 16u;\n\
             if (s0 >= kv_len || t0 >= n_tokens) return;\n\
             const uint32_t tid = threadIdx.x, wid = tid >> 5u, lane = tid & 31u;\n\
             const uint32_t gid = lane >> 2u, tig = lane & 3u;\n\
             __shared__ __nv_bfloat16 s_k[32][128];\n\
             __shared__ __nv_bfloat16 s_q[16][128];\n\
             __shared__ float s_w[16];\n\
             const uint32_t d_u4 = head_dim >> 3u;\n\
             const uint32_t k_vecs = 32u * d_u4;\n\
             for (uint32_t idx = tid; idx < k_vecs; idx += 128u) {{\n\
                 const uint32_t r = idx / d_u4, c = idx % d_u4;\n\
                 const uint32_t gs = s0 + r;\n\
                 *reinterpret_cast<uint4*>(&s_k[r][c << 3u]) = (gs < kv_len)\n\
                     ? __ldg(reinterpret_cast<const uint4*>(k + static_cast<uint64_t>(gs) * head_dim + (c << 3u)))\n\
                     : make_uint4(0u, 0u, 0u, 0u);\n\
             }}\n\
             __syncthreads();\n\
             float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;\n\
             const uint32_t q_vecs = 16u * d_u4;\n\
             const uint32_t s_row = wid * 8u + gid;\n\
             for (uint32_t h = 0u; h < n_heads; ++h) {{\n\
                 for (uint32_t idx = tid; idx < q_vecs; idx += 128u) {{\n\
                     const uint32_t r = idx / d_u4, c = idx % d_u4;\n\
                     const uint32_t gt = t0 + r;\n\
                     *reinterpret_cast<uint4*>(&s_q[r][c << 3u]) = (gt < n_tokens)\n\
                         ? __ldg(reinterpret_cast<const uint4*>(q + (static_cast<uint64_t>(gt) * n_heads + h) * head_dim + (c << 3u)))\n\
                         : make_uint4(0u, 0u, 0u, 0u);\n\
                 }}\n\
                 if (tid < 16u) {{\n\
                     const uint32_t gt = t0 + tid;\n\
                     s_w[tid] = (gt < n_tokens) ? __ldg(weights + static_cast<uint64_t>(gt) * n_heads + h) : 0.0f;\n\
                 }}\n\
                 __syncthreads();\n\
                 float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;\n\
                 #pragma unroll 1\n\
                 for (uint32_t kk = 0u; kk < head_dim; kk += 16u) {{\n\
                     const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[gid][kk + tig * 2u]);\n\
                     const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[gid + 8u][kk + tig * 2u]);\n\
                     const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[gid][kk + 8u + tig * 2u]);\n\
                     const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[gid + 8u][kk + 8u + tig * 2u]);\n\
                     const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[s_row][kk + tig * 2u]);\n\
                     const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[s_row][kk + 8u + tig * 2u]);\n\
                     asm volatile(\n\
                         \"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 \"\n\
                         \"{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\\n\"\n\
                         : \"+f\"(d0), \"+f\"(d1), \"+f\"(d2), \"+f\"(d3)\n\
                         : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1)\n\
                     );\n\
                 }}\n\
                 const float w0 = s_w[gid], w1 = s_w[gid + 8u];\n\
                 tot0 = fmaf(fmaxf(d0, 0.0f), w0, tot0);\n\
                 tot1 = fmaf(fmaxf(d1, 0.0f), w0, tot1);\n\
                 tot2 = fmaf(fmaxf(d2, 0.0f), w1, tot2);\n\
                 tot3 = fmaf(fmaxf(d3, 0.0f), w1, tot3);\n\
                 __syncthreads();\n\
             }}\n\
             const uint32_t sc0 = s0 + wid * 8u + tig * 2u;\n\
             const uint32_t tr0 = t0 + gid, tr1 = t0 + gid + 8u;\n\
             if (tr0 < n_tokens) {{\n\
                 if (sc0 < kv_len) scores_out[static_cast<uint64_t>(tr0) * kv_len + sc0] = tot0;\n\
                 if (sc0 + 1u < kv_len) scores_out[static_cast<uint64_t>(tr0) * kv_len + sc0 + 1u] = tot1;\n\
             }}\n\
             if (tr1 < n_tokens) {{\n\
                 if (sc0 < kv_len) scores_out[static_cast<uint64_t>(tr1) * kv_len + sc0] = tot2;\n\
                 if (sc0 + 1u < kv_len) scores_out[static_cast<uint64_t>(tr1) * kv_len + sc0 + 1u] = tot3;\n\
             }}\n\
             #endif\n\
         }}"
    );
}

/// Emits companion `laminar_sparse_kv_attn_sink_bf16_mma`: fused BF16 Tensor Core (`m16n8k16`)
/// MQA sparse KV attention with learnable sink (`16` Q heads x `1` query token per CTA, `8` warps,
/// `0B` spills, `80` regs, `42.2 KiB` SMEM, padded stride `520` for zero bank conflicts).
///
/// Grid: `(n_heads.div_ceil(16), n_tokens, 1)`, Block: `(256, 1, 1)`.
/// Requires `head_dim <= 512 && head_dim % 64 == 0 && head_dim >= 64`.
#[expect(
    clippy::too_many_lines,
    reason = "emits fused BF16 TC MQA sparse attention kernel with online softmax and sink"
)]
pub(super) fn emit_sparse_kv_attn_sink_bf16_mma_cuda(out: &mut String) {
    let _ = writeln!(
        out,
        "\n// Fused BF16 Tensor Core (m16n8k16) MQA Sparse KV Attention with Sink (16h x 1q / CTA)\n\
         extern \"C\" __global__ __launch_bounds__(256, 2) void laminar_sparse_kv_attn_sink_bf16_mma(\n\
             const __nv_bfloat16* __restrict__ q,\n\
             const __nv_bfloat16* __restrict__ kv,\n\
             const int32_t* __restrict__ topk_idxs,\n\
             const float* __restrict__ attn_sink,\n\
             __nv_bfloat16* __restrict__ out,\n\
             uint32_t n_tokens,\n\
             uint32_t n_heads,\n\
             uint32_t head_dim,\n\
             uint32_t kv_len,\n\
             uint32_t max_k,\n\
             float softmax_scale\n\
         ) {{\n\
             #if __CUDA_ARCH__ >= 800\n\
             const uint32_t t = blockIdx.y;\n\
             const uint32_t h0 = blockIdx.x * 16u;\n\
             if (t >= n_tokens || h0 >= n_heads) return;\n\
             const uint32_t tid = threadIdx.x;\n\
             const uint32_t wid = tid >> 5u;\n\
             const uint32_t lane = tid & 31u;\n\
             const uint32_t gid = lane >> 2u;\n\
             const uint32_t tig = lane & 3u;\n\
             constexpr uint32_t S_STRIDE = 520u;\n\
             __shared__ __nv_bfloat16 s_q[16][S_STRIDE];\n\
             __shared__ __nv_bfloat16 s_kv[16][S_STRIDE];\n\
             __shared__ float s_part[8][16][16];\n\
             __shared__ __nv_bfloat16 s_p[16][16];\n\
             __shared__ float s_m[16];\n\
             __shared__ float s_l[16];\n\
             __shared__ float s_rescale[16];\n\
             __shared__ int32_t s_idx[16];\n\
             const uint32_t q_u4_per_row = head_dim >> 3u;\n\
             const uint32_t total_u4 = 16u * q_u4_per_row;\n\
             const uint64_t q_tok_base = static_cast<uint64_t>(t) * n_heads * head_dim;\n\
             for (uint32_t idx = tid; idx < total_u4; idx += 256u) {{\n\
                 const uint32_t r = idx / q_u4_per_row;\n\
                 const uint32_t c8 = idx % q_u4_per_row;\n\
                 uint4 v = make_uint4(0u, 0u, 0u, 0u);\n\
                 if (h0 + r < n_heads) {{\n\
                     v = *reinterpret_cast<const uint4*>(\n\
                         q + q_tok_base + static_cast<uint64_t>(h0 + r) * head_dim + c8 * 8u);\n\
                 }}\n\
                 *reinterpret_cast<uint4*>(&s_q[r][c8 * 8u]) = v;\n\
             }}\n\
             if (tid < 16u) {{\n\
                 const float sink = (h0 + tid < n_heads) ? attn_sink[h0 + tid] : -1e30f;\n\
                 s_m[tid] = sink;\n\
                 s_l[tid] = 1.0f;\n\
                 s_rescale[tid] = 1.0f;\n\
             }}\n\
             __syncthreads();\n\
             const uint32_t d_per_warp = head_dim >> 3u;\n\
             const uint32_t warp_d0 = wid * d_per_warp;\n\
             const uint32_t warp_ntiles = d_per_warp >> 3u;\n\
             const uint32_t warp_k_steps = d_per_warp >> 4u;\n\
             float acc[8][4];\n\
             #pragma unroll\n\
             for (int nt = 0; nt < 8; ++nt) {{\n\
                 acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;\n\
             }}\n\
             const int32_t* idx_row = topk_idxs + static_cast<uint64_t>(t) * max_k;\n\
             for (uint32_t kv0 = 0u; kv0 < max_k; kv0 += 16u) {{\n\
                 if (tid < 16u) {{\n\
                     int32_t ki = (kv0 + tid < max_k) ? idx_row[kv0 + tid] : -1;\n\
                     if (ki < 0 || static_cast<uint32_t>(ki) >= kv_len) ki = -1;\n\
                     s_idx[tid] = ki;\n\
                 }}\n\
                 __syncthreads();\n\
                 uint32_t valid_mask = 0u;\n\
                 #pragma unroll\n\
                 for (uint32_t j = 0u; j < 16u; ++j) if (s_idx[j] >= 0) valid_mask |= (1u << j);\n\
                 if (valid_mask == 0u) continue;\n\
                 for (uint32_t idx = tid; idx < total_u4; idx += 256u) {{\n\
                     const uint32_t r = idx / q_u4_per_row;\n\
                     const uint32_t c8 = idx % q_u4_per_row;\n\
                     const int32_t ki = s_idx[r];\n\
                     uint4 v = make_uint4(0u, 0u, 0u, 0u);\n\
                     if (ki >= 0) {{\n\
                         v = *reinterpret_cast<const uint4*>(kv + static_cast<uint64_t>(ki) * head_dim + c8 * 8u);\n\
                     }}\n\
                     *reinterpret_cast<uint4*>(&s_kv[r][c8 * 8u]) = v;\n\
                 }}\n\
                 __syncthreads();\n\
                 float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;\n\
                 float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;\n\
                 #pragma unroll\n\
                 for (uint32_t ks = 0u; ks < 4u; ++ks) {{\n\
                     if (ks < warp_k_steps) {{\n\
                         const uint32_t d0 = warp_d0 + ks * 16u;\n\
                         uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[gid][d0 + tig * 2u]);\n\
                         uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[gid + 8u][d0 + tig * 2u]);\n\
                         uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[gid][d0 + 8u + tig * 2u]);\n\
                         uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[gid + 8u][d0 + 8u + tig * 2u]);\n\
                         uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_kv[gid][d0 + tig * 2u]);\n\
                         uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_kv[gid][d0 + 8u + tig * 2u]);\n\
                         asm volatile(\n\
                             \"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 \"\n\
                             \"{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\\n\"\n\
                             : \"+f\"(s0_0), \"+f\"(s0_1), \"+f\"(s0_2), \"+f\"(s0_3)\n\
                             : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b00), \"r\"(b01)\n\
                         );\n\
                         uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_kv[gid + 8u][d0 + tig * 2u]);\n\
                         uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_kv[gid + 8u][d0 + 8u + tig * 2u]);\n\
                         asm volatile(\n\
                             \"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 \"\n\
                             \"{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\\n\"\n\
                             : \"+f\"(s1_0), \"+f\"(s1_1), \"+f\"(s1_2), \"+f\"(s1_3)\n\
                             : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b10), \"r\"(b11)\n\
                         );\n\
                     }}\n\
                 }}\n\
                 s_part[wid][gid][tig * 2u]           = s0_0;\n\
                 s_part[wid][gid][tig * 2u + 1u]      = s0_1;\n\
                 s_part[wid][gid + 8u][tig * 2u]      = s0_2;\n\
                 s_part[wid][gid + 8u][tig * 2u + 1u] = s0_3;\n\
                 s_part[wid][gid][8u + tig * 2u]           = s1_0;\n\
                 s_part[wid][gid][8u + tig * 2u + 1u]      = s1_1;\n\
                 s_part[wid][gid + 8u][8u + tig * 2u]      = s1_2;\n\
                 s_part[wid][gid + 8u][8u + tig * 2u + 1u] = s1_3;\n\
                 __syncthreads();\n\
                 {{\n\
                     const uint32_t hh = tid >> 4u;\n\
                     const uint32_t jj = tid & 15u;\n\
                     float v = -1e30f;\n\
                     if (s_idx[jj] >= 0) {{\n\
                         float sum = ((s_part[0][hh][jj] + s_part[1][hh][jj]) + (s_part[2][hh][jj] + s_part[3][hh][jj]))\n\
                                   + ((s_part[4][hh][jj] + s_part[5][hh][jj]) + (s_part[6][hh][jj] + s_part[7][hh][jj]));\n\
                         v = sum * softmax_scale;\n\
                     }}\n\
                     float m_tile = v;\n\
                     m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 8));\n\
                     m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 4));\n\
                     m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 2));\n\
                     m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 1));\n\
                     const float m_old = s_m[hh];\n\
                     const float m_new = fmaxf(m_old, m_tile);\n\
                     const float p = (s_idx[jj] >= 0) ? __expf(v - m_new) : 0.0f;\n\
                     s_p[hh][jj] = __float2bfloat16_rn(p);\n\
                     float l_tile = p;\n\
                     l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 8);\n\
                     l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 4);\n\
                     l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 2);\n\
                     l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 1);\n\
                     if (jj == 0u) {{\n\
                         const float alpha = __expf(m_old - m_new);\n\
                         s_m[hh] = m_new;\n\
                         s_l[hh] = s_l[hh] * alpha + l_tile;\n\
                         s_rescale[hh] = alpha;\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
                 const float r_lo = s_rescale[gid];\n\
                 const float r_hi = s_rescale[gid + 8u];\n\
                 uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[gid][tig * 2u]);\n\
                 uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8u][tig * 2u]);\n\
                 uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[gid][8u + tig * 2u]);\n\
                 uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[gid + 8u][8u + tig * 2u]);\n\
                 #pragma unroll\n\
                 for (uint32_t nt = 0u; nt < 8u; ++nt) {{\n\
                     if (nt < warp_ntiles) {{\n\
                         acc[nt][0] *= r_lo; acc[nt][1] *= r_lo;\n\
                         acc[nt][2] *= r_hi; acc[nt][3] *= r_hi;\n\
                         const uint32_t col = warp_d0 + nt * 8u + gid;\n\
                         uint16_t v0 = __bfloat16_as_ushort(s_kv[tig * 2u][col]);\n\
                         uint16_t v1 = __bfloat16_as_ushort(s_kv[tig * 2u + 1u][col]);\n\
                         uint16_t v2 = __bfloat16_as_ushort(s_kv[8u + tig * 2u][col]);\n\
                         uint16_t v3 = __bfloat16_as_ushort(s_kv[8u + tig * 2u + 1u][col]);\n\
                         uint32_t b0 = static_cast<uint32_t>(v0) | (static_cast<uint32_t>(v1) << 16u);\n\
                         uint32_t b1 = static_cast<uint32_t>(v2) | (static_cast<uint32_t>(v3) << 16u);\n\
                         asm volatile(\n\
                             \"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 \"\n\
                             \"{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\\n\"\n\
                             : \"+f\"(acc[nt][0]), \"+f\"(acc[nt][1]), \"+f\"(acc[nt][2]), \"+f\"(acc[nt][3])\n\
                             : \"r\"(pa0), \"r\"(pa1), \"r\"(pa2), \"r\"(pa3), \"r\"(b0), \"r\"(b1)\n\
                         );\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
             const float inv_lo = 1.0f / fmaxf(s_l[gid], 1e-20f);\n\
             const float inv_hi = 1.0f / fmaxf(s_l[gid + 8u], 1e-20f);\n\
             const uint32_t h_lo = h0 + gid;\n\
             const uint32_t h_hi = h0 + gid + 8u;\n\
             const uint64_t out_tok_base = static_cast<uint64_t>(t) * n_heads * head_dim;\n\
             #pragma unroll\n\
             for (uint32_t nt = 0u; nt < 8u; ++nt) {{\n\
                 if (nt < warp_ntiles) {{\n\
                     const uint32_t c0 = warp_d0 + nt * 8u + tig * 2u;\n\
                     if (h_lo < n_heads) {{\n\
                         *reinterpret_cast<__nv_bfloat162*>(out + out_tok_base + static_cast<uint64_t>(h_lo) * head_dim + c0) =\n\
                             __floats2bfloat162_rn(acc[nt][0] * inv_lo, acc[nt][1] * inv_lo);\n\
                     }}\n\
                     if (h_hi < n_heads) {{\n\
                         *reinterpret_cast<__nv_bfloat162*>(out + out_tok_base + static_cast<uint64_t>(h_hi) * head_dim + c0) =\n\
                             __floats2bfloat162_rn(acc[nt][2] * inv_hi, acc[nt][3] * inv_hi);\n\
                     }}\n\
                 }}\n\
             }}\n\
             #endif\n\
         }}"
    );
}

/// Emits `uint4`-vectorized `laminar_gemm_bf16_small_n` (exact 2x4 grid ABI) AND companion
/// `laminar_gemm_bf16_small_n_t8` (8 warps/CTA, 1 output row/CTA, `T_TILE=8`, streaming `W` ONCE
/// in 16-byte `uint4` loads across all `M <= 8` tokens for high SM utilization on mHC / router GEMMs).
#[expect(
    clippy::too_many_lines,
    reason = "emits vectorized small-N BF16 GEMM plus 8-token companion kernel"
)]
pub(super) fn emit_gemm_bf16_small_n_cuda(out: &mut String, sym: &str) -> [u32; 3] {
    let _ = writeln!(
        out,
        "\n// Vectorized uint4 BF16 Small-N GEMM (exact 4-col x 2-row CTA ABI) + T_TILE=8 companion\n\
         static __device__ __forceinline__ float small_n_dot8_u4(uint4 xv, uint4 wv) {{\n\
             float s0 = siphon_dsl::bf16_lo(xv.x) * siphon_dsl::bf16_lo(wv.x);\n\
             float s1 = siphon_dsl::bf16_hi(xv.x) * siphon_dsl::bf16_hi(wv.x);\n\
             s0 = fmaf(siphon_dsl::bf16_lo(xv.y), siphon_dsl::bf16_lo(wv.y), s0);\n\
             s1 = fmaf(siphon_dsl::bf16_hi(xv.y), siphon_dsl::bf16_hi(wv.y), s1);\n\
             s0 = fmaf(siphon_dsl::bf16_lo(xv.z), siphon_dsl::bf16_lo(wv.z), s0);\n\
             s1 = fmaf(siphon_dsl::bf16_hi(xv.z), siphon_dsl::bf16_hi(wv.z), s1);\n\
             s0 = fmaf(siphon_dsl::bf16_lo(xv.w), siphon_dsl::bf16_lo(wv.w), s0);\n\
             s1 = fmaf(siphon_dsl::bf16_hi(xv.w), siphon_dsl::bf16_hi(wv.w), s1);\n\
             return s0 + s1;\n\
         }}\n\
         extern \"C\" __global__ __launch_bounds__(256, 4) void {sym}(\n\
             const __nv_bfloat16* __restrict__ x,\n\
             const __nv_bfloat16* __restrict__ w,\n\
             __nv_bfloat16* __restrict__ y,\n\
             uint32_t m,\n\
             uint32_t n,\n\
             uint32_t k\n\
         ) {{\n\
             const uint32_t n0 = blockIdx.x * 4u;\n\
             const uint32_t m0 = blockIdx.y * 2u;\n\
             if (n0 >= n || m0 >= m) return;\n\
             const uint32_t tid = threadIdx.x;\n\
             const uint32_t wid = tid >> 5u;\n\
             const uint32_t lane = tid & 31u;\n\
             const uint64_t k_u64 = static_cast<uint64_t>(k);\n\
             const uint64_t x0_base = static_cast<uint64_t>(m0) * k_u64;\n\
             const uint64_t x1_base = static_cast<uint64_t>((m0 + 1u < m) ? (m0 + 1u) : (m - 1u)) * k_u64;\n\
             const uint64_t w0_base = static_cast<uint64_t>(n0) * k_u64;\n\
             const uint64_t w1_base = static_cast<uint64_t>((n0 + 1u < n) ? (n0 + 1u) : (n - 1u)) * k_u64;\n\
             const uint64_t w2_base = static_cast<uint64_t>((n0 + 2u < n) ? (n0 + 2u) : (n - 1u)) * k_u64;\n\
             const uint64_t w3_base = static_cast<uint64_t>((n0 + 3u < n) ? (n0 + 3u) : (n - 1u)) * k_u64;\n\
             float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;\n\
             float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;\n\
             if ((k & 7u) == 0u) {{\n\
                 const uint32_t k8 = k >> 3u;\n\
                 const uint4* x0_4 = reinterpret_cast<const uint4*>(x + x0_base);\n\
                 const uint4* x1_4 = reinterpret_cast<const uint4*>(x + x1_base);\n\
                 const uint4* w0_4 = reinterpret_cast<const uint4*>(w + w0_base);\n\
                 const uint4* w1_4 = reinterpret_cast<const uint4*>(w + w1_base);\n\
                 const uint4* w2_4 = reinterpret_cast<const uint4*>(w + w2_base);\n\
                 const uint4* w3_4 = reinterpret_cast<const uint4*>(w + w3_base);\n\
                 for (uint32_t c = tid; c < k8; c += 256u) {{\n\
                     const uint4 xv0 = __ldg(x0_4 + c);\n\
                     const uint4 xv1 = __ldg(x1_4 + c);\n\
                     const uint4 wv0 = __ldg(w0_4 + c);\n\
                     a00 += small_n_dot8_u4(xv0, wv0); a10 += small_n_dot8_u4(xv1, wv0);\n\
                     const uint4 wv1 = __ldg(w1_4 + c);\n\
                     a01 += small_n_dot8_u4(xv0, wv1); a11 += small_n_dot8_u4(xv1, wv1);\n\
                     const uint4 wv2 = __ldg(w2_4 + c);\n\
                     a02 += small_n_dot8_u4(xv0, wv2); a12 += small_n_dot8_u4(xv1, wv2);\n\
                     const uint4 wv3 = __ldg(w3_4 + c);\n\
                     a03 += small_n_dot8_u4(xv0, wv3); a13 += small_n_dot8_u4(xv1, wv3);\n\
                 }}\n\
             }} else {{\n\
                 for (uint32_t c = tid; c < k; c += 256u) {{\n\
                     const float xv0 = __bfloat162float(x[x0_base + c]);\n\
                     const float xv1 = __bfloat162float(x[x1_base + c]);\n\
                     const float wv0 = __bfloat162float(w[w0_base + c]);\n\
                     a00 = fmaf(xv0, wv0, a00); a10 = fmaf(xv1, wv0, a10);\n\
                     const float wv1 = __bfloat162float(w[w1_base + c]);\n\
                     a01 = fmaf(xv0, wv1, a01); a11 = fmaf(xv1, wv1, a11);\n\
                     const float wv2 = __bfloat162float(w[w2_base + c]);\n\
                     a02 = fmaf(xv0, wv2, a02); a12 = fmaf(xv1, wv2, a12);\n\
                     const float wv3 = __bfloat162float(w[w3_base + c]);\n\
                     a03 = fmaf(xv0, wv3, a03); a13 = fmaf(xv1, wv3, a13);\n\
                 }}\n\
             }}\n\
             __shared__ float s_w[8][8];\n\
             float v[8] = {{a00, a01, a02, a03, a10, a11, a12, a13}};\n\
             #pragma unroll\n\
             for (int i = 0; i < 8; ++i) {{\n\
                 v[i] = siphon_dsl::warp_sum_f32(v[i]);\n\
                 if (lane == 0u) s_w[wid][i] = v[i];\n\
             }}\n\
             __syncthreads();\n\
             if (tid < 8u) {{\n\
                 float sum = s_w[0][tid] + s_w[1][tid] + s_w[2][tid] + s_w[3][tid]\n\
                           + s_w[4][tid] + s_w[5][tid] + s_w[6][tid] + s_w[7][tid];\n\
                 const uint32_t rm = m0 + (tid >> 2u);\n\
                 const uint32_t rn = n0 + (tid & 3u);\n\
                 if (rm < m && rn < n) y[static_cast<uint64_t>(rm) * n + rn] = __float2bfloat16_rn(sum);\n\
             }}\n\
         }}\n\
         \n\
         // High-SM-occupancy T_TILE=8 BF16 Small-N GEMM: Grid (n, (m+7)/8, 1), Block (256, 1, 1).\n\
         // Reads W[out_n, :] ONCE in coalesced uint4 loads across up to 8 tokens.\n\
         extern \"C\" __global__ __launch_bounds__(256, 4) void {sym}_t8(\n\
             const __nv_bfloat16* __restrict__ x,\n\
             const __nv_bfloat16* __restrict__ w,\n\
             __nv_bfloat16* __restrict__ y,\n\
             uint32_t m,\n\
             uint32_t n,\n\
             uint32_t k\n\
         ) {{\n\
             const uint32_t out_n = blockIdx.x;\n\
             const uint32_t t_base = blockIdx.y * 8u;\n\
             if (out_n >= n || t_base >= m) return;\n\
             const uint32_t n_tok = (m - t_base < 8u) ? (m - t_base) : 8u;\n\
             const uint32_t tid = threadIdx.x;\n\
             const uint32_t wid = tid >> 5u;\n\
             const uint32_t lane = tid & 31u;\n\
             const uint32_t k8 = k >> 3u;\n\
             const uint4* w_row = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(out_n) * k);\n\
             const uint4* x_base = reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(t_base) * k);\n\
             float acc[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};\n\
             for (uint32_t c = tid; c < k8; c += 256u) {{\n\
                 uint4 wv;\n\
                 asm volatile(\"ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {{%0, %1, %2, %3}}, [%4];\"\n\
                              : \"=r\"(wv.x), \"=r\"(wv.y), \"=r\"(wv.z), \"=r\"(wv.w)\n\
                              : \"l\"(w_row + c));\n\
                 #pragma unroll\n\
                 for (uint32_t t = 0u; t < 8u; ++t) {{\n\
                     if (t < n_tok) {{\n\
                         const uint4 xv = __ldg(x_base + static_cast<uint64_t>(t) * k8 + c);\n\
                         acc[t] += small_n_dot8_u4(xv, wv);\n\
                     }}\n\
                 }}\n\
             }}\n\
             __shared__ float s_w[8][8];\n\
             #pragma unroll\n\
             for (uint32_t t = 0u; t < 8u; ++t) {{\n\
                 if (t < n_tok) {{\n\
                     const float ws = siphon_dsl::warp_sum_f32(acc[t]);\n\
                     if (lane == 0u) s_w[wid][t] = ws;\n\
                 }}\n\
             }}\n\
             __syncthreads();\n\
             if (tid < n_tok) {{\n\
                 const float tot = s_w[0][tid] + s_w[1][tid] + s_w[2][tid] + s_w[3][tid]\n\
                                 + s_w[4][tid] + s_w[5][tid] + s_w[6][tid] + s_w[7][tid];\n\
                 y[static_cast<uint64_t>(t_base + tid) * n + out_n] = __float2bfloat16_rn(tot);\n\
             }}\n\
         }}"
    );
    [256, 1, 1]
}
