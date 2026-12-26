//! Zero-overhead CUDA C++ lowering for [`crate::dsl::attention_ir::AttentionSpec`].
//!
//! Lowers all 6 [`AttentionOp`] families (`QkNormKvAppend`, `GqaAttn`, `GqaSplitk`,
//! `SplitkReduce`, `DsaKvAppend`, `MqaAttn`) across `SingleSlot` and `BatchedIndirect` modes and
//! `{Bf16, F16, Fp8E4m3, Nvfp4}` KV cache encodings while preserving:
//! - Exact 4-warp 16-Q-head `mma.sync.aligned.m16n8k16` Tensor Core FlashAttention & NVFP4
//!   FlashDecoding hot loops (`0B` stack frame, `0B` register spills on `sm_120a` & `sm_89`).
//! - Shared core device helpers between single-slot and indirect batched kernels.
//! - Exact C/CUDA entry symbol names and parameter ABIs.

use std::fmt::Write as _;

use crate::dsl::{
    attention_ir::{AttentionBatchMode, AttentionOp, AttentionSpec},
    lower_cuda::{cuda_launch_attrs, format_cuda_tile_signature},
    schedule::TargetArch,
    spec::{KernelProgram, QuantEncoding},
};

/// Shared CUDA device helpers for `AttentionSpec` (emitted once per TU when any
/// `KernelBody::AttentionDesc` kernel is present).
const ATTENTION_CUDA_PRELUDE: &str = r"namespace laminar_attn_cuda {

// GQA-grouped (<=16 Q heads sharing 1 KV head, head_dim=128) FlashAttention inner Q@K^T + online softmax step.
// k_smem_base points to a swizzled [16, 128] bf16 tile (16 rows x 16 uint4s, col_swiz = c ^ (r & 7)).
__device__ __forceinline__ void gqa16_qk_softmax_step(
    const uint32_t (&q_frag)[8][4],
    uint32_t k_smem_base,
    uint32_t valid_cnt,
    float scale,
    float& m_run0,
    float& m_run1,
    float& l_run0,
    float& l_run1,
    float (&o_acc)[16][4],
    uint32_t (&p_frag)[4],
    uint32_t lane
) {
    const uint32_t t = lane & 3u;
    const uint32_t r0 = lane & 7u;
    const uint32_t r1 = 8u + r0;
    const uint32_t c_half = (lane >> 3u) & 1u;

    float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        const uint32_t c_swiz = (2u * ks + c_half) ^ r0;
        uint32_t kb0[2], kb1[2];
        siphon_dsl::ldmatrix_x2_smem(kb0, k_smem_base + (r0 * 16u + c_swiz) * 16u);
        siphon_dsl::ldmatrix_x2_smem(kb1, k_smem_base + (r1 * 16u + c_swiz) * 16u);
        siphon_dsl::mma_bf16_m16n8k16(s0, q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3], kb0[0], kb0[1]);
        siphon_dsl::mma_bf16_m16n8k16(s1, q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3], kb1[0], kb1[1]);
    }

    const bool v00 = (2u * t + 0u) < valid_cnt;
    const bool v01 = (2u * t + 1u) < valid_cnt;
    const bool v10 = (8u + 2u * t + 0u) < valid_cnt;
    const bool v11 = (8u + 2u * t + 1u) < valid_cnt;
    s0[0] = v00 ? (s0[0] * scale) : -1e30f;
    s0[1] = v01 ? (s0[1] * scale) : -1e30f;
    s0[2] = v00 ? (s0[2] * scale) : -1e30f;
    s0[3] = v01 ? (s0[3] * scale) : -1e30f;
    s1[0] = v10 ? (s1[0] * scale) : -1e30f;
    s1[1] = v11 ? (s1[1] * scale) : -1e30f;
    s1[2] = v10 ? (s1[2] * scale) : -1e30f;
    s1[3] = v11 ? (s1[3] * scale) : -1e30f;

    float rmax0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
    rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
    float rmax1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
    rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

    const float m_new0 = fmaxf(m_run0, rmax0);
    const float m_new1 = fmaxf(m_run1, rmax1);
    const float alpha0 = __expf(m_run0 - m_new0);
    const float alpha1 = __expf(m_run1 - m_new1);

    const float p00 = v00 ? __expf(s0[0] - m_new0) : 0.0f;
    const float p01 = v01 ? __expf(s0[1] - m_new0) : 0.0f;
    const float p02 = v00 ? __expf(s0[2] - m_new1) : 0.0f;
    const float p03 = v01 ? __expf(s0[3] - m_new1) : 0.0f;
    const float p10 = v10 ? __expf(s1[0] - m_new0) : 0.0f;
    const float p11 = v11 ? __expf(s1[1] - m_new0) : 0.0f;
    const float p12 = v10 ? __expf(s1[2] - m_new1) : 0.0f;
    const float p13 = v11 ? __expf(s1[3] - m_new1) : 0.0f;

    float rsum0 = (p00 + p01) + (p10 + p11);
    rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
    rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
    float rsum1 = (p02 + p03) + (p12 + p13);
    rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
    rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);

    l_run0 = fmaf(l_run0, alpha0, rsum0);
    l_run1 = fmaf(l_run1, alpha1, rsum1);
    m_run0 = m_new0;
    m_run1 = m_new1;

    #pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        o_acc[dt][0] *= alpha0;
        o_acc[dt][1] *= alpha0;
        o_acc[dt][2] *= alpha1;
        o_acc[dt][3] *= alpha1;
    }

    p_frag[0] = siphon_dsl::pack_bf16x2(p00, p01);
    p_frag[1] = siphon_dsl::pack_bf16x2(p02, p03);
    p_frag[2] = siphon_dsl::pack_bf16x2(p10, p11);
    p_frag[3] = siphon_dsl::pack_bf16x2(p12, p13);
}

// GQA-grouped FlashAttention inner O += P @ V step using ldmatrix.x2.trans + mma.m16n8k16.
__device__ __forceinline__ void gqa16_pv_step(
    const uint32_t (&p_frag)[4],
    uint32_t v_smem_base,
    float (&o_acc)[16][4],
    uint32_t lane
) {
    const uint32_t vr = lane & 15u;
    const uint32_t vr_swiz = vr & 7u;
    #pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        uint32_t vb[2];
        const uint32_t vc = dt ^ vr_swiz;
        siphon_dsl::ldmatrix_x2_trans_smem(vb, v_smem_base + (vr * 16u + vc) * 16u);
        siphon_dsl::mma_bf16_m16n8k16(o_acc[dt], p_frag[0], p_frag[1], p_frag[2], p_frag[3], vb[0], vb[1]);
    }
}

__device__ __forceinline__ void gqa16_load_q_reg(
    const __nv_bfloat16* __restrict__ q_base,
    uint32_t gqa,
    uint32_t lane,
    uint32_t (&q_frag)[8][4]
) {
    const uint32_t g = lane >> 2u;
    const uint32_t t = lane & 3u;
    const bool v0 = (g < gqa);
    const bool v1 = ((g + 8u) < gqa);
    const uint32_t* q0_u32 = reinterpret_cast<const uint32_t*>(q_base + static_cast<uint64_t>(v0 ? g : 0u) * 128u);
    const uint32_t* q1_u32 = reinterpret_cast<const uint32_t*>(q_base + static_cast<uint64_t>(v1 ? (g + 8u) : 0u) * 128u);
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        const uint32_t d_u32 = ks * 8u + t;
        q_frag[ks][0] = v0 ? q0_u32[d_u32] : 0u;
        q_frag[ks][1] = v1 ? q1_u32[d_u32] : 0u;
        q_frag[ks][2] = v0 ? q0_u32[d_u32 + 4u] : 0u;
        q_frag[ks][3] = v1 ? q1_u32[d_u32 + 4u] : 0u;
    }
}

__device__ __forceinline__ void gqa_attn_bf16_impl(
    const __nv_bfloat16* q,
    const __nv_bfloat16* kv_k_b,
    const __nv_bfloat16* kv_v_b,
    const __nv_bfloat16* gate,
    __nv_bfloat16* out_y,
    uint32_t kvh,
    uint32_t row_idx,
    uint32_t q_pos,
    uint32_t n_q,
    uint32_t n_kv,
    uint32_t head_dim,
    float scale,
    uint32_t window,
    uint32_t kv_cap,
    uint32_t is_ring,
    uint32_t use_gate,
    uint4* s_kv,
    float (*s_m)[16],
    float (*s_l)[16]
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gqa = n_q / n_kv;
    const uint32_t qh0 = kvh * gqa;
    const uint32_t start_pos = (window > 0u && q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;
    const uint32_t end_pos = q_pos + 1u;

    if (head_dim == 128u && gqa >= 1u && gqa <= 16u) {
        const __nv_bfloat16* q_base = q + (static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(n_q) + qh0) * 128u;
        uint32_t q_frag[8][4];
        gqa16_load_q_reg(q_base, gqa, lane, q_frag);

        float m_run0 = -1e30f, m_run1 = -1e30f;
        float l_run0 = 0.0f,   l_run1 = 0.0f;
        float o_acc[16][4];
        #pragma unroll
        for (uint32_t dt = 0u; dt < 16u; ++dt) {
            o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
            o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
        }

        const uint32_t kv_len = (end_pos > start_pos) ? (end_pos - start_pos) : 0u;
        const uint32_t n_tiles = (kv_len + 15u) >> 4u;
        const uint32_t w_iters = (n_tiles > warp) ? ((n_tiles - warp + 3u) >> 2u) : 0u;

        uint4* k_buf = s_kv + (warp * 2u + 0u) * 256u;
        uint4* v_buf = s_kv + (warp * 2u + 1u) * 256u;
        const uint32_t k_smem_base = siphon_dsl::smem_addr(k_buf);
        const uint32_t v_smem_base = siphon_dsl::smem_addr(v_buf);

        const uint32_t ld_r0 = lane >> 4u;
        const uint32_t ld_c = lane & 15u;

        auto issue_tile = [&](uint4* dst_buf, const __nv_bfloat16* src_base, uint32_t p0) {
            #pragma unroll
            for (uint32_t rb = 0u; rb < 8u; ++rb) {
                const uint32_t r = rb * 2u + ld_r0;
                const uint32_t p_idx = p0 + r;
                const uint32_t c_swiz = ld_c ^ (r & 7u);
                const bool live = (p_idx < end_pos);
                const uint32_t slot = live ? ((is_ring != 0u) ? (p_idx % kv_cap) : p_idx) : 0u;
                const __nv_bfloat16* src_p = src_base + (static_cast<uint64_t>(slot) * static_cast<uint64_t>(n_kv) + kvh) * 128u + ld_c * 8u;
                siphon_dsl::cp_async16_cg_ptr_zfill(dst_buf + r * 16u + c_swiz, src_p, live ? 16 : 0);
            }
            siphon_dsl::cp_async_commit();
        };

        if (w_iters > 0u) {
            issue_tile(k_buf, kv_k_b, start_pos + warp * 16u);
        }

        for (uint32_t it = 0u; it < w_iters; ++it) {
            const uint32_t p0 = start_pos + (warp + it * 4u) * 16u;
            const uint32_t valid_cnt = min(16u, end_pos - p0);
            issue_tile(v_buf, kv_v_b, p0);
            siphon_dsl::cp_async_wait_n<1>();
            __syncwarp();

            uint32_t p_frag[4];
            gqa16_qk_softmax_step(
                q_frag, k_smem_base, valid_cnt, scale,
                m_run0, m_run1, l_run0, l_run1, o_acc, p_frag, lane
            );
            __syncwarp();

            if (it + 1u < w_iters) {
                issue_tile(k_buf, kv_k_b, start_pos + (warp + (it + 1u) * 4u) * 16u);
                siphon_dsl::cp_async_wait_n<1>();
            } else {
                siphon_dsl::cp_async_wait_n<0>();
            }
            __syncwarp();

            gqa16_pv_step(p_frag, v_smem_base, o_acc, lane);
            __syncwarp();
        }

        const uint32_t g = lane >> 2u;
        const uint32_t lt = lane & 3u;
        if (lt == 0u) {
            s_m[warp][g]      = m_run0;
            s_l[warp][g]      = l_run0;
            s_m[warp][g + 8u] = m_run1;
            s_l[warp][g + 8u] = l_run1;
        }
        __syncthreads();

        float* s_o = reinterpret_cast<float*>(s_kv);
        #pragma unroll
        for (uint32_t dt = 0u; dt < 16u; ++dt) {
            const uint32_t d = dt * 8u + 2u * lt;
            const uint32_t base0 = (warp * 16u + g) * 128u + d;
            const uint32_t base1 = (warp * 16u + g + 8u) * 128u + d;
            s_o[base0 + 0u] = o_acc[dt][0];
            s_o[base0 + 1u] = o_acc[dt][1];
            s_o[base1 + 0u] = o_acc[dt][2];
            s_o[base1 + 1u] = o_acc[dt][3];
        }
        __syncthreads();

        const uint32_t d = tid;
        for (uint32_t r = 0u; r < gqa; ++r) {
            float m_tot = -1e30f;
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                if (s_l[w][r] > 0.0f) m_tot = fmaxf(m_tot, s_m[w][r]);
            }
            float o_tot = 0.0f;
            float l_tot = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                const float lw = s_l[w][r];
                if (lw > 0.0f) {
                    const float ws = __expf(s_m[w][r] - m_tot);
                    o_tot = fmaf(s_o[(w * 16u + r) * 128u + d], ws, o_tot);
                    l_tot = fmaf(lw, ws, l_tot);
                }
            }
            float res = (l_tot > 0.0f) ? __fdividef(o_tot, l_tot) : 0.0f;
            const uint64_t q_off = (static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(n_q) + (qh0 + r)) * 128u + d;
            if (use_gate != 0u) {
                res *= siphon_dsl::fast_sigmoid_f32(__bfloat162float(gate[q_off]));
            }
            out_y[q_off] = __float2bfloat16_rn(res);
        }
        return;
    }

    // Fast register-resident 4-warp-parallel path for head_dim == 64 (SmolLM2 / small GQA):
    // processes up to 4 query heads per KV load (0 SMEM inside token loop, 4x parallel K/V scan).
    if (head_dim == 64u && gqa >= 1u && gqa <= 16u) {
        float* s_o64 = reinterpret_cast<float*>(s_kv); // 4 warps * 4 heads * 64 floats = 4 KiB (fits in 32 KiB s_kv)
        for (uint32_t r0 = 0u; r0 < gqa; r0 += 4u) {
            const uint32_t rc = min(4u, gqa - r0);
            float q0[4], q1[4], o0[4], o1[4], mr[4], lr[4];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                o0[j] = 0.0f; o1[j] = 0.0f; mr[j] = -1e30f; lr[j] = 0.0f;
                if (j < rc) {
                    const uint64_t q_off = (static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(n_q) + (qh0 + r0 + j)) * 64u + lane * 2u;
                    const uint32_t raw = *reinterpret_cast<const uint32_t*>(q + q_off);
                    q0[j] = siphon_dsl::bf16_lo(raw) * scale;
                    q1[j] = siphon_dsl::bf16_hi(raw) * scale;
                } else {
                    q0[j] = 0.0f; q1[j] = 0.0f;
                }
            }
            for (uint32_t p_idx = start_pos + warp; p_idx < end_pos; p_idx += 4u) {
                const uint32_t slot = (is_ring != 0u) ? (p_idx % kv_cap) : p_idx;
                const uint64_t kv_off = (static_cast<uint64_t>(slot) * static_cast<uint64_t>(n_kv) + kvh) * 64u + lane * 2u;
                const uint32_t kr = *reinterpret_cast<const uint32_t*>(kv_k_b + kv_off);
                const uint32_t vr = *reinterpret_cast<const uint32_t*>(kv_v_b + kv_off);
                const float k0 = siphon_dsl::bf16_lo(kr), k1 = siphon_dsl::bf16_hi(kr);
                const float v0 = siphon_dsl::bf16_lo(vr), v1 = siphon_dsl::bf16_hi(vr);
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (j < rc) {
                        const float score = siphon_dsl::warp_sum_f32(fmaf(q0[j], k0, q1[j] * k1));
                        const float m_new = fmaxf(mr[j], score);
                        const float alpha = __expf(mr[j] - m_new);
                        const float pw = __expf(score - m_new);
                        o0[j] = fmaf(pw, v0, o0[j] * alpha);
                        o1[j] = fmaf(pw, v1, o1[j] * alpha);
                        lr[j] = fmaf(lr[j], alpha, pw);
                        mr[j] = m_new;
                    }
                }
            }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (j < rc) {
                    if (lane == 0u) { s_m[warp][j] = mr[j]; s_l[warp][j] = lr[j]; }
                    s_o64[(warp * 4u + j) * 64u + lane * 2u] = o0[j];
                    s_o64[(warp * 4u + j) * 64u + lane * 2u + 1u] = o1[j];
                }
            }
            __syncthreads();
            if (warp < rc) {
                const uint32_t j = warp;
                float m_tot = -1e30f;
                #pragma unroll
                for (uint32_t w = 0u; w < 4u; ++w) if (s_l[w][j] > 0.0f) m_tot = fmaxf(m_tot, s_m[w][j]);
                float a0 = 0.0f, a1 = 0.0f, l_tot = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < 4u; ++w) {
                    const float lw = s_l[w][j];
                    if (lw > 0.0f) {
                        const float ws = __expf(s_m[w][j] - m_tot);
                        a0 = fmaf(s_o64[(w * 4u + j) * 64u + lane * 2u], ws, a0);
                        a1 = fmaf(s_o64[(w * 4u + j) * 64u + lane * 2u + 1u], ws, a1);
                        l_tot = fmaf(lw, ws, l_tot);
                    }
                }
                const float inv_l = (l_tot > 0.0f) ? __fdividef(1.0f, l_tot) : 0.0f;
                float res0 = a0 * inv_l, res1 = a1 * inv_l;
                const uint64_t q_off = (static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(n_q) + (qh0 + r0 + j)) * 64u + lane * 2u;
                if (use_gate != 0u) {
                    const uint32_t gr = *reinterpret_cast<const uint32_t*>(gate + q_off);
                    res0 *= siphon_dsl::fast_sigmoid_f32(siphon_dsl::bf16_lo(gr));
                    res1 *= siphon_dsl::fast_sigmoid_f32(siphon_dsl::bf16_hi(gr));
                }
                *reinterpret_cast<uint32_t*>(out_y + q_off) = siphon_dsl::pack_bf16x2(res0, res1);
            }
            __syncthreads();
        }
        return;
    }

    // Fast register-resident 4-warp-parallel path for head_dim == 256 (Gemma 3/4, Qwen 4):
    // 128-bit uint4 K/V loads, 0 SMEM inside token loop, 4x parallel K/V scan.
    if (head_dim == 256u && gqa >= 1u && gqa <= 16u) {
        float* s_o256 = reinterpret_cast<float*>(s_kv); // 4 warps * 256 floats = 4 KiB
        for (uint32_t r = 0u; r < gqa; ++r) {
            const uint64_t q_off = (static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(n_q) + (qh0 + r)) * 256u + lane * 8u;
            const uint4 qr = *reinterpret_cast<const uint4*>(q + q_off);
            const float qv[8] = {
                siphon_dsl::bf16_lo(qr.x) * scale, siphon_dsl::bf16_hi(qr.x) * scale,
                siphon_dsl::bf16_lo(qr.y) * scale, siphon_dsl::bf16_hi(qr.y) * scale,
                siphon_dsl::bf16_lo(qr.z) * scale, siphon_dsl::bf16_hi(qr.z) * scale,
                siphon_dsl::bf16_lo(qr.w) * scale, siphon_dsl::bf16_hi(qr.w) * scale
            };
            float ov[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float m_run = -1e30f, l_run = 0.0f;
            for (uint32_t p_idx = start_pos + warp; p_idx < end_pos; p_idx += 4u) {
                const uint32_t slot = (is_ring != 0u) ? (p_idx % kv_cap) : p_idx;
                const uint64_t kv_off = (static_cast<uint64_t>(slot) * static_cast<uint64_t>(n_kv) + kvh) * 256u + lane * 8u;
                const uint4 kr = *reinterpret_cast<const uint4*>(kv_k_b + kv_off);
                const uint4 vr = *reinterpret_cast<const uint4*>(kv_v_b + kv_off);
                float dot = fmaf(qv[0], siphon_dsl::bf16_lo(kr.x), qv[1] * siphon_dsl::bf16_hi(kr.x));
                dot = fmaf(qv[2], siphon_dsl::bf16_lo(kr.y), fmaf(qv[3], siphon_dsl::bf16_hi(kr.y), dot));
                dot = fmaf(qv[4], siphon_dsl::bf16_lo(kr.z), fmaf(qv[5], siphon_dsl::bf16_hi(kr.z), dot));
                dot = fmaf(qv[6], siphon_dsl::bf16_lo(kr.w), fmaf(qv[7], siphon_dsl::bf16_hi(kr.w), dot));
                const float score = siphon_dsl::warp_sum_f32(dot);
                const float m_new = fmaxf(m_run, score);
                const float alpha = __expf(m_run - m_new);
                const float pw = __expf(score - m_new);
                ov[0] = fmaf(pw, siphon_dsl::bf16_lo(vr.x), ov[0] * alpha);
                ov[1] = fmaf(pw, siphon_dsl::bf16_hi(vr.x), ov[1] * alpha);
                ov[2] = fmaf(pw, siphon_dsl::bf16_lo(vr.y), ov[2] * alpha);
                ov[3] = fmaf(pw, siphon_dsl::bf16_hi(vr.y), ov[3] * alpha);
                ov[4] = fmaf(pw, siphon_dsl::bf16_lo(vr.z), ov[4] * alpha);
                ov[5] = fmaf(pw, siphon_dsl::bf16_hi(vr.z), ov[5] * alpha);
                ov[6] = fmaf(pw, siphon_dsl::bf16_lo(vr.w), ov[6] * alpha);
                ov[7] = fmaf(pw, siphon_dsl::bf16_hi(vr.w), ov[7] * alpha);
                l_run = fmaf(l_run, alpha, pw);
                m_run = m_new;
            }
            if (lane == 0u) { s_m[warp][0] = m_run; s_l[warp][0] = l_run; }
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) s_o256[warp * 256u + lane * 8u + j] = ov[j];
            __syncthreads();
            if (warp == 0u) {
                float m_tot = -1e30f;
                #pragma unroll
                for (uint32_t w = 0u; w < 4u; ++w) if (s_l[w][0] > 0.0f) m_tot = fmaxf(m_tot, s_m[w][0]);
                float ws[4], l_tot = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < 4u; ++w) {
                    ws[w] = (s_l[w][0] > 0.0f) ? __expf(s_m[w][0] - m_tot) : 0.0f;
                    l_tot = fmaf(s_l[w][0], ws[w], l_tot);
                }
                const float inv_l = (l_tot > 0.0f) ? __fdividef(1.0f, l_tot) : 0.0f;
                float out_r[8];
                #pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    float a = 0.0f;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 4u; ++w) a = fmaf(s_o256[w * 256u + lane * 8u + j], ws[w], a);
                    out_r[j] = a * inv_l;
                }
                if (use_gate != 0u) {
                    const uint4 gr = *reinterpret_cast<const uint4*>(gate + q_off);
                    out_r[0] *= siphon_dsl::fast_sigmoid_f32(siphon_dsl::bf16_lo(gr.x));
                    out_r[1] *= siphon_dsl::fast_sigmoid_f32(siphon_dsl::bf16_hi(gr.x));
                    out_r[2] *= siphon_dsl::fast_sigmoid_f32(siphon_dsl::bf16_lo(gr.y));
                    out_r[3] *= siphon_dsl::fast_sigmoid_f32(siphon_dsl::bf16_hi(gr.y));
                    out_r[4] *= siphon_dsl::fast_sigmoid_f32(siphon_dsl::bf16_lo(gr.z));
                    out_r[5] *= siphon_dsl::fast_sigmoid_f32(siphon_dsl::bf16_hi(gr.z));
                    out_r[6] *= siphon_dsl::fast_sigmoid_f32(siphon_dsl::bf16_lo(gr.w));
                    out_r[7] *= siphon_dsl::fast_sigmoid_f32(siphon_dsl::bf16_hi(gr.w));
                }
                uint4 ov4;
                ov4.x = siphon_dsl::pack_bf16x2(out_r[0], out_r[1]);
                ov4.y = siphon_dsl::pack_bf16x2(out_r[2], out_r[3]);
                ov4.z = siphon_dsl::pack_bf16x2(out_r[4], out_r[5]);
                ov4.w = siphon_dsl::pack_bf16x2(out_r[6], out_r[7]);
                *reinterpret_cast<uint4*>(out_y + q_off) = ov4;
            }
            __syncthreads();
        }
        return;
    }

    // Generic fallback for other head_dims (<= 512) or gqa > 16; caches scaled Q and O in 32 KiB s_kv (4 warps * 2 * 512 floats = 16 KiB).
    float* s_o_fb = reinterpret_cast<float*>(s_kv) + warp * 1024u;
    float* s_q_fb = s_o_fb + 512u;
    for (uint32_t r = warp; r < gqa; r += 4u) {
        const uint32_t qh = qh0 + r;
        const uint64_t q_base = (static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(n_q) + qh) * static_cast<uint64_t>(head_dim);
        float m_run = -1e30f;
        float l_run = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            s_q_fb[d] = __bfloat162float(q[q_base + d]) * scale;
            s_o_fb[d] = 0.0f;
        }
        for (uint32_t p_idx = start_pos; p_idx < end_pos; ++p_idx) {
            const uint32_t slot = (is_ring != 0u) ? (p_idx % kv_cap) : p_idx;
            const uint64_t kv_base = (static_cast<uint64_t>(slot) * static_cast<uint64_t>(n_kv) + kvh) * static_cast<uint64_t>(head_dim);
            float dot = 0.0f;
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                dot = fmaf(s_q_fb[d], __bfloat162float(kv_k_b[kv_base + d]), dot);
            }
            const float score = siphon_dsl::warp_sum_f32(dot);
            const float m_new = fmaxf(m_run, score);
            const float alpha = __expf(m_run - m_new);
            const float pw = __expf(score - m_new);
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                s_o_fb[d] = fmaf(pw, __bfloat162float(kv_v_b[kv_base + d]), s_o_fb[d] * alpha);
            }
            l_run = fmaf(l_run, alpha, pw);
            m_run = m_new;
        }
        const float inv_l = (l_run > 0.0f) ? __fdividef(1.0f, l_run) : 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            float res = s_o_fb[d] * inv_l;
            if (use_gate != 0u) res *= siphon_dsl::fast_sigmoid_f32(__bfloat162float(gate[q_base + d]));
            out_y[q_base + d] = __float2bfloat16_rn(res);
        }
    }
}

__device__ __forceinline__ void gqa_attn_nvfp4_splitk_impl(
    const __nv_bfloat16* q,
    const uint8_t* kv_k_u8,
    const uint8_t* kv_k_sc,
    const uint8_t* kv_v_u8,
    const uint8_t* kv_v_sc,
    float* part_o,
    float* part_ml,
    uint32_t kvh,
    uint32_t row_idx,
    uint32_t sp,
    uint32_t end_pos,
    uint64_t tok_base,
    uint32_t n_q,
    uint32_t n_kv,
    uint32_t head_dim,
    float scale,
    uint32_t n_splits,
    uint4* s_kv,
    float (*s_m)[16],
    float (*s_l)[16]
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gqa = n_q / n_kv;
    const uint32_t qh0 = kvh * gqa;
    const uint32_t chunk = (end_pos + n_splits - 1u) / n_splits;
    const uint32_t s_start = sp * chunk;
    const uint32_t s_end = min(end_pos, s_start + chunk);

    if (head_dim == 128u && gqa >= 1u && gqa <= 16u) {
        if (s_start >= s_end) {
            const uint32_t d = tid;
            for (uint32_t r = 0u; r < gqa; ++r) {
                const uint64_t slot_out = (static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(n_q) + (qh0 + r)) * static_cast<uint64_t>(n_splits) + sp;
                part_o[slot_out * 128u + d] = 0.0f;
                if (d == 0u) {
                    part_ml[slot_out * 2u] = -1e30f;
                    part_ml[slot_out * 2u + 1u] = 0.0f;
                }
            }
            return;
        }

        const __nv_bfloat16* q_base = q + (static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(n_q) + qh0) * 128u;
        uint32_t q_frag[8][4];
        gqa16_load_q_reg(q_base, gqa, lane, q_frag);

        float m_run0 = -1e30f, m_run1 = -1e30f;
        float l_run0 = 0.0f,   l_run1 = 0.0f;
        float o_acc[16][4];
        #pragma unroll
        for (uint32_t dt = 0u; dt < 16u; ++dt) {
            o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
            o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
        }

        const uint32_t kv_len = s_end - s_start;
        const uint32_t n_tiles = (kv_len + 15u) >> 4u;
        const uint32_t w_iters = (n_tiles > warp) ? ((n_tiles - warp + 3u) >> 2u) : 0u;

        uint4* kv_buf = s_kv + (warp * 2u) * 256u;
        const uint32_t kv_smem_base = siphon_dsl::smem_addr(kv_buf);

        const uint32_t tok_sub = lane >> 2u;
        const uint32_t pair = lane & 3u;

        auto dequant_tile = [&](const uint8_t* src_u8, const uint8_t* src_sc, uint32_t p0) {
            #pragma unroll
            for (uint32_t tg = 0u; tg < 2u; ++tg) {
                const uint32_t r = tg * 8u + tok_sub;
                const uint32_t p_idx = p0 + r;
                const uint32_t r_swiz = r & 7u;
                const uint32_t c0 = pair * 4u;
                if (p_idx < s_end) {
                    const uint64_t slot_h = (tok_base + static_cast<uint64_t>(p_idx)) * static_cast<uint64_t>(n_kv) + kvh;
                    const uint4 wv = *reinterpret_cast<const uint4*>(src_u8 + slot_h * 64u + pair * 16u);
                    const uint32_t sc_pair = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(src_sc + slot_h * 8u + pair * 2u));
                    uint32_t sc0, sc1;
                    siphon_dsl::e4m3x2_scale_pairs(sc_pair, sc0, sc1);
                    const uint4 d0 = make_uint4(
                        siphon_dsl::e2m1x2_to_bf16x2_scaled(wv.x, sc0),
                        siphon_dsl::e2m1x2_to_bf16x2_scaled(wv.x >> 8u, sc0),
                        siphon_dsl::e2m1x2_to_bf16x2_scaled(wv.x >> 16u, sc0),
                        siphon_dsl::e2m1x2_to_bf16x2_scaled(wv.x >> 24u, sc0)
                    );
                    const uint4 d1 = make_uint4(
                        siphon_dsl::e2m1x2_to_bf16x2_scaled(wv.y, sc0),
                        siphon_dsl::e2m1x2_to_bf16x2_scaled(wv.y >> 8u, sc0),
                        siphon_dsl::e2m1x2_to_bf16x2_scaled(wv.y >> 16u, sc0),
                        siphon_dsl::e2m1x2_to_bf16x2_scaled(wv.y >> 24u, sc0)
                    );
                    const uint4 d2 = make_uint4(
                        siphon_dsl::e2m1x2_to_bf16x2_scaled(wv.z, sc1),
                        siphon_dsl::e2m1x2_to_bf16x2_scaled(wv.z >> 8u, sc1),
                        siphon_dsl::e2m1x2_to_bf16x2_scaled(wv.z >> 16u, sc1),
                        siphon_dsl::e2m1x2_to_bf16x2_scaled(wv.z >> 24u, sc1)
                    );
                    const uint4 d3 = make_uint4(
                        siphon_dsl::e2m1x2_to_bf16x2_scaled(wv.w, sc1),
                        siphon_dsl::e2m1x2_to_bf16x2_scaled(wv.w >> 8u, sc1),
                        siphon_dsl::e2m1x2_to_bf16x2_scaled(wv.w >> 16u, sc1),
                        siphon_dsl::e2m1x2_to_bf16x2_scaled(wv.w >> 24u, sc1)
                    );
                    kv_buf[r * 16u + ((c0 + 0u) ^ r_swiz)] = d0;
                    kv_buf[r * 16u + ((c0 + 1u) ^ r_swiz)] = d1;
                    kv_buf[r * 16u + ((c0 + 2u) ^ r_swiz)] = d2;
                    kv_buf[r * 16u + ((c0 + 3u) ^ r_swiz)] = d3;
                } else {
                    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                    kv_buf[r * 16u + ((c0 + 0u) ^ r_swiz)] = z;
                    kv_buf[r * 16u + ((c0 + 1u) ^ r_swiz)] = z;
                    kv_buf[r * 16u + ((c0 + 2u) ^ r_swiz)] = z;
                    kv_buf[r * 16u + ((c0 + 3u) ^ r_swiz)] = z;
                }
            }
            __syncwarp();
        };

        for (uint32_t it = 0u; it < w_iters; ++it) {
            const uint32_t p0 = s_start + (warp + it * 4u) * 16u;
            const uint32_t valid_cnt = min(16u, s_end - p0);

            dequant_tile(kv_k_u8, kv_k_sc, p0);
            uint32_t p_frag[4];
            gqa16_qk_softmax_step(
                q_frag, kv_smem_base, valid_cnt, scale,
                m_run0, m_run1, l_run0, l_run1, o_acc, p_frag, lane
            );
            __syncwarp();

            dequant_tile(kv_v_u8, kv_v_sc, p0);
            gqa16_pv_step(p_frag, kv_smem_base, o_acc, lane);
            __syncwarp();
        }

        const uint32_t g = lane >> 2u;
        const uint32_t lt = lane & 3u;
        if (lt == 0u) {
            s_m[warp][g]      = m_run0;
            s_l[warp][g]      = l_run0;
            s_m[warp][g + 8u] = m_run1;
            s_l[warp][g + 8u] = l_run1;
        }
        __syncthreads();

        float* s_o = reinterpret_cast<float*>(s_kv);
        #pragma unroll
        for (uint32_t dt = 0u; dt < 16u; ++dt) {
            const uint32_t d = dt * 8u + 2u * lt;
            const uint32_t base0 = (warp * 16u + g) * 128u + d;
            const uint32_t base1 = (warp * 16u + g + 8u) * 128u + d;
            s_o[base0 + 0u] = o_acc[dt][0];
            s_o[base0 + 1u] = o_acc[dt][1];
            s_o[base1 + 0u] = o_acc[dt][2];
            s_o[base1 + 1u] = o_acc[dt][3];
        }
        __syncthreads();

        const uint32_t d = tid;
        for (uint32_t r = 0u; r < gqa; ++r) {
            float m_tot = -1e30f;
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                if (s_l[w][r] > 0.0f) m_tot = fmaxf(m_tot, s_m[w][r]);
            }
            float o_tot = 0.0f;
            float l_tot = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                const float lw = s_l[w][r];
                if (lw > 0.0f) {
                    const float ws = __expf(s_m[w][r] - m_tot);
                    o_tot = fmaf(s_o[(w * 16u + r) * 128u + d], ws, o_tot);
                    l_tot = fmaf(lw, ws, l_tot);
                }
            }
            const uint64_t slot_out = (static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(n_q) + (qh0 + r)) * static_cast<uint64_t>(n_splits) + sp;
            part_o[slot_out * 128u + d] = o_tot;
            if (d == 0u) {
                part_ml[slot_out * 2u] = m_tot;
                part_ml[slot_out * 2u + 1u] = l_tot;
            }
        }
        return;
    }

    // Fallback for head_dim == 128 && gqa > 16
    const uint32_t blk = lane >> 2u;
    const uint32_t byte_off = lane * 2u;
    for (uint32_t r = warp; r < gqa; r += 4u) {
        const uint32_t qh = qh0 + r;
        const uint64_t q_off = (static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(n_q) + qh) * static_cast<uint64_t>(head_dim) + lane * 4u;
        const uint2 q_raw = *reinterpret_cast<const uint2*>(q + q_off);
        const float q0 = siphon_dsl::bf16_lo(q_raw.x) * scale;
        const float q1 = siphon_dsl::bf16_hi(q_raw.x) * scale;
        const float q2 = siphon_dsl::bf16_lo(q_raw.y) * scale;
        const float q3 = siphon_dsl::bf16_hi(q_raw.y) * scale;
        float m_run = -1e30f, l_run = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (uint32_t p_idx = s_start; p_idx < s_end; ++p_idx) {
            const uint64_t slot_h = (tok_base + static_cast<uint64_t>(p_idx)) * static_cast<uint64_t>(n_kv) + kvh;
            const float k_sc = siphon_dsl::e4m3_to_f32(kv_k_sc[slot_h * 8u + blk]);
            const uint16_t kb = *reinterpret_cast<const uint16_t*>(kv_k_u8 + slot_h * 64u + byte_off);
            const float2 k01 = siphon_dsl::e2m1x2_to_float2(kb & 0xFFu);
            const float2 k23 = siphon_dsl::e2m1x2_to_float2(kb >> 8u);
            const float v_sc = siphon_dsl::e4m3_to_f32(kv_v_sc[slot_h * 8u + blk]);
            const uint16_t vb = *reinterpret_cast<const uint16_t*>(kv_v_u8 + slot_h * 64u + byte_off);
            const float2 v01 = siphon_dsl::e2m1x2_to_float2(vb & 0xFFu);
            const float2 v23 = siphon_dsl::e2m1x2_to_float2(vb >> 8u);
            const float dot = (fmaf(q0, k01.x, fmaf(q1, k01.y, fmaf(q2, k23.x, q3 * k23.y)))) * k_sc;
            const float score = siphon_dsl::warp_sum_f32(dot);
            const float m_new = fmaxf(m_run, score);
            const float alpha = __expf(m_run - m_new);
            const float pw = __expf(score - m_new);
            const float pv = pw * v_sc;
            o0 = fmaf(pv, v01.x, o0 * alpha);
            o1 = fmaf(pv, v01.y, o1 * alpha);
            o2 = fmaf(pv, v23.x, o2 * alpha);
            o3 = fmaf(pv, v23.y, o3 * alpha);
            l_run = fmaf(l_run, alpha, pw);
            m_run = m_new;
        }
        const uint64_t slot_out = (static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(n_q) + qh) * static_cast<uint64_t>(n_splits) + sp;
        *reinterpret_cast<float4*>(part_o + slot_out * static_cast<uint64_t>(head_dim) + lane * 4u) = make_float4(o0, o1, o2, o3);
        if (lane == 0u) {
            part_ml[slot_out * 2u] = m_run;
            part_ml[slot_out * 2u + 1u] = l_run;
        }
    }
}

__device__ __forceinline__ void gqa_attn_bf16_splitk_warp_impl(
    const __nv_bfloat16* q,
    const __nv_bfloat16* kv_k_b,
    const __nv_bfloat16* kv_v_b,
    float* part_o,
    float* part_ml,
    uint32_t qh,
    uint32_t row_idx,
    uint32_t q_pos,
    uint32_t sp,
    uint32_t n_q,
    uint32_t n_kv,
    uint32_t head_dim,
    float scale,
    uint32_t window,
    uint32_t kv_cap,
    uint32_t is_ring,
    uint32_t n_splits
) {
    const uint32_t lane = threadIdx.x & 31u;
    if (threadIdx.x >= 32u) return;

    const uint32_t kvh = qh / (n_q / n_kv);
    const uint32_t start_pos = (window > 0u && q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;
    const uint32_t end_pos = q_pos + 1u;
    const uint32_t kv_len = end_pos - start_pos;
    const uint32_t chunk = (kv_len + n_splits - 1u) / n_splits;
    const uint32_t s_start = start_pos + sp * chunk;
    const uint32_t s_end = min(end_pos, s_start + chunk);

    const uint64_t q_off = (static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(n_q) + qh) * static_cast<uint64_t>(head_dim) + lane * 4u;
    float qv[4];
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) qv[j] = __bfloat162float(q[q_off + j]) * scale;

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o_run[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t p_idx = s_start; p_idx < s_end; ++p_idx) {
        const uint32_t slot = (is_ring != 0u) ? (p_idx % kv_cap) : p_idx;
        const uint64_t kv_off = (static_cast<uint64_t>(slot) * static_cast<uint64_t>(n_kv) + kvh) * static_cast<uint64_t>(head_dim) + lane * 4u;
        float dot_loc = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) dot_loc = fmaf(qv[j], __bfloat162float(kv_k_b[kv_off + j]), dot_loc);
        const float sc = siphon_dsl::warp_sum_f32(dot_loc);
        const float m_new = fmaxf(m_run, sc);
        const float alpha = __expf(m_run - m_new);
        const float pw = __expf(sc - m_new);
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) o_run[j] = fmaf(__bfloat162float(kv_v_b[kv_off + j]), pw, o_run[j] * alpha);
        l_run = fmaf(l_run, alpha, pw);
        m_run = m_new;
    }

    const uint64_t slot_out = (static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(n_q) + qh) * static_cast<uint64_t>(n_splits) + sp;
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) part_o[slot_out * static_cast<uint64_t>(head_dim) + lane * 4u + j] = o_run[j];
    if (lane == 0u) {
        part_ml[slot_out * 2u] = (l_run > 0.0f) ? m_run : -1e30f;
        part_ml[slot_out * 2u + 1u] = l_run;
    }
}

} // namespace laminar_attn_cuda
";

/// Emits the shared `laminar_attn_cuda` helper namespace once per translation unit.
pub fn emit_attention_cuda_prelude(out: &mut String) {
    out.push('\n');
    out.push_str(ATTENTION_CUDA_PRELUDE);
}

/// Lowers an [`AttentionSpec`] into a zero-spill CUDA `__global__` kernel.
///
/// Returns the default launch grid `[gx, gy, gz]`.
#[expect(
    clippy::too_many_lines,
    reason = "Dispatches all 6 AttentionOp variants across SingleSlot/BatchedIndirect and Bf16/F16/Fp8/Nvfp4 encodings."
)]
pub fn emit_attention_desc_cuda(
    out: &mut String,
    sym: &str,
    spec: &AttentionSpec,
    program: &KernelProgram,
    _arch: TargetArch,
    is_sm89: bool,
    pdl_enabled: bool,
) -> [u32; 3] {
    let sched = &program.schedule;
    let params = spec.full_cuda_params();
    let sig = format_cuda_tile_signature(&params, pdl_enabled, false);
    let attrs = cuda_launch_attrs(sched, is_sm89);
    let is_batched = spec.batch_mode == AttentionBatchMode::BatchedIndirect;

    let _ = writeln!(
        out,
        "\n// Composable Attention IR ({}, kv={}, pos={}, mask={}, qk_norm={}, gate={}, batch={})",
        spec.op.keyword(),
        spec.kv_enc,
        spec.pos_enc.keyword(),
        spec.mask.keyword(),
        spec.qk_norm.keyword(),
        spec.output_gate.keyword(),
        spec.batch_mode.keyword(),
    );
    let _ = writeln!(
        out,
        "extern \"C\" __global__ {attrs}\nvoid {sym}(\n    {sig}\n) {{"
    );

    match spec.op {
        AttentionOp::QkNormKvAppend => {
            unreachable!("AttentionOp::QkNormKvAppend is lowered by BlockIr Phase 2A/2B")
        }

        AttentionOp::GqaAttn => {
            assert_eq!(
                spec.kv_enc,
                QuantEncoding::Bf16,
                "F16/FP8 GqaAttn is lowered by BlockIr Phase 2B"
            );
            if is_batched {
                let _ = writeln!(
                    out,
                    "    const uint32_t kvh = blockIdx.x;\n\
                         const uint32_t b = blockIdx.y;\n\
                         if (kvh >= n_kv || b >= batch) return;\n\
                         const uint64_t slot_base = static_cast<uint64_t>(b) * static_cast<uint64_t>(slot_kv_stride);\n\
                         __shared__ __align__(128) uint4 s_kv[4u * 2u * 256u];\n\
                         __shared__ float s_m[4u][16u];\n\
                         __shared__ float s_l[4u][16u];\n\
                         laminar_attn_cuda::gqa_attn_bf16_impl(\n\
                             q, kv_k + slot_base, kv_v + slot_base, gate, out_y, kvh, b, pos_ids[b],\n\
                             n_q, n_kv, head_dim, scale, window, kv_cap, is_ring, use_gate,\n\
                             s_kv, s_m, s_l\n\
                         );\n\
                     }}"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    const uint32_t kvh = blockIdx.x;\n\
                         const uint32_t t = blockIdx.y;\n\
                         if (kvh >= n_kv || t >= n_toks) return;\n\
                         __shared__ __align__(128) uint4 s_kv[4u * 2u * 256u];\n\
                         __shared__ float s_m[4u][16u];\n\
                         __shared__ float s_l[4u][16u];\n\
                         laminar_attn_cuda::gqa_attn_bf16_impl(\n\
                             q, kv_k, kv_v, gate, out_y, kvh, t, pos0 + t,\n\
                             n_q, n_kv, head_dim, scale, window, kv_cap, is_ring, use_gate,\n\
                             s_kv, s_m, s_l\n\
                         );\n\
                     }}"
                );
            }
            [spec.num_kv_heads as u32, 1, 1]
        }

        AttentionOp::GqaSplitk => {
            if spec.kv_enc == QuantEncoding::Nvfp4 {
                if is_batched {
                    let _ = writeln!(
                        out,
                        "    const uint32_t kvh = blockIdx.x;\n\
                             const uint32_t b = blockIdx.y;\n\
                             const uint32_t sp = blockIdx.z;\n\
                             if (kvh >= n_kv || b >= batch || sp >= n_splits) return;\n\
                             __shared__ __align__(128) uint4 s_kv[4u * 2u * 256u];\n\
                             __shared__ float s_m[4u][16u];\n\
                             __shared__ float s_l[4u][16u];\n\
                             laminar_attn_cuda::gqa_attn_nvfp4_splitk_impl(\n\
                                 q, kv_k_u8, kv_k_sc, kv_v_u8, kv_v_sc, part_o, part_ml,\n\
                                 kvh, b, sp, pos_ids[b] + 1u, static_cast<uint64_t>(slot_tok_offsets[b]),\n\
                                 n_q, n_kv, head_dim, scale, n_splits, s_kv, s_m, s_l\n\
                             );\n\
                         }}"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "    const uint32_t kvh = blockIdx.x;\n\
                             const uint32_t t = blockIdx.y;\n\
                             const uint32_t sp = blockIdx.z;\n\
                             if (kvh >= n_kv || t >= n_toks || sp >= n_splits) return;\n\
                             __shared__ __align__(128) uint4 s_kv[4u * 2u * 256u];\n\
                             __shared__ float s_m[4u][16u];\n\
                             __shared__ float s_l[4u][16u];\n\
                             laminar_attn_cuda::gqa_attn_nvfp4_splitk_impl(\n\
                                 q, kv_k_u8, kv_k_sc, kv_v_u8, kv_v_sc, part_o, part_ml,\n\
                                 kvh, t, sp, pos0 + t + 1u, 0ull,\n\
                                 n_q, n_kv, head_dim, scale, n_splits, s_kv, s_m, s_l\n\
                             );\n\
                         }}"
                    );
                }
                return [spec.num_kv_heads as u32, 1, spec.num_splits as u32];
            }

            assert_eq!(
                spec.kv_enc,
                QuantEncoding::Bf16,
                "F16/FP8 GqaSplitk is lowered by BlockIr Phase 2B"
            );
            if is_batched {
                let _ = writeln!(
                    out,
                    "    const uint32_t qh = blockIdx.x;\n\
                         const uint32_t b = blockIdx.y;\n\
                         const uint32_t sp = blockIdx.z;\n\
                         if (qh >= n_q || b >= batch || sp >= n_splits) return;\n\
                         const uint64_t slot_base = static_cast<uint64_t>(b) * static_cast<uint64_t>(slot_kv_stride);\n\
                         laminar_attn_cuda::gqa_attn_bf16_splitk_warp_impl(\n\
                             q, kv_k + slot_base, kv_v + slot_base, part_o, part_ml,\n\
                             qh, b, pos_ids[b], sp, n_q, n_kv, head_dim, scale, window, kv_cap, is_ring, n_splits\n\
                         );\n\
                     }}"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    const uint32_t qh = blockIdx.x;\n\
                         const uint32_t t = blockIdx.y;\n\
                         const uint32_t sp = blockIdx.z;\n\
                         if (qh >= n_q || t >= n_toks || sp >= n_splits) return;\n\
                         laminar_attn_cuda::gqa_attn_bf16_splitk_warp_impl(\n\
                             q, kv_k, kv_v, part_o, part_ml,\n\
                             qh, t, pos0 + t, sp, n_q, n_kv, head_dim, scale, window, kv_cap, is_ring, n_splits\n\
                         );\n\
                     }}"
                );
            }
            [spec.num_q_heads as u32, 1, spec.num_splits as u32]
        }

        AttentionOp::SplitkReduce => unreachable!("lowered by BlockIr Phase 2A"),

        AttentionOp::DsaKvAppend => {
            unreachable!("AttentionOp::DsaKvAppend is lowered by BlockIr Phase 2B")
        }

        AttentionOp::MqaAttn => {
            let kv_loop = if spec.kv_enc == QuantEncoding::Nvfp4 {
                "    const uint32_t s_col = lane >> 1u;\n\
                     for (uint32_t idx = warp_id; idx < n_attend; idx += 4u) {\n\
                         const uint32_t k_pos = use_sparse ? row_topk[idx] : idx;\n\
                         const uint32_t kp = *reinterpret_cast<const uint32_t*>(k_q + static_cast<uint64_t>(k_pos) * 128ull + lane * 4u);\n\
                         const float ks = __half2float(k_s[static_cast<uint64_t>(k_pos) * 16ull + s_col]);\n\
                         const float2 k01 = siphon_dsl::e2m1x2_to_float2(kp & 0xffu);\n\
                         const float2 k23 = siphon_dsl::e2m1x2_to_float2((kp >> 8u) & 0xffu);\n\
                         const float2 k45 = siphon_dsl::e2m1x2_to_float2((kp >> 16u) & 0xffu);\n\
                         const float2 k67 = siphon_dsl::e2m1x2_to_float2(kp >> 24u);\n\
                         float dot = fmaf(q0, k01.x, 0.0f);\n\
                         dot = fmaf(q1, k01.y, dot); dot = fmaf(q2, k23.x, dot); dot = fmaf(q3, k23.y, dot);\n\
                         dot = fmaf(q4, k45.x, dot); dot = fmaf(q5, k45.y, dot); dot = fmaf(q6, k67.x, dot); dot = fmaf(q7, k67.y, dot);\n\
                         const float score = siphon_dsl::warp_sum_f32(dot * ks);\n\
                         const float new_m = fmaxf(m_max, score);\n\
                         const float alpha = (l_sum == 0.0f) ? 0.0f : __expf(m_max - new_m);\n\
                         const float beta = __expf(score - new_m);\n\
                         const uint32_t vp = *reinterpret_cast<const uint32_t*>(v_q + static_cast<uint64_t>(k_pos) * 128ull + lane * 4u);\n\
                         const float bvs = beta * __half2float(v_s[static_cast<uint64_t>(k_pos) * 16ull + s_col]);\n\
                         const float2 v01 = siphon_dsl::e2m1x2_to_float2(vp & 0xffu);\n\
                         const float2 v23 = siphon_dsl::e2m1x2_to_float2((vp >> 8u) & 0xffu);\n\
                         const float2 v45 = siphon_dsl::e2m1x2_to_float2((vp >> 16u) & 0xffu);\n\
                         const float2 v67 = siphon_dsl::e2m1x2_to_float2(vp >> 24u);\n\
                         a0 = fmaf(v01.x, bvs, a0 * alpha); a1 = fmaf(v01.y, bvs, a1 * alpha);\n\
                         a2 = fmaf(v23.x, bvs, a2 * alpha); a3 = fmaf(v23.y, bvs, a3 * alpha);\n\
                         a4 = fmaf(v45.x, bvs, a4 * alpha); a5 = fmaf(v45.y, bvs, a5 * alpha);\n\
                         a6 = fmaf(v67.x, bvs, a6 * alpha); a7 = fmaf(v67.y, bvs, a7 * alpha);\n\
                         l_sum = fmaf(l_sum, alpha, beta);\n\
                         m_max = new_m;\n\
                     }"
            } else {
                "    for (uint32_t idx = warp_id; idx < n_attend; idx += 4u) {\n\
                         const uint32_t k_pos = use_sparse ? row_topk[idx] : idx;\n\
                         const __nv_bfloat16* kp = k_cache + static_cast<uint64_t>(k_pos) * 256ull;\n\
                         const uint4 kv = *reinterpret_cast<const uint4*>(kp + lane * 8u);\n\
                         float dot = fmaf(q0, siphon_dsl::bf16_lo(kv.x), 0.0f);\n\
                         dot = fmaf(q1, siphon_dsl::bf16_hi(kv.x), dot); dot = fmaf(q2, siphon_dsl::bf16_lo(kv.y), dot);\n\
                         dot = fmaf(q3, siphon_dsl::bf16_hi(kv.y), dot); dot = fmaf(q4, siphon_dsl::bf16_lo(kv.z), dot);\n\
                         dot = fmaf(q5, siphon_dsl::bf16_hi(kv.z), dot); dot = fmaf(q6, siphon_dsl::bf16_lo(kv.w), dot);\n\
                         dot = fmaf(q7, siphon_dsl::bf16_hi(kv.w), dot);\n\
                         const float score = siphon_dsl::warp_sum_f32(dot);\n\
                         const float new_m = fmaxf(m_max, score);\n\
                         const float alpha = (l_sum == 0.0f) ? 0.0f : __expf(m_max - new_m);\n\
                         const float beta = __expf(score - new_m);\n\
                         const __nv_bfloat16* vp = v_cache + static_cast<uint64_t>(k_pos) * 256ull;\n\
                         const uint4 vv = *reinterpret_cast<const uint4*>(vp + lane * 8u);\n\
                         a0 = fmaf(siphon_dsl::bf16_lo(vv.x), beta, a0 * alpha); a1 = fmaf(siphon_dsl::bf16_hi(vv.x), beta, a1 * alpha);\n\
                         a2 = fmaf(siphon_dsl::bf16_lo(vv.y), beta, a2 * alpha); a3 = fmaf(siphon_dsl::bf16_hi(vv.y), beta, a3 * alpha);\n\
                         a4 = fmaf(siphon_dsl::bf16_lo(vv.z), beta, a4 * alpha); a5 = fmaf(siphon_dsl::bf16_hi(vv.z), beta, a5 * alpha);\n\
                         a6 = fmaf(siphon_dsl::bf16_lo(vv.w), beta, a6 * alpha); a7 = fmaf(siphon_dsl::bf16_hi(vv.w), beta, a7 * alpha);\n\
                         l_sum = fmaf(l_sum, alpha, beta);\n\
                         m_max = new_m;\n\
                     }"
            };
            let _ = writeln!(
                out,
                "    const uint32_t warp_id = threadIdx.x >> 5u;\n\
                     const uint32_t lane = threadIdx.x & 31u;\n\
                     const uint32_t head = blockIdx.x;\n\
                     const uint32_t row = blockIdx.y;\n\
                     if (head >= n_heads || row >= num_tokens) return;\n\
                     const uint32_t q_pos = start_pos + row;\n\
                     const bool use_sparse = (q_pos >= topk);\n\
                     const uint32_t n_attend = use_sparse ? topk : (q_pos + 1u);\n\
                     const uint32_t* row_topk = topk_indices + static_cast<uint64_t>(row) * static_cast<uint64_t>(topk);\n\
                     const __nv_bfloat16* qp = qkv + static_cast<uint64_t>(row) * static_cast<uint64_t>(qkv_stride) + static_cast<uint64_t>(head) * 256ull;\n\
                     const uint4 qv = *reinterpret_cast<const uint4*>(qp + lane * 8u);\n\
                     const float q0 = siphon_dsl::bf16_lo(qv.x) * scale; const float q1 = siphon_dsl::bf16_hi(qv.x) * scale;\n\
                     const float q2 = siphon_dsl::bf16_lo(qv.y) * scale; const float q3 = siphon_dsl::bf16_hi(qv.y) * scale;\n\
                     const float q4 = siphon_dsl::bf16_lo(qv.z) * scale; const float q5 = siphon_dsl::bf16_hi(qv.z) * scale;\n\
                     const float q6 = siphon_dsl::bf16_lo(qv.w) * scale; const float q7 = siphon_dsl::bf16_hi(qv.w) * scale;\n\
                     float m_max = -3.402823466e38f;\n\
                     float l_sum = 0.0f;\n\
                     float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n\
                     float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;\n\
                 {kv_loop}\n\
                     __shared__ float sh_m[4];\n\
                     __shared__ float sh_l[4];\n\
                     __shared__ float sh_o[4][256];\n\
                     if (lane == 0u) {{ sh_m[warp_id] = m_max; sh_l[warp_id] = l_sum; }}\n\
                     *reinterpret_cast<float4*>(&sh_o[warp_id][lane * 8u]) = make_float4(a0, a1, a2, a3);\n\
                     *reinterpret_cast<float4*>(&sh_o[warp_id][lane * 8u + 4u]) = make_float4(a4, a5, a6, a7);\n\
                     __syncthreads();\n\
                     if (warp_id == 0u) {{\n\
                         const float g_m = fmaxf(fmaxf(sh_m[0], sh_m[1]), fmaxf(sh_m[2], sh_m[3]));\n\
                         float g_l = 0.0f;\n\
                         float4 g0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n\
                         float4 g1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);\n\
                         #pragma unroll\n\
                         for (int s = 0; s < 4; ++s) {{\n\
                             if (sh_l[s] > 0.0f) {{\n\
                                 const float w = __expf(sh_m[s] - g_m);\n\
                                 g_l = fmaf(sh_l[s], w, g_l);\n\
                                 const float4 o0 = *reinterpret_cast<const float4*>(&sh_o[s][lane * 8u]);\n\
                                 const float4 o1 = *reinterpret_cast<const float4*>(&sh_o[s][lane * 8u + 4u]);\n\
                                 g0.x = fmaf(o0.x, w, g0.x); g0.y = fmaf(o0.y, w, g0.y);\n\
                                 g0.z = fmaf(o0.z, w, g0.z); g0.w = fmaf(o0.w, w, g0.w);\n\
                                 g1.x = fmaf(o1.x, w, g1.x); g1.y = fmaf(o1.y, w, g1.y);\n\
                                 g1.z = fmaf(o1.z, w, g1.z); g1.w = fmaf(o1.w, w, g1.w);\n\
                             }}\n\
                         }}\n\
                         const float inv_l = (g_l > 0.0f) ? __fdividef(1.0f, g_l) : 0.0f;\n\
                         __nv_bfloat16* op = out + static_cast<uint64_t>(row) * static_cast<uint64_t>(n_heads) * 256ull + static_cast<uint64_t>(head) * 256ull;\n\
                         uint4 packed;\n\
                         packed.x = siphon_dsl::pack_bf16x2(g0.x * inv_l, g0.y * inv_l);\n\
                         packed.y = siphon_dsl::pack_bf16x2(g0.z * inv_l, g0.w * inv_l);\n\
                         packed.z = siphon_dsl::pack_bf16x2(g1.x * inv_l, g1.y * inv_l);\n\
                         packed.w = siphon_dsl::pack_bf16x2(g1.z * inv_l, g1.w * inv_l);\n\
                         *reinterpret_cast<uint4*>(op + lane * 8u) = packed;\n\
                     }}\n\
                 }}"
            );
            [spec.num_q_heads as u32, 1, 1]
        }
        AttentionOp::DflashQkNormKvAppend => {
            unreachable!("AttentionOp::DflashQkNormKvAppend is lowered by BlockIr Phase 2B")
        }
        AttentionOp::DflashBlockAttn => {
            let _ = writeln!(
                out,
                "    const uint32_t kvh = blockIdx.x;\n\
                     const uint32_t t = blockIdx.y;\n\
                     const uint32_t tid = threadIdx.x;\n\
                     const uint32_t warp = tid >> 5u;\n\
                     const uint32_t lane = tid & 31u;\n\
                     if (kvh >= n_kv || t >= blk_len) return;\n\
                     const uint32_t gqa = n_q / n_kv;\n\
                     const uint32_t qh0 = kvh * gqa;\n\
                     const uint32_t q_pos = ctx_len + t;\n\
                     const uint32_t ctx_start = (q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;\n\
                     const uint32_t ctx_cnt = (ctx_len > ctx_start) ? (ctx_len - ctx_start) : 0u;\n\
                     const uint32_t total_len = ctx_cnt + blk_len;\n\
                     __shared__ __align__(128) uint4 s_kv[4u * 2u * 256u];\n\
                     __shared__ float s_m[4u][16u];\n\
                     __shared__ float s_l[4u][16u];\n\
                     if (head_dim == 128u && gqa >= 1u && gqa <= 16u) {{\n\
                         const __nv_bfloat16* q_base = q + (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_q) + qh0) * 128u;\n\
                         uint32_t q_frag[8][4];\n\
                         laminar_attn_cuda::gqa16_load_q_reg(q_base, gqa, lane, q_frag);\n\
                         float m_run0 = -1e30f, m_run1 = -1e30f;\n\
                         float l_run0 = 0.0f,   l_run1 = 0.0f;\n\
                         float o_acc[16][4];\n\
                         #pragma unroll\n\
                         for (uint32_t dt = 0u; dt < 16u; ++dt) {{\n\
                             o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;\n\
                             o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;\n\
                         }}\n\
                         const uint32_t n_tiles = (total_len + 15u) >> 4u;\n\
                         const uint32_t w_iters = (n_tiles > warp) ? ((n_tiles - warp + 3u) >> 2u) : 0u;\n\
                         uint4* k_buf = s_kv + (warp * 2u + 0u) * 256u;\n\
                         uint4* v_buf = s_kv + (warp * 2u + 1u) * 256u;\n\
                         const uint32_t k_smem_base = siphon_dsl::smem_addr(k_buf);\n\
                         const uint32_t v_smem_base = siphon_dsl::smem_addr(v_buf);\n\
                         const uint32_t ld_r0 = lane >> 4u;\n\
                         const uint32_t ld_c = lane & 15u;\n\
                         auto issue_unified = [&](uint4* dst_buf, const __nv_bfloat16* ctx_base, const __nv_bfloat16* blk_base, uint32_t idx0) {{\n\
                             #pragma unroll\n\
                             for (uint32_t rb = 0u; rb < 8u; ++rb) {{\n\
                                 const uint32_t r = rb * 2u + ld_r0;\n\
                                 const uint32_t v_idx = idx0 + r;\n\
                                 const uint32_t c_swiz = ld_c ^ (r & 7u);\n\
                                 const bool live = (v_idx < total_len);\n\
                                 const bool in_ctx = (v_idx < ctx_cnt);\n\
                                 const uint32_t slot = live ? (in_ctx ? ((ctx_start + v_idx) % kv_cap) : (v_idx - ctx_cnt)) : 0u;\n\
                                 const __nv_bfloat16* base_ptr = in_ctx ? ctx_base : blk_base;\n\
                                 const __nv_bfloat16* src_p = base_ptr + (static_cast<uint64_t>(slot) * static_cast<uint64_t>(n_kv) + kvh) * 128u + ld_c * 8u;\n\
                                 siphon_dsl::cp_async16_cg_ptr_zfill(dst_buf + r * 16u + c_swiz, src_p, live ? 16 : 0);\n\
                             }}\n\
                             siphon_dsl::cp_async_commit();\n\
                         }};\n\
                         if (w_iters > 0u) {{\n\
                             issue_unified(k_buf, kv_k, k_blk, warp * 16u);\n\
                         }}\n\
                         for (uint32_t it = 0u; it < w_iters; ++it) {{\n\
                             const uint32_t idx0 = (warp + it * 4u) * 16u;\n\
                             const uint32_t valid_cnt = min(16u, total_len - idx0);\n\
                             issue_unified(v_buf, kv_v, v_blk, idx0);\n\
                             siphon_dsl::cp_async_wait_n<1>();\n\
                             __syncwarp();\n\
                             uint32_t p_frag[4];\n\
                             laminar_attn_cuda::gqa16_qk_softmax_step(\n\
                                 q_frag, k_smem_base, valid_cnt, scale,\n\
                                 m_run0, m_run1, l_run0, l_run1, o_acc, p_frag, lane\n\
                             );\n\
                             __syncwarp();\n\
                             if (it + 1u < w_iters) {{\n\
                                 issue_unified(k_buf, kv_k, k_blk, (warp + (it + 1u) * 4u) * 16u);\n\
                                 siphon_dsl::cp_async_wait_n<1>();\n\
                             }} else {{\n\
                                 siphon_dsl::cp_async_wait_n<0>();\n\
                             }}\n\
                             __syncwarp();\n\
                             laminar_attn_cuda::gqa16_pv_step(p_frag, v_smem_base, o_acc, lane);\n\
                             __syncwarp();\n\
                         }}\n\
                         const uint32_t g = lane >> 2u;\n\
                         const uint32_t lt = lane & 3u;\n\
                         if (lt == 0u) {{\n\
                             s_m[warp][g]      = m_run0;\n\
                             s_l[warp][g]      = l_run0;\n\
                             s_m[warp][g + 8u] = m_run1;\n\
                             s_l[warp][g + 8u] = l_run1;\n\
                         }}\n\
                         __syncthreads();\n\
                         float* s_o = reinterpret_cast<float*>(s_kv);\n\
                         #pragma unroll\n\
                         for (uint32_t dt = 0u; dt < 16u; ++dt) {{\n\
                             const uint32_t d = dt * 8u + 2u * lt;\n\
                             const uint32_t base0 = (warp * 16u + g) * 128u + d;\n\
                             const uint32_t base1 = (warp * 16u + g + 8u) * 128u + d;\n\
                             s_o[base0 + 0u] = o_acc[dt][0];\n\
                             s_o[base0 + 1u] = o_acc[dt][1];\n\
                             s_o[base1 + 0u] = o_acc[dt][2];\n\
                             s_o[base1 + 1u] = o_acc[dt][3];\n\
                         }}\n\
                         __syncthreads();\n\
                         const uint32_t d = tid;\n\
                         for (uint32_t r = 0u; r < gqa; ++r) {{\n\
                             float m_tot = -1e30f;\n\
                             #pragma unroll\n\
                             for (uint32_t w = 0u; w < 4u; ++w) {{\n\
                                 if (s_l[w][r] > 0.0f) m_tot = fmaxf(m_tot, s_m[w][r]);\n\
                             }}\n\
                             float o_tot = 0.0f;\n\
                             float l_tot = 0.0f;\n\
                             #pragma unroll\n\
                             for (uint32_t w = 0u; w < 4u; ++w) {{\n\
                                 const float lw = s_l[w][r];\n\
                                 if (lw > 0.0f) {{\n\
                                     const float ws = __expf(s_m[w][r] - m_tot);\n\
                                     o_tot = fmaf(s_o[(w * 16u + r) * 128u + d], ws, o_tot);\n\
                                     l_tot = fmaf(lw, ws, l_tot);\n\
                                 }}\n\
                             }}\n\
                             const float res = (l_tot > 0.0f) ? __fdividef(o_tot, l_tot) : 0.0f;\n\
                             const uint64_t q_off = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_q) + (qh0 + r)) * 128u + d;\n\
                             out_y[q_off] = __float2bfloat16_rn(res);\n\
                         }}\n\
                         return;\n\
                     }}\n\
                     for (uint32_t r = warp; r < gqa; r += 4u) {{\n\
                         const uint32_t qh = qh0 + r;\n\
                         const uint64_t q_off = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_q) + qh) * static_cast<uint64_t>(head_dim) + lane * 4u;\n\
                         const uint2 q_raw = *reinterpret_cast<const uint2*>(q + q_off);\n\
                         const float q0 = siphon_dsl::bf16_lo(q_raw.x) * scale;\n\
                         const float q1 = siphon_dsl::bf16_hi(q_raw.x) * scale;\n\
                         const float q2 = siphon_dsl::bf16_lo(q_raw.y) * scale;\n\
                         const float q3 = siphon_dsl::bf16_hi(q_raw.y) * scale;\n\
                         float m_run = -1e30f, l_run = 0.0f;\n\
                         float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;\n\
                         for (uint32_t v_idx = 0u; v_idx < total_len; ++v_idx) {{\n\
                             const bool in_ctx = (v_idx < ctx_cnt);\n\
                             const uint32_t slot = in_ctx ? ((ctx_start + v_idx) % kv_cap) : (v_idx - ctx_cnt);\n\
                             const uint64_t kv_off = (static_cast<uint64_t>(slot) * static_cast<uint64_t>(n_kv) + kvh) * static_cast<uint64_t>(head_dim) + lane * 4u;\n\
                             const uint2 k_raw = *reinterpret_cast<const uint2*>((in_ctx ? kv_k : k_blk) + kv_off);\n\
                             const uint2 v_raw = *reinterpret_cast<const uint2*>((in_ctx ? kv_v : v_blk) + kv_off);\n\
                             const float dot = fmaf(q0, siphon_dsl::bf16_lo(k_raw.x),\n\
                                               fmaf(q1, siphon_dsl::bf16_hi(k_raw.x),\n\
                                               fmaf(q2, siphon_dsl::bf16_lo(k_raw.y),\n\
                                                    q3 * siphon_dsl::bf16_hi(k_raw.y))));\n\
                             const float score = siphon_dsl::warp_sum_f32(dot);\n\
                             const float m_new = fmaxf(m_run, score);\n\
                             const float alpha = __expf(m_run - m_new);\n\
                             const float pw = __expf(score - m_new);\n\
                             o0 = fmaf(pw, siphon_dsl::bf16_lo(v_raw.x), o0 * alpha);\n\
                             o1 = fmaf(pw, siphon_dsl::bf16_hi(v_raw.x), o1 * alpha);\n\
                             o2 = fmaf(pw, siphon_dsl::bf16_lo(v_raw.y), o2 * alpha);\n\
                             o3 = fmaf(pw, siphon_dsl::bf16_hi(v_raw.y), o3 * alpha);\n\
                             l_run = fmaf(l_run, alpha, pw);\n\
                             m_run = m_new;\n\
                         }}\n\
                         const float inv_l = (l_run > 0.0f) ? __fdividef(1.0f, l_run) : 0.0f;\n\
                         uint2 out_v;\n\
                         out_v.x = siphon_dsl::pack_bf16x2(o0 * inv_l, o1 * inv_l);\n\
                         out_v.y = siphon_dsl::pack_bf16x2(o2 * inv_l, o3 * inv_l);\n\
                         *reinterpret_cast<uint2*>(out_y + q_off) = out_v;\n\
                     }}\n\
                 }}"
            );
            [spec.num_kv_heads as u32, 1, 1]
        }
        AttentionOp::SparseKvAttnSink => {
            super::lower_sparse_attn_cuda::emit_sparse_kv_attn_sink_cuda_body(
                out,
                spec,
                pdl_enabled,
            )
        }
        AttentionOp::DsaIdxKNormAppend
        | AttentionOp::GqaAttnSink
        | AttentionOp::RopeInterleavedPartial
        | AttentionOp::IndexerScore
        | AttentionOp::DsaIndexerScores
        | AttentionOp::DsaIndexerTopk => {
            unreachable!("AttentionOp is lowered by BlockIr")
        }
    }
}
