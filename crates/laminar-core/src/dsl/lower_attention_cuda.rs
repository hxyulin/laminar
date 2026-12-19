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
    attention_ir::{
        AttentionBatchMode, AttentionOp, AttentionSpec, OutputGateKind, PosEncKind, QkNormKind,
    },
    schedule::{ReduceScope, TargetArch, TileSchedule},
    spec::{KernelProgram, QuantEncoding},
    tile_ir::TileParam,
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

__device__ __forceinline__ void qk_norm_rope_kv_append_bf16_impl(
    __nv_bfloat16* q,
    __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* kv_k,
    __nv_bfloat16* kv_v,
    uint32_t h_idx,
    uint32_t row_idx,
    uint32_t pos,
    uint64_t kv_slot_base,
    uint32_t n_q,
    uint32_t n_kv,
    uint32_t head_dim,
    float eps,
    float rope_theta,
    uint32_t use_rope,
    uint32_t kv_cap,
    uint32_t is_ring,
    float* s_w
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t half_d = head_dim >> 1u;
    const bool active = (tid < half_d);

    const bool is_q = (h_idx < n_q);
    const uint32_t h = is_q ? h_idx : (h_idx - n_q);
    __nv_bfloat16* vec = is_q
        ? (q + (static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(n_q) + h) * static_cast<uint64_t>(head_dim))
        : (k + (static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(n_kv) + h) * static_cast<uint64_t>(head_dim));

    float x0 = active ? __bfloat162float(vec[tid]) : 0.0f;
    float x1 = active ? __bfloat162float(vec[tid + half_d]) : 0.0f;

    float ss = x0 * x0 + x1 * x1;
    ss = siphon_dsl::warp_sum_f32(ss);
    if ((tid & 31u) == 0u) s_w[tid >> 5u] = ss;
    __syncthreads();
    if (!active) return;
    const float inv = rsqrtf((s_w[0] + s_w[1]) / static_cast<float>(head_dim) + eps);
    x0 *= inv;
    x1 *= inv;

    if (use_rope != 0u) {
        const float fpos = static_cast<float>(pos);
        const float freq = fpos / powf(rope_theta, static_cast<float>(2u * tid) / static_cast<float>(head_dim));
        float sn, cs;
        __sincosf(freq, &sn, &cs);
        const float r0 = x0 * cs - x1 * sn;
        const float r1 = x1 * cs + x0 * sn;
        x0 = r0;
        x1 = r1;
    }

    vec[tid] = __float2bfloat16_rn(x0);
    vec[tid + half_d] = __float2bfloat16_rn(x1);

    if (!is_q) {
        const uint32_t slot = (is_ring != 0u) ? (pos % kv_cap) : pos;
        const uint64_t dst_off = kv_slot_base
            + (static_cast<uint64_t>(slot) * static_cast<uint64_t>(n_kv) + h) * static_cast<uint64_t>(head_dim);
        const uint64_t v_off = (static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(n_kv) + h) * static_cast<uint64_t>(head_dim);
        kv_k[dst_off + tid] = __float2bfloat16_rn(x0);
        kv_k[dst_off + tid + half_d] = __float2bfloat16_rn(x1);
        kv_v[dst_off + tid] = v[v_off + tid];
        kv_v[dst_off + tid + half_d] = v[v_off + tid + half_d];
    }
}

__device__ __forceinline__ void qk_norm_kv_append_nvfp4_impl(
    __nv_bfloat16* q,
    __nv_bfloat16* k,
    const __nv_bfloat16* v,
    uint8_t* kv_k_u8,
    uint8_t* kv_k_sc,
    uint8_t* kv_v_u8,
    uint8_t* kv_v_sc,
    uint32_t h_idx,
    uint32_t row_idx,
    uint64_t tok_idx,
    uint32_t n_q,
    uint32_t n_kv,
    uint32_t head_dim,
    float eps,
    float* s_w,
    float* s_buf,
    float* s_vbuf
) {
    const uint32_t tid = threadIdx.x;
    const bool is_q = (h_idx < n_q);
    const uint32_t h = is_q ? h_idx : (h_idx - n_q);
    __nv_bfloat16* vec = is_q
        ? (q + (static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(n_q) + h) * static_cast<uint64_t>(head_dim))
        : (k + (static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(n_kv) + h) * static_cast<uint64_t>(head_dim));

    const float raw = __bfloat162float(vec[tid]);
    float ss = siphon_dsl::warp_sum_f32(raw * raw);
    if ((tid & 31u) == 0u) s_w[tid >> 5u] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) / static_cast<float>(head_dim) + eps);
    const float normed = raw * inv;
    vec[tid] = __float2bfloat16_rn(normed);

    if (is_q) return;

    s_buf[tid] = normed;
    const uint64_t v_off = (static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(n_kv) + h) * static_cast<uint64_t>(head_dim);
    s_vbuf[tid] = __bfloat162float(v[v_off + tid]);
    __syncthreads();

    // 8 blocks of 16 elements along head_dim=128 -> threads 0..7 encode K, threads 8..15 encode V
    const uint64_t slot_h = tok_idx * static_cast<uint64_t>(n_kv) + h;
    if (tid < 16u) {
        const bool is_v = (tid >= 8u);
        const uint32_t blk = tid & 7u;
        const float* src = is_v ? &s_vbuf[blk * 16u] : &s_buf[blk * 16u];
        uint8_t* dst_u8 = (is_v ? kv_v_u8 : kv_k_u8) + slot_h * 64u + blk * 8u;
        uint8_t* dst_sc = (is_v ? kv_v_sc : kv_k_sc) + slot_h * 8u + blk;
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(src[j]));
        const uint8_t sc_b = siphon_dsl::f32_to_fp8_e4m3_bits(fmaxf(amax / 6.0f, 1.0f / 512.0f));
        const float inv_sc = 1.0f / siphon_dsl::e4m3_to_f32(sc_b);
        *dst_sc = sc_b;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t n0 = siphon_dsl::f32_to_e2m1_nibble(src[2 * j] * inv_sc);
            const uint8_t n1 = siphon_dsl::f32_to_e2m1_nibble(src[2 * j + 1] * inv_sc);
            dst_u8[j] = static_cast<uint8_t>(n0 | (n1 << 4u));
        }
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

    // Generic fallback for non-128 head_dim or gqa > 16
    for (uint32_t r = warp; r < gqa; r += 4u) {
        const uint32_t qh = qh0 + r;
        const uint64_t q_base = (static_cast<uint64_t>(row_idx) * static_cast<uint64_t>(n_q) + qh) * static_cast<uint64_t>(head_dim);
        float m_run = -1e30f;
        float l_run = 0.0f;
        for (uint32_t d0 = lane; d0 < head_dim; d0 += 32u) {
            out_y[q_base + d0] = __float2bfloat16_rn(0.0f);
        }
        float o_val = 0.0f;
        for (uint32_t p_idx = start_pos; p_idx < end_pos; ++p_idx) {
            const uint32_t slot = (is_ring != 0u) ? (p_idx % kv_cap) : p_idx;
            const uint64_t kv_base = (static_cast<uint64_t>(slot) * static_cast<uint64_t>(n_kv) + kvh) * static_cast<uint64_t>(head_dim);
            float dot = 0.0f;
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                dot = fmaf(__bfloat162float(q[q_base + d]) * scale, __bfloat162float(kv_k_b[kv_base + d]), dot);
            }
            const float score = siphon_dsl::warp_sum_f32(dot);
            const float m_new = fmaxf(m_run, score);
            const float alpha = __expf(m_run - m_new);
            const float pw = __expf(score - m_new);
            if (lane < head_dim) {
                o_val = fmaf(pw, __bfloat162float(kv_v_b[kv_base + lane]), o_val * alpha);
            }
            l_run = fmaf(l_run, alpha, pw);
            m_run = m_new;
        }
        if (lane < head_dim) {
            float res = (l_run > 0.0f) ? (o_val / l_run) : 0.0f;
            if (use_gate != 0u) res *= siphon_dsl::fast_sigmoid_f32(__bfloat162float(gate[q_base + lane]));
            out_y[q_base + lane] = __float2bfloat16_rn(res);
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
                let restrict_q = if role.allows_cuda_restrict(pdl_enabled) {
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

fn kv_decode_cuda(enc: QuantEncoding, expr: &str) -> String {
    match enc {
        QuantEncoding::Bf16 => format!("__bfloat162float({expr})"),
        QuantEncoding::F16 => format!("__half2float({expr})"),
        QuantEncoding::Fp8E4m3 => format!("siphon_dsl::e4m3_to_f32({expr})"),
        _ => format!("static_cast<float>({expr})"),
    }
}

fn kv_encode_cuda(enc: QuantEncoding, expr: &str) -> String {
    match enc {
        QuantEncoding::Bf16 => format!("__float2bfloat16_rn({expr})"),
        QuantEncoding::F16 => format!("__float2half_rn({expr})"),
        QuantEncoding::Fp8E4m3 => format!("siphon_dsl::f32_to_fp8_e4m3_bits({expr})"),
        _ => expr.to_owned(),
    }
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
    let sig = format_cuda_signature(&params, pdl_enabled);
    let attrs = attrs_for(sched, is_sm89);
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
            if spec.kv_enc == QuantEncoding::Nvfp4 {
                if is_batched {
                    let _ = writeln!(
                        out,
                        "    const uint32_t h_idx = blockIdx.x;\n\
                             const uint32_t b = blockIdx.y;\n\
                             if (b >= batch || h_idx >= n_q + n_kv || threadIdx.x >= head_dim) return;\n\
                             __shared__ float s_w[4];\n\
                             __shared__ float s_buf[128];\n\
                             __shared__ float s_vbuf[128];\n\
                             laminar_attn_cuda::qk_norm_kv_append_nvfp4_impl(\n\
                                 q, k, v, kv_k_u8, kv_k_sc, kv_v_u8, kv_v_sc,\n\
                                 h_idx, b, static_cast<uint64_t>(slot_tok_offsets[b]) + static_cast<uint64_t>(pos_ids[b]),\n\
                                 n_q, n_kv, head_dim, eps, s_w, s_buf, s_vbuf\n\
                             );\n\
                         }}"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "    const uint32_t h_idx = blockIdx.x;\n\
                             const uint32_t t = blockIdx.y;\n\
                             if (t >= n_toks || h_idx >= n_q + n_kv || threadIdx.x >= head_dim) return;\n\
                             __shared__ float s_w[4];\n\
                             __shared__ float s_buf[128];\n\
                             __shared__ float s_vbuf[128];\n\
                             laminar_attn_cuda::qk_norm_kv_append_nvfp4_impl(\n\
                                 q, k, v, kv_k_u8, kv_k_sc, kv_v_u8, kv_v_sc,\n\
                                 h_idx, t, static_cast<uint64_t>(pos0 + t),\n\
                                 n_q, n_kv, head_dim, eps, s_w, s_buf, s_vbuf\n\
                             );\n\
                         }}"
                    );
                }
                return [(spec.num_q_heads + spec.num_kv_heads) as u32, 1, 1];
            }

            // Fast exact path for BF16 + Weightless + RopeHalfSplit (Muse Glimmer SWA/global KV append).
            if spec.kv_enc == QuantEncoding::Bf16
                && spec.qk_norm == QkNormKind::Weightless
                && matches!(spec.pos_enc, PosEncKind::RopeHalfSplit | PosEncKind::None)
            {
                if is_batched {
                    let _ = writeln!(
                        out,
                        "    const uint32_t h_idx = blockIdx.x;\n\
                             const uint32_t b = blockIdx.y;\n\
                             if (b >= batch || h_idx >= n_q + n_kv) return;\n\
                             __shared__ float s_w[2];\n\
                             laminar_attn_cuda::qk_norm_rope_kv_append_bf16_impl(\n\
                                 q, k, v, kv_k, kv_v, h_idx, b, pos_ids[b],\n\
                                 static_cast<uint64_t>(b) * static_cast<uint64_t>(slot_kv_stride),\n\
                                 n_q, n_kv, head_dim, eps, rope_theta, use_rope, kv_cap, is_ring, s_w\n\
                             );\n\
                         }}"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "    const uint32_t h_idx = blockIdx.x;\n\
                             const uint32_t t = blockIdx.y;\n\
                             if (t >= n_toks || h_idx >= n_q + n_kv) return;\n\
                             __shared__ float s_w[2];\n\
                             laminar_attn_cuda::qk_norm_rope_kv_append_bf16_impl(\n\
                                 q, k, v, kv_k, kv_v, h_idx, t, pos0 + t, 0ull,\n\
                                 n_q, n_kv, head_dim, eps, rope_theta, use_rope, kv_cap, is_ring, s_w\n\
                             );\n\
                         }}"
                    );
                }
                return [(spec.num_q_heads + spec.num_kv_heads) as u32, 1, 1];
            }

            // Generalized path for F16/FP8 KV, Standard/OnePlusW QK-norm, or Interleaved RoPE.
            let row_lim = if is_batched { "batch" } else { "n_toks" };
            let pos_expr = if is_batched {
                "pos_ids[row]"
            } else {
                "pos0 + row"
            };
            let slot_base = if is_batched {
                "static_cast<uint64_t>(row) * static_cast<uint64_t>(slot_kv_stride)"
            } else {
                "0ull"
            };
            let idx0 = match spec.pos_enc {
                PosEncKind::RopeInterleaved => "2u * tid",
                PosEncKind::RopeHalfSplit | PosEncKind::None => "tid",
            };
            let idx1 = match spec.pos_enc {
                PosEncKind::RopeInterleaved => "2u * tid + 1u",
                PosEncKind::RopeHalfSplit | PosEncKind::None => "tid + half_d",
            };
            let norm_block = match spec.qk_norm {
                QkNormKind::None => String::new(),
                QkNormKind::Weightless => "    float ss = siphon_dsl::warp_sum_f32(x0 * x0 + x1 * x1);\n\
                     if ((tid & 31u) == 0u) s_w[tid >> 5u] = ss;\n\
                     __syncthreads();\n\
                     const float inv = rsqrtf((s_w[0] + s_w[1]) / static_cast<float>(head_dim) + eps);\n\
                     x0 *= inv;\n\
                     x1 *= inv;\n"
                    .to_owned(),
                QkNormKind::Standard => "    float ss = siphon_dsl::warp_sum_f32(x0 * x0 + x1 * x1);\n\
                     if ((tid & 31u) == 0u) s_w[tid >> 5u] = ss;\n\
                     __syncthreads();\n\
                     const float inv = rsqrtf((s_w[0] + s_w[1]) / static_cast<float>(head_dim) + eps);\n\
                     const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;\n\
                     x0 *= inv * __bfloat162float(nw[i0]);\n\
                     x1 *= inv * __bfloat162float(nw[i1]);\n"
                    .to_owned(),
                QkNormKind::OnePlusW => "    float ss = siphon_dsl::warp_sum_f32(x0 * x0 + x1 * x1);\n\
                     if ((tid & 31u) == 0u) s_w[tid >> 5u] = ss;\n\
                     __syncthreads();\n\
                     const float inv = rsqrtf((s_w[0] + s_w[1]) / static_cast<float>(head_dim) + eps);\n\
                     const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;\n\
                     x0 *= inv * (1.0f + __bfloat162float(nw[i0]));\n\
                     x1 *= inv * (1.0f + __bfloat162float(nw[i1]));\n"
                    .to_owned(),
            };
            let key_enc0 = kv_encode_cuda(spec.kv_enc, "x0");
            let key_enc1 = kv_encode_cuda(spec.kv_enc, "x1");
            let val_enc0 = kv_encode_cuda(spec.kv_enc, "__bfloat162float(v[v_off + i0])");
            let val_enc1 = kv_encode_cuda(spec.kv_enc, "__bfloat162float(v[v_off + i1])");
            let _ = writeln!(
                out,
                "    const uint32_t h_idx = blockIdx.x;\n\
                     const uint32_t row = blockIdx.y;\n\
                     const uint32_t tid = threadIdx.x;\n\
                     const uint32_t half_d = head_dim >> 1u;\n\
                     if (row >= {row_lim} || h_idx >= n_q + n_kv) return;\n\
                     const bool active = (tid < half_d);\n\
                     __shared__ float s_w[2];\n\
                     const bool is_q = (h_idx < n_q);\n\
                     const uint32_t h = is_q ? h_idx : (h_idx - n_q);\n\
                     __nv_bfloat16* vec = is_q\n\
                         ? (q + (static_cast<uint64_t>(row) * static_cast<uint64_t>(n_q) + h) * static_cast<uint64_t>(head_dim))\n\
                         : (k + (static_cast<uint64_t>(row) * static_cast<uint64_t>(n_kv) + h) * static_cast<uint64_t>(head_dim));\n\
                     const uint32_t i0 = {idx0};\n\
                     const uint32_t i1 = {idx1};\n\
                     float x0 = active ? __bfloat162float(vec[i0]) : 0.0f;\n\
                     float x1 = active ? __bfloat162float(vec[i1]) : 0.0f;\n\
                 {norm_block}\
                     if (!active) return;\n\
                     const uint32_t pos = {pos_expr};\n\
                     if (use_rope != 0u) {{\n\
                         const float freq = static_cast<float>(pos) / powf(rope_theta, static_cast<float>(2u * tid) / static_cast<float>(head_dim));\n\
                         float sn, cs;\n\
                         __sincosf(freq, &sn, &cs);\n\
                         const float r0 = x0 * cs - x1 * sn;\n\
                         const float r1 = x1 * cs + x0 * sn;\n\
                         x0 = r0; x1 = r1;\n\
                     }}\n\
                     vec[i0] = __float2bfloat16_rn(x0);\n\
                     vec[i1] = __float2bfloat16_rn(x1);\n\
                     if (!is_q) {{\n\
                         const uint32_t slot = (is_ring != 0u) ? (pos % kv_cap) : pos;\n\
                         const uint64_t dst_off = {slot_base} + (static_cast<uint64_t>(slot) * static_cast<uint64_t>(n_kv) + h) * static_cast<uint64_t>(head_dim);\n\
                         const uint64_t v_off = (static_cast<uint64_t>(row) * static_cast<uint64_t>(n_kv) + h) * static_cast<uint64_t>(head_dim);\n\
                         kv_k[dst_off + i0] = {key_enc0};\n\
                         kv_k[dst_off + i1] = {key_enc1};\n\
                         kv_v[dst_off + i0] = {val_enc0};\n\
                         kv_v[dst_off + i1] = {val_enc1};\n\
                     }}\n\
                 }}"
            );
            [(spec.num_q_heads + spec.num_kv_heads) as u32, 1, 1]
        }

        AttentionOp::GqaAttn => {
            if spec.kv_enc == QuantEncoding::Bf16 {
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
                return [spec.num_kv_heads as u32, 1, 1];
            }

            // Generalized F16 / FP8_E4M3 GQA attention path.
            let row_lim = if is_batched { "batch" } else { "n_toks" };
            let pos_expr = if is_batched {
                "pos_ids[row]"
            } else {
                "pos0 + row"
            };
            let slot_off = if is_batched {
                "static_cast<uint64_t>(row) * static_cast<uint64_t>(slot_kv_stride)"
            } else {
                "0ull"
            };
            let dec_k = kv_decode_cuda(spec.kv_enc, "kv_k[kv_base + d]");
            let dec_v = kv_decode_cuda(spec.kv_enc, "kv_v[kv_base + d]");
            let gate_expr = if spec.output_gate == OutputGateKind::SigmoidGate {
                "if (use_gate != 0u) res *= siphon_dsl::fast_sigmoid_f32(__bfloat162float(gate[q_base + d]));"
            } else {
                "(void)gate; (void)use_gate;"
            };
            let _ = writeln!(
                out,
                "    const uint32_t kvh = blockIdx.x;\n\
                     const uint32_t row = blockIdx.y;\n\
                     if (kvh >= n_kv || row >= {row_lim}) return;\n\
                     const uint32_t warp = threadIdx.x >> 5u;\n\
                     const uint32_t lane = threadIdx.x & 31u;\n\
                     const uint32_t gqa = n_q / n_kv;\n\
                     const uint32_t qh0 = kvh * gqa;\n\
                     const uint32_t q_pos = {pos_expr};\n\
                     const uint32_t start_pos = (window > 0u && q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;\n\
                     const uint32_t end_pos = q_pos + 1u;\n\
                     const uint64_t slot_base = {slot_off};\n\
                     for (uint32_t r = warp; r < gqa; r += 4u) {{\n\
                         const uint32_t qh = qh0 + r;\n\
                         const uint64_t q_base = (static_cast<uint64_t>(row) * static_cast<uint64_t>(n_q) + qh) * static_cast<uint64_t>(head_dim);\n\
                         float m_run = -1e30f, l_run = 0.0f;\n\
                         float o_acc[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n\
                         for (uint32_t p_idx = start_pos; p_idx < end_pos; ++p_idx) {{\n\
                             const uint32_t slot = (is_ring != 0u) ? (p_idx % kv_cap) : p_idx;\n\
                             const uint64_t kv_base = slot_base + (static_cast<uint64_t>(slot) * static_cast<uint64_t>(n_kv) + kvh) * static_cast<uint64_t>(head_dim);\n\
                             float dot = 0.0f;\n\
                             for (uint32_t d = lane; d < head_dim; d += 32u) {{\n\
                                 dot = fmaf(__bfloat162float(q[q_base + d]) * scale, {dec_k}, dot);\n\
                             }}\n\
                             const float sc = siphon_dsl::warp_sum_f32(dot);\n\
                             const float m_new = fmaxf(m_run, sc);\n\
                             const float alpha = __expf(m_run - m_new);\n\
                             const float pw = __expf(sc - m_new);\n\
                             for (uint32_t j = 0u; j < 4u; ++j) {{\n\
                                 const uint32_t d = lane + j * 32u;\n\
                                 if (d < head_dim) o_acc[j] = fmaf(pw, {dec_v}, o_acc[j] * alpha);\n\
                             }}\n\
                             l_run = fmaf(l_run, alpha, pw);\n\
                             m_run = m_new;\n\
                         }}\n\
                         for (uint32_t j = 0u; j < 4u; ++j) {{\n\
                             const uint32_t d = lane + j * 32u;\n\
                             if (d < head_dim) {{\n\
                                 float res = (l_run > 0.0f) ? (o_acc[j] / l_run) : 0.0f;\n\
                                 {gate_expr}\n\
                                 out_y[q_base + d] = __float2bfloat16_rn(res);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}"
            );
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

            if spec.kv_enc == QuantEncoding::Bf16 {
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
                return [spec.num_q_heads as u32, 1, spec.num_splits as u32];
            }

            // Generalized F16 / FP8_E4M3 Split-K path.
            let row_lim = if is_batched { "batch" } else { "n_toks" };
            let pos_expr = if is_batched {
                "pos_ids[row]"
            } else {
                "pos0 + row"
            };
            let slot_off = if is_batched {
                "static_cast<uint64_t>(row) * static_cast<uint64_t>(slot_kv_stride)"
            } else {
                "0ull"
            };
            let dec_k = kv_decode_cuda(spec.kv_enc, "kv_k[kv_off + j]");
            let dec_v = kv_decode_cuda(spec.kv_enc, "kv_v[kv_off + j]");
            let _ = writeln!(
                out,
                "    const uint32_t qh = blockIdx.x;\n\
                     const uint32_t row = blockIdx.y;\n\
                     const uint32_t sp = blockIdx.z;\n\
                     const uint32_t lane = threadIdx.x & 31u;\n\
                     if (qh >= n_q || row >= {row_lim} || sp >= n_splits || threadIdx.x >= 32u) return;\n\
                     const uint32_t kvh = qh / (n_q / n_kv);\n\
                     const uint32_t q_pos = {pos_expr};\n\
                     const uint32_t start_pos = (window > 0u && q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;\n\
                     const uint32_t end_pos = q_pos + 1u;\n\
                     const uint32_t kv_len = end_pos - start_pos;\n\
                     const uint32_t chunk = (kv_len + n_splits - 1u) / n_splits;\n\
                     const uint32_t s_start = start_pos + sp * chunk;\n\
                     const uint32_t s_end = min(end_pos, s_start + chunk);\n\
                     const uint64_t slot_base = {slot_off};\n\
                     const uint64_t q_off = (static_cast<uint64_t>(row) * static_cast<uint64_t>(n_q) + qh) * static_cast<uint64_t>(head_dim) + lane * 4u;\n\
                     float qv[4];\n\
                     #pragma unroll\n\
                     for (uint32_t j = 0u; j < 4u; ++j) qv[j] = __bfloat162float(q[q_off + j]) * scale;\n\
                     float m_run = -1e30f, l_run = 0.0f;\n\
                     float o_run[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n\
                     for (uint32_t p_idx = s_start; p_idx < s_end; ++p_idx) {{\n\
                         const uint32_t slot = (is_ring != 0u) ? (p_idx % kv_cap) : p_idx;\n\
                         const uint64_t kv_off = slot_base + (static_cast<uint64_t>(slot) * static_cast<uint64_t>(n_kv) + kvh) * static_cast<uint64_t>(head_dim) + lane * 4u;\n\
                         float dot_loc = 0.0f;\n\
                         #pragma unroll\n\
                         for (uint32_t j = 0u; j < 4u; ++j) dot_loc = fmaf(qv[j], {dec_k}, dot_loc);\n\
                         const float sc = siphon_dsl::warp_sum_f32(dot_loc);\n\
                         const float m_new = fmaxf(m_run, sc);\n\
                         const float alpha = __expf(m_run - m_new);\n\
                         const float pw = __expf(sc - m_new);\n\
                         #pragma unroll\n\
                         for (uint32_t j = 0u; j < 4u; ++j) o_run[j] = fmaf({dec_v}, pw, o_run[j] * alpha);\n\
                         l_run = fmaf(l_run, alpha, pw);\n\
                         m_run = m_new;\n\
                     }}\n\
                     const uint64_t slot_out = (static_cast<uint64_t>(row) * static_cast<uint64_t>(n_q) + qh) * static_cast<uint64_t>(n_splits) + sp;\n\
                     #pragma unroll\n\
                     for (uint32_t j = 0u; j < 4u; ++j) part_o[slot_out * static_cast<uint64_t>(head_dim) + lane * 4u + j] = o_run[j];\n\
                     if (lane == 0u) {{\n\
                         part_ml[slot_out * 2u] = (l_run > 0.0f) ? m_run : -1e30f;\n\
                         part_ml[slot_out * 2u + 1u] = l_run;\n\
                     }}\n\
                 }}"
            );
            [spec.num_q_heads as u32, 1, spec.num_splits as u32]
        }

        AttentionOp::SplitkReduce => {
            let _ = writeln!(
                out,
                "    const uint32_t qh = blockIdx.x;\n\
                     const uint32_t t = blockIdx.y;\n\
                     const uint32_t tid = threadIdx.x;\n\
                     if (qh >= n_q || t >= n_toks || tid >= head_dim) return;\n\
                     const uint64_t base_slot = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_q) + qh) * static_cast<uint64_t>(n_splits);\n\
                     float m_max = -1e30f;\n\
                     for (uint32_t sp = 0u; sp < n_splits; ++sp) {{\n\
                         const float l_sp = part_ml[(base_slot + sp) * 2u + 1u];\n\
                         if (l_sp > 0.0f) {{\n\
                             m_max = fmaxf(m_max, part_ml[(base_slot + sp) * 2u]);\n\
                         }}\n\
                     }}\n\
                     float o_tot = 0.0f;\n\
                     float l_tot = 0.0f;\n\
                     for (uint32_t sp = 0u; sp < n_splits; ++sp) {{\n\
                         const float l_sp = part_ml[(base_slot + sp) * 2u + 1u];\n\
                         if (l_sp > 0.0f) {{\n\
                             const float m_sp = part_ml[(base_slot + sp) * 2u];\n\
                             const float w = __expf(m_sp - m_max);\n\
                             o_tot += part_o[(base_slot + sp) * static_cast<uint64_t>(head_dim) + tid] * w;\n\
                             l_tot += l_sp * w;\n\
                         }}\n\
                     }}\n\
                     const uint64_t q_off = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_q) + qh) * static_cast<uint64_t>(head_dim);\n\
                     float res = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;\n\
                     if (use_gate != 0u) {{\n\
                         res *= siphon_dsl::fast_sigmoid_f32(__bfloat162float(gate[q_off + tid]));\n\
                     }}\n\
                     out_y[q_off + tid] = __float2bfloat16_rn(res);\n\
                 }}"
            );
            [spec.num_q_heads as u32, 1, 1]
        }

        AttentionOp::DsaKvAppend => {
            if spec.kv_enc == QuantEncoding::Nvfp4 {
                let _ = writeln!(
                    out,
                    "    const uint32_t tok = blockIdx.x;\n\
                         const uint32_t is_v = blockIdx.y;\n\
                         const uint32_t lane = threadIdx.x & 31u;\n\
                         if (tok >= num_tokens) return;\n\
                         const uint64_t src_off = static_cast<uint64_t>(tok) * static_cast<uint64_t>(qkv_stride)\n\
                             + static_cast<uint64_t>((is_v == 0u) ? k_offset : v_offset)\n\
                             + static_cast<uint64_t>(lane) * 8ull;\n\
                         const uint4 xv = *reinterpret_cast<const uint4*>(qkv + src_off);\n\
                         float vals[8];\n\
                         vals[0] = siphon_dsl::bf16_lo(xv.x); vals[1] = siphon_dsl::bf16_hi(xv.x);\n\
                         vals[2] = siphon_dsl::bf16_lo(xv.y); vals[3] = siphon_dsl::bf16_hi(xv.y);\n\
                         vals[4] = siphon_dsl::bf16_lo(xv.z); vals[5] = siphon_dsl::bf16_hi(xv.z);\n\
                         vals[6] = siphon_dsl::bf16_lo(xv.w); vals[7] = siphon_dsl::bf16_hi(xv.w);\n\
                         float am = 0.0f;\n\
                         #pragma unroll\n\
                         for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(vals[i]));\n\
                         am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));\n\
                         const __half sc_h = __float2half(am * (1.0f / 6.0f));\n\
                         const float sc = __half2float(sc_h);\n\
                         const float inv_sc = (sc > 1e-12f) ? __fdividef(1.0f, sc) : 0.0f;\n\
                         uint32_t packed = 0u;\n\
                         #pragma unroll\n\
                         for (int j = 0; j < 4; ++j) {{\n\
                             const uint8_t lo = siphon_dsl::f32_to_e2m1_nibble(vals[2 * j] * inv_sc);\n\
                             const uint8_t hi = siphon_dsl::f32_to_e2m1_nibble(vals[2 * j + 1] * inv_sc);\n\
                             packed |= static_cast<uint32_t>(lo | (hi << 4u)) << (j * 8u);\n\
                         }}\n\
                         const uint64_t pos = static_cast<uint64_t>(start_pos + tok);\n\
                         uint8_t* dst_q = (is_v == 0u) ? k_q : v_q;\n\
                         __half* dst_s = (is_v == 0u) ? k_s : v_s;\n\
                         *reinterpret_cast<uint32_t*>(dst_q + pos * 128ull + static_cast<uint64_t>(lane) * 4ull) = packed;\n\
                         if ((lane & 1u) == 0u) {{\n\
                             dst_s[pos * 16ull + (lane >> 1u)] = sc_h;\n\
                         }}\n\
                     }}"
                );
                [1, 2, 1]
            } else {
                let _ = writeln!(
                    out,
                    "    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;\n\
                         const uint32_t t = blockIdx.y;\n\
                         if (d >= head_dim || t >= num_tokens) return;\n\
                         const uint64_t src = static_cast<uint64_t>(t) * static_cast<uint64_t>(qkv_stride);\n\
                         const uint64_t dst = static_cast<uint64_t>(start_pos + t) * static_cast<uint64_t>(head_dim) + d;\n\
                         k_cache[dst] = qkv[src + k_offset + d];\n\
                         v_cache[dst] = qkv[src + v_offset + d];\n\
                     }}"
                );
                [(spec.head_dim as u32).div_ceil(256).max(1), 1, 1]
            }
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
            let _ = writeln!(
                out,
                "    const uint32_t h_idx = blockIdx.x;\n\
                     const uint32_t t = blockIdx.y;\n\
                     const uint32_t tid = threadIdx.x;\n\
                     const uint32_t half_d = head_dim >> 1u;\n\
                     if (t >= n_toks) return;\n\
                     const bool is_q = (do_q != 0u) && (h_idx < n_q);\n\
                     if (!is_q && ((do_q != 0u) ? (h_idx >= n_q + n_kv) : (h_idx >= n_kv))) return;\n\
                     const bool active = (tid < half_d);\n\
                     const uint32_t h = is_q ? h_idx : ((do_q != 0u) ? (h_idx - n_q) : h_idx);\n\
                     __nv_bfloat16* vec = is_q\n\
                         ? (q + (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_q) + h) * static_cast<uint64_t>(head_dim))\n\
                         : (k + (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_kv) + h) * static_cast<uint64_t>(head_dim));\n\
                     const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;\n\
                     float x0 = active ? __bfloat162float(vec[tid]) : 0.0f;\n\
                     float x1 = active ? __bfloat162float(vec[tid + half_d]) : 0.0f;\n\
                     __shared__ float s_w[2];\n\
                     float ss = siphon_dsl::warp_sum_f32(x0 * x0 + x1 * x1);\n\
                     if ((tid & 31u) == 0u) s_w[tid >> 5u] = ss;\n\
                     __syncthreads();\n\
                     if (!active) return;\n\
                     const float inv = rsqrtf((s_w[0] + s_w[1]) / static_cast<float>(head_dim) + eps);\n\
                     x0 = x0 * inv * __bfloat162float(nw[tid]);\n\
                     x1 = x1 * inv * __bfloat162float(nw[tid + half_d]);\n\
                     const float pos = static_cast<float>(pos0 + t);\n\
                     const float freq = pos / powf(rope_theta, static_cast<float>(2u * tid) / static_cast<float>(head_dim));\n\
                     float sn, cs;\n\
                     __sincosf(freq, &sn, &cs);\n\
                     const float r0 = x0 * cs - x1 * sn;\n\
                     const float r1 = x1 * cs + x0 * sn;\n\
                     vec[tid] = __float2bfloat16_rn(r0);\n\
                     vec[tid + half_d] = __float2bfloat16_rn(r1);\n\
                     if (!is_q && write_kv != 0u) {{\n\
                         const uint32_t slot = (pos0 + t) % kv_cap;\n\
                         const uint64_t dst_off = (static_cast<uint64_t>(slot) * static_cast<uint64_t>(n_kv) + h) * static_cast<uint64_t>(head_dim);\n\
                         const uint64_t v_off = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_kv) + h) * static_cast<uint64_t>(head_dim);\n\
                         kv_k[dst_off + tid] = __float2bfloat16_rn(r0);\n\
                         kv_k[dst_off + tid + half_d] = __float2bfloat16_rn(r1);\n\
                         kv_v[dst_off + tid] = v[v_off + tid];\n\
                         kv_v[dst_off + tid + half_d] = v[v_off + tid + half_d];\n\
                     }}\n\
                 }}"
            );
            [(spec.num_q_heads + spec.num_kv_heads) as u32, 1, 1]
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
        AttentionOp::DsaIndexerScores => {
            let k_load = match spec.kv_enc {
                QuantEncoding::Fp8E4m3 => {
                    "    const uint8_t* kc = idx_k_q + static_cast<uint64_t>(k_pos) * 128ull;\n\
                         const uchar4 kb = *reinterpret_cast<const uchar4*>(kc + lane * 4u);\n\
                         const float ks = idx_k_s[k_pos];\n\
                         const float k0 = siphon_dsl::e4m3_to_f32(kb.x) * ks;\n\
                         const float k1 = siphon_dsl::e4m3_to_f32(kb.y) * ks;\n\
                         const float k2 = siphon_dsl::e4m3_to_f32(kb.z) * ks;\n\
                         const float k3 = siphon_dsl::e4m3_to_f32(kb.w) * ks;"
                }
                QuantEncoding::Int4G32 => {
                    "    const uint8_t* kc = idx_k_q + static_cast<uint64_t>(k_pos) * 64ull;\n\
                         const uint16_t packed = *reinterpret_cast<const uint16_t*>(kc + lane * 2u);\n\
                         const float ks = __half2float(idx_k_s[static_cast<uint64_t>(k_pos) * 4ull + (lane >> 3u)]);\n\
                         const float k0 = static_cast<float>(static_cast<int32_t>(packed & 0xfu) - 8) * ks;\n\
                         const float k1 = static_cast<float>(static_cast<int32_t>((packed >> 4u) & 0xfu) - 8) * ks;\n\
                         const float k2 = static_cast<float>(static_cast<int32_t>((packed >> 8u) & 0xfu) - 8) * ks;\n\
                         const float k3 = static_cast<float>(static_cast<int32_t>((packed >> 12u) & 0xfu) - 8) * ks;"
                }
                _ => {
                    "    const __nv_bfloat16* kc = idx_k_cache + static_cast<uint64_t>(k_pos) * 128ull;\n\
                         const uint2 kv = *reinterpret_cast<const uint2*>(kc + lane * 4u);\n\
                         const float k0 = siphon_dsl::bf16_lo(kv.x);\n\
                         const float k1 = siphon_dsl::bf16_hi(kv.x);\n\
                         const float k2 = siphon_dsl::bf16_lo(kv.y);\n\
                         const float k3 = siphon_dsl::bf16_hi(kv.y);"
                }
            };
            let _ = writeln!(
                out,
                "    const uint32_t warp_id = threadIdx.x >> 5u;\n\
                     const uint32_t lane = threadIdx.x & 31u;\n\
                     const uint32_t row = blockIdx.y;\n\
                     const uint32_t k_pos = blockIdx.x * 4u + warp_id;\n\
                     if (row >= num_tokens) return;\n\
                     const uint32_t q_pos = start_pos + row;\n\
                     if (k_pos > q_pos) return;\n\
                     if (k_pos == q_pos) {{\n\
                         if (lane == 0u) scores[static_cast<uint64_t>(row) * static_cast<uint64_t>(score_stride) + k_pos] = 3.402823e38f;\n\
                         return;\n\
                     }}\n\
                 {k_load}\n\
                     const __nv_bfloat16* qr = q_idx + static_cast<uint64_t>(row) * 512ull;\n\
                     const __nv_bfloat16* wr = kw + static_cast<uint64_t>(row) * static_cast<uint64_t>(kw_stride) + 128ull;\n\
                     float total = 0.0f;\n\
                     #pragma unroll\n\
                     for (uint32_t h = 0u; h < 4u; ++h) {{\n\
                         const uint2 qv = *reinterpret_cast<const uint2*>(qr + h * 128u + lane * 4u);\n\
                         const float partial = fmaf(siphon_dsl::bf16_lo(qv.x), k0,\n\
                                               fmaf(siphon_dsl::bf16_hi(qv.x), k1,\n\
                                               fmaf(siphon_dsl::bf16_lo(qv.y), k2,\n\
                                                    siphon_dsl::bf16_hi(qv.y) * k3)));\n\
                         const float dot = siphon_dsl::warp_sum_f32(partial);\n\
                         const float w = __bfloat162float(wr[h]) * weights_scale;\n\
                         total = fmaf(w, fmaxf(0.0f, dot), total);\n\
                     }}\n\
                     if (lane == 0u) scores[static_cast<uint64_t>(row) * static_cast<uint64_t>(score_stride) + k_pos] = total;\n\
                 }}"
            );
            [512, 1, 1]
        }
        AttentionOp::DsaIdxKNormAppend => {
            let _ = writeln!(
                out,
                "    const uint32_t row = blockIdx.x;\n\
                     if (row >= num_tokens) return;\n\
                     const uint32_t tid = threadIdx.x;\n\
                     const uint32_t warp = tid >> 5u;\n\
                     const uint32_t lane = tid & 31u;\n\
                     __shared__ float s_sum[4];\n\
                     const float xv = __bfloat162float(kw[static_cast<uint64_t>(row) * static_cast<uint64_t>(kw_stride) + tid]);\n\
                     const float ws = siphon_dsl::warp_sum_f32(xv);\n\
                     if (lane == 0u) s_sum[warp] = ws;\n\
                     __syncthreads();\n\
                     const float m = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / 128.0f);\n\
                     const float d = xv - m;\n\
                     const float wsq = siphon_dsl::warp_sum_f32(d * d);\n\
                     if (lane == 0u) s_sum[warp] = wsq;\n\
                     __syncthreads();\n\
                     const float inv_std = rsqrtf((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / 128.0f) + eps);\n\
                     const float y = fmaf(d * inv_std, __bfloat162float(k_norm_w[tid]), __bfloat162float(k_norm_b[tid]));\n\
                     float amax = siphon_dsl::warp_max_f32(fabsf(y));\n\
                     const __half sc_h = __float2half(fmaxf(amax * (1.0f / 7.0f), 1e-12f));\n\
                     const float sc = __half2float(sc_h);\n\
                     const uint64_t dst_pos = static_cast<uint64_t>(start_pos) + static_cast<uint64_t>(row);\n\
                     if (lane == 0u) idx_k_s[dst_pos * 4ull + warp] = sc_h;\n\
                     const float qf = fminf(fmaxf(rintf(y / sc), -7.0f), 7.0f) + 8.0f;\n\
                     const uint32_t q_u = static_cast<uint32_t>(qf);\n\
                     const uint32_t peer = __shfl_xor_sync(0xffffffffu, q_u, 1);\n\
                     if ((tid & 1u) == 0u) idx_k_q[dst_pos * 64ull + (tid >> 1u)] = static_cast<uint8_t>((q_u & 0xfu) | ((peer & 0xfu) << 4u));\n\
                 }}"
            );
            [1, 1, 1]
        }
        AttentionOp::DsaIndexerTopk => {
            let _ = writeln!(
                out,
                "    const uint32_t row = blockIdx.x;\n\
                     const uint32_t tid = threadIdx.x;\n\
                     const uint32_t warp_id = tid >> 5u;\n\
                     const uint32_t lane = tid & 31u;\n\
                     if (row >= num_tokens) return;\n\
                     const uint32_t n_keys = start_pos + row + 1u;\n\
                     if (n_keys <= topk) return;\n\
                     const float* row_scores = scores + static_cast<uint64_t>(row) * static_cast<uint64_t>(score_stride);\n\
                     uint32_t* out_ids = topk_indices + static_cast<uint64_t>(row) * static_cast<uint64_t>(topk);\n\
                     __shared__ uint32_t sh_cnt[8];\n\
                     __shared__ uint32_t out_cursor;\n\
                     uint32_t lo = 0u, hi = 0xFFFFFFFFu;\n\
                     while (lo < hi) {{\n\
                         const uint32_t mid = lo + ((hi - lo) >> 1u) + 1u;\n\
                         uint32_t local_c = 0u;\n\
                         for (uint32_t k = tid; k < n_keys; k += 256u) {{\n\
                             if (siphon_dsl::float_to_ordered_u32(row_scores[k]) >= mid) local_c += 1u;\n\
                         }}\n\
                         uint32_t s = local_c;\n\
                         #pragma unroll\n\
                         for (int offset = 16; offset > 0; offset >>= 1) s += __shfl_xor_sync(0xffffffffu, s, offset);\n\
                         if (lane == 0u) sh_cnt[warp_id] = s;\n\
                         __syncthreads();\n\
                         uint32_t total = 0u;\n\
                         #pragma unroll\n\
                         for (int i = 0; i < 8; ++i) total += sh_cnt[i];\n\
                         if (total >= topk) lo = mid; else hi = mid - 1u;\n\
                         __syncthreads();\n\
                     }}\n\
                     if (tid == 0u) out_cursor = 0u;\n\
                     __syncthreads();\n\
                     for (uint32_t k = tid; k < n_keys; k += 256u) {{\n\
                         if (siphon_dsl::float_to_ordered_u32(row_scores[k]) > lo) {{\n\
                             const uint32_t pos = atomicAdd(&out_cursor, 1u);\n\
                             if (pos < topk) out_ids[pos] = k;\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                     for (uint32_t k = tid; k < n_keys; k += 256u) {{\n\
                         if (siphon_dsl::float_to_ordered_u32(row_scores[k]) == lo) {{\n\
                             const uint32_t pos = atomicAdd(&out_cursor, 1u);\n\
                             if (pos < topk) out_ids[pos] = k;\n\
                         }}\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
    }
}
