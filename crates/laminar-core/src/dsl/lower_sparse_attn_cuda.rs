//! Specialized zero-spill 4-warp Split-KV CUDA C++ lowering for
//! `AttentionOp::SparseKvAttnSink` (`laminar_sparse_kv_attn_sink_nvfp4` and
//! `laminar_sparse_kv_attn_sink_bf16`).
//!
//! Preserves the exact ABI and launch geometry (`grid = [n_heads, n_tokens, 1]`,
//! `block = [128, 1, 1]`) while eliminating:
//! - All per-key CTA `__syncthreads()` barriers (`2 * max_k` -> `1` total barrier per CTA).
//! - All shared-memory traffic inside the `j` key loop (Q and accumulators stay 100% in registers).
//! - Scalar per-element NVFP4 nibble/scale loads (coalesced 4-key interleaved balanced fast paths
//!   for `head_dim == 576` and `head_dim == 512`, plus a vectorized block-16 `uint2` fallback for
//!   any `head_dim <= 1024`).
//!
//! Overflow safety:
//! - Q*K dot products are accumulated in FP32 (`fmaf`), immune to FP16 overflow for any `|q|`.
//! - 4-key V accumulation combines `p_k * (e2m1 * e4m3)` in `__half2` before adding to FP32 `acc`:
//!   since `p_k in [0, 1]` and `|e2m1 * e4m3| <= 6 * 448 = 2688`, the 4-key sum is bounded by
//!   `10752 << 65504` (mathematically FP16-overflow-free for all finite NVFP4 inputs).

use std::fmt::Write as _;

use crate::dsl::{attention_ir::AttentionSpec, spec::QuantEncoding};

/// Shared CUDA device helpers for `AttentionOp::SparseKvAttnSink` (emitted once per TU when any
/// `SparseKvAttnSink` kernel is present).
const SPARSE_ATTN_CUDA_PRELUDE: &str = r"namespace laminar_sparse_attn_cuda {

__device__ __forceinline__ __half e4m3_to_half(uint8_t bits) {
#if SIPHON_HAS_FP8_MMA
    return __half(__nv_cvt_fp8_to_halfraw(bits, __NV_E4M3));
#else
    return __float2half_rn(siphon_dsl::e4m3_to_f32(bits));
#endif
}

// Single-barrier 4-warp online-softmax merge + attention sink + coalesced BF16 output store.
__device__ __forceinline__ void merge_4warp(
    float (*s_out)[1024],
    const float* s_m,
    const float* s_l,
    const uint32_t* s_cnt,
    const float* attn_sink,
    __nv_bfloat16* out,
    uint64_t q_base,
    uint32_t h,
    uint32_t head_dim,
    uint32_t tid
) {
    const uint32_t total_valid = s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3];
    if (total_valid == 0u) {
        for (uint32_t d = tid; d < head_dim; d += 128u) {
            out[q_base + d] = __float2bfloat16_rn(0.0f);
        }
        return;
    }
    const float sink_val_log2 = attn_sink[h] * 1.4426950408889634f;
    float m_global = sink_val_log2;
    #pragma unroll
    for (uint32_t w = 0u; w < 4u; ++w) {
        if (s_cnt[w] > 0u) m_global = fmaxf(m_global, s_m[w]);
    }
    float denom = exp2f(sink_val_log2 - m_global);
    float ws[4];
    #pragma unroll
    for (uint32_t w = 0u; w < 4u; ++w) {
        if (s_cnt[w] > 0u) {
            const float s = exp2f(s_m[w] - m_global);
            ws[w] = s;
            denom = fmaf(s_l[w], s, denom);
        } else {
            ws[w] = 0.0f;
        }
    }
    const float inv_denom = 1.0f / denom;
    #pragma unroll
    for (uint32_t w = 0u; w < 4u; ++w) ws[w] *= inv_denom;
    for (uint32_t d = tid; d < head_dim; d += 128u) {
        float val = 0.0f;
        if (s_cnt[0] > 0u) val = fmaf(ws[0], s_out[0][d], val);
        if (s_cnt[1] > 0u) val = fmaf(ws[1], s_out[1][d], val);
        if (s_cnt[2] > 0u) val = fmaf(ws[2], s_out[2][d], val);
        if (s_cnt[3] > 0u) val = fmaf(ws[3], s_out[3][d], val);
        out[q_base + d] = __float2bfloat16_rn(val);
    }
}

// Balanced 2-elem/pass 4-key interleaved NVFP4 inner loop for head_dim = 64 * P
// (P=8 -> head_dim=512, P=9 -> head_dim=576). Zero idle lanes, zero SMEM in j loop, 0B spills.
template <int P>
__device__ __forceinline__ void sparse_nvfp4_balanced_4key(
    const __nv_bfloat16* q,
    const uint8_t* kv_q,
    const uint8_t* kv_s,
    const int32_t* topk_idxs,
    uint64_t q_base,
    uint64_t idx_row_base,
    uint32_t kv_len,
    uint32_t max_k,
    float scale_log2,
    uint32_t wid,
    uint32_t lane,
    float (*s_out)[1024],
    float* s_m,
    float* s_l,
    uint32_t* s_cnt
) {
    constexpr uint64_t kHalfD = static_cast<uint64_t>(P) * 32ull;
    constexpr uint64_t kNBlk = static_cast<uint64_t>(P) * 4ull;
    const uint32_t sc_lane = lane >> 3u;

    uint32_t qp[P];
    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(q + q_base);
    #pragma unroll
    for (int p = 0; p < P; ++p) qp[p] = q32[p * 32u + lane];

    float2 acc[P];
    #pragma unroll
    for (int p = 0; p < P; ++p) acc[p] = make_float2(0.0f, 0.0f);

    float max_score = -1e30f;
    float sum_exp = 0.0f;
    uint32_t valid_cnt = 0u;

    auto process_one = [&](uint32_t r_u32) {
        valid_cnt += 1u;
        const uint64_t r = static_cast<uint64_t>(r_u32);
        const uint8_t* kq = kv_q + r * kHalfD;
        const uint8_t* ks = kv_s + r * kNBlk;
        __half2 vh[P];
        float pdot = 0.0f;
        #pragma unroll
        for (int p = 0; p < P; ++p) {
            const __half sh = e4m3_to_half(ks[p * 4u + sc_lane]);
            const __half2 h2 = __hmul2(siphon_dsl::e2m1x2_to_half2(kq[p * 32u + lane]), __half2(sh, sh));
            vh[p] = h2;
            const float2 f = __half22float2(h2);
            pdot = fmaf(siphon_dsl::bf16_lo(qp[p]), f.x, fmaf(siphon_dsl::bf16_hi(qp[p]), f.y, pdot));
        }
        const float score = siphon_dsl::warp_sum_f32(pdot) * scale_log2;
        const float new_max = fmaxf(max_score, score);
        const float alpha = exp2f(max_score - new_max);
        const float prob = exp2f(score - new_max);
        sum_exp = fmaf(sum_exp, alpha, prob);
        max_score = new_max;
        #pragma unroll
        for (int p = 0; p < P; ++p) {
            const float2 f = __half22float2(vh[p]);
            acc[p].x = fmaf(prob, f.x, acc[p].x * alpha);
            acc[p].y = fmaf(prob, f.y, acc[p].y * alpha);
        }
    };

    uint32_t j = wid;
    for (; j + 12u < max_k; j += 16u) {
        const int32_t i0 = topk_idxs[idx_row_base + j];
        const int32_t i1 = topk_idxs[idx_row_base + j + 4u];
        const int32_t i2 = topk_idxs[idx_row_base + j + 8u];
        const int32_t i3 = topk_idxs[idx_row_base + j + 12u];
        const bool v0 = (i0 >= 0 && static_cast<uint32_t>(i0) < kv_len);
        const bool v1 = (i1 >= 0 && static_cast<uint32_t>(i1) < kv_len);
        const bool v2 = (i2 >= 0 && static_cast<uint32_t>(i2) < kv_len);
        const bool v3 = (i3 >= 0 && static_cast<uint32_t>(i3) < kv_len);
        if (v0 && v1 && v2 && v3) {
            valid_cnt += 4u;
            const uint8_t* kq0 = kv_q + static_cast<uint64_t>(static_cast<uint32_t>(i0)) * kHalfD;
            const uint8_t* ks0 = kv_s + static_cast<uint64_t>(static_cast<uint32_t>(i0)) * kNBlk;
            const uint8_t* kq1 = kv_q + static_cast<uint64_t>(static_cast<uint32_t>(i1)) * kHalfD;
            const uint8_t* ks1 = kv_s + static_cast<uint64_t>(static_cast<uint32_t>(i1)) * kNBlk;
            const uint8_t* kq2 = kv_q + static_cast<uint64_t>(static_cast<uint32_t>(i2)) * kHalfD;
            const uint8_t* ks2 = kv_s + static_cast<uint64_t>(static_cast<uint32_t>(i2)) * kNBlk;
            const uint8_t* kq3 = kv_q + static_cast<uint64_t>(static_cast<uint32_t>(i3)) * kHalfD;
            const uint8_t* ks3 = kv_s + static_cast<uint64_t>(static_cast<uint32_t>(i3)) * kNBlk;

            __half2 vh0[P], vh1[P], vh2[P], vh3[P];
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int p = 0; p < P; ++p) {
                const uint32_t q_off = p * 32u + lane;
                const uint32_t s_off = p * 4u + sc_lane;
                const __half sh0 = e4m3_to_half(ks0[s_off]);
                const __half sh1 = e4m3_to_half(ks1[s_off]);
                const __half sh2 = e4m3_to_half(ks2[s_off]);
                const __half sh3 = e4m3_to_half(ks3[s_off]);
                vh0[p] = __hmul2(siphon_dsl::e2m1x2_to_half2(kq0[q_off]), __half2(sh0, sh0));
                vh1[p] = __hmul2(siphon_dsl::e2m1x2_to_half2(kq1[q_off]), __half2(sh1, sh1));
                vh2[p] = __hmul2(siphon_dsl::e2m1x2_to_half2(kq2[q_off]), __half2(sh2, sh2));
                vh3[p] = __hmul2(siphon_dsl::e2m1x2_to_half2(kq3[q_off]), __half2(sh3, sh3));
                const float qx = siphon_dsl::bf16_lo(qp[p]);
                const float qy = siphon_dsl::bf16_hi(qp[p]);
                const float2 f0 = __half22float2(vh0[p]);
                const float2 f1 = __half22float2(vh1[p]);
                const float2 f2 = __half22float2(vh2[p]);
                const float2 f3 = __half22float2(vh3[p]);
                d0 = fmaf(qx, f0.x, fmaf(qy, f0.y, d0));
                d1 = fmaf(qx, f1.x, fmaf(qy, f1.y, d1));
                d2 = fmaf(qx, f2.x, fmaf(qy, f2.y, d2));
                d3 = fmaf(qx, f3.x, fmaf(qy, f3.y, d3));
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                d0 += __shfl_xor_sync(0xffffffffu, d0, offset);
                d1 += __shfl_xor_sync(0xffffffffu, d1, offset);
                d2 += __shfl_xor_sync(0xffffffffu, d2, offset);
                d3 += __shfl_xor_sync(0xffffffffu, d3, offset);
            }
            const float sc0 = d0 * scale_log2;
            const float sc1 = d1 * scale_log2;
            const float sc2 = d2 * scale_log2;
            const float sc3 = d3 * scale_log2;
            const float batch_max = fmaxf(max_score, fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3)));
            const float alpha = exp2f(max_score - batch_max);
            const float p0 = exp2f(sc0 - batch_max);
            const float p1 = exp2f(sc1 - batch_max);
            const float p2 = exp2f(sc2 - batch_max);
            const float p3 = exp2f(sc3 - batch_max);
            sum_exp = fmaf(sum_exp, alpha, (p0 + p1) + (p2 + p3));
            max_score = batch_max;

            const __half2 ph0 = __float2half2_rn(p0);
            const __half2 ph1 = __float2half2_rn(p1);
            const __half2 ph2 = __float2half2_rn(p2);
            const __half2 ph3 = __float2half2_rn(p3);
            #pragma unroll
            for (int p = 0; p < P; ++p) {
                const __half2 vs = __hfma2(ph3, vh3[p],
                                   __hfma2(ph2, vh2[p],
                                   __hfma2(ph1, vh1[p],
                                           __hmul2(ph0, vh0[p]))));
                const float2 vf = __half22float2(vs);
                acc[p].x = fmaf(acc[p].x, alpha, vf.x);
                acc[p].y = fmaf(acc[p].y, alpha, vf.y);
            }
        } else {
            if (v0) process_one(static_cast<uint32_t>(i0));
            if (v1) process_one(static_cast<uint32_t>(i1));
            if (v2) process_one(static_cast<uint32_t>(i2));
            if (v3) process_one(static_cast<uint32_t>(i3));
        }
    }
    for (; j < max_k; j += 4u) {
        const int32_t raw_idx = topk_idxs[idx_row_base + j];
        if (raw_idx >= 0 && static_cast<uint32_t>(raw_idx) < kv_len) {
            process_one(static_cast<uint32_t>(raw_idx));
        }
    }

    if (lane == 0u) { s_m[wid] = max_score; s_l[wid] = sum_exp; s_cnt[wid] = valid_cnt; }
    if (valid_cnt > 0u) {
        #pragma unroll
        for (int p = 0; p < P; ++p) {
            const uint32_t d0 = (p * 32u + lane) * 2u;
            s_out[wid][d0]      = acc[p].x;
            s_out[wid][d0 + 1u] = acc[p].y;
        }
    }
}

// Generic vectorized block-16 fallback for any head_dim <= 1024 (divisible by 16).
__device__ __noinline__ void sparse_nvfp4_generic_b16(
    const __nv_bfloat16* q,
    const uint8_t* kv_q,
    const uint8_t* kv_s,
    const int32_t* topk_idxs,
    uint64_t q_base,
    uint64_t idx_row_base,
    uint32_t head_dim,
    uint32_t kv_len,
    uint32_t max_k,
    float scale_log2,
    uint32_t wid,
    uint32_t lane,
    float (*s_out)[1024],
    float* s_m,
    float* s_l,
    uint32_t* s_cnt
) {
    const uint32_t n_blk16 = head_dim >> 4u;
    const uint64_t half_d = head_dim >> 1u;
    const bool has_b0 = (lane < n_blk16);
    const bool has_b1 = ((lane + 32u) < n_blk16);

    uint32_t q0[8], q1[8];
    if (has_b0) {
        const uint4* qp = reinterpret_cast<const uint4*>(q + q_base + lane * 16u);
        const uint4 a = qp[0], b = qp[1];
        q0[0] = a.x; q0[1] = a.y; q0[2] = a.z; q0[3] = a.w;
        q0[4] = b.x; q0[5] = b.y; q0[6] = b.z; q0[7] = b.w;
    }
    if (has_b1) {
        const uint4* qp = reinterpret_cast<const uint4*>(q + q_base + (lane + 32u) * 16u);
        const uint4 a = qp[0], b = qp[1];
        q1[0] = a.x; q1[1] = a.y; q1[2] = a.z; q1[3] = a.w;
        q1[4] = b.x; q1[5] = b.y; q1[6] = b.z; q1[7] = b.w;
    }

    float acc0[16], acc1[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; }

    float max_score = -1e30f;
    float sum_exp = 0.0f;
    uint32_t valid_cnt = 0u;

    auto dot_b16 = [](const uint32_t (&qp)[8], uint2 pk) -> float {
        float s = 0.0f;
        uint32_t w = pk.x;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __half22float2(siphon_dsl::e2m1x2_to_half2((w >> (i * 8)) & 0xFFu));
            s = fmaf(siphon_dsl::bf16_lo(qp[i]), v.x, fmaf(siphon_dsl::bf16_hi(qp[i]), v.y, s));
        }
        w = pk.y;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __half22float2(siphon_dsl::e2m1x2_to_half2((w >> (i * 8)) & 0xFFu));
            s = fmaf(siphon_dsl::bf16_lo(qp[i + 4]), v.x, fmaf(siphon_dsl::bf16_hi(qp[i + 4]), v.y, s));
        }
        return s;
    };
    auto acc_b16 = [](float (&acc)[16], uint2 pk, float alpha, float w_sc) {
        uint32_t w = pk.x;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __half22float2(siphon_dsl::e2m1x2_to_half2((w >> (i * 8)) & 0xFFu));
            acc[2 * i + 0] = fmaf(w_sc, v.x, acc[2 * i + 0] * alpha);
            acc[2 * i + 1] = fmaf(w_sc, v.y, acc[2 * i + 1] * alpha);
        }
        w = pk.y;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 v = __half22float2(siphon_dsl::e2m1x2_to_half2((w >> (i * 8)) & 0xFFu));
            acc[2 * i + 8] = fmaf(w_sc, v.x, acc[2 * i + 8] * alpha);
            acc[2 * i + 9] = fmaf(w_sc, v.y, acc[2 * i + 9] * alpha);
        }
    };

    for (uint32_t j = wid; j < max_k; j += 4u) {
        const int32_t raw_idx = topk_idxs[idx_row_base + j];
        if (raw_idx >= 0 && static_cast<uint32_t>(raw_idx) < kv_len) {
            valid_cnt += 1u;
            const uint64_t r = static_cast<uint64_t>(static_cast<uint32_t>(raw_idx));
            uint2 pk0 = make_uint2(0u, 0u), pk1 = make_uint2(0u, 0u);
            float sc0 = 0.0f, sc1 = 0.0f, pdot = 0.0f;
            if (has_b0) {
                pk0 = *reinterpret_cast<const uint2*>(kv_q + r * half_d + lane * 8u);
                sc0 = siphon_dsl::e4m3_to_f32(kv_s[r * n_blk16 + lane]);
                pdot = dot_b16(q0, pk0) * sc0;
            }
            if (has_b1) {
                pk1 = *reinterpret_cast<const uint2*>(kv_q + r * half_d + (lane + 32u) * 8u);
                sc1 = siphon_dsl::e4m3_to_f32(kv_s[r * n_blk16 + lane + 32u]);
                pdot = fmaf(dot_b16(q1, pk1), sc1, pdot);
            }
            const float score = siphon_dsl::warp_sum_f32(pdot) * scale_log2;
            const float new_max = fmaxf(max_score, score);
            const float alpha = exp2f(max_score - new_max);
            const float prob = exp2f(score - new_max);
            sum_exp = fmaf(sum_exp, alpha, prob);
            max_score = new_max;
            if (has_b0) acc_b16(acc0, pk0, alpha, prob * sc0);
            if (has_b1) acc_b16(acc1, pk1, alpha, prob * sc1);
        }
    }

    if (lane == 0u) { s_m[wid] = max_score; s_l[wid] = sum_exp; s_cnt[wid] = valid_cnt; }
    if (valid_cnt > 0u) {
        if (has_b0) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) s_out[wid][lane * 16u + i] = acc0[i];
        }
        if (has_b1) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) s_out[wid][(lane + 32u) * 16u + i] = acc1[i];
        }
    }
}

// Balanced 2-elem/pass 4-key interleaved BF16 inner loop for head_dim = 64 * P.
template <int P>
__device__ __forceinline__ void sparse_bf16_balanced_4key(
    const __nv_bfloat16* q,
    const __nv_bfloat16* kv,
    const int32_t* topk_idxs,
    uint64_t q_base,
    uint64_t idx_row_base,
    uint32_t kv_len,
    uint32_t max_k,
    float scale_log2,
    uint32_t wid,
    uint32_t lane,
    float (*s_out)[1024],
    float* s_m,
    float* s_l,
    uint32_t* s_cnt
) {
    constexpr uint64_t kHeadDim = static_cast<uint64_t>(P) * 64ull;
    uint32_t qp[P];
    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(q + q_base);
    #pragma unroll
    for (int p = 0; p < P; ++p) qp[p] = q32[p * 32u + lane];

    float2 acc[P];
    #pragma unroll
    for (int p = 0; p < P; ++p) acc[p] = make_float2(0.0f, 0.0f);

    float max_score = -1e30f;
    float sum_exp = 0.0f;
    uint32_t valid_cnt = 0u;

    auto process_one = [&](uint32_t r_u32) {
        valid_cnt += 1u;
        const uint32_t* k32 = reinterpret_cast<const uint32_t*>(kv + static_cast<uint64_t>(r_u32) * kHeadDim);
        uint32_t kr[P];
        float pdot = 0.0f;
        #pragma unroll
        for (int p = 0; p < P; ++p) {
            kr[p] = k32[p * 32u + lane];
            pdot = fmaf(siphon_dsl::bf16_lo(qp[p]), siphon_dsl::bf16_lo(kr[p]),
                   fmaf(siphon_dsl::bf16_hi(qp[p]), siphon_dsl::bf16_hi(kr[p]), pdot));
        }
        const float score = siphon_dsl::warp_sum_f32(pdot) * scale_log2;
        const float new_max = fmaxf(max_score, score);
        const float alpha = exp2f(max_score - new_max);
        const float prob = exp2f(score - new_max);
        sum_exp = fmaf(sum_exp, alpha, prob);
        max_score = new_max;
        #pragma unroll
        for (int p = 0; p < P; ++p) {
            acc[p].x = fmaf(prob, siphon_dsl::bf16_lo(kr[p]), acc[p].x * alpha);
            acc[p].y = fmaf(prob, siphon_dsl::bf16_hi(kr[p]), acc[p].y * alpha);
        }
    };

    uint32_t j = wid;
    for (; j + 12u < max_k; j += 16u) {
        const int32_t i0 = topk_idxs[idx_row_base + j];
        const int32_t i1 = topk_idxs[idx_row_base + j + 4u];
        const int32_t i2 = topk_idxs[idx_row_base + j + 8u];
        const int32_t i3 = topk_idxs[idx_row_base + j + 12u];
        const bool v0 = (i0 >= 0 && static_cast<uint32_t>(i0) < kv_len);
        const bool v1 = (i1 >= 0 && static_cast<uint32_t>(i1) < kv_len);
        const bool v2 = (i2 >= 0 && static_cast<uint32_t>(i2) < kv_len);
        const bool v3 = (i3 >= 0 && static_cast<uint32_t>(i3) < kv_len);
        if (v0 && v1 && v2 && v3) {
            valid_cnt += 4u;
            const uint32_t* k0 = reinterpret_cast<const uint32_t*>(kv + static_cast<uint64_t>(static_cast<uint32_t>(i0)) * kHeadDim);
            const uint32_t* k1 = reinterpret_cast<const uint32_t*>(kv + static_cast<uint64_t>(static_cast<uint32_t>(i1)) * kHeadDim);
            const uint32_t* k2 = reinterpret_cast<const uint32_t*>(kv + static_cast<uint64_t>(static_cast<uint32_t>(i2)) * kHeadDim);
            const uint32_t* k3 = reinterpret_cast<const uint32_t*>(kv + static_cast<uint64_t>(static_cast<uint32_t>(i3)) * kHeadDim);
            uint32_t r0[P], r1[P], r2[P], r3[P];
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int p = 0; p < P; ++p) {
                const uint32_t off = p * 32u + lane;
                r0[p] = k0[off]; r1[p] = k1[off]; r2[p] = k2[off]; r3[p] = k3[off];
                const float qx = siphon_dsl::bf16_lo(qp[p]);
                const float qy = siphon_dsl::bf16_hi(qp[p]);
                d0 = fmaf(qx, siphon_dsl::bf16_lo(r0[p]), fmaf(qy, siphon_dsl::bf16_hi(r0[p]), d0));
                d1 = fmaf(qx, siphon_dsl::bf16_lo(r1[p]), fmaf(qy, siphon_dsl::bf16_hi(r1[p]), d1));
                d2 = fmaf(qx, siphon_dsl::bf16_lo(r2[p]), fmaf(qy, siphon_dsl::bf16_hi(r2[p]), d2));
                d3 = fmaf(qx, siphon_dsl::bf16_lo(r3[p]), fmaf(qy, siphon_dsl::bf16_hi(r3[p]), d3));
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                d0 += __shfl_xor_sync(0xffffffffu, d0, offset);
                d1 += __shfl_xor_sync(0xffffffffu, d1, offset);
                d2 += __shfl_xor_sync(0xffffffffu, d2, offset);
                d3 += __shfl_xor_sync(0xffffffffu, d3, offset);
            }
            const float sc0 = d0 * scale_log2;
            const float sc1 = d1 * scale_log2;
            const float sc2 = d2 * scale_log2;
            const float sc3 = d3 * scale_log2;
            const float batch_max = fmaxf(max_score, fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3)));
            const float alpha = exp2f(max_score - batch_max);
            const float p0 = exp2f(sc0 - batch_max);
            const float p1 = exp2f(sc1 - batch_max);
            const float p2 = exp2f(sc2 - batch_max);
            const float p3 = exp2f(sc3 - batch_max);
            sum_exp = fmaf(sum_exp, alpha, (p0 + p1) + (p2 + p3));
            max_score = batch_max;
            #pragma unroll
            for (int p = 0; p < P; ++p) {
                acc[p].x = fmaf(p3, siphon_dsl::bf16_lo(r3[p]),
                           fmaf(p2, siphon_dsl::bf16_lo(r2[p]),
                           fmaf(p1, siphon_dsl::bf16_lo(r1[p]),
                           fmaf(p0, siphon_dsl::bf16_lo(r0[p]), acc[p].x * alpha))));
                acc[p].y = fmaf(p3, siphon_dsl::bf16_hi(r3[p]),
                           fmaf(p2, siphon_dsl::bf16_hi(r2[p]),
                           fmaf(p1, siphon_dsl::bf16_hi(r1[p]),
                           fmaf(p0, siphon_dsl::bf16_hi(r0[p]), acc[p].y * alpha))));
            }
        } else {
            if (v0) process_one(static_cast<uint32_t>(i0));
            if (v1) process_one(static_cast<uint32_t>(i1));
            if (v2) process_one(static_cast<uint32_t>(i2));
            if (v3) process_one(static_cast<uint32_t>(i3));
        }
    }
    for (; j < max_k; j += 4u) {
        const int32_t raw_idx = topk_idxs[idx_row_base + j];
        if (raw_idx >= 0 && static_cast<uint32_t>(raw_idx) < kv_len) {
            process_one(static_cast<uint32_t>(raw_idx));
        }
    }

    if (lane == 0u) { s_m[wid] = max_score; s_l[wid] = sum_exp; s_cnt[wid] = valid_cnt; }
    if (valid_cnt > 0u) {
        #pragma unroll
        for (int p = 0; p < P; ++p) {
            const uint32_t d0 = (p * 32u + lane) * 2u;
            s_out[wid][d0]      = acc[p].x;
            s_out[wid][d0 + 1u] = acc[p].y;
        }
    }
}

// Generic 4-warp Split-KV BF16 fallback for any head_dim <= 1024 (including non-multiples of 64).
__device__ __noinline__ void sparse_bf16_generic(
    const __nv_bfloat16* q,
    const __nv_bfloat16* kv,
    const int32_t* topk_idxs,
    uint64_t q_base,
    uint64_t idx_row_base,
    uint32_t head_dim,
    uint32_t kv_len,
    uint32_t max_k,
    float scale_log2,
    uint32_t wid,
    uint32_t lane,
    float (*s_out)[1024],
    float* s_m,
    float* s_l,
    uint32_t* s_cnt
) {
    float qr[32];
    float acc[32];
    #pragma unroll
    for (uint32_t p = 0u; p < 32u; ++p) {
        const uint32_t d = p * 32u + lane;
        qr[p] = (d < head_dim) ? __bfloat162float(q[q_base + d]) : 0.0f;
        acc[p] = 0.0f;
    }

    float max_score = -1e30f;
    float sum_exp = 0.0f;
    uint32_t valid_cnt = 0u;

    for (uint32_t j = wid; j < max_k; j += 4u) {
        const int32_t raw_idx = topk_idxs[idx_row_base + j];
        if (raw_idx >= 0 && static_cast<uint32_t>(raw_idx) < kv_len) {
            valid_cnt += 1u;
            const __nv_bfloat16* kv_row = kv + static_cast<uint64_t>(static_cast<uint32_t>(raw_idx)) * static_cast<uint64_t>(head_dim);
            float kvr[32];
            float pdot = 0.0f;
            #pragma unroll
            for (uint32_t p = 0u; p < 32u; ++p) {
                const uint32_t d = p * 32u + lane;
                const float v = (d < head_dim) ? __bfloat162float(kv_row[d]) : 0.0f;
                kvr[p] = v;
                pdot = fmaf(qr[p], v, pdot);
            }
            const float score = siphon_dsl::warp_sum_f32(pdot) * scale_log2;
            const float new_max = fmaxf(max_score, score);
            const float alpha = exp2f(max_score - new_max);
            const float prob = exp2f(score - new_max);
            sum_exp = fmaf(sum_exp, alpha, prob);
            max_score = new_max;
            #pragma unroll
            for (uint32_t p = 0u; p < 32u; ++p) {
                acc[p] = fmaf(prob, kvr[p], acc[p] * alpha);
            }
        }
    }

    if (lane == 0u) { s_m[wid] = max_score; s_l[wid] = sum_exp; s_cnt[wid] = valid_cnt; }
    if (valid_cnt > 0u) {
        #pragma unroll
        for (uint32_t p = 0u; p < 32u; ++p) {
            const uint32_t d = p * 32u + lane;
            if (d < head_dim) s_out[wid][d] = acc[p];
        }
    }
}

} // namespace laminar_sparse_attn_cuda
";

/// Emits the shared CUDA helper namespace for `AttentionOp::SparseKvAttnSink`.
pub(crate) fn emit_sparse_attn_cuda_prelude(out: &mut String) {
    out.push('\n');
    out.push_str(SPARSE_ATTN_CUDA_PRELUDE);
}

/// Emits the kernel body (inside an already-opened `extern "C" __global__` function) for
/// `AttentionOp::SparseKvAttnSink` (`Nvfp4` or `Bf16`).
pub(crate) fn emit_sparse_kv_attn_sink_cuda_body(
    out: &mut String,
    spec: &AttentionSpec,
    pdl_enabled: bool,
) -> [u32; 3] {
    let pdl_wait = if pdl_enabled {
        "    siphon_dsl::pdl_wait();\n"
    } else {
        ""
    };
    match spec.kv_enc {
        QuantEncoding::Nvfp4 => {
            let _ = writeln!(
                out,
                "    __shared__ float s_out[4][1024];\n\
                     __shared__ float s_m[4];\n\
                     __shared__ float s_l[4];\n\
                     __shared__ uint32_t s_cnt[4];\n\
                     const uint32_t h = blockIdx.x;\n\
                     const uint32_t t = blockIdx.y;\n\
                     if (h >= n_heads || t >= n_tokens) return;\n\
                 {pdl_wait}\
                     const uint32_t tid = threadIdx.x;\n\
                     const uint32_t wid = tid >> 5u;\n\
                     const uint32_t lane = tid & 31u;\n\
                     const uint64_t q_base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) + static_cast<uint64_t>(h)) * static_cast<uint64_t>(head_dim);\n\
                     const uint64_t idx_row_base = static_cast<uint64_t>(t) * static_cast<uint64_t>(max_k);\n\
                     const float scale_log2 = softmax_scale * 1.4426950408889634f;\n\
                     if (head_dim == 576u) {{\n\
                         laminar_sparse_attn_cuda::sparse_nvfp4_balanced_4key<9>(\n\
                             q, kv_q, kv_s, topk_idxs, q_base, idx_row_base, kv_len, max_k,\n\
                             scale_log2, wid, lane, s_out, s_m, s_l, s_cnt);\n\
                     }} else if (head_dim == 512u) {{\n\
                         laminar_sparse_attn_cuda::sparse_nvfp4_balanced_4key<8>(\n\
                             q, kv_q, kv_s, topk_idxs, q_base, idx_row_base, kv_len, max_k,\n\
                             scale_log2, wid, lane, s_out, s_m, s_l, s_cnt);\n\
                     }} else {{\n\
                         laminar_sparse_attn_cuda::sparse_nvfp4_generic_b16(\n\
                             q, kv_q, kv_s, topk_idxs, q_base, idx_row_base, head_dim, kv_len, max_k,\n\
                             scale_log2, wid, lane, s_out, s_m, s_l, s_cnt);\n\
                     }}\n\
                     __syncthreads();\n\
                     laminar_sparse_attn_cuda::merge_4warp(s_out, s_m, s_l, s_cnt, attn_sink, out, q_base, h, head_dim, tid);\n\
                 }}"
            );
        }
        QuantEncoding::Bf16 => {
            let _ = writeln!(
                out,
                "    __shared__ float s_out[4][1024];\n\
                     __shared__ float s_m[4];\n\
                     __shared__ float s_l[4];\n\
                     __shared__ uint32_t s_cnt[4];\n\
                     const uint32_t h = blockIdx.x;\n\
                     const uint32_t t = blockIdx.y;\n\
                     if (h >= n_heads || t >= n_tokens) return;\n\
                 {pdl_wait}\
                     const uint32_t tid = threadIdx.x;\n\
                     const uint32_t wid = tid >> 5u;\n\
                     const uint32_t lane = tid & 31u;\n\
                     const uint64_t q_base = (static_cast<uint64_t>(t) * static_cast<uint64_t>(n_heads) + static_cast<uint64_t>(h)) * static_cast<uint64_t>(head_dim);\n\
                     const uint64_t idx_row_base = static_cast<uint64_t>(t) * static_cast<uint64_t>(max_k);\n\
                     const float scale_log2 = softmax_scale * 1.4426950408889634f;\n\
                     if (head_dim == 576u) {{\n\
                         laminar_sparse_attn_cuda::sparse_bf16_balanced_4key<9>(\n\
                             q, kv, topk_idxs, q_base, idx_row_base, kv_len, max_k,\n\
                             scale_log2, wid, lane, s_out, s_m, s_l, s_cnt);\n\
                     }} else if (head_dim == 512u) {{\n\
                         laminar_sparse_attn_cuda::sparse_bf16_balanced_4key<8>(\n\
                             q, kv, topk_idxs, q_base, idx_row_base, kv_len, max_k,\n\
                             scale_log2, wid, lane, s_out, s_m, s_l, s_cnt);\n\
                     }} else {{\n\
                         laminar_sparse_attn_cuda::sparse_bf16_generic(\n\
                             q, kv, topk_idxs, q_base, idx_row_base, head_dim, kv_len, max_k,\n\
                             scale_log2, wid, lane, s_out, s_m, s_l, s_cnt);\n\
                     }}\n\
                     __syncthreads();\n\
                     laminar_sparse_attn_cuda::merge_4warp(s_out, s_m, s_l, s_cnt, attn_sink, out, q_base, h, head_dim, tid);\n\
                 }}"
            );
        }
        other => unreachable!("unsupported SparseKvAttnSink CUDA encoding: {other}"),
    }
    [1, 1, 1]
}
