//! Specialized 4-simdgroup Split-KV Apple Silicon Metal (MSL 3.1) lowering for
//! `AttentionOp::SparseKvAttnSink` (`laminar_sparse_kv_attn_sink_nvfp4` and
//! `laminar_sparse_kv_attn_sink_bf16`).
//!
//! Preserves the exact ABI and launch geometry (`grid = [n_heads, n_tokens, 1]`,
//! `block = [128, 1, 1]`) with a single `threadgroup_barrier` per threadgroup, zero threadgroup
//! memory traffic inside the `j` key loop, balanced 4-key interleaved fast paths for
//! `head_dim == 576` and `head_dim == 512`, and generic `head_dim <= 1024` fallbacks.

use std::fmt::Write as _;

use crate::dsl::{attention_ir::AttentionSpec, spec::QuantEncoding};

/// Shared MSL device helpers for `AttentionOp::SparseKvAttnSink` (emitted once per TU when any
/// `SparseKvAttnSink` kernel is present).
const SPARSE_ATTN_METAL_PRELUDE: &str = r"namespace laminar_sparse_attn_metal {

static inline half2 e2m1_byte_to_h2(uchar b) {
    ushort2 nib = ushort2(b & 0xFu, b >> 4u);
    ushort2 mag = nib & ushort2(7u);
    ushort2 sgn = (nib & ushort2(8u)) << 12u;
    ushort2 norm = ushort2(0x3800u) + (mag << 9u);
    ushort2 sub = select(ushort2(0x0000u), ushort2(0x3800u), mag == ushort2(1u));
    return as_type<half2>(sgn | select(norm, sub, mag < ushort2(2u)));
}

static inline void decode_b16_h4(uint2 pk, thread half4 (&v)[4]) {
    uint w0 = pk.x, w1 = pk.y;
    v[0] = ::e2m1_u16_to_h4(ushort4(w0 & 0xFu, (w0 >> 4u) & 0xFu, (w0 >> 8u) & 0xFu, (w0 >> 12u) & 0xFu));
    v[1] = ::e2m1_u16_to_h4(ushort4((w0 >> 16u) & 0xFu, (w0 >> 20u) & 0xFu, (w0 >> 24u) & 0xFu, w0 >> 28u));
    v[2] = ::e2m1_u16_to_h4(ushort4(w1 & 0xFu, (w1 >> 4u) & 0xFu, (w1 >> 8u) & 0xFu, (w1 >> 12u) & 0xFu));
    v[3] = ::e2m1_u16_to_h4(ushort4((w1 >> 16u) & 0xFu, (w1 >> 20u) & 0xFu, (w1 >> 24u) & 0xFu, w1 >> 28u));
}

static inline void merge_4sg(
    threadgroup float (*s_out)[1024],
    threadgroup const float* s_m,
    threadgroup const float* s_l,
    threadgroup const uint* s_cnt,
    device const float* attn_sink,
    device bfloat* out,
    ulong q_base,
    uint h,
    uint head_dim,
    uint tid
) {
    uint total_valid = s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3];
    if (total_valid == 0u) {
        for (uint d = tid; d < head_dim; d += 128u) {
            out[q_base + d] = bfloat(0.0f);
        }
        return;
    }
    float sink_log2 = attn_sink[h] * 1.4426950408889634f;
    float m_global = sink_log2;
    for (uint w = 0u; w < 4u; ++w) {
        if (s_cnt[w] > 0u) m_global = max(m_global, s_m[w]);
    }
    float denom = exp2(sink_log2 - m_global);
    float ws[4];
    for (uint w = 0u; w < 4u; ++w) {
        if (s_cnt[w] > 0u) {
            float s = exp2(s_m[w] - m_global);
            ws[w] = s;
            denom = fma(s_l[w], s, denom);
        } else {
            ws[w] = 0.0f;
        }
    }
    float inv_denom = 1.0f / denom;
    for (uint w = 0u; w < 4u; ++w) ws[w] *= inv_denom;
    for (uint d = tid; d < head_dim; d += 128u) {
        float val = 0.0f;
        if (s_cnt[0] > 0u) val = fma(ws[0], s_out[0][d], val);
        if (s_cnt[1] > 0u) val = fma(ws[1], s_out[1][d], val);
        if (s_cnt[2] > 0u) val = fma(ws[2], s_out[2][d], val);
        if (s_cnt[3] > 0u) val = fma(ws[3], s_out[3][d], val);
        out[q_base + d] = bfloat(val);
    }
}

template <uint P>
static inline void sparse_nvfp4_balanced_4key(
    device const bfloat* q,
    device const uchar* kv_q,
    device const uchar* kv_s,
    device const int* topk_idxs,
    ulong q_base,
    ulong idx_row_base,
    uint kv_len,
    uint max_k,
    float scale_log2,
    uint sg,
    uint lane,
    threadgroup float (*s_out)[1024],
    threadgroup float* s_m,
    threadgroup float* s_l,
    threadgroup uint* s_cnt
) {
    constexpr ulong kHalfD = ulong(P) * 32ul;
    constexpr ulong kNBlk = ulong(P) * 4ul;
    uint sc_lane = lane >> 3u;

    float2 qv[P];
    device const bfloat2* q2 = (device const bfloat2*)(q + q_base);
    for (uint i = 0u; i < P; ++i) qv[i] = float2(q2[i * 32u + lane]);

    float2 acc[P];
    for (uint i = 0u; i < P; ++i) acc[i] = float2(0.0f);

    float max_score = -1e30f;
    float sum_exp = 0.0f;
    uint valid_cnt = 0u;

    uint j = sg;
    for (; j + 12u < max_k; j += 16u) {
        int i0 = topk_idxs[idx_row_base + j];
        int i1 = topk_idxs[idx_row_base + j + 4u];
        int i2 = topk_idxs[idx_row_base + j + 8u];
        int i3 = topk_idxs[idx_row_base + j + 12u];
        bool v0 = (i0 >= 0 && uint(i0) < kv_len);
        bool v1 = (i1 >= 0 && uint(i1) < kv_len);
        bool v2 = (i2 >= 0 && uint(i2) < kv_len);
        bool v3 = (i3 >= 0 && uint(i3) < kv_len);
        if (v0 && v1 && v2 && v3) {
            valid_cnt += 4u;
            device const uchar* kq0 = kv_q + ulong(uint(i0)) * kHalfD;
            device const uchar* ks0 = kv_s + ulong(uint(i0)) * kNBlk;
            device const uchar* kq1 = kv_q + ulong(uint(i1)) * kHalfD;
            device const uchar* ks1 = kv_s + ulong(uint(i1)) * kNBlk;
            device const uchar* kq2 = kv_q + ulong(uint(i2)) * kHalfD;
            device const uchar* ks2 = kv_s + ulong(uint(i2)) * kNBlk;
            device const uchar* kq3 = kv_q + ulong(uint(i3)) * kHalfD;
            device const uchar* ks3 = kv_s + ulong(uint(i3)) * kNBlk;

            half2 vh0[P], vh1[P], vh2[P], vh3[P];
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (uint i = 0u; i < P; ++i) {
                uint q_off = i * 32u + lane;
                uint s_off = i * 4u + sc_lane;
                half sh0 = half(::e4m3_to_f32(ks0[s_off]));
                half sh1 = half(::e4m3_to_f32(ks1[s_off]));
                half sh2 = half(::e4m3_to_f32(ks2[s_off]));
                half sh3 = half(::e4m3_to_f32(ks3[s_off]));
                vh0[i] = e2m1_byte_to_h2(kq0[q_off]) * sh0;
                vh1[i] = e2m1_byte_to_h2(kq1[q_off]) * sh1;
                vh2[i] = e2m1_byte_to_h2(kq2[q_off]) * sh2;
                vh3[i] = e2m1_byte_to_h2(kq3[q_off]) * sh3;
                d0 += dot(qv[i], float2(vh0[i]));
                d1 += dot(qv[i], float2(vh1[i]));
                d2 += dot(qv[i], float2(vh2[i]));
                d3 += dot(qv[i], float2(vh3[i]));
            }
            float sc0 = simd_sum(d0) * scale_log2;
            float sc1 = simd_sum(d1) * scale_log2;
            float sc2 = simd_sum(d2) * scale_log2;
            float sc3 = simd_sum(d3) * scale_log2;
            float batch_max = max(max_score, max(max(sc0, sc1), max(sc2, sc3)));
            float alpha = exp2(max_score - batch_max);
            float p0 = exp2(sc0 - batch_max);
            float p1 = exp2(sc1 - batch_max);
            float p2 = exp2(sc2 - batch_max);
            float p3 = exp2(sc3 - batch_max);
            sum_exp = fma(sum_exp, alpha, (p0 + p1) + (p2 + p3));
            max_score = batch_max;

            half ph0 = half(p0), ph1 = half(p1), ph2 = half(p2), ph3 = half(p3);
            for (uint i = 0u; i < P; ++i) {
                half2 vs = fma(ph3, vh3[i], fma(ph2, vh2[i], fma(ph1, vh1[i], ph0 * vh0[i])));
                acc[i] = fma(acc[i], alpha, float2(vs));
            }
        } else {
            int idxs[4] = {i0, i1, i2, i3};
            for (uint k = 0u; k < 4u; ++k) {
                if (idxs[k] >= 0 && uint(idxs[k]) < kv_len) {
                    valid_cnt += 1u;
                    device const uchar* kq = kv_q + ulong(uint(idxs[k])) * kHalfD;
                    device const uchar* ks = kv_s + ulong(uint(idxs[k])) * kNBlk;
                    half2 vh[P];
                    float pd = 0.0f;
                    for (uint i = 0u; i < P; ++i) {
                        half sh = half(::e4m3_to_f32(ks[i * 4u + sc_lane]));
                        vh[i] = e2m1_byte_to_h2(kq[i * 32u + lane]) * sh;
                        pd += dot(qv[i], float2(vh[i]));
                    }
                    float sc = simd_sum(pd) * scale_log2;
                    float nm = max(max_score, sc);
                    float a = exp2(max_score - nm);
                    float pr = exp2(sc - nm);
                    sum_exp = fma(sum_exp, a, pr);
                    max_score = nm;
                    for (uint i = 0u; i < P; ++i) {
                        acc[i] = fma(float2(vh[i]), pr, acc[i] * a);
                    }
                }
            }
        }
    }
    for (; j < max_k; j += 4u) {
        int raw_idx = topk_idxs[idx_row_base + j];
        if (raw_idx >= 0 && uint(raw_idx) < kv_len) {
            valid_cnt += 1u;
            device const uchar* kq = kv_q + ulong(uint(raw_idx)) * kHalfD;
            device const uchar* ks = kv_s + ulong(uint(raw_idx)) * kNBlk;
            half2 vh[P];
            float pd = 0.0f;
            for (uint i = 0u; i < P; ++i) {
                half sh = half(::e4m3_to_f32(ks[i * 4u + sc_lane]));
                vh[i] = e2m1_byte_to_h2(kq[i * 32u + lane]) * sh;
                pd += dot(qv[i], float2(vh[i]));
            }
            float sc = simd_sum(pd) * scale_log2;
            float nm = max(max_score, sc);
            float a = exp2(max_score - nm);
            float pr = exp2(sc - nm);
            sum_exp = fma(sum_exp, a, pr);
            max_score = nm;
            for (uint i = 0u; i < P; ++i) {
                acc[i] = fma(float2(vh[i]), pr, acc[i] * a);
            }
        }
    }

    if (lane == 0u) { s_m[sg] = max_score; s_l[sg] = sum_exp; s_cnt[sg] = valid_cnt; }
    if (valid_cnt > 0u) {
        for (uint i = 0u; i < P; ++i) {
            uint d0 = (i * 32u + lane) * 2u;
            s_out[sg][d0]      = acc[i].x;
            s_out[sg][d0 + 1u] = acc[i].y;
        }
    }
}

static inline void sparse_nvfp4_generic_b16(
    device const bfloat* q,
    device const uchar* kv_q,
    device const uchar* kv_s,
    device const int* topk_idxs,
    ulong q_base,
    ulong idx_row_base,
    uint head_dim,
    uint kv_len,
    uint max_k,
    float scale_log2,
    uint sg,
    uint lane,
    threadgroup float (*s_out)[1024],
    threadgroup float* s_m,
    threadgroup float* s_l,
    threadgroup uint* s_cnt
) {
    uint n_blk16 = head_dim >> 4u;
    ulong half_d = ulong(head_dim >> 1u);
    bool has_b0 = (lane < n_blk16);
    bool has_b1 = ((lane + 32u) < n_blk16);

    float4 q0[4], q1[4];
    float4 acc0[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    float4 acc1[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};
    if (has_b0) {
        device const bfloat4* qp = (device const bfloat4*)(q + q_base + ulong(lane) * 16ul);
        q0[0] = float4(qp[0]); q0[1] = float4(qp[1]); q0[2] = float4(qp[2]); q0[3] = float4(qp[3]);
    }
    if (has_b1) {
        device const bfloat4* qp = (device const bfloat4*)(q + q_base + ulong(lane + 32u) * 16ul);
        q1[0] = float4(qp[0]); q1[1] = float4(qp[1]); q1[2] = float4(qp[2]); q1[3] = float4(qp[3]);
    }

    float max_score = -1e30f;
    float sum_exp = 0.0f;
    uint valid_cnt = 0u;

    for (uint j = sg; j < max_k; j += 4u) {
        int raw_idx = topk_idxs[idx_row_base + j];
        if (raw_idx >= 0 && uint(raw_idx) < kv_len) {
            valid_cnt += 1u;
            ulong r = ulong(uint(raw_idx));
            half4 v0[4], v1[4];
            float sc0 = 0.0f, sc1 = 0.0f, pdot = 0.0f;
            if (has_b0) {
                uint2 pk0 = *(device const uint2*)(kv_q + r * half_d + ulong(lane) * 8ul);
                sc0 = ::e4m3_to_f32(kv_s[r * ulong(n_blk16) + lane]);
                decode_b16_h4(pk0, v0);
                pdot = (dot(q0[0], float4(v0[0])) + dot(q0[1], float4(v0[1])) +
                        dot(q0[2], float4(v0[2])) + dot(q0[3], float4(v0[3]))) * sc0;
            }
            if (has_b1) {
                uint2 pk1 = *(device const uint2*)(kv_q + r * half_d + ulong(lane + 32u) * 8ul);
                sc1 = ::e4m3_to_f32(kv_s[r * ulong(n_blk16) + lane + 32u]);
                decode_b16_h4(pk1, v1);
                pdot = fma((dot(q1[0], float4(v1[0])) + dot(q1[1], float4(v1[1])) +
                            dot(q1[2], float4(v1[2])) + dot(q1[3], float4(v1[3]))), sc1, pdot);
            }
            float score = simd_sum(pdot) * scale_log2;
            float new_max = max(max_score, score);
            float alpha = exp2(max_score - new_max);
            float prob = exp2(score - new_max);
            sum_exp = fma(sum_exp, alpha, prob);
            max_score = new_max;
            if (has_b0) {
                float w0 = prob * sc0;
                acc0[0] = fma(float4(v0[0]), w0, acc0[0] * alpha);
                acc0[1] = fma(float4(v0[1]), w0, acc0[1] * alpha);
                acc0[2] = fma(float4(v0[2]), w0, acc0[2] * alpha);
                acc0[3] = fma(float4(v0[3]), w0, acc0[3] * alpha);
            }
            if (has_b1) {
                float w1 = prob * sc1;
                acc1[0] = fma(float4(v1[0]), w1, acc1[0] * alpha);
                acc1[1] = fma(float4(v1[1]), w1, acc1[1] * alpha);
                acc1[2] = fma(float4(v1[2]), w1, acc1[2] * alpha);
                acc1[3] = fma(float4(v1[3]), w1, acc1[3] * alpha);
            }
        }
    }

    if (lane == 0u) { s_m[sg] = max_score; s_l[sg] = sum_exp; s_cnt[sg] = valid_cnt; }
    if (valid_cnt > 0u) {
        if (has_b0) {
            threadgroup float4* dst = (threadgroup float4*)(&s_out[sg][lane * 16u]);
            dst[0] = acc0[0]; dst[1] = acc0[1]; dst[2] = acc0[2]; dst[3] = acc0[3];
        }
        if (has_b1) {
            threadgroup float4* dst = (threadgroup float4*)(&s_out[sg][(lane + 32u) * 16u]);
            dst[0] = acc1[0]; dst[1] = acc1[1]; dst[2] = acc1[2]; dst[3] = acc1[3];
        }
    }
}

template <uint P>
static inline void sparse_bf16_balanced_4key(
    device const bfloat* q,
    device const bfloat* kv,
    device const int* topk_idxs,
    ulong q_base,
    ulong idx_row_base,
    uint kv_len,
    uint max_k,
    float scale_log2,
    uint sg,
    uint lane,
    threadgroup float (*s_out)[1024],
    threadgroup float* s_m,
    threadgroup float* s_l,
    threadgroup uint* s_cnt
) {
    constexpr ulong kHeadDim = ulong(P) * 64ul;
    float2 qv[P];
    device const bfloat2* q2 = (device const bfloat2*)(q + q_base);
    for (uint i = 0u; i < P; ++i) qv[i] = float2(q2[i * 32u + lane]);

    float2 acc[P];
    for (uint i = 0u; i < P; ++i) acc[i] = float2(0.0f);

    float max_score = -1e30f;
    float sum_exp = 0.0f;
    uint valid_cnt = 0u;

    uint j = sg;
    for (; j + 12u < max_k; j += 16u) {
        int i0 = topk_idxs[idx_row_base + j];
        int i1 = topk_idxs[idx_row_base + j + 4u];
        int i2 = topk_idxs[idx_row_base + j + 8u];
        int i3 = topk_idxs[idx_row_base + j + 12u];
        bool v0 = (i0 >= 0 && uint(i0) < kv_len);
        bool v1 = (i1 >= 0 && uint(i1) < kv_len);
        bool v2 = (i2 >= 0 && uint(i2) < kv_len);
        bool v3 = (i3 >= 0 && uint(i3) < kv_len);
        if (v0 && v1 && v2 && v3) {
            valid_cnt += 4u;
            device const bfloat2* k0 = (device const bfloat2*)(kv + ulong(uint(i0)) * kHeadDim);
            device const bfloat2* k1 = (device const bfloat2*)(kv + ulong(uint(i1)) * kHeadDim);
            device const bfloat2* k2 = (device const bfloat2*)(kv + ulong(uint(i2)) * kHeadDim);
            device const bfloat2* k3 = (device const bfloat2*)(kv + ulong(uint(i3)) * kHeadDim);
            bfloat2 r0[P], r1[P], r2[P], r3[P];
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (uint i = 0u; i < P; ++i) {
                uint off = i * 32u + lane;
                r0[i] = k0[off]; r1[i] = k1[off]; r2[i] = k2[off]; r3[i] = k3[off];
                d0 += dot(qv[i], float2(r0[i]));
                d1 += dot(qv[i], float2(r1[i]));
                d2 += dot(qv[i], float2(r2[i]));
                d3 += dot(qv[i], float2(r3[i]));
            }
            float sc0 = simd_sum(d0) * scale_log2;
            float sc1 = simd_sum(d1) * scale_log2;
            float sc2 = simd_sum(d2) * scale_log2;
            float sc3 = simd_sum(d3) * scale_log2;
            float batch_max = max(max_score, max(max(sc0, sc1), max(sc2, sc3)));
            float alpha = exp2(max_score - batch_max);
            float p0 = exp2(sc0 - batch_max);
            float p1 = exp2(sc1 - batch_max);
            float p2 = exp2(sc2 - batch_max);
            float p3 = exp2(sc3 - batch_max);
            sum_exp = fma(sum_exp, alpha, (p0 + p1) + (p2 + p3));
            max_score = batch_max;
            for (uint i = 0u; i < P; ++i) {
                acc[i] = fma(float2(r3[i]), p3,
                         fma(float2(r2[i]), p2,
                         fma(float2(r1[i]), p1,
                         fma(float2(r0[i]), p0, acc[i] * alpha))));
            }
        } else {
            int idxs[4] = {i0, i1, i2, i3};
            for (uint k = 0u; k < 4u; ++k) {
                if (idxs[k] >= 0 && uint(idxs[k]) < kv_len) {
                    valid_cnt += 1u;
                    device const bfloat2* kr = (device const bfloat2*)(kv + ulong(uint(idxs[k])) * kHeadDim);
                    bfloat2 rv[P];
                    float pd = 0.0f;
                    for (uint i = 0u; i < P; ++i) {
                        rv[i] = kr[i * 32u + lane];
                        pd += dot(qv[i], float2(rv[i]));
                    }
                    float sc = simd_sum(pd) * scale_log2;
                    float nm = max(max_score, sc);
                    float a = exp2(max_score - nm);
                    float pr = exp2(sc - nm);
                    sum_exp = fma(sum_exp, a, pr);
                    max_score = nm;
                    for (uint i = 0u; i < P; ++i) {
                        acc[i] = fma(float2(rv[i]), pr, acc[i] * a);
                    }
                }
            }
        }
    }
    for (; j < max_k; j += 4u) {
        int raw_idx = topk_idxs[idx_row_base + j];
        if (raw_idx >= 0 && uint(raw_idx) < kv_len) {
            valid_cnt += 1u;
            device const bfloat2* kr = (device const bfloat2*)(kv + ulong(uint(raw_idx)) * kHeadDim);
            bfloat2 rv[P];
            float pd = 0.0f;
            for (uint i = 0u; i < P; ++i) {
                rv[i] = kr[i * 32u + lane];
                pd += dot(qv[i], float2(rv[i]));
            }
            float sc = simd_sum(pd) * scale_log2;
            float nm = max(max_score, sc);
            float a = exp2(max_score - nm);
            float pr = exp2(sc - nm);
            sum_exp = fma(sum_exp, a, pr);
            max_score = nm;
            for (uint i = 0u; i < P; ++i) {
                acc[i] = fma(float2(rv[i]), pr, acc[i] * a);
            }
        }
    }

    if (lane == 0u) { s_m[sg] = max_score; s_l[sg] = sum_exp; s_cnt[sg] = valid_cnt; }
    if (valid_cnt > 0u) {
        for (uint i = 0u; i < P; ++i) {
            uint d0 = (i * 32u + lane) * 2u;
            s_out[sg][d0]      = acc[i].x;
            s_out[sg][d0 + 1u] = acc[i].y;
        }
    }
}

static inline void sparse_bf16_generic(
    device const bfloat* q,
    device const bfloat* kv,
    device const int* topk_idxs,
    ulong q_base,
    ulong idx_row_base,
    uint head_dim,
    uint kv_len,
    uint max_k,
    float scale_log2,
    uint sg,
    uint lane,
    threadgroup float (*s_out)[1024],
    threadgroup float* s_m,
    threadgroup float* s_l,
    threadgroup uint* s_cnt
) {
    float qr[32];
    float acc[32];
    for (uint i = 0u; i < 32u; ++i) {
        uint d = i * 32u + lane;
        qr[i] = (d < head_dim) ? float(q[q_base + d]) : 0.0f;
        acc[i] = 0.0f;
    }

    float max_score = -1e30f;
    float sum_exp = 0.0f;
    uint valid_cnt = 0u;

    for (uint j = sg; j < max_k; j += 4u) {
        int raw_idx = topk_idxs[idx_row_base + j];
        if (raw_idx >= 0 && uint(raw_idx) < kv_len) {
            valid_cnt += 1u;
            device const bfloat* kv_row = kv + ulong(uint(raw_idx)) * ulong(head_dim);
            float kvr[32];
            float pdot = 0.0f;
            for (uint i = 0u; i < 32u; ++i) {
                uint d = i * 32u + lane;
                float v = (d < head_dim) ? float(kv_row[d]) : 0.0f;
                kvr[i] = v;
                pdot = fma(qr[i], v, pdot);
            }
            float score = simd_sum(pdot) * scale_log2;
            float new_max = max(max_score, score);
            float alpha = exp2(max_score - new_max);
            float prob = exp2(score - new_max);
            sum_exp = fma(sum_exp, alpha, prob);
            max_score = new_max;
            for (uint i = 0u; i < 32u; ++i) {
                acc[i] = fma(prob, kvr[i], acc[i] * alpha);
            }
        }
    }

    if (lane == 0u) { s_m[sg] = max_score; s_l[sg] = sum_exp; s_cnt[sg] = valid_cnt; }
    if (valid_cnt > 0u) {
        for (uint i = 0u; i < 32u; ++i) {
            uint d = i * 32u + lane;
            if (d < head_dim) s_out[sg][d] = acc[i];
        }
    }
}

} // namespace laminar_sparse_attn_metal
";

/// Emits the shared MSL helper namespace for `AttentionOp::SparseKvAttnSink`.
pub(crate) fn emit_sparse_attn_metal_prelude(out: &mut String) {
    out.push('\n');
    out.push_str(SPARSE_ATTN_METAL_PRELUDE);
}

/// Emits the Metal kernel body (inside an already-opened `kernel void` function) for
/// `AttentionOp::SparseKvAttnSink` (`Nvfp4` or `Bf16`).
pub(crate) fn emit_sparse_kv_attn_sink_metal_body(
    out: &mut String,
    spec: &AttentionSpec,
) -> [u32; 3] {
    match spec.kv_enc {
        QuantEncoding::Nvfp4 => {
            let _ = writeln!(
                out,
                "    threadgroup float s_out[4][1024];\n\
                     threadgroup float s_m[4];\n\
                     threadgroup float s_l[4];\n\
                     threadgroup uint s_cnt[4];\n\
                     uint h = tgid.x;\n\
                     uint t = tgid.y;\n\
                     if (h >= p.n_heads || t >= p.n_tokens) return;\n\
                     ulong q_base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);\n\
                     ulong idx_row_base = ulong(t) * ulong(p.max_k);\n\
                     float scale_log2 = p.softmax_scale * 1.4426950408889634f;\n\
                     if (p.head_dim == 576u) {{\n\
                         laminar_sparse_attn_metal::sparse_nvfp4_balanced_4key<9u>(\n\
                             q, kv_q, kv_s, topk_idxs, q_base, idx_row_base, p.kv_len, p.max_k,\n\
                             scale_log2, sg, lane, s_out, s_m, s_l, s_cnt);\n\
                     }} else if (p.head_dim == 512u) {{\n\
                         laminar_sparse_attn_metal::sparse_nvfp4_balanced_4key<8u>(\n\
                             q, kv_q, kv_s, topk_idxs, q_base, idx_row_base, p.kv_len, p.max_k,\n\
                             scale_log2, sg, lane, s_out, s_m, s_l, s_cnt);\n\
                     }} else {{\n\
                         laminar_sparse_attn_metal::sparse_nvfp4_generic_b16(\n\
                             q, kv_q, kv_s, topk_idxs, q_base, idx_row_base, p.head_dim, p.kv_len, p.max_k,\n\
                             scale_log2, sg, lane, s_out, s_m, s_l, s_cnt);\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     laminar_sparse_attn_metal::merge_4sg(s_out, s_m, s_l, s_cnt, attn_sink, out, q_base, h, p.head_dim, tid);\n\
                 }}"
            );
        }
        QuantEncoding::Bf16 => {
            let _ = writeln!(
                out,
                "    threadgroup float s_out[4][1024];\n\
                     threadgroup float s_m[4];\n\
                     threadgroup float s_l[4];\n\
                     threadgroup uint s_cnt[4];\n\
                     uint h = tgid.x;\n\
                     uint t = tgid.y;\n\
                     if (h >= p.n_heads || t >= p.n_tokens) return;\n\
                     ulong q_base = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);\n\
                     ulong idx_row_base = ulong(t) * ulong(p.max_k);\n\
                     float scale_log2 = p.softmax_scale * 1.4426950408889634f;\n\
                     if (p.head_dim == 576u) {{\n\
                         laminar_sparse_attn_metal::sparse_bf16_balanced_4key<9u>(\n\
                             q, kv, topk_idxs, q_base, idx_row_base, p.kv_len, p.max_k,\n\
                             scale_log2, sg, lane, s_out, s_m, s_l, s_cnt);\n\
                     }} else if (p.head_dim == 512u) {{\n\
                         laminar_sparse_attn_metal::sparse_bf16_balanced_4key<8u>(\n\
                             q, kv, topk_idxs, q_base, idx_row_base, p.kv_len, p.max_k,\n\
                             scale_log2, sg, lane, s_out, s_m, s_l, s_cnt);\n\
                     }} else {{\n\
                         laminar_sparse_attn_metal::sparse_bf16_generic(\n\
                             q, kv, topk_idxs, q_base, idx_row_base, p.head_dim, p.kv_len, p.max_k,\n\
                             scale_log2, sg, lane, s_out, s_m, s_l, s_cnt);\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     laminar_sparse_attn_metal::merge_4sg(s_out, s_m, s_l, s_cnt, attn_sink, out, q_base, h, p.head_dim, tid);\n\
                 }}"
            );
        }
        other => unreachable!("unsupported SparseKvAttnSink Metal encoding: {other}"),
    }
    [1, 1, 1]
}
