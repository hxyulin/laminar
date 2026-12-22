//! Apple10 Metal 4 (`__METAL_VERSION__ >= 400`, `mpp::tensor_ops::matmul2d`) emitters for
//! shared-KV NVFP4 MQA FlashAttention (`hd = 512`, `32Q` and `64Q` query-head tiles):
//! - `laminar_sparse_kv_attn_32q_m4_nvfp4_hd512` (`BQ=32, BKV=16, HD=512`, 8 SGs = 256 threads)
//! - `laminar_sparse_kv_attn_64q_m4_nvfp4_hd512` (`BQ=64, BKV=16, HD=512`, 8 SGs = 256 threads)
//!
//! Dequantizes each `BKV=16` NVFP4 KV block ONCE into `16 KiB` `threadgroup half s_kv[16 * 512]`
//! and shares it across `32` or `64` MQA query heads for both `Q @ K^T` (`BK=128`) and `P @ V` via
//! 8-SG `mpp::tensor_ops::matmul2d`, including SWA ring-wrap, sparse compressed top-K KV indices,
//! learned per-head `attn_sink` logits, and an optional fused inverse tail interleaved RoPE
//! epilogue (`inv_rope_dim` in `1..=64` on `[512 - inv_rope_dim .. 512)`).

const METAL4_SPARSE_KV_ATTN_NVFP4_MSL: &str = r"
// --- Laminar MSL 3.1+ & Apple10 Metal 4 Shared-KV NVFP4 FlashAttention (hd=512: 1Q/2Q LUT + 32Q/64Q M4) ---
struct LaminarSparseKvAttnNvfp4M4Params {
    uint n_tokens;
    uint n_heads;
    uint start_pos;
    uint win;
    uint n_comp_slots;
    uint comp_len;
    uint wrapped;
    float softmax_scale;
    uint inv_rope_dim;
};

namespace laminar_m4_attn {

constant float E4M3_POS_FN_F[128] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
};

constant half2 E2M1_PAIR_H2[256] = {
    half2(0.0h, 0.0h), half2(0.5h, 0.0h), half2(1.0h, 0.0h), half2(1.5h, 0.0h),
    half2(2.0h, 0.0h), half2(3.0h, 0.0h), half2(4.0h, 0.0h), half2(6.0h, 0.0h),
    half2(-0.0h, 0.0h), half2(-0.5h, 0.0h), half2(-1.0h, 0.0h), half2(-1.5h, 0.0h),
    half2(-2.0h, 0.0h), half2(-3.0h, 0.0h), half2(-4.0h, 0.0h), half2(-6.0h, 0.0h),
    half2(0.0h, 0.5h), half2(0.5h, 0.5h), half2(1.0h, 0.5h), half2(1.5h, 0.5h),
    half2(2.0h, 0.5h), half2(3.0h, 0.5h), half2(4.0h, 0.5h), half2(6.0h, 0.5h),
    half2(-0.0h, 0.5h), half2(-0.5h, 0.5h), half2(-1.0h, 0.5h), half2(-1.5h, 0.5h),
    half2(-2.0h, 0.5h), half2(-3.0h, 0.5h), half2(-4.0h, 0.5h), half2(-6.0h, 0.5h),
    half2(0.0h, 1.0h), half2(0.5h, 1.0h), half2(1.0h, 1.0h), half2(1.5h, 1.0h),
    half2(2.0h, 1.0h), half2(3.0h, 1.0h), half2(4.0h, 1.0h), half2(6.0h, 1.0h),
    half2(-0.0h, 1.0h), half2(-0.5h, 1.0h), half2(-1.0h, 1.0h), half2(-1.5h, 1.0h),
    half2(-2.0h, 1.0h), half2(-3.0h, 1.0h), half2(-4.0h, 1.0h), half2(-6.0h, 1.0h),
    half2(0.0h, 1.5h), half2(0.5h, 1.5h), half2(1.0h, 1.5h), half2(1.5h, 1.5h),
    half2(2.0h, 1.5h), half2(3.0h, 1.5h), half2(4.0h, 1.5h), half2(6.0h, 1.5h),
    half2(-0.0h, 1.5h), half2(-0.5h, 1.5h), half2(-1.0h, 1.5h), half2(-1.5h, 1.5h),
    half2(-2.0h, 1.5h), half2(-3.0h, 1.5h), half2(-4.0h, 1.5h), half2(-6.0h, 1.5h),
    half2(0.0h, 2.0h), half2(0.5h, 2.0h), half2(1.0h, 2.0h), half2(1.5h, 2.0h),
    half2(2.0h, 2.0h), half2(3.0h, 2.0h), half2(4.0h, 2.0h), half2(6.0h, 2.0h),
    half2(-0.0h, 2.0h), half2(-0.5h, 2.0h), half2(-1.0h, 2.0h), half2(-1.5h, 2.0h),
    half2(-2.0h, 2.0h), half2(-3.0h, 2.0h), half2(-4.0h, 2.0h), half2(-6.0h, 2.0h),
    half2(0.0h, 3.0h), half2(0.5h, 3.0h), half2(1.0h, 3.0h), half2(1.5h, 3.0h),
    half2(2.0h, 3.0h), half2(3.0h, 3.0h), half2(4.0h, 3.0h), half2(6.0h, 3.0h),
    half2(-0.0h, 3.0h), half2(-0.5h, 3.0h), half2(-1.0h, 3.0h), half2(-1.5h, 3.0h),
    half2(-2.0h, 3.0h), half2(-3.0h, 3.0h), half2(-4.0h, 3.0h), half2(-6.0h, 3.0h),
    half2(0.0h, 4.0h), half2(0.5h, 4.0h), half2(1.0h, 4.0h), half2(1.5h, 4.0h),
    half2(2.0h, 4.0h), half2(3.0h, 4.0h), half2(4.0h, 4.0h), half2(6.0h, 4.0h),
    half2(-0.0h, 4.0h), half2(-0.5h, 4.0h), half2(-1.0h, 4.0h), half2(-1.5h, 4.0h),
    half2(-2.0h, 4.0h), half2(-3.0h, 4.0h), half2(-4.0h, 4.0h), half2(-6.0h, 4.0h),
    half2(0.0h, 6.0h), half2(0.5h, 6.0h), half2(1.0h, 6.0h), half2(1.5h, 6.0h),
    half2(2.0h, 6.0h), half2(3.0h, 6.0h), half2(4.0h, 6.0h), half2(6.0h, 6.0h),
    half2(-0.0h, 6.0h), half2(-0.5h, 6.0h), half2(-1.0h, 6.0h), half2(-1.5h, 6.0h),
    half2(-2.0h, 6.0h), half2(-3.0h, 6.0h), half2(-4.0h, 6.0h), half2(-6.0h, 6.0h),
    half2(0.0h, -0.0h), half2(0.5h, -0.0h), half2(1.0h, -0.0h), half2(1.5h, -0.0h),
    half2(2.0h, -0.0h), half2(3.0h, -0.0h), half2(4.0h, -0.0h), half2(6.0h, -0.0h),
    half2(-0.0h, -0.0h), half2(-0.5h, -0.0h), half2(-1.0h, -0.0h), half2(-1.5h, -0.0h),
    half2(-2.0h, -0.0h), half2(-3.0h, -0.0h), half2(-4.0h, -0.0h), half2(-6.0h, -0.0h),
    half2(0.0h, -0.5h), half2(0.5h, -0.5h), half2(1.0h, -0.5h), half2(1.5h, -0.5h),
    half2(2.0h, -0.5h), half2(3.0h, -0.5h), half2(4.0h, -0.5h), half2(6.0h, -0.5h),
    half2(-0.0h, -0.5h), half2(-0.5h, -0.5h), half2(-1.0h, -0.5h), half2(-1.5h, -0.5h),
    half2(-2.0h, -0.5h), half2(-3.0h, -0.5h), half2(-4.0h, -0.5h), half2(-6.0h, -0.5h),
    half2(0.0h, -1.0h), half2(0.5h, -1.0h), half2(1.0h, -1.0h), half2(1.5h, -1.0h),
    half2(2.0h, -1.0h), half2(3.0h, -1.0h), half2(4.0h, -1.0h), half2(6.0h, -1.0h),
    half2(-0.0h, -1.0h), half2(-0.5h, -1.0h), half2(-1.0h, -1.0h), half2(-1.5h, -1.0h),
    half2(-2.0h, -1.0h), half2(-3.0h, -1.0h), half2(-4.0h, -1.0h), half2(-6.0h, -1.0h),
    half2(0.0h, -1.5h), half2(0.5h, -1.5h), half2(1.0h, -1.5h), half2(1.5h, -1.5h),
    half2(2.0h, -1.5h), half2(3.0h, -1.5h), half2(4.0h, -1.5h), half2(6.0h, -1.5h),
    half2(-0.0h, -1.5h), half2(-0.5h, -1.5h), half2(-1.0h, -1.5h), half2(-1.5h, -1.5h),
    half2(-2.0h, -1.5h), half2(-3.0h, -1.5h), half2(-4.0h, -1.5h), half2(-6.0h, -1.5h),
    half2(0.0h, -2.0h), half2(0.5h, -2.0h), half2(1.0h, -2.0h), half2(1.5h, -2.0h),
    half2(2.0h, -2.0h), half2(3.0h, -2.0h), half2(4.0h, -2.0h), half2(6.0h, -2.0h),
    half2(-0.0h, -2.0h), half2(-0.5h, -2.0h), half2(-1.0h, -2.0h), half2(-1.5h, -2.0h),
    half2(-2.0h, -2.0h), half2(-3.0h, -2.0h), half2(-4.0h, -2.0h), half2(-6.0h, -2.0h),
    half2(0.0h, -3.0h), half2(0.5h, -3.0h), half2(1.0h, -3.0h), half2(1.5h, -3.0h),
    half2(2.0h, -3.0h), half2(3.0h, -3.0h), half2(4.0h, -3.0h), half2(6.0h, -3.0h),
    half2(-0.0h, -3.0h), half2(-0.5h, -3.0h), half2(-1.0h, -3.0h), half2(-1.5h, -3.0h),
    half2(-2.0h, -3.0h), half2(-3.0h, -3.0h), half2(-4.0h, -3.0h), half2(-6.0h, -3.0h),
    half2(0.0h, -4.0h), half2(0.5h, -4.0h), half2(1.0h, -4.0h), half2(1.5h, -4.0h),
    half2(2.0h, -4.0h), half2(3.0h, -4.0h), half2(4.0h, -4.0h), half2(6.0h, -4.0h),
    half2(-0.0h, -4.0h), half2(-0.5h, -4.0h), half2(-1.0h, -4.0h), half2(-1.5h, -4.0h),
    half2(-2.0h, -4.0h), half2(-3.0h, -4.0h), half2(-4.0h, -4.0h), half2(-6.0h, -4.0h),
    half2(0.0h, -6.0h), half2(0.5h, -6.0h), half2(1.0h, -6.0h), half2(1.5h, -6.0h),
    half2(2.0h, -6.0h), half2(3.0h, -6.0h), half2(4.0h, -6.0h), half2(6.0h, -6.0h),
    half2(-0.0h, -6.0h), half2(-0.5h, -6.0h), half2(-1.0h, -6.0h), half2(-1.5h, -6.0h),
    half2(-2.0h, -6.0h), half2(-3.0h, -6.0h), half2(-4.0h, -6.0h), half2(-6.0h, -6.0h),
};

static inline float4 inv_rope_f4(
    float4 v,
    uint d0,
    uint rope_start,
    device const float* cos_row,
    device const float* sin_row
) {
    if (d0 + 4u <= rope_start) return v;
    float x0 = v.x, y0 = v.y;
    if (d0 >= rope_start) {
        uint p0 = (d0 - rope_start) >> 1u;
        float c0 = cos_row[p0], s0 = sin_row[p0];
        x0 = fma(v.x, c0, v.y * s0);
        y0 = fma(-v.x, s0, v.y * c0);
    }
    float x1 = v.z, y1 = v.w;
    if (d0 + 2u >= rope_start) {
        uint p1 = (d0 + 2u - rope_start) >> 1u;
        float c1 = cos_row[p1], s1 = sin_row[p1];
        x1 = fma(v.z, c1, v.w * s1);
        y1 = fma(-v.z, s1, v.w * c1);
    }
    return float4(x0, y0, x1, y1);
}

static inline void attn_nvfp4_step_2q_hd512(
    device const uchar* kv_q,
    device const uchar* kv_s,
    ulong kv_row,
    uint lane,
    half4 qa0, half4 qa1, half4 qa2, half4 qa3,
    half4 qb0, half4 qb1, half4 qb2, half4 qb3,
    thread float4& aa0, thread float4& aa1, thread float4& aa2, thread float4& aa3,
    thread float& max_a, thread float& sum_a,
    thread float4& ab0, thread float4& ab1, thread float4& ab2, thread float4& ab3,
    thread float& max_b, thread float& sum_b
) {
    float sc = E4M3_POS_FN_F[kv_s[kv_row * 32ul + ulong(lane)] & 0x7Fu];
    uint2 wq = *(device const uint2*)(kv_q + kv_row * 256ul + ulong(lane) * 8ul);
    half4 v0 = half4(E2M1_PAIR_H2[wq.x & 255u], E2M1_PAIR_H2[(wq.x >> 8u) & 255u]);
    half4 v1 = half4(E2M1_PAIR_H2[(wq.x >> 16u) & 255u], E2M1_PAIR_H2[wq.x >> 24u]);
    half4 v2 = half4(E2M1_PAIR_H2[wq.y & 255u], E2M1_PAIR_H2[(wq.y >> 8u) & 255u]);
    half4 v3 = half4(E2M1_PAIR_H2[(wq.y >> 16u) & 255u], E2M1_PAIR_H2[wq.y >> 24u]);
    float4 fv0 = float4(v0), fv1 = float4(v1), fv2 = float4(v2), fv3 = float4(v3);

    float pd_a = (float(dot(qa0, v0) + dot(qa1, v1)) + float(dot(qa2, v2) + dot(qa3, v3))) * sc;
    float sc_a = simd_sum(pd_a);
    float nm_a = max(max_a, sc_a);
    float al_a = exp2(max_a - nm_a);
    float pr_a = exp2(sc_a - nm_a);
    sum_a = fma(sum_a, al_a, pr_a);
    max_a = nm_a;
    float ps_a = pr_a * sc;
    aa0 = fma(fv0, float4(ps_a), aa0 * al_a);
    aa1 = fma(fv1, float4(ps_a), aa1 * al_a);
    aa2 = fma(fv2, float4(ps_a), aa2 * al_a);
    aa3 = fma(fv3, float4(ps_a), aa3 * al_a);

    float pd_b = (float(dot(qb0, v0) + dot(qb1, v1)) + float(dot(qb2, v2) + dot(qb3, v3))) * sc;
    float sc_b = simd_sum(pd_b);
    float nm_b = max(max_b, sc_b);
    float al_b = exp2(max_b - nm_b);
    float pr_b = exp2(sc_b - nm_b);
    sum_b = fma(sum_b, al_b, pr_b);
    max_b = nm_b;
    float ps_b = pr_b * sc;
    ab0 = fma(fv0, float4(ps_b), ab0 * al_b);
    ab1 = fma(fv1, float4(ps_b), ab1 * al_b);
    ab2 = fma(fv2, float4(ps_b), ab2 * al_b);
    ab3 = fma(fv3, float4(ps_b), ab3 * al_b);
}

static inline void attn_nvfp4_step2_2q_hd512(
    device const uchar* kv_q0, device const uchar* kv_s0, ulong row0,
    device const uchar* kv_q1, device const uchar* kv_s1, ulong row1,
    uint lane,
    half4 qa0, half4 qa1, half4 qa2, half4 qa3,
    half4 qb0, half4 qb1, half4 qb2, half4 qb3,
    thread float4& aa0, thread float4& aa1, thread float4& aa2, thread float4& aa3,
    thread float& max_a, thread float& sum_a,
    thread float4& ab0, thread float4& ab1, thread float4& ab2, thread float4& ab3,
    thread float& max_b, thread float& sum_b
) {
    float sc0 = E4M3_POS_FN_F[kv_s0[row0 * 32ul + ulong(lane)] & 0x7Fu];
    float sc1 = E4M3_POS_FN_F[kv_s1[row1 * 32ul + ulong(lane)] & 0x7Fu];
    uint2 wq0 = *(device const uint2*)(kv_q0 + row0 * 256ul + ulong(lane) * 8ul);
    uint2 wq1 = *(device const uint2*)(kv_q1 + row1 * 256ul + ulong(lane) * 8ul);

    half4 u0 = half4(E2M1_PAIR_H2[wq0.x & 255u], E2M1_PAIR_H2[(wq0.x >> 8u) & 255u]);
    half4 u1 = half4(E2M1_PAIR_H2[(wq0.x >> 16u) & 255u], E2M1_PAIR_H2[wq0.x >> 24u]);
    half4 u2 = half4(E2M1_PAIR_H2[wq0.y & 255u], E2M1_PAIR_H2[(wq0.y >> 8u) & 255u]);
    half4 u3 = half4(E2M1_PAIR_H2[(wq0.y >> 16u) & 255u], E2M1_PAIR_H2[wq0.y >> 24u]);

    half4 v0 = half4(E2M1_PAIR_H2[wq1.x & 255u], E2M1_PAIR_H2[(wq1.x >> 8u) & 255u]);
    half4 v1 = half4(E2M1_PAIR_H2[(wq1.x >> 16u) & 255u], E2M1_PAIR_H2[wq1.x >> 24u]);
    half4 v2 = half4(E2M1_PAIR_H2[wq1.y & 255u], E2M1_PAIR_H2[(wq1.y >> 8u) & 255u]);
    half4 v3 = half4(E2M1_PAIR_H2[(wq1.y >> 16u) & 255u], E2M1_PAIR_H2[wq1.y >> 24u]);

    float sc_a0 = simd_sum((float(dot(qa0, u0) + dot(qa1, u1)) + float(dot(qa2, u2) + dot(qa3, u3))) * sc0);
    float sc_a1 = simd_sum((float(dot(qa0, v0) + dot(qa1, v1)) + float(dot(qa2, v2) + dot(qa3, v3))) * sc1);
    float sc_b0 = simd_sum((float(dot(qb0, u0) + dot(qb1, u1)) + float(dot(qb2, u2) + dot(qb3, u3))) * sc0);
    float sc_b1 = simd_sum((float(dot(qb0, v0) + dot(qb1, v1)) + float(dot(qb2, v2) + dot(qb3, v3))) * sc1);

    float nm_a = max(max_a, max(sc_a0, sc_a1));
    float al_a = exp2(max_a - nm_a);
    float p_a0 = exp2(sc_a0 - nm_a);
    float p_a1 = exp2(sc_a1 - nm_a);
    sum_a = fma(sum_a, al_a, p_a0 + p_a1);
    max_a = nm_a;
    float psa0 = p_a0 * sc0, psa1 = p_a1 * sc1;

    float nm_b = max(max_b, max(sc_b0, sc_b1));
    float al_b = exp2(max_b - nm_b);
    float p_b0 = exp2(sc_b0 - nm_b);
    float p_b1 = exp2(sc_b1 - nm_b);
    sum_b = fma(sum_b, al_b, p_b0 + p_b1);
    max_b = nm_b;
    float psb0 = p_b0 * sc0, psb1 = p_b1 * sc1;

    float4 fu0 = float4(u0), fv0 = float4(v0);
    aa0 = fma(fv0, float4(psa1), fma(fu0, float4(psa0), aa0 * al_a));
    ab0 = fma(fv0, float4(psb1), fma(fu0, float4(psb0), ab0 * al_b));
    float4 fu1 = float4(u1), fv1 = float4(v1);
    aa1 = fma(fv1, float4(psa1), fma(fu1, float4(psa0), aa1 * al_a));
    ab1 = fma(fv1, float4(psb1), fma(fu1, float4(psb0), ab1 * al_b));
    float4 fu2 = float4(u2), fv2 = float4(v2);
    aa2 = fma(fv2, float4(psa1), fma(fu2, float4(psa0), aa2 * al_a));
    ab2 = fma(fv2, float4(psb1), fma(fu2, float4(psb0), ab2 * al_b));
    float4 fu3 = float4(u3), fv3 = float4(v3);
    aa3 = fma(fv3, float4(psa1), fma(fu3, float4(psa0), aa3 * al_a));
    ab3 = fma(fv3, float4(psb1), fma(fu3, float4(psb0), ab3 * al_b));
}

static inline void attn_nvfp4_step_hd512(
    device const uchar* kv_q,
    device const uchar* kv_s,
    ulong kv_row,
    uint lane,
    half4 q0, half4 q1, half4 q2, half4 q3,
    thread float4& a0, thread float4& a1, thread float4& a2, thread float4& a3,
    thread float& max_score, thread float& sum_exp
) {
    float sc = E4M3_POS_FN_F[kv_s[kv_row * 32ul + ulong(lane)] & 0x7Fu];
    uint2 wq = *(device const uint2*)(kv_q + kv_row * 256ul + ulong(lane) * 8ul);
    half4 v0 = half4(E2M1_PAIR_H2[wq.x & 255u], E2M1_PAIR_H2[(wq.x >> 8u) & 255u]);
    half4 v1 = half4(E2M1_PAIR_H2[(wq.x >> 16u) & 255u], E2M1_PAIR_H2[wq.x >> 24u]);
    half4 v2 = half4(E2M1_PAIR_H2[wq.y & 255u], E2M1_PAIR_H2[(wq.y >> 8u) & 255u]);
    half4 v3 = half4(E2M1_PAIR_H2[(wq.y >> 16u) & 255u], E2M1_PAIR_H2[wq.y >> 24u]);
    float pdot = (float(dot(q0, v0) + dot(q1, v1)) + float(dot(q2, v2) + dot(q3, v3))) * sc;
    float score = simd_sum(pdot);
    float new_max = max(max_score, score);
    float alpha = exp2(max_score - new_max);
    float prob = exp2(score - new_max);
    sum_exp = fma(sum_exp, alpha, prob);
    max_score = new_max;
    float ps = prob * sc;
    a0 = fma(float4(v0), float4(ps), a0 * alpha);
    a1 = fma(float4(v1), float4(ps), a1 * alpha);
    a2 = fma(float4(v2), float4(ps), a2 * alpha);
    a3 = fma(float4(v3), float4(ps), a3 * alpha);
}

static inline void attn_nvfp4_step2_hd512(
    device const uchar* kv_q0, device const uchar* kv_s0, ulong row0,
    device const uchar* kv_q1, device const uchar* kv_s1, ulong row1,
    uint lane,
    half4 q0, half4 q1, half4 q2, half4 q3,
    thread float4& a0, thread float4& a1, thread float4& a2, thread float4& a3,
    thread float& max_score, thread float& sum_exp
) {
    float sc0 = E4M3_POS_FN_F[kv_s0[row0 * 32ul + ulong(lane)] & 0x7Fu];
    float sc1 = E4M3_POS_FN_F[kv_s1[row1 * 32ul + ulong(lane)] & 0x7Fu];
    uint2 wq0 = *(device const uint2*)(kv_q0 + row0 * 256ul + ulong(lane) * 8ul);
    uint2 wq1 = *(device const uint2*)(kv_q1 + row1 * 256ul + ulong(lane) * 8ul);

    half4 u0 = half4(E2M1_PAIR_H2[wq0.x & 255u], E2M1_PAIR_H2[(wq0.x >> 8u) & 255u]);
    half4 u1 = half4(E2M1_PAIR_H2[(wq0.x >> 16u) & 255u], E2M1_PAIR_H2[wq0.x >> 24u]);
    half4 u2 = half4(E2M1_PAIR_H2[wq0.y & 255u], E2M1_PAIR_H2[(wq0.y >> 8u) & 255u]);
    half4 u3 = half4(E2M1_PAIR_H2[(wq0.y >> 16u) & 255u], E2M1_PAIR_H2[wq0.y >> 24u]);

    half4 v0 = half4(E2M1_PAIR_H2[wq1.x & 255u], E2M1_PAIR_H2[(wq1.x >> 8u) & 255u]);
    half4 v1 = half4(E2M1_PAIR_H2[(wq1.x >> 16u) & 255u], E2M1_PAIR_H2[wq1.x >> 24u]);
    half4 v2 = half4(E2M1_PAIR_H2[wq1.y & 255u], E2M1_PAIR_H2[(wq1.y >> 8u) & 255u]);
    half4 v3 = half4(E2M1_PAIR_H2[(wq1.y >> 16u) & 255u], E2M1_PAIR_H2[wq1.y >> 24u]);

    float score0 = simd_sum((float(dot(q0, u0) + dot(q1, u1)) + float(dot(q2, u2) + dot(q3, u3))) * sc0);
    float score1 = simd_sum((float(dot(q0, v0) + dot(q1, v1)) + float(dot(q2, v2) + dot(q3, v3))) * sc1);
    float new_max = max(max_score, max(score0, score1));
    float alpha = exp2(max_score - new_max);
    float p0 = exp2(score0 - new_max);
    float p1 = exp2(score1 - new_max);
    sum_exp = fma(sum_exp, alpha, p0 + p1);
    max_score = new_max;
    float ps0 = p0 * sc0, ps1 = p1 * sc1;
    a0 = fma(float4(v0), float4(ps1), fma(float4(u0), float4(ps0), a0 * alpha));
    a1 = fma(float4(v1), float4(ps1), fma(float4(u1), float4(ps0), a1 * alpha));
    a2 = fma(float4(v2), float4(ps1), fma(float4(u2), float4(ps0), a2 * alpha));
    a3 = fma(float4(v3), float4(ps1), fma(float4(u3), float4(ps0), a3 * alpha));
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
template <uint BQ>
static inline void sparse_kv_attn_m4_nvfp4_hd512_run(
    device const bfloat* q,
    device const uchar* swa_q,
    device const uchar* swa_s,
    device const uchar* new_q,
    device const uchar* new_s,
    device const uchar* comp_q,
    device const uchar* comp_s,
    device const int* active_topk,
    device const float* attn_sink,
    device bfloat* out,
    device const float* cos_tbl,
    device const float* sin_tbl,
    device const uint* pos_ids,
    constant LaminarSparseKvAttnNvfp4M4Params& p,
    threadgroup float* s_kv_f32,
    threadgroup float* s_s,
    threadgroup half* s_p,
    threadgroup float* s_m,
    threadgroup float* s_l,
    threadgroup float* s_alpha,
    threadgroup int* s_row,
    threadgroup uint& s_any_valid,
    uint2 tgid,
    uint tid
) {
    constexpr uint BKV = 16u;
    uint h0 = tgid.x * BQ;
    uint t = tgid.y;
    if (h0 >= p.n_heads || t >= p.n_tokens) return;

    threadgroup half* s_kv = (threadgroup half*)s_kv_f32;
    if (tid < BQ) {
        s_m[tid] = -1.0000000150474662e30f;
        s_l[tid] = 0.0f;
    }

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        BQ, BKV, 128, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        BQ, 64, BKV, false, false, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<8>> op_qk;
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<8>> op_pv;

    auto tQ0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(q) + (ulong(t) * ulong(p.n_heads) + ulong(h0)) * 512ul,
        dextents<int, 2>(512, int(min(BQ, p.n_heads - h0)))
    );
    auto tK_full = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        s_kv, dextents<int, 2>(512, int(BKV))
    );
    auto tP = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
        s_p, dextents<int, 2>(int(BKV), int(BQ))
    );

    auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tK_full.slice(0, 0)), float>();
    auto o1 = o0; auto o2 = o0; auto o3 = o0;
    auto o4 = o0; auto o5 = o0; auto o6 = o0; auto o7 = o0;
    #pragma clang loop unroll(full)
    for (int i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
            o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
            o4[i] = 0.0f; o5[i] = 0.0f; o6[i] = 0.0f; o7[i] = 0.0f;
        }
    }

    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.softmax_scale * LOG2E;

    // Phase 1: Sliding-window KV [0..valid_t)
    uint valid_t = min(p.start_pos + t + 1u, p.win);
    uint pos = p.start_pos + t;
    uint win_lo = (pos + 1u > p.win) ? (pos + 1u - p.win) : 0u;
    for (uint k0 = 0u; k0 < valid_t; k0 += BKV) {
        uint kb = min(BKV, valid_t - k0);
        for (uint blk = tid; blk < BKV * 32u; blk += 256u) {
            uint r = blk >> 5u;
            uint b = blk & 31u;
            threadgroup half4* dst = (threadgroup half4*)(&s_kv[r * 512u + b * 16u]);
            if (r < kb) {
                device const uchar* kq_ptr = swa_q;
                device const uchar* ks_ptr = swa_s;
                ulong kv_row;
                if (p.wrapped == 0u) {
                    kv_row = ulong(k0 + r);
                } else {
                    uint pr = win_lo + k0 + r;
                    bool is_n = (pr >= p.start_pos);
                    kq_ptr = is_n ? new_q : swa_q;
                    ks_ptr = is_n ? new_s : swa_s;
                    kv_row = ulong(is_n ? (pr - p.start_pos) : (pr % p.win));
                }
                half sc = half(E4M3_POS_FN_F[ks_ptr[kv_row * 32ul + ulong(b)] & 0x7Fu]);
                uint2 wq = *(device const uint2*)(kq_ptr + kv_row * 256ul + ulong(b) * 8ul);
                dst[0] = half4(E2M1_PAIR_H2[wq.x & 255u], E2M1_PAIR_H2[(wq.x >> 8u) & 255u]) * sc;
                dst[1] = half4(E2M1_PAIR_H2[(wq.x >> 16u) & 255u], E2M1_PAIR_H2[wq.x >> 24u]) * sc;
                dst[2] = half4(E2M1_PAIR_H2[wq.y & 255u], E2M1_PAIR_H2[(wq.y >> 8u) & 255u]) * sc;
                dst[3] = half4(E2M1_PAIR_H2[(wq.y >> 16u) & 255u], E2M1_PAIR_H2[wq.y >> 24u]) * sc;
            } else {
                dst[0] = half4(0.0h); dst[1] = half4(0.0h);
                dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cs = op_qk.template get_destination_cooperative_tensor<decltype(tQ0.slice(0, 0)), decltype(tK_full.slice(0, 0)), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cs.get_capacity(); ++i) if (cs.is_valid_element(i)) cs[i] = 0.0f;
        #pragma unroll
        for (int d0 = 0; d0 < 512; d0 += 128) {
            auto tQ = tQ0.slice(d0, 0);
            auto tK = tK_full.slice(d0, 0);
            op_qk.run(tQ, tK, cs);
        }
        auto tS = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(s_s, dextents<int, 2>(int(BKV), int(BQ)));
        cs.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < BQ) {
            float m_old = s_m[tid];
            float l_old = s_l[tid];
            float m_blk = m_old;
            for (uint j = 0u; j < kb; ++j) {
                m_blk = max(m_blk, s_s[tid * BKV + j] * scale_log2);
            }
            float alpha = (l_old > 0.0f) ? exp2(m_old - m_blk) : 0.0f;
            float l_new = l_old * alpha;
            for (uint j = 0u; j < BKV; ++j) {
                float w = (j < kb) ? exp2(s_s[tid * BKV + j] * scale_log2 - m_blk) : 0.0f;
                s_p[tid * BKV + j] = half(w);
                l_new += w;
            }
            s_m[tid] = m_blk;
            s_l[tid] = l_new;
            s_alpha[tid] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                auto idx = o0.get_multidimensional_index(i);
                float a = s_alpha[uint(idx[1])];
                o0[i] *= a; o1[i] *= a; o2[i] *= a; o3[i] *= a;
                o4[i] *= a; o5[i] *= a; o6[i] *= a; o7[i] *= a;
            }
        }
        { auto tV = tK_full.slice(0,   0); op_pv.run(tP, tV, o0); }
        { auto tV = tK_full.slice(64,  0); op_pv.run(tP, tV, o1); }
        { auto tV = tK_full.slice(128, 0); op_pv.run(tP, tV, o2); }
        { auto tV = tK_full.slice(192, 0); op_pv.run(tP, tV, o3); }
        { auto tV = tK_full.slice(256, 0); op_pv.run(tP, tV, o4); }
        { auto tV = tK_full.slice(320, 0); op_pv.run(tP, tV, o5); }
        { auto tV = tK_full.slice(384, 0); op_pv.run(tP, tV, o6); }
        { auto tV = tK_full.slice(448, 0); op_pv.run(tP, tV, o7); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 2: Sparse compressed KV `active_topk` [0..comp_limit)
    uint comp_limit = min(p.n_comp_slots, p.comp_len);
    if (comp_limit > 0u) {
        ulong tk_base = ulong(t) * ulong(p.n_comp_slots);
        for (uint k0 = 0u; k0 < comp_limit; k0 += BKV) {
            if (tid < 32u) {
                uint ki = k0 + tid;
                int idx = (tid < BKV && ki < comp_limit) ? active_topk[tk_base + ulong(ki)] : -1;
                int v_row = (idx >= 0 && uint(idx) < p.comp_len) ? idx : -1;
                if (tid < BKV) s_row[tid] = v_row;
                uint any = simd_or(v_row >= 0 ? 1u : 0u);
                if (tid == 0u) s_any_valid = any;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s_any_valid == 0u) break;

            for (uint blk = tid; blk < BKV * 32u; blk += 256u) {
                uint r = blk >> 5u;
                uint b = blk & 31u;
                threadgroup half4* dst = (threadgroup half4*)(&s_kv[r * 512u + b * 16u]);
                int row_i = s_row[r];
                if (row_i >= 0) {
                    ulong kv_row = ulong(uint(row_i));
                    half sc = half(E4M3_POS_FN_F[comp_s[kv_row * 32ul + ulong(b)] & 0x7Fu]);
                    uint2 wq = *(device const uint2*)(comp_q + kv_row * 256ul + ulong(b) * 8ul);
                    dst[0] = half4(E2M1_PAIR_H2[wq.x & 255u], E2M1_PAIR_H2[(wq.x >> 8u) & 255u]) * sc;
                    dst[1] = half4(E2M1_PAIR_H2[(wq.x >> 16u) & 255u], E2M1_PAIR_H2[wq.x >> 24u]) * sc;
                    dst[2] = half4(E2M1_PAIR_H2[wq.y & 255u], E2M1_PAIR_H2[(wq.y >> 8u) & 255u]) * sc;
                    dst[3] = half4(E2M1_PAIR_H2[(wq.y >> 16u) & 255u], E2M1_PAIR_H2[wq.y >> 24u]) * sc;
                } else {
                    dst[0] = half4(0.0h); dst[1] = half4(0.0h);
                    dst[2] = half4(0.0h); dst[3] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto cs = op_qk.template get_destination_cooperative_tensor<decltype(tQ0.slice(0, 0)), decltype(tK_full.slice(0, 0)), float>();
            #pragma clang loop unroll(full)
            for (int i = 0; i < cs.get_capacity(); ++i) if (cs.is_valid_element(i)) cs[i] = 0.0f;
            #pragma unroll
            for (int d0 = 0; d0 < 512; d0 += 128) {
                auto tQ = tQ0.slice(d0, 0);
                auto tK = tK_full.slice(d0, 0);
                op_qk.run(tQ, tK, cs);
            }
            auto tS = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(s_s, dextents<int, 2>(int(BKV), int(BQ)));
            cs.store(tS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < BQ) {
                float m_old = s_m[tid];
                float l_old = s_l[tid];
                float m_blk = m_old;
                for (uint j = 0u; j < BKV; ++j) {
                    if (s_row[j] >= 0) {
                        m_blk = max(m_blk, s_s[tid * BKV + j] * scale_log2);
                    }
                }
                float alpha = (l_old > 0.0f) ? exp2(m_old - m_blk) : 0.0f;
                float l_new = l_old * alpha;
                for (uint j = 0u; j < BKV; ++j) {
                    float w = (s_row[j] >= 0) ? exp2(s_s[tid * BKV + j] * scale_log2 - m_blk) : 0.0f;
                    s_p[tid * BKV + j] = half(w);
                    l_new += w;
                }
                s_m[tid] = m_blk;
                s_l[tid] = l_new;
                s_alpha[tid] = alpha;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (int i = 0; i < o0.get_capacity(); ++i) {
                if (o0.is_valid_element(i)) {
                    auto idx = o0.get_multidimensional_index(i);
                    float a = s_alpha[uint(idx[1])];
                    o0[i] *= a; o1[i] *= a; o2[i] *= a; o3[i] *= a;
                    o4[i] *= a; o5[i] *= a; o6[i] *= a; o7[i] *= a;
                }
            }
            { auto tV = tK_full.slice(0,   0); op_pv.run(tP, tV, o0); }
            { auto tV = tK_full.slice(64,  0); op_pv.run(tP, tV, o1); }
            { auto tV = tK_full.slice(128, 0); op_pv.run(tP, tV, o2); }
            { auto tV = tK_full.slice(192, 0); op_pv.run(tP, tV, o3); }
            { auto tV = tK_full.slice(256, 0); op_pv.run(tP, tV, o4); }
            { auto tV = tK_full.slice(320, 0); op_pv.run(tP, tV, o5); }
            { auto tV = tK_full.slice(384, 0); op_pv.run(tP, tV, o6); }
            { auto tV = tK_full.slice(448, 0); op_pv.run(tP, tV, o7); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid < BQ && (h0 + tid) < p.n_heads) {
        float sk = attn_sink[ulong(h0 + tid)] * LOG2E;
        float m = s_m[tid];
        float l = s_l[tid];
        float m_fin = max(m, sk);
        float wm = (l > 0.0f) ? exp2(m - m_fin) : 0.0f;
        float denom = l * wm + exp2(sk - m_fin);
        s_alpha[tid] = (l > 0.0f) ? (wm / denom) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong out_base = (ulong(t) * ulong(p.n_heads) + ulong(h0)) * 512ul;
    #define LAMINAR_M4_ATTN_STORE_TILE(ot, d_off) \
        do { \
            for (int i = 0; i < (ot).get_capacity(); ++i) { \
                if ((ot).is_valid_element(i)) { \
                    auto idx = (ot).get_multidimensional_index(i); \
                    uint lh = uint(idx[1]); \
                    uint ld = (d_off) + uint(idx[0]); \
                    if (h0 + lh < p.n_heads) { \
                        out[out_base + ulong(lh) * 512ul + ulong(ld)] = bfloat((ot)[i] * s_alpha[lh]); \
                    } \
                } \
            } \
        } while (0)
    LAMINAR_M4_ATTN_STORE_TILE(o0, 0u);   LAMINAR_M4_ATTN_STORE_TILE(o1, 64u);
    LAMINAR_M4_ATTN_STORE_TILE(o2, 128u); LAMINAR_M4_ATTN_STORE_TILE(o3, 192u);
    LAMINAR_M4_ATTN_STORE_TILE(o4, 256u); LAMINAR_M4_ATTN_STORE_TILE(o5, 320u);
    LAMINAR_M4_ATTN_STORE_TILE(o6, 384u);
    if (p.inv_rope_dim > 0u && p.inv_rope_dim <= 64u) {
        // Reuse 16 KiB `s_kv_f32` (4096 floats == 64 * 64 >= BQ * 64) to apply inverse
        // interleaved tail RoPE on `[512 - inv_rope_dim .. 512)` in a single pass.
        auto tO7 = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(
            s_kv_f32, dextents<int, 2>(64, int(BQ))
        );
        o7.store(tO7);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint rope_start = 512u - p.inv_rope_dim;
        uint half_rope = p.inv_rope_dim >> 1u;
        ulong cs_off = ulong(pos_ids[t]) * ulong(half_rope);
        device const float* cr = cos_tbl + cs_off;
        device const float* sr = sin_tbl + cs_off;
        for (uint pidx = tid; pidx < BQ * 32u; pidx += 256u) {
            uint lh = pidx >> 5u;
            uint pair = pidx & 31u;
            if (h0 + lh < p.n_heads) {
                float al = s_alpha[lh];
                float a = s_kv_f32[lh * 64u + pair * 2u] * al;
                float b = s_kv_f32[lh * 64u + pair * 2u + 1u] * al;
                uint d_abs = 448u + pair * 2u;
                if (d_abs >= rope_start) {
                    uint rp = (d_abs - rope_start) >> 1u;
                    float c = cr[rp], s = sr[rp];
                    float ra = fma(a, c, b * s);
                    float rb = fma(-a, s, b * c);
                    a = ra; b = rb;
                }
                ulong dst_off = out_base + ulong(lh) * 512ul + ulong(d_abs);
                out[dst_off]      = bfloat(a);
                out[dst_off + 1u] = bfloat(b);
            }
        }
    } else {
        LAMINAR_M4_ATTN_STORE_TILE(o7, 448u);
    }
    #undef LAMINAR_M4_ATTN_STORE_TILE
}
#endif

} // namespace laminar_m4_attn

kernel void laminar_sparse_kv_attn_2q_lut_nvfp4_hd512(
    device const bfloat* q [[buffer(0)]],
    device const uchar* swa_q [[buffer(1)]],
    device const uchar* swa_s [[buffer(2)]],
    device const uchar* new_q [[buffer(3)]],
    device const uchar* new_s [[buffer(4)]],
    device const uchar* comp_q [[buffer(5)]],
    device const uchar* comp_s [[buffer(6)]],
    device const int* active_topk [[buffer(7)]],
    device const float* attn_sink [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    device const float* cos_tbl [[buffer(10)]],
    device const float* sin_tbl [[buffer(11)]],
    device const uint* pos_ids [[buffer(12)]],
    constant LaminarSparseKvAttnNvfp4M4Params& p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_m[2][4];
    threadgroup float s_l[2][4];
    threadgroup float4 s_o[2][4][128];

    uint h0 = tgid.x * 2u;
    uint h1 = h0 + 1u;
    uint t = tgid.y;
    if (h0 >= p.n_heads || t >= p.n_tokens) return;
    bool h1_ok = (h1 < p.n_heads);

    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.softmax_scale * LOG2E;
    ulong qa_off = (ulong(t) * ulong(p.n_heads) + ulong(h0)) * 512ul + ulong(lane) * 16ul;
    ulong qb_off = (ulong(t) * ulong(p.n_heads) + ulong(h1_ok ? h1 : h0)) * 512ul + ulong(lane) * 16ul;

    half4 qa0 = half4(float4(*(device const bfloat4*)(q + qa_off + 0ul)) * scale_log2);
    half4 qa1 = half4(float4(*(device const bfloat4*)(q + qa_off + 4ul)) * scale_log2);
    half4 qa2 = half4(float4(*(device const bfloat4*)(q + qa_off + 8ul)) * scale_log2);
    half4 qa3 = half4(float4(*(device const bfloat4*)(q + qa_off + 12ul)) * scale_log2);
    half4 qb0 = half4(float4(*(device const bfloat4*)(q + qb_off + 0ul)) * scale_log2);
    half4 qb1 = half4(float4(*(device const bfloat4*)(q + qb_off + 4ul)) * scale_log2);
    half4 qb2 = half4(float4(*(device const bfloat4*)(q + qb_off + 8ul)) * scale_log2);
    half4 qb3 = half4(float4(*(device const bfloat4*)(q + qb_off + 12ul)) * scale_log2);

    float4 aa0 = float4(0.0f), aa1 = float4(0.0f), aa2 = float4(0.0f), aa3 = float4(0.0f);
    float4 ab0 = float4(0.0f), ab1 = float4(0.0f), ab2 = float4(0.0f), ab3 = float4(0.0f);
    float max_a = -1.0000000150474662e30f, sum_a = 0.0f;
    float max_b = -1.0000000150474662e30f, sum_b = 0.0f;

    uint valid_t = min(p.start_pos + t + 1u, p.win);
    if (p.wrapped == 0u) {
        uint j = sg;
        for (; j + 4u < valid_t; j += 8u) {
            laminar_m4_attn::attn_nvfp4_step2_2q_hd512(
                swa_q, swa_s, ulong(j), swa_q, swa_s, ulong(j + 4u), lane,
                qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3,
                aa0, aa1, aa2, aa3, max_a, sum_a,
                ab0, ab1, ab2, ab3, max_b, sum_b
            );
        }
        if (j < valid_t) {
            laminar_m4_attn::attn_nvfp4_step_2q_hd512(
                swa_q, swa_s, ulong(j), lane,
                qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3,
                aa0, aa1, aa2, aa3, max_a, sum_a,
                ab0, ab1, ab2, ab3, max_b, sum_b
            );
        }
    } else {
        uint pos = p.start_pos + t;
        uint win_lo = (pos + 1u > p.win) ? (pos + 1u - p.win) : 0u;
        uint j = sg;
        for (; j + 4u < valid_t; j += 8u) {
            uint p0 = win_lo + j;
            uint p1 = p0 + 4u;
            bool n0 = (p0 >= p.start_pos), n1 = (p1 >= p.start_pos);
            ulong r0 = ulong(n0 ? (p0 - p.start_pos) : (p0 % p.win));
            ulong r1 = ulong(n1 ? (p1 - p.start_pos) : (p1 % p.win));
            laminar_m4_attn::attn_nvfp4_step2_2q_hd512(
                n0 ? new_q : swa_q, n0 ? new_s : swa_s, r0,
                n1 ? new_q : swa_q, n1 ? new_s : swa_s, r1, lane,
                qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3,
                aa0, aa1, aa2, aa3, max_a, sum_a,
                ab0, ab1, ab2, ab3, max_b, sum_b
            );
        }
        if (j < valid_t) {
            uint p0 = win_lo + j;
            bool is_n = (p0 >= p.start_pos);
            ulong r0 = ulong(is_n ? (p0 - p.start_pos) : (p0 % p.win));
            laminar_m4_attn::attn_nvfp4_step_2q_hd512(
                is_n ? new_q : swa_q, is_n ? new_s : swa_s, r0, lane,
                qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3,
                aa0, aa1, aa2, aa3, max_a, sum_a,
                ab0, ab1, ab2, ab3, max_b, sum_b
            );
        }
    }

    uint comp_limit = min(p.n_comp_slots, p.comp_len);
    if (comp_limit > 0u) {
        ulong tk_base = ulong(t) * ulong(p.n_comp_slots);
        uint k = sg;
        bool stopped = false;
        for (; k + 4u < comp_limit; k += 8u) {
            int i0 = active_topk[tk_base + ulong(k)];
            if (i0 < 0) { stopped = true; break; }
            int i1 = active_topk[tk_base + ulong(k + 4u)];
            if (i1 >= 0 && uint(i0) < p.comp_len && uint(i1) < p.comp_len) {
                laminar_m4_attn::attn_nvfp4_step2_2q_hd512(
                    comp_q, comp_s, ulong(uint(i0)), comp_q, comp_s, ulong(uint(i1)), lane,
                    qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3,
                    aa0, aa1, aa2, aa3, max_a, sum_a,
                    ab0, ab1, ab2, ab3, max_b, sum_b
                );
            } else {
                if (uint(i0) < p.comp_len) {
                    laminar_m4_attn::attn_nvfp4_step_2q_hd512(
                        comp_q, comp_s, ulong(uint(i0)), lane,
                        qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3,
                        aa0, aa1, aa2, aa3, max_a, sum_a,
                        ab0, ab1, ab2, ab3, max_b, sum_b
                    );
                }
                if (i1 < 0) { stopped = true; break; }
                if (uint(i1) < p.comp_len) {
                    laminar_m4_attn::attn_nvfp4_step_2q_hd512(
                        comp_q, comp_s, ulong(uint(i1)), lane,
                        qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3,
                        aa0, aa1, aa2, aa3, max_a, sum_a,
                        ab0, ab1, ab2, ab3, max_b, sum_b
                    );
                }
            }
        }
        if (!stopped && k < comp_limit) {
            int idx = active_topk[tk_base + ulong(k)];
            if (idx >= 0 && uint(idx) < p.comp_len) {
                laminar_m4_attn::attn_nvfp4_step_2q_hd512(
                    comp_q, comp_s, ulong(uint(idx)), lane,
                    qa0, qa1, qa2, qa3, qb0, qb1, qb2, qb3,
                    aa0, aa1, aa2, aa3, max_a, sum_a,
                    ab0, ab1, ab2, ab3, max_b, sum_b
                );
            }
        }
    }

    if (lane == 0u) {
        s_m[0][sg] = max_a; s_l[0][sg] = sum_a;
        s_m[1][sg] = max_b; s_l[1][sg] = sum_b;
    }
    uint o_base = lane * 4u;
    s_o[0][sg][o_base + 0u] = aa0; s_o[0][sg][o_base + 1u] = aa1;
    s_o[0][sg][o_base + 2u] = aa2; s_o[0][sg][o_base + 3u] = aa3;
    s_o[1][sg][o_base + 0u] = ab0; s_o[1][sg][o_base + 1u] = ab1;
    s_o[1][sg][o_base + 2u] = ab2; s_o[1][sg][o_base + 3u] = ab3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 2u && (sg == 0u || h1_ok)) {
        uint hh = (sg == 0u) ? h0 : h1;
        ulong o_off = (sg == 0u) ? qa_off : qb_off;
        float sink_log2 = attn_sink[ulong(hh)] * LOG2E;
        float m0 = s_m[sg][0], m1 = s_m[sg][1], m2 = s_m[sg][2], m3 = s_m[sg][3];
        float l0 = s_l[sg][0], l1 = s_l[sg][1], l2 = s_l[sg][2], l3 = s_l[sg][3];
        float m_final = max(sink_log2, max(max(m0, m1), max(m2, m3)));
        float w0 = (l0 > 0.0f) ? exp2(m0 - m_final) : 0.0f;
        float w1 = (l1 > 0.0f) ? exp2(m1 - m_final) : 0.0f;
        float w2 = (l2 > 0.0f) ? exp2(m2 - m_final) : 0.0f;
        float w3 = (l3 > 0.0f) ? exp2(m3 - m_final) : 0.0f;
        float l_tot = l0 * w0 + l1 * w1 + l2 * w2 + l3 * w3;
        float denom = l_tot + exp2(sink_log2 - m_final);
        float inv_denom = (l_tot > 0.0f) ? (1.0f / denom) : 0.0f;
        float4 r0 = (s_o[sg][0][o_base + 0u] * w0 + s_o[sg][1][o_base + 0u] * w1 +
                     s_o[sg][2][o_base + 0u] * w2 + s_o[sg][3][o_base + 0u] * w3) * inv_denom;
        float4 r1 = (s_o[sg][0][o_base + 1u] * w0 + s_o[sg][1][o_base + 1u] * w1 +
                     s_o[sg][2][o_base + 1u] * w2 + s_o[sg][3][o_base + 1u] * w3) * inv_denom;
        float4 r2 = (s_o[sg][0][o_base + 2u] * w0 + s_o[sg][1][o_base + 2u] * w1 +
                     s_o[sg][2][o_base + 2u] * w2 + s_o[sg][3][o_base + 2u] * w3) * inv_denom;
        float4 r3 = (s_o[sg][0][o_base + 3u] * w0 + s_o[sg][1][o_base + 3u] * w1 +
                     s_o[sg][2][o_base + 3u] * w2 + s_o[sg][3][o_base + 3u] * w3) * inv_denom;
        if (p.inv_rope_dim > 0u) {
            uint rope_start = 512u - p.inv_rope_dim;
            uint d0 = lane * 16u;
            if (d0 + 16u > rope_start) {
                uint half_rope = p.inv_rope_dim >> 1u;
                ulong cs_off = ulong(pos_ids[t]) * ulong(half_rope);
                device const float* cr = cos_tbl + cs_off;
                device const float* sr = sin_tbl + cs_off;
                r0 = laminar_m4_attn::inv_rope_f4(r0, d0 + 0u,  rope_start, cr, sr);
                r1 = laminar_m4_attn::inv_rope_f4(r1, d0 + 4u,  rope_start, cr, sr);
                r2 = laminar_m4_attn::inv_rope_f4(r2, d0 + 8u,  rope_start, cr, sr);
                r3 = laminar_m4_attn::inv_rope_f4(r3, d0 + 12u, rope_start, cr, sr);
            }
        }
        *(device bfloat4*)(out + o_off + 0ul)  = bfloat4(r0);
        *(device bfloat4*)(out + o_off + 4ul)  = bfloat4(r1);
        *(device bfloat4*)(out + o_off + 8ul)  = bfloat4(r2);
        *(device bfloat4*)(out + o_off + 12ul) = bfloat4(r3);
    }
}

kernel void laminar_sparse_kv_attn_1q_lut_nvfp4_hd512(
    device const bfloat* q [[buffer(0)]],
    device const uchar* swa_q [[buffer(1)]],
    device const uchar* swa_s [[buffer(2)]],
    device const uchar* new_q [[buffer(3)]],
    device const uchar* new_s [[buffer(4)]],
    device const uchar* comp_q [[buffer(5)]],
    device const uchar* comp_s [[buffer(6)]],
    device const int* active_topk [[buffer(7)]],
    device const float* attn_sink [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    device const float* cos_tbl [[buffer(10)]],
    device const float* sin_tbl [[buffer(11)]],
    device const uint* pos_ids [[buffer(12)]],
    constant LaminarSparseKvAttnNvfp4M4Params& p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_m[8];
    threadgroup float s_l[8];
    threadgroup float4 s_o[8][128];

    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.n_tokens) return;
    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.softmax_scale * LOG2E;
    ulong q_off = (ulong(t) * ulong(p.n_heads) + ulong(h)) * 512ul + ulong(lane) * 16ul;
    half4 q0 = half4(float4(*(device const bfloat4*)(q + q_off)) * scale_log2);
    half4 q1 = half4(float4(*(device const bfloat4*)(q + q_off + 4ul)) * scale_log2);
    half4 q2 = half4(float4(*(device const bfloat4*)(q + q_off + 8ul)) * scale_log2);
    half4 q3 = half4(float4(*(device const bfloat4*)(q + q_off + 12ul)) * scale_log2);

    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    float max_score = -1.0000000150474662e30f;
    float sum_exp = 0.0f;

    uint valid_t = min(p.start_pos + t + 1u, p.win);
    uint stride2 = n_sg << 1u;
    if (p.wrapped == 0u) {
        uint j = sg;
        for (; j + n_sg < valid_t; j += stride2) {
            laminar_m4_attn::attn_nvfp4_step2_hd512(
                swa_q, swa_s, ulong(j), swa_q, swa_s, ulong(j + n_sg), lane,
                q0, q1, q2, q3, a0, a1, a2, a3, max_score, sum_exp
            );
        }
        if (j < valid_t) {
            laminar_m4_attn::attn_nvfp4_step_hd512(
                swa_q, swa_s, ulong(j), lane, q0, q1, q2, q3,
                a0, a1, a2, a3, max_score, sum_exp
            );
        }
    } else {
        uint pos = p.start_pos + t;
        uint win_lo = (pos + 1u > p.win) ? (pos + 1u - p.win) : 0u;
        uint j = sg;
        for (; j + n_sg < valid_t; j += stride2) {
            uint p0 = win_lo + j;
            uint p1 = p0 + n_sg;
            bool n0 = (p0 >= p.start_pos), n1 = (p1 >= p.start_pos);
            ulong r0 = ulong(n0 ? (p0 - p.start_pos) : (p0 % p.win));
            ulong r1 = ulong(n1 ? (p1 - p.start_pos) : (p1 % p.win));
            laminar_m4_attn::attn_nvfp4_step2_hd512(
                n0 ? new_q : swa_q, n0 ? new_s : swa_s, r0,
                n1 ? new_q : swa_q, n1 ? new_s : swa_s, r1, lane,
                q0, q1, q2, q3, a0, a1, a2, a3, max_score, sum_exp
            );
        }
        if (j < valid_t) {
            uint p0 = win_lo + j;
            bool is_n = (p0 >= p.start_pos);
            ulong r0 = ulong(is_n ? (p0 - p.start_pos) : (p0 % p.win));
            laminar_m4_attn::attn_nvfp4_step_hd512(
                is_n ? new_q : swa_q, is_n ? new_s : swa_s, r0, lane,
                q0, q1, q2, q3, a0, a1, a2, a3, max_score, sum_exp
            );
        }
    }

    uint comp_limit = min(p.n_comp_slots, p.comp_len);
    if (comp_limit > 0u) {
        ulong tk_base = ulong(t) * ulong(p.n_comp_slots);
        uint k = sg;
        bool stopped = false;
        for (; k + n_sg < comp_limit; k += stride2) {
            int i0 = active_topk[tk_base + ulong(k)];
            if (i0 < 0) { stopped = true; break; }
            int i1 = active_topk[tk_base + ulong(k + n_sg)];
            if (i1 >= 0 && uint(i0) < p.comp_len && uint(i1) < p.comp_len) {
                laminar_m4_attn::attn_nvfp4_step2_hd512(
                    comp_q, comp_s, ulong(uint(i0)), comp_q, comp_s, ulong(uint(i1)), lane,
                    q0, q1, q2, q3, a0, a1, a2, a3, max_score, sum_exp
                );
            } else {
                if (uint(i0) < p.comp_len) {
                    laminar_m4_attn::attn_nvfp4_step_hd512(
                        comp_q, comp_s, ulong(uint(i0)), lane,
                        q0, q1, q2, q3, a0, a1, a2, a3, max_score, sum_exp
                    );
                }
                if (i1 < 0) { stopped = true; break; }
                if (uint(i1) < p.comp_len) {
                    laminar_m4_attn::attn_nvfp4_step_hd512(
                        comp_q, comp_s, ulong(uint(i1)), lane,
                        q0, q1, q2, q3, a0, a1, a2, a3, max_score, sum_exp
                    );
                }
            }
        }
        if (!stopped && k < comp_limit) {
            int idx = active_topk[tk_base + ulong(k)];
            if (idx >= 0 && uint(idx) < p.comp_len) {
                laminar_m4_attn::attn_nvfp4_step_hd512(
                    comp_q, comp_s, ulong(uint(idx)), lane, q0, q1, q2, q3,
                    a0, a1, a2, a3, max_score, sum_exp
                );
            }
        }
    }

    if (lane == 0u) {
        s_m[sg] = max_score;
        s_l[sg] = sum_exp;
    }
    uint o_base = lane * 4u;
    s_o[sg][o_base + 0u] = a0;
    s_o[sg][o_base + 1u] = a1;
    s_o[sg][o_base + 2u] = a2;
    s_o[sg][o_base + 3u] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float sink_log2 = attn_sink[ulong(h)] * LOG2E;
        float m_final = sink_log2;
        for (uint s = 0u; s < n_sg; ++s) {
            m_final = max(m_final, s_m[s]);
        }
        float l_tot = 0.0f;
        float4 r0 = float4(0.0f), r1 = float4(0.0f), r2 = float4(0.0f), r3 = float4(0.0f);
        for (uint s = 0u; s < n_sg; ++s) {
            float ls = s_l[s];
            if (ls > 0.0f) {
                float ws = exp2(s_m[s] - m_final);
                l_tot = fma(ls, ws, l_tot);
                r0 = fma(s_o[s][o_base + 0u], float4(ws), r0);
                r1 = fma(s_o[s][o_base + 1u], float4(ws), r1);
                r2 = fma(s_o[s][o_base + 2u], float4(ws), r2);
                r3 = fma(s_o[s][o_base + 3u], float4(ws), r3);
            }
        }
        float denom = l_tot + exp2(sink_log2 - m_final);
        float inv_denom = (l_tot > 0.0f) ? (1.0f / denom) : 0.0f;
        r0 *= inv_denom;
        r1 *= inv_denom;
        r2 *= inv_denom;
        r3 *= inv_denom;
        if (p.inv_rope_dim > 0u) {
            uint rope_start = 512u - p.inv_rope_dim;
            uint d0 = lane * 16u;
            if (d0 + 16u > rope_start) {
                uint half_rope = p.inv_rope_dim >> 1u;
                ulong cs_off = ulong(pos_ids[t]) * ulong(half_rope);
                device const float* cr = cos_tbl + cs_off;
                device const float* sr = sin_tbl + cs_off;
                r0 = laminar_m4_attn::inv_rope_f4(r0, d0 + 0u,  rope_start, cr, sr);
                r1 = laminar_m4_attn::inv_rope_f4(r1, d0 + 4u,  rope_start, cr, sr);
                r2 = laminar_m4_attn::inv_rope_f4(r2, d0 + 8u,  rope_start, cr, sr);
                r3 = laminar_m4_attn::inv_rope_f4(r3, d0 + 12u, rope_start, cr, sr);
            }
        }
        *(device bfloat4*)(out + q_off + 0ul)  = bfloat4(r0);
        *(device bfloat4*)(out + q_off + 4ul)  = bfloat4(r1);
        *(device bfloat4*)(out + q_off + 8ul)  = bfloat4(r2);
        *(device bfloat4*)(out + q_off + 12ul) = bfloat4(r3);
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
kernel void laminar_sparse_kv_attn_32q_m4_nvfp4_hd512(
    device const bfloat* q [[buffer(0)]],
    device const uchar* swa_q [[buffer(1)]],
    device const uchar* swa_s [[buffer(2)]],
    device const uchar* new_q [[buffer(3)]],
    device const uchar* new_s [[buffer(4)]],
    device const uchar* comp_q [[buffer(5)]],
    device const uchar* comp_s [[buffer(6)]],
    device const int* active_topk [[buffer(7)]],
    device const float* attn_sink [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    device const float* cos_tbl [[buffer(10)]],
    device const float* sin_tbl [[buffer(11)]],
    device const uint* pos_ids [[buffer(12)]],
    constant LaminarSparseKvAttnNvfp4M4Params& p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_kv_f32[4096];
    threadgroup float s_s[32 * 16];
    threadgroup half s_p[32 * 16];
    threadgroup float s_m[32];
    threadgroup float s_l[32];
    threadgroup float s_alpha[32];
    threadgroup int s_row[16];
    threadgroup uint s_any_valid;
    laminar_m4_attn::sparse_kv_attn_m4_nvfp4_hd512_run<32u>(
        q, swa_q, swa_s, new_q, new_s, comp_q, comp_s, active_topk, attn_sink, out,
        cos_tbl, sin_tbl, pos_ids, p,
        s_kv_f32, s_s, s_p, s_m, s_l, s_alpha, s_row, s_any_valid, tgid, tid
    );
}

kernel void laminar_sparse_kv_attn_64q_m4_nvfp4_hd512(
    device const bfloat* q [[buffer(0)]],
    device const uchar* swa_q [[buffer(1)]],
    device const uchar* swa_s [[buffer(2)]],
    device const uchar* new_q [[buffer(3)]],
    device const uchar* new_s [[buffer(4)]],
    device const uchar* comp_q [[buffer(5)]],
    device const uchar* comp_s [[buffer(6)]],
    device const int* active_topk [[buffer(7)]],
    device const float* attn_sink [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    device const float* cos_tbl [[buffer(10)]],
    device const float* sin_tbl [[buffer(11)]],
    device const uint* pos_ids [[buffer(12)]],
    constant LaminarSparseKvAttnNvfp4M4Params& p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_kv_f32[4096];
    threadgroup float s_s[64 * 16];
    threadgroup half s_p[64 * 16];
    threadgroup float s_m[64];
    threadgroup float s_l[64];
    threadgroup float s_alpha[64];
    threadgroup int s_row[16];
    threadgroup uint s_any_valid;
    laminar_m4_attn::sparse_kv_attn_m4_nvfp4_hd512_run<64u>(
        q, swa_q, swa_s, new_q, new_s, comp_q, comp_s, active_topk, attn_sink, out,
        cos_tbl, sin_tbl, pos_ids, p,
        s_kv_f32, s_s, s_p, s_m, s_l, s_alpha, s_row, s_any_valid, tgid, tid
    );
}

#endif
";

/// Emits the Apple10 Metal 4 shared-KV NVFP4 MQA FlashAttention (`hd=512`, `32Q` and `64Q`)
/// kernels into `out`.
pub(super) fn emit_metal4_sparse_kv_attn_nvfp4_kernels(out: &mut String) {
    out.push_str(METAL4_SPARSE_KV_ATTN_NVFP4_MSL);
}
