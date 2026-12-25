//! Optimized Apple10 / Metal 3.1+ & Metal 4 symmetric packed INT4-G128 MoE kernels:
//! - Branchless `M=1` 16-lane Gate+Up+SwiGLU (`u4` 16B-aligned & `u2` 8B-aligned)
//! - Single-stage fused split-expert `M=1` Down-Proj + Weighted Combine (`s16_2r` / `s8_2r`,
//!   eliminating the intermediate `tmp` buffer and second kernel launch barrier)
//! - Zero-spill scalar 3-branch (`cnt == 1`, `cnt == 2`, scalar-4 loop) unpack-once 16-lane
//!   CSR Gate+Up+SwiGLU and 2-row CSR Down-Proj (`u4` 16B-aligned & `u2` 8B-aligned)

const INT4_MOE_FAST_MSL: &str = r"
// --- Laminar Fast INT4-G128 MoE Kernels (Zero-Spill Scalar CSR + Fused Split-Expert M=1 DN) ---
namespace laminar_m4_moe_fast {

struct MoeInt4GuParams {
    uint num_tokens;
    uint topk;
    uint hidden_dim;
    uint inter_dim;
    uint num_experts;
    float swiglu_limit;
};

struct MoeInt4DnParams {
    uint num_tokens;
    uint topk;
    uint hidden_dim;
    uint inter_dim;
    uint num_experts;
};

// Symmetric signed INT4 [-8..+7] stored as unsigned (v + 8) in [0..15] via IEEE FP16 magic-bias
// unpack (exact integer reconstruction in [-8, +7], safe under MTLMathModeFast).
static inline float q4_sym_dot(uint w, float4 xa, float4 xb) {
    ushort4 ua = ushort4((w & 0xfu) | 0x6400u, ((w >> 4u) & 0xfu) | 0x6400u,
                         ((w >> 8u) & 0xfu) | 0x6400u, ((w >> 12u) & 0xfu) | 0x6400u);
    ushort4 ub = ushort4(((w >> 16u) & 0xfu) | 0x6400u, ((w >> 20u) & 0xfu) | 0x6400u,
                         ((w >> 24u) & 0xfu) | 0x6400u, (w >> 28u) | 0x6400u);
    float4 qa = float4(as_type<half4>(ua) - half4(1032.0h));
    float4 qb = float4(as_type<half4>(ub) - half4(1032.0h));
    return dot(xa, qa) + dot(xb, qb);
}

static inline void q4_sym_unpack(uint w, thread float4& qa, thread float4& qb) {
    ushort4 ua = ushort4((w & 0xfu) | 0x6400u, ((w >> 4u) & 0xfu) | 0x6400u,
                         ((w >> 8u) & 0xfu) | 0x6400u, ((w >> 12u) & 0xfu) | 0x6400u);
    ushort4 ub = ushort4(((w >> 16u) & 0xfu) | 0x6400u, ((w >> 20u) & 0xfu) | 0x6400u,
                         ((w >> 24u) & 0xfu) | 0x6400u, (w >> 28u) | 0x6400u);
    qa = float4(as_type<half4>(ua) - half4(1032.0h));
    qb = float4(as_type<half4>(ub) - half4(1032.0h));
}

static inline float swiglu_act(float g, float u, float lim) {
    if (lim > 0.0f) {
        g = min(g, lim);
        u = clamp(u, -lim, lim);
    }
    return (g / (1.0f + exp(-g))) * u;
}

template <bool ALIGN16>
static inline uint4 load_w4(device const uint* base, uint wi) {
    if (ALIGN16) {
        return ((device const uint4*)base)[wi];
    } else {
        device const uint2* p2 = (device const uint2*)base;
        uint2 a = p2[wi * 2u];
        uint2 b = p2[wi * 2u + 1u];
        return uint4(a.x, a.y, b.x, b.y);
    }
}

static inline float sub16_sum(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

template <bool ALIGN16>
static inline void gu_m1_16l_impl(
    device const bfloat* x,
    device const uint* gu_p,
    device const bfloat* gu_s,
    device const uint* topk_ids,
    device bfloat* y,
    MoeInt4GuParams p,
    uint3 tgid,
    uint tid
) {
    uint slot = tgid.y;
    uint tok = tgid.z;
    uint sub = tid >> 4u;
    uint sl = tid & 15u;
    uint c = tgid.x * 8u + sub;
    if (tok >= p.num_tokens || slot >= p.topk || c >= p.inter_dim) return;
    uint eid = topk_ids[ulong(tok) * ulong(p.topk) + ulong(slot)];
    ulong ob = (ulong(tok) * ulong(p.topk) + ulong(slot)) * ulong(p.inter_dim);
    if (eid >= p.num_experts) {
        if (sl == 0u) y[ob + ulong(c)] = bfloat(0.0f);
        return;
    }
    uint kw4 = p.hidden_dim >> 5u;
    uint kg = (p.hidden_dim + 127u) >> 7u;
    ulong kw = ulong(p.hidden_dim >> 3u);
    ulong gr = ulong(eid) * ulong(p.inter_dim) * 2ul + ulong(c);
    ulong ur = gr + ulong(p.inter_dim);
    device const uint* gw = gu_p + gr * kw;
    device const uint* uw = gu_p + ur * kw;
    device const bfloat* gs = gu_s + gr * ulong(kg);
    device const bfloat* us = gu_s + ur * ulong(kg);
    device const bfloat4* x4 = (device const bfloat4*)(x + ulong(tok) * ulong(p.hidden_dim));
    float ga = 0.0f, ua = 0.0f;
    for (uint wi = sl; wi < kw4; wi += 16u) {
        uint grp = wi >> 2u;
        float4 f0 = float4(x4[wi * 8u + 0u]), f1 = float4(x4[wi * 8u + 1u]);
        float4 f2 = float4(x4[wi * 8u + 2u]), f3 = float4(x4[wi * 8u + 3u]);
        float4 f4 = float4(x4[wi * 8u + 4u]), f5 = float4(x4[wi * 8u + 5u]);
        float4 f6 = float4(x4[wi * 8u + 6u]), f7 = float4(x4[wi * 8u + 7u]);
        uint4 g4 = load_w4<ALIGN16>(gw, wi);
        uint4 u4 = load_w4<ALIGN16>(uw, wi);
        float gd = (q4_sym_dot(g4.x, f0, f1) + q4_sym_dot(g4.y, f2, f3))
                 + (q4_sym_dot(g4.z, f4, f5) + q4_sym_dot(g4.w, f6, f7));
        float ud = (q4_sym_dot(u4.x, f0, f1) + q4_sym_dot(u4.y, f2, f3))
                 + (q4_sym_dot(u4.z, f4, f5) + q4_sym_dot(u4.w, f6, f7));
        ga = fma(gd, float(gs[grp]), ga);
        ua = fma(ud, float(us[grp]), ua);
    }
    ga = sub16_sum(ga);
    ua = sub16_sum(ua);
    if (sl == 0u) {
        y[ob + ulong(c)] = bfloat(swiglu_act(ga, ua, p.swiglu_limit));
    }
}

template <uint NSUBS, bool ALIGN16>
static inline void dn_combine_split_2r_impl(
    device const bfloat* h,
    device const uint* dn_p,
    device const bfloat* dn_s,
    device const uint* topk_ids,
    device const float* topk_w,
    device bfloat* y,
    threadgroup float* sp0,
    threadgroup float* sp1,
    MoeInt4DnParams p,
    uint2 tgid,
    uint tid
) {
    uint c0 = tgid.x * 2u;
    uint tok = tgid.y;
    if (tok >= p.num_tokens || c0 >= p.hidden_dim) return;
    bool ok1 = (c0 + 1u) < p.hidden_dim;
    uint c1 = ok1 ? (c0 + 1u) : c0;
    uint sub = tid >> 4u;
    uint sl = tid & 15u;
    uint kw4 = p.inter_dim >> 5u;
    uint kg = (p.inter_dim + 127u) >> 7u;
    ulong kw = ulong(p.inter_dim >> 3u);
    ulong tb = ulong(tok) * ulong(p.topk);
    float tot0 = 0.0f, tot1 = 0.0f;
    for (uint s = sub; s < p.topk; s += NSUBS) {
        uint eid = topk_ids[tb + ulong(s)];
        if (eid >= p.num_experts) continue;
        float wt = topk_w[tb + ulong(s)];
        ulong dr0 = ulong(eid) * ulong(p.hidden_dim) + ulong(c0);
        ulong dr1 = ulong(eid) * ulong(p.hidden_dim) + ulong(c1);
        device const uint* dw0 = dn_p + dr0 * kw;
        device const uint* dw1 = dn_p + dr1 * kw;
        device const bfloat* ds0 = dn_s + dr0 * ulong(kg);
        device const bfloat* ds1 = dn_s + dr1 * ulong(kg);
        device const bfloat4* h4 = (device const bfloat4*)(h + (tb + ulong(s)) * ulong(p.inter_dim));
        float a0 = 0.0f, a1 = 0.0f;
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            float4 f0 = float4(h4[wi * 8u + 0u]), f1 = float4(h4[wi * 8u + 1u]);
            float4 f2 = float4(h4[wi * 8u + 2u]), f3 = float4(h4[wi * 8u + 3u]);
            float4 f4 = float4(h4[wi * 8u + 4u]), f5 = float4(h4[wi * 8u + 5u]);
            float4 f6 = float4(h4[wi * 8u + 6u]), f7 = float4(h4[wi * 8u + 7u]);
            uint4 d0 = load_w4<ALIGN16>(dw0, wi);
            uint4 d1 = load_w4<ALIGN16>(dw1, wi);
            float da = (q4_sym_dot(d0.x, f0, f1) + q4_sym_dot(d0.y, f2, f3))
                     + (q4_sym_dot(d0.z, f4, f5) + q4_sym_dot(d0.w, f6, f7));
            float db = (q4_sym_dot(d1.x, f0, f1) + q4_sym_dot(d1.y, f2, f3))
                     + (q4_sym_dot(d1.z, f4, f5) + q4_sym_dot(d1.w, f6, f7));
            a0 = fma(da, float(ds0[grp]), a0);
            a1 = fma(db, float(ds1[grp]), a1);
        }
        tot0 = fma(wt, a0, tot0);
        tot1 = fma(wt, a1, tot1);
    }
    tot0 = sub16_sum(tot0);
    tot1 = sub16_sum(tot1);
    if (sl == 0u) {
        sp0[sub] = tot0;
        sp1[sub] = tot1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float s0 = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < NSUBS; ++i) s0 += sp0[i];
        y[ulong(tok) * ulong(p.hidden_dim) + ulong(c0)] = bfloat(s0);
    } else if (tid == 1u && ok1) {
        float s1 = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < NSUBS; ++i) s1 += sp1[i];
        y[ulong(tok) * ulong(p.hidden_dim) + ulong(c1)] = bfloat(s1);
    }
}

template <bool ALIGN16>
static inline void gu_csr_zspill_16l_impl(
    device const bfloat* x,
    device const uint* gu_p,
    device const bfloat* gu_s,
    device const uint* uniq,
    device const uint* offs,
    device const uint* srt,
    device const uint* num_u,
    device bfloat* y,
    MoeInt4GuParams p,
    uint2 tgid,
    uint tid
) {
    uint u = tgid.y;
    if (u >= num_u[0]) return;
    uint lo = offs[u], hi = offs[u + 1u];
    uint sub = tid >> 4u;
    uint sl = tid & 15u;
    uint c = tgid.x * 8u + sub;
    if (lo >= hi || c >= p.inter_dim) return;
    uint eid = uniq[u];
    if (eid >= p.num_experts) return;
    uint kw4 = p.hidden_dim >> 5u;
    uint kg = (p.hidden_dim + 127u) >> 7u;
    ulong kw = ulong(p.hidden_dim >> 3u);
    ulong gr = ulong(eid) * ulong(p.inter_dim) * 2ul + ulong(c);
    ulong ur = gr + ulong(p.inter_dim);
    device const uint* gw = gu_p + gr * kw;
    device const uint* uw = gu_p + ur * kw;
    device const bfloat* gs = gu_s + gr * ulong(kg);
    device const bfloat* us = gu_s + ur * ulong(kg);
    uint cnt = hi - lo;
    if (cnt == 1u) {
        uint s = srt[lo];
        device const bfloat4* x4 = (device const bfloat4*)(x + ulong(s / p.topk) * ulong(p.hidden_dim));
        float ga = 0.0f, ua = 0.0f;
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            uint4 g4 = load_w4<ALIGN16>(gw, wi);
            uint4 u4 = load_w4<ALIGN16>(uw, wi);
            float4 f0 = float4(x4[wi * 8u + 0u]), f1 = float4(x4[wi * 8u + 1u]);
            float4 f2 = float4(x4[wi * 8u + 2u]), f3 = float4(x4[wi * 8u + 3u]);
            float4 f4 = float4(x4[wi * 8u + 4u]), f5 = float4(x4[wi * 8u + 5u]);
            float4 f6 = float4(x4[wi * 8u + 6u]), f7 = float4(x4[wi * 8u + 7u]);
            float gd = (q4_sym_dot(g4.x, f0, f1) + q4_sym_dot(g4.y, f2, f3))
                     + (q4_sym_dot(g4.z, f4, f5) + q4_sym_dot(g4.w, f6, f7));
            float ud = (q4_sym_dot(u4.x, f0, f1) + q4_sym_dot(u4.y, f2, f3))
                     + (q4_sym_dot(u4.z, f4, f5) + q4_sym_dot(u4.w, f6, f7));
            ga = fma(gd, float(gs[grp]), ga);
            ua = fma(ud, float(us[grp]), ua);
        }
        ga = sub16_sum(ga);
        ua = sub16_sum(ua);
        if (sl == 0u) {
            y[ulong(s) * ulong(p.inter_dim) + ulong(c)] = bfloat(swiglu_act(ga, ua, p.swiglu_limit));
        }
        return;
    }
    if (cnt == 2u) {
        uint s0 = srt[lo], s1 = srt[lo + 1u];
        device const bfloat4* x0 = (device const bfloat4*)(x + ulong(s0 / p.topk) * ulong(p.hidden_dim));
        device const bfloat4* x1 = (device const bfloat4*)(x + ulong(s1 / p.topk) * ulong(p.hidden_dim));
        float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            uint4 g4 = load_w4<ALIGN16>(gw, wi);
            uint4 u4 = load_w4<ALIGN16>(uw, wi);
            float gsc = float(gs[grp]), usc = float(us[grp]);
            float gd0 = 0.0f, ud0 = 0.0f, gd1 = 0.0f, ud1 = 0.0f;
            uint gwa[4] = {g4.x, g4.y, g4.z, g4.w};
            uint uwa[4] = {u4.x, u4.y, u4.z, u4.w};
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                float4 gqa, gqb, uqa, uqb;
                q4_sym_unpack(gwa[j], gqa, gqb);
                q4_sym_unpack(uwa[j], uqa, uqb);
                float4 a0 = float4(x0[wi * 8u + j * 2u]), b0 = float4(x0[wi * 8u + j * 2u + 1u]);
                float4 a1 = float4(x1[wi * 8u + j * 2u]), b1 = float4(x1[wi * 8u + j * 2u + 1u]);
                gd0 += dot(a0, gqa) + dot(b0, gqb);
                ud0 += dot(a0, uqa) + dot(b0, uqb);
                gd1 += dot(a1, gqa) + dot(b1, gqb);
                ud1 += dot(a1, uqa) + dot(b1, uqb);
            }
            ga0 = fma(gd0, gsc, ga0); ua0 = fma(ud0, usc, ua0);
            ga1 = fma(gd1, gsc, ga1); ua1 = fma(ud1, usc, ua1);
        }
        ga0 = sub16_sum(ga0); ua0 = sub16_sum(ua0);
        ga1 = sub16_sum(ga1); ua1 = sub16_sum(ua1);
        if (sl == 0u) {
            y[ulong(s0) * ulong(p.inter_dim) + ulong(c)] = bfloat(swiglu_act(ga0, ua0, p.swiglu_limit));
            y[ulong(s1) * ulong(p.inter_dim) + ulong(c)] = bfloat(swiglu_act(ga1, ua1, p.swiglu_limit));
        }
        return;
    }
    for (uint ti = lo; ti < hi; ti += 4u) {
        uint rem = hi - ti;
        uint s0 = srt[ti];
        uint s1 = (rem > 1u) ? srt[ti + 1u] : s0;
        uint s2 = (rem > 2u) ? srt[ti + 2u] : s0;
        uint s3 = (rem > 3u) ? srt[ti + 3u] : s0;
        device const bfloat4* x0 = (device const bfloat4*)(x + ulong(s0 / p.topk) * ulong(p.hidden_dim));
        device const bfloat4* x1 = (device const bfloat4*)(x + ulong(s1 / p.topk) * ulong(p.hidden_dim));
        device const bfloat4* x2 = (device const bfloat4*)(x + ulong(s2 / p.topk) * ulong(p.hidden_dim));
        device const bfloat4* x3 = (device const bfloat4*)(x + ulong(s3 / p.topk) * ulong(p.hidden_dim));
        float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
        float ga2 = 0.0f, ua2 = 0.0f, ga3 = 0.0f, ua3 = 0.0f;
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            uint4 g4 = load_w4<ALIGN16>(gw, wi);
            uint4 u4 = load_w4<ALIGN16>(uw, wi);
            float gsc = float(gs[grp]), usc = float(us[grp]);
            float gd0 = 0.0f, ud0 = 0.0f, gd1 = 0.0f, ud1 = 0.0f;
            float gd2 = 0.0f, ud2 = 0.0f, gd3 = 0.0f, ud3 = 0.0f;
            uint gwa[4] = {g4.x, g4.y, g4.z, g4.w};
            uint uwa[4] = {u4.x, u4.y, u4.z, u4.w};
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                float4 gqa, gqb, uqa, uqb;
                q4_sym_unpack(gwa[j], gqa, gqb);
                q4_sym_unpack(uwa[j], uqa, uqb);
                {
                    float4 a = float4(x0[wi * 8u + j * 2u]), b = float4(x0[wi * 8u + j * 2u + 1u]);
                    gd0 += dot(a, gqa) + dot(b, gqb); ud0 += dot(a, uqa) + dot(b, uqb);
                }
                {
                    float4 a = float4(x1[wi * 8u + j * 2u]), b = float4(x1[wi * 8u + j * 2u + 1u]);
                    gd1 += dot(a, gqa) + dot(b, gqb); ud1 += dot(a, uqa) + dot(b, uqb);
                }
                {
                    float4 a = float4(x2[wi * 8u + j * 2u]), b = float4(x2[wi * 8u + j * 2u + 1u]);
                    gd2 += dot(a, gqa) + dot(b, gqb); ud2 += dot(a, uqa) + dot(b, uqb);
                }
                {
                    float4 a = float4(x3[wi * 8u + j * 2u]), b = float4(x3[wi * 8u + j * 2u + 1u]);
                    gd3 += dot(a, gqa) + dot(b, gqb); ud3 += dot(a, uqa) + dot(b, uqb);
                }
            }
            ga0 = fma(gd0, gsc, ga0); ua0 = fma(ud0, usc, ua0);
            ga1 = fma(gd1, gsc, ga1); ua1 = fma(ud1, usc, ua1);
            ga2 = fma(gd2, gsc, ga2); ua2 = fma(ud2, usc, ua2);
            ga3 = fma(gd3, gsc, ga3); ua3 = fma(ud3, usc, ua3);
        }
        ga0 = sub16_sum(ga0); ua0 = sub16_sum(ua0);
        ga1 = sub16_sum(ga1); ua1 = sub16_sum(ua1);
        ga2 = sub16_sum(ga2); ua2 = sub16_sum(ua2);
        ga3 = sub16_sum(ga3); ua3 = sub16_sum(ua3);
        if (sl == 0u) {
            y[ulong(s0) * ulong(p.inter_dim) + ulong(c)] = bfloat(swiglu_act(ga0, ua0, p.swiglu_limit));
            if (rem > 1u) y[ulong(s1) * ulong(p.inter_dim) + ulong(c)] = bfloat(swiglu_act(ga1, ua1, p.swiglu_limit));
            if (rem > 2u) y[ulong(s2) * ulong(p.inter_dim) + ulong(c)] = bfloat(swiglu_act(ga2, ua2, p.swiglu_limit));
            if (rem > 3u) y[ulong(s3) * ulong(p.inter_dim) + ulong(c)] = bfloat(swiglu_act(ga3, ua3, p.swiglu_limit));
        }
    }
}

template <bool ALIGN16>
static inline void dn_csr_zspill_16l_2r_impl(
    device const bfloat* h,
    device const uint* dn_p,
    device const bfloat* dn_s,
    device const uint* uniq,
    device const uint* offs,
    device const uint* srt,
    device const uint* num_u,
    device bfloat* y,
    MoeInt4DnParams p,
    uint2 tgid,
    uint tid
) {
    uint u = tgid.y;
    if (u >= num_u[0]) return;
    uint lo = offs[u], hi = offs[u + 1u];
    uint sub = tid >> 4u;
    uint sl = tid & 15u;
    uint c0 = tgid.x * 16u + sub * 2u;
    if (lo >= hi || c0 >= p.hidden_dim) return;
    uint eid = uniq[u];
    if (eid >= p.num_experts) return;
    bool ok1 = (c0 + 1u) < p.hidden_dim;
    uint c1 = ok1 ? (c0 + 1u) : c0;
    uint kw4 = p.inter_dim >> 5u;
    uint kg = (p.inter_dim + 127u) >> 7u;
    ulong kw = ulong(p.inter_dim >> 3u);
    ulong dr0 = ulong(eid) * ulong(p.hidden_dim) + ulong(c0);
    ulong dr1 = ulong(eid) * ulong(p.hidden_dim) + ulong(c1);
    device const uint* dw0 = dn_p + dr0 * kw;
    device const uint* dw1 = dn_p + dr1 * kw;
    device const bfloat* ds0 = dn_s + dr0 * ulong(kg);
    device const bfloat* ds1 = dn_s + dr1 * ulong(kg);
    uint cnt = hi - lo;
    if (cnt == 1u) {
        uint s = srt[lo];
        device const bfloat4* h4 = (device const bfloat4*)(h + ulong(s) * ulong(p.inter_dim));
        float a0 = 0.0f, a1 = 0.0f;
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            uint4 d0 = load_w4<ALIGN16>(dw0, wi);
            uint4 d1 = load_w4<ALIGN16>(dw1, wi);
            float4 f0 = float4(h4[wi * 8u + 0u]), f1 = float4(h4[wi * 8u + 1u]);
            float4 f2 = float4(h4[wi * 8u + 2u]), f3 = float4(h4[wi * 8u + 3u]);
            float4 f4 = float4(h4[wi * 8u + 4u]), f5 = float4(h4[wi * 8u + 5u]);
            float4 f6 = float4(h4[wi * 8u + 6u]), f7 = float4(h4[wi * 8u + 7u]);
            float da = (q4_sym_dot(d0.x, f0, f1) + q4_sym_dot(d0.y, f2, f3))
                     + (q4_sym_dot(d0.z, f4, f5) + q4_sym_dot(d0.w, f6, f7));
            float db = (q4_sym_dot(d1.x, f0, f1) + q4_sym_dot(d1.y, f2, f3))
                     + (q4_sym_dot(d1.z, f4, f5) + q4_sym_dot(d1.w, f6, f7));
            a0 = fma(da, float(ds0[grp]), a0);
            a1 = fma(db, float(ds1[grp]), a1);
        }
        a0 = sub16_sum(a0);
        a1 = sub16_sum(a1);
        if (sl == 0u) {
            ulong ob = ulong(s) * ulong(p.hidden_dim);
            y[ob + ulong(c0)] = bfloat(a0);
            if (ok1) y[ob + ulong(c1)] = bfloat(a1);
        }
        return;
    }
    if (cnt == 2u) {
        uint s0 = srt[lo], s1 = srt[lo + 1u];
        device const bfloat4* h0 = (device const bfloat4*)(h + ulong(s0) * ulong(p.inter_dim));
        device const bfloat4* h1 = (device const bfloat4*)(h + ulong(s1) * ulong(p.inter_dim));
        float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            uint4 d0 = load_w4<ALIGN16>(dw0, wi);
            uint4 d1 = load_w4<ALIGN16>(dw1, wi);
            float sc0 = float(ds0[grp]), sc1 = float(ds1[grp]);
            float v00 = 0.0f, v01 = 0.0f, v10 = 0.0f, v11 = 0.0f;
            uint d0a[4] = {d0.x, d0.y, d0.z, d0.w};
            uint d1a[4] = {d1.x, d1.y, d1.z, d1.w};
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                float4 q0a, q0b, q1a, q1b;
                q4_sym_unpack(d0a[j], q0a, q0b);
                q4_sym_unpack(d1a[j], q1a, q1b);
                float4 f0a = float4(h0[wi * 8u + j * 2u]), f0b = float4(h0[wi * 8u + j * 2u + 1u]);
                float4 f1a = float4(h1[wi * 8u + j * 2u]), f1b = float4(h1[wi * 8u + j * 2u + 1u]);
                v00 += dot(f0a, q0a) + dot(f0b, q0b); v10 += dot(f0a, q1a) + dot(f0b, q1b);
                v01 += dot(f1a, q0a) + dot(f1b, q0b); v11 += dot(f1a, q1a) + dot(f1b, q1b);
            }
            a00 = fma(v00, sc0, a00); a10 = fma(v10, sc1, a10);
            a01 = fma(v01, sc0, a01); a11 = fma(v11, sc1, a11);
        }
        a00 = sub16_sum(a00); a10 = sub16_sum(a10);
        a01 = sub16_sum(a01); a11 = sub16_sum(a11);
        if (sl == 0u) {
            ulong ob0 = ulong(s0) * ulong(p.hidden_dim);
            ulong ob1 = ulong(s1) * ulong(p.hidden_dim);
            y[ob0 + ulong(c0)] = bfloat(a00); if (ok1) y[ob0 + ulong(c1)] = bfloat(a10);
            y[ob1 + ulong(c0)] = bfloat(a01); if (ok1) y[ob1 + ulong(c1)] = bfloat(a11);
        }
        return;
    }
    for (uint ti = lo; ti < hi; ti += 4u) {
        uint rem = hi - ti;
        uint s0 = srt[ti];
        uint s1 = (rem > 1u) ? srt[ti + 1u] : s0;
        uint s2 = (rem > 2u) ? srt[ti + 2u] : s0;
        uint s3 = (rem > 3u) ? srt[ti + 3u] : s0;
        device const bfloat4* h0 = (device const bfloat4*)(h + ulong(s0) * ulong(p.inter_dim));
        device const bfloat4* h1 = (device const bfloat4*)(h + ulong(s1) * ulong(p.inter_dim));
        device const bfloat4* h2 = (device const bfloat4*)(h + ulong(s2) * ulong(p.inter_dim));
        device const bfloat4* h3 = (device const bfloat4*)(h + ulong(s3) * ulong(p.inter_dim));
        float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
        float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            uint4 d0 = load_w4<ALIGN16>(dw0, wi);
            uint4 d1 = load_w4<ALIGN16>(dw1, wi);
            float sc0 = float(ds0[grp]), sc1 = float(ds1[grp]);
            float v00 = 0.0f, v01 = 0.0f, v02 = 0.0f, v03 = 0.0f;
            float v10 = 0.0f, v11 = 0.0f, v12 = 0.0f, v13 = 0.0f;
            uint d0a[4] = {d0.x, d0.y, d0.z, d0.w};
            uint d1a[4] = {d1.x, d1.y, d1.z, d1.w};
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                float4 q0a, q0b, q1a, q1b;
                q4_sym_unpack(d0a[j], q0a, q0b);
                q4_sym_unpack(d1a[j], q1a, q1b);
                {
                    float4 fa = float4(h0[wi * 8u + j * 2u]), fb = float4(h0[wi * 8u + j * 2u + 1u]);
                    v00 += dot(fa, q0a) + dot(fb, q0b); v10 += dot(fa, q1a) + dot(fb, q1b);
                }
                {
                    float4 fa = float4(h1[wi * 8u + j * 2u]), fb = float4(h1[wi * 8u + j * 2u + 1u]);
                    v01 += dot(fa, q0a) + dot(fb, q0b); v11 += dot(fa, q1a) + dot(fb, q1b);
                }
                {
                    float4 fa = float4(h2[wi * 8u + j * 2u]), fb = float4(h2[wi * 8u + j * 2u + 1u]);
                    v02 += dot(fa, q0a) + dot(fb, q0b); v12 += dot(fa, q1a) + dot(fb, q1b);
                }
                {
                    float4 fa = float4(h3[wi * 8u + j * 2u]), fb = float4(h3[wi * 8u + j * 2u + 1u]);
                    v03 += dot(fa, q0a) + dot(fb, q0b); v13 += dot(fa, q1a) + dot(fb, q1b);
                }
            }
            a00 = fma(v00, sc0, a00); a10 = fma(v10, sc1, a10);
            a01 = fma(v01, sc0, a01); a11 = fma(v11, sc1, a11);
            a02 = fma(v02, sc0, a02); a12 = fma(v12, sc1, a12);
            a03 = fma(v03, sc0, a03); a13 = fma(v13, sc1, a13);
        }
        a00 = sub16_sum(a00); a10 = sub16_sum(a10);
        a01 = sub16_sum(a01); a11 = sub16_sum(a11);
        a02 = sub16_sum(a02); a12 = sub16_sum(a12);
        a03 = sub16_sum(a03); a13 = sub16_sum(a13);
        if (sl == 0u) {
            ulong ob0 = ulong(s0) * ulong(p.hidden_dim);
            y[ob0 + ulong(c0)] = bfloat(a00); if (ok1) y[ob0 + ulong(c1)] = bfloat(a10);
            if (rem > 1u) {
                ulong ob1 = ulong(s1) * ulong(p.hidden_dim);
                y[ob1 + ulong(c0)] = bfloat(a01); if (ok1) y[ob1 + ulong(c1)] = bfloat(a11);
            }
            if (rem > 2u) {
                ulong ob2 = ulong(s2) * ulong(p.hidden_dim);
                y[ob2 + ulong(c0)] = bfloat(a02); if (ok1) y[ob2 + ulong(c1)] = bfloat(a12);
            }
            if (rem > 3u) {
                ulong ob3 = ulong(s3) * ulong(p.hidden_dim);
                y[ob3 + ulong(c0)] = bfloat(a03); if (ok1) y[ob3 + ulong(c1)] = bfloat(a13);
            }
        }
    }
}

} // namespace laminar_m4_moe_fast

// --- Branchless M=1 INT4-G128 Gate+Up+SwiGLU (16-lane u4 / u2, hidden_dim % 32 == 0) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_gu_m1_fast_u4_16l(
    device const bfloat* x [[buffer(0)]],
    device const uint* gu_p [[buffer(1)]],
    device const bfloat* gu_s [[buffer(2)]],
    device const uint* topk_ids [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant laminar_m4_moe_fast::MoeInt4GuParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    laminar_m4_moe_fast::gu_m1_16l_impl<true>(x, gu_p, gu_s, topk_ids, y, p, tgid, tid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_gu_m1_fast_u2_16l(
    device const bfloat* x [[buffer(0)]],
    device const uint* gu_p [[buffer(1)]],
    device const bfloat* gu_s [[buffer(2)]],
    device const uint* topk_ids [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant laminar_m4_moe_fast::MoeInt4GuParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    laminar_m4_moe_fast::gu_m1_16l_impl<false>(x, gu_p, gu_s, topk_ids, y, p, tgid, tid);
}

// --- Single-Stage Fused Split-Expert M=1 INT4-G128 Down-Proj + Weighted Combine ---
// Exact MoeInt4G128DownCombineBf16 ABI: zero tmp buffer, zero second kernel launch barrier.
[[max_total_threads_per_threadgroup(256)]]
kernel void laminar_moe_int4_g128_dn_combine_fast_s16_2r_u4(
    device const bfloat* h [[buffer(0)]],
    device const uint* dn_p [[buffer(1)]],
    device const bfloat* dn_s [[buffer(2)]],
    device const uint* topk_ids [[buffer(3)]],
    device const float* topk_w [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant laminar_m4_moe_fast::MoeInt4DnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sp0[16];
    threadgroup float sp1[16];
    laminar_m4_moe_fast::dn_combine_split_2r_impl<16u, true>(
        h, dn_p, dn_s, topk_ids, topk_w, y, sp0, sp1, p, tgid, tid
    );
}

[[max_total_threads_per_threadgroup(256)]]
kernel void laminar_moe_int4_g128_dn_combine_fast_s16_2r_u2(
    device const bfloat* h [[buffer(0)]],
    device const uint* dn_p [[buffer(1)]],
    device const bfloat* dn_s [[buffer(2)]],
    device const uint* topk_ids [[buffer(3)]],
    device const float* topk_w [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant laminar_m4_moe_fast::MoeInt4DnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sp0[16];
    threadgroup float sp1[16];
    laminar_m4_moe_fast::dn_combine_split_2r_impl<16u, false>(
        h, dn_p, dn_s, topk_ids, topk_w, y, sp0, sp1, p, tgid, tid
    );
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_dn_combine_fast_s8_2r_u4(
    device const bfloat* h [[buffer(0)]],
    device const uint* dn_p [[buffer(1)]],
    device const bfloat* dn_s [[buffer(2)]],
    device const uint* topk_ids [[buffer(3)]],
    device const float* topk_w [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant laminar_m4_moe_fast::MoeInt4DnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sp0[8];
    threadgroup float sp1[8];
    laminar_m4_moe_fast::dn_combine_split_2r_impl<8u, true>(
        h, dn_p, dn_s, topk_ids, topk_w, y, sp0, sp1, p, tgid, tid
    );
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_dn_combine_fast_s8_2r_u2(
    device const bfloat* h [[buffer(0)]],
    device const uint* dn_p [[buffer(1)]],
    device const bfloat* dn_s [[buffer(2)]],
    device const uint* topk_ids [[buffer(3)]],
    device const float* topk_w [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant laminar_m4_moe_fast::MoeInt4DnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sp0[8];
    threadgroup float sp1[8];
    laminar_m4_moe_fast::dn_combine_split_2r_impl<8u, false>(
        h, dn_p, dn_s, topk_ids, topk_w, y, sp0, sp1, p, tgid, tid
    );
}

// --- Zero-Spill Scalar Unpack-Once CSR INT4-G128 Gate+Up+SwiGLU (16-lane u4 & u2) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_gu_csr_zspill_u4_16l(
    device const bfloat* x [[buffer(0)]],
    device const uint* gu_p [[buffer(1)]],
    device const bfloat* gu_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_m4_moe_fast::MoeInt4GuParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    laminar_m4_moe_fast::gu_csr_zspill_16l_impl<true>(
        x, gu_p, gu_s, uniq, offs, srt, num_u, y, p, tgid, tid
    );
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_gu_csr_zspill_u2_16l(
    device const bfloat* x [[buffer(0)]],
    device const uint* gu_p [[buffer(1)]],
    device const bfloat* gu_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_m4_moe_fast::MoeInt4GuParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    laminar_m4_moe_fast::gu_csr_zspill_16l_impl<false>(
        x, gu_p, gu_s, uniq, offs, srt, num_u, y, p, tgid, tid
    );
}

// --- Zero-Spill Scalar Unpack-Once CSR INT4-G128 Down-Proj (16-lane 2-row u4 & u2) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_dn_csr_zspill_u4_16l_2r(
    device const bfloat* h [[buffer(0)]],
    device const uint* dn_p [[buffer(1)]],
    device const bfloat* dn_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_m4_moe_fast::MoeInt4DnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    laminar_m4_moe_fast::dn_csr_zspill_16l_2r_impl<true>(
        h, dn_p, dn_s, uniq, offs, srt, num_u, y, p, tgid, tid
    );
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_dn_csr_zspill_u2_16l_2r(
    device const bfloat* h [[buffer(0)]],
    device const uint* dn_p [[buffer(1)]],
    device const bfloat* dn_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_m4_moe_fast::MoeInt4DnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    laminar_m4_moe_fast::dn_csr_zspill_16l_2r_impl<false>(
        h, dn_p, dn_s, uniq, offs, srt, num_u, y, p, tgid, tid
    );
}
";

/// Emits optimized Apple10 / Metal 3.1+ & Metal 4 INT4-G128 MoE kernels with self-contained
/// `namespace laminar_m4_moe_fast` (ABI-identical to `laminar_dm::MoeInt4*Params`).
pub(super) fn emit_metal4_int4_moe_fast_kernels(out: &mut String) {
    out.push_str(INT4_MOE_FAST_MSL);
}
