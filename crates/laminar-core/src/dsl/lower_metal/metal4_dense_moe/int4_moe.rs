//! Symmetric packed INT4-G128 MoE decode, CSR, and Apple10 Metal 4 CSR MSL entrypoints.

pub(super) const INT4_MOE_ENTRYPOINTS_MSL: &str = r"// --- INT4-G128 MoE M=1 128-bit uint4 + 16-lane sub-SG (hidden_dim % 32 == 0, 505+ GB/s SLC-cold) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_gu_fast_u4_16l(
    device const bfloat* x [[buffer(0)]],
    device const uint* gu_p [[buffer(1)]],
    device const bfloat* gu_s [[buffer(2)]],
    device const uint* topk_ids [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant laminar_dm::MoeInt4GuParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint slot = tgid.y;
    uint tok = tgid.z;
    uint sub = lane >> 4u;
    uint sl = lane & 15u;
    uint c = tgid.x * 8u + sg * 2u + sub;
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
    ulong two_i = ulong(p.inter_dim) * 2ul;
    ulong gr = ulong(eid) * two_i + ulong(c);
    ulong ur = gr + ulong(p.inter_dim);
    device const bfloat* gs = gu_s + gr * ulong(kg);
    device const bfloat* us = gu_s + ur * ulong(kg);
    device const bfloat4* x4 = (device const bfloat4*)(x + ulong(tok) * ulong(p.hidden_dim));
    float ga = 0.0f, ua = 0.0f;
    if ((ulong(gu_p) & 15ul) == 0ul) {
        device const uint4* gw = (device const uint4*)(gu_p + gr * kw);
        device const uint4* uw = (device const uint4*)(gu_p + ur * kw);
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            float4 f0 = float4(x4[wi * 8u + 0u]), f1 = float4(x4[wi * 8u + 1u]);
            float4 f2 = float4(x4[wi * 8u + 2u]), f3 = float4(x4[wi * 8u + 3u]);
            float4 f4 = float4(x4[wi * 8u + 4u]), f5 = float4(x4[wi * 8u + 5u]);
            float4 f6 = float4(x4[wi * 8u + 6u]), f7 = float4(x4[wi * 8u + 7u]);
            uint4 g4 = gw[wi];
            uint4 u4 = uw[wi];
            float gd = (laminar_dm::q4_sym_dot(g4.x, f0, f1) + laminar_dm::q4_sym_dot(g4.y, f2, f3))
                     + (laminar_dm::q4_sym_dot(g4.z, f4, f5) + laminar_dm::q4_sym_dot(g4.w, f6, f7));
            float ud = (laminar_dm::q4_sym_dot(u4.x, f0, f1) + laminar_dm::q4_sym_dot(u4.y, f2, f3))
                     + (laminar_dm::q4_sym_dot(u4.z, f4, f5) + laminar_dm::q4_sym_dot(u4.w, f6, f7));
            ga = fma(gd, float(gs[grp]), ga);
            ua = fma(ud, float(us[grp]), ua);
        }
    } else {
        device const uint2* gw = (device const uint2*)(gu_p + gr * kw);
        device const uint2* uw = (device const uint2*)(gu_p + ur * kw);
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            float4 f0 = float4(x4[wi * 8u + 0u]), f1 = float4(x4[wi * 8u + 1u]);
            float4 f2 = float4(x4[wi * 8u + 2u]), f3 = float4(x4[wi * 8u + 3u]);
            float4 f4 = float4(x4[wi * 8u + 4u]), f5 = float4(x4[wi * 8u + 5u]);
            float4 f6 = float4(x4[wi * 8u + 6u]), f7 = float4(x4[wi * 8u + 7u]);
            uint2 g2a = gw[wi * 2u], g2b = gw[wi * 2u + 1u];
            uint2 u2a = uw[wi * 2u], u2b = uw[wi * 2u + 1u];
            float gd = (laminar_dm::q4_sym_dot(g2a.x, f0, f1) + laminar_dm::q4_sym_dot(g2a.y, f2, f3))
                     + (laminar_dm::q4_sym_dot(g2b.x, f4, f5) + laminar_dm::q4_sym_dot(g2b.y, f6, f7));
            float ud = (laminar_dm::q4_sym_dot(u2a.x, f0, f1) + laminar_dm::q4_sym_dot(u2a.y, f2, f3))
                     + (laminar_dm::q4_sym_dot(u2b.x, f4, f5) + laminar_dm::q4_sym_dot(u2b.y, f6, f7));
            ga = fma(gd, float(gs[grp]), ga);
            ua = fma(ud, float(us[grp]), ua);
        }
    }
    ga += simd_shuffle_xor(ga, 8); ua += simd_shuffle_xor(ua, 8);
    ga += simd_shuffle_xor(ga, 4); ua += simd_shuffle_xor(ua, 4);
    ga += simd_shuffle_xor(ga, 2); ua += simd_shuffle_xor(ua, 2);
    ga += simd_shuffle_xor(ga, 1); ua += simd_shuffle_xor(ua, 1);
    if (sl == 0u) {
        y[ob + ulong(c)] = bfloat(laminar_dm::swiglu_act(ga, ua, p.swiglu_limit));
    }
}

// --- INT4-G128 MoE M=1 Vectorized 2r uint2 ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_gu_fast_2r_u2(
    device const bfloat* x [[buffer(0)]],
    device const uint* gu_p [[buffer(1)]],
    device const bfloat* gu_s [[buffer(2)]],
    device const uint* topk_ids [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant laminar_dm::MoeInt4GuParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint slot = tgid.y;
    uint tok = tgid.z;
    uint c0 = tgid.x * 8u + sg * 2u;
    if (tok >= p.num_tokens || slot >= p.topk || c0 >= p.inter_dim) return;
    bool ok1 = (c0 + 1u) < p.inter_dim;
    uint c1 = ok1 ? (c0 + 1u) : c0;
    uint eid = topk_ids[ulong(tok) * ulong(p.topk) + ulong(slot)];
    ulong ob = (ulong(tok) * ulong(p.topk) + ulong(slot)) * ulong(p.inter_dim);
    if (eid >= p.num_experts) {
        if (lane == 0u) {
            y[ob + ulong(c0)] = bfloat(0.0f);
            if (ok1) y[ob + ulong(c1)] = bfloat(0.0f);
        }
        return;
    }
    uint kw2 = p.hidden_dim >> 4u;
    uint kg = (p.hidden_dim + 127u) >> 7u;
    ulong two_i = ulong(p.inter_dim) * 2ul;
    ulong gr0 = ulong(eid) * two_i + ulong(c0);
    ulong gr1 = ulong(eid) * two_i + ulong(c1);
    ulong ur0 = gr0 + ulong(p.inter_dim);
    ulong ur1 = gr1 + ulong(p.inter_dim);
    ulong kw = ulong(p.hidden_dim >> 3u);
    device const uint2* gw0 = (device const uint2*)(gu_p + gr0 * kw);
    device const uint2* gw1 = (device const uint2*)(gu_p + gr1 * kw);
    device const uint2* uw0 = (device const uint2*)(gu_p + ur0 * kw);
    device const uint2* uw1 = (device const uint2*)(gu_p + ur1 * kw);
    device const bfloat* gs0 = gu_s + gr0 * ulong(kg);
    device const bfloat* gs1 = gu_s + gr1 * ulong(kg);
    device const bfloat* us0 = gu_s + ur0 * ulong(kg);
    device const bfloat* us1 = gu_s + ur1 * ulong(kg);
    device const bfloat4* x4 = (device const bfloat4*)(x + ulong(tok) * ulong(p.hidden_dim));
    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
    for (uint wi = lane; wi < kw2; wi += 32u) {
        uint grp = wi >> 3u;
        float4 x0 = float4(x4[wi * 4u + 0u]);
        float4 x1 = float4(x4[wi * 4u + 1u]);
        float4 x2 = float4(x4[wi * 4u + 2u]);
        float4 x3 = float4(x4[wi * 4u + 3u]);
        uint2 g2 = gw0[wi];
        uint2 u2 = uw0[wi];
        ga0 = fma(laminar_dm::q4_sym_dot(g2.x, x0, x1) + laminar_dm::q4_sym_dot(g2.y, x2, x3), float(gs0[grp]), ga0);
        ua0 = fma(laminar_dm::q4_sym_dot(u2.x, x0, x1) + laminar_dm::q4_sym_dot(u2.y, x2, x3), float(us0[grp]), ua0);
        uint2 g2b = gw1[wi];
        uint2 u2b = uw1[wi];
        ga1 = fma(laminar_dm::q4_sym_dot(g2b.x, x0, x1) + laminar_dm::q4_sym_dot(g2b.y, x2, x3), float(gs1[grp]), ga1);
        ua1 = fma(laminar_dm::q4_sym_dot(u2b.x, x0, x1) + laminar_dm::q4_sym_dot(u2b.y, x2, x3), float(us1[grp]), ua1);
    }
    ga0 = simd_sum(ga0); ua0 = simd_sum(ua0);
    ga1 = simd_sum(ga1); ua1 = simd_sum(ua1);
    if (lane == 0u) {
        y[ob + ulong(c0)] = bfloat(laminar_dm::swiglu_act(ga0, ua0, p.swiglu_limit));
        if (ok1) y[ob + ulong(c1)] = bfloat(laminar_dm::swiglu_act(ga1, ua1, p.swiglu_limit));
    }
}

// --- INT4-G128 MoE M=1 Per-Expert Down-Proj (uint4 16-lane x 2r -> tmp[tk, hd], 500 GB/s) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_dn_per_exp_u4_16l_2r(
    device const bfloat* h [[buffer(0)]],
    device const uint* dn_p [[buffer(1)]],
    device const bfloat* dn_s [[buffer(2)]],
    device const uint* topk_ids [[buffer(3)]],
    device bfloat* tmp [[buffer(4)]],
    constant laminar_dm::MoeInt4DnParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint slot = tgid.y;
    uint tok = tgid.z;
    uint sub = lane >> 4u;
    uint sl = lane & 15u;
    uint c0 = tgid.x * 16u + (sg * 2u + sub) * 2u;
    if (tok >= p.num_tokens || slot >= p.topk || c0 >= p.hidden_dim) return;
    bool ok1 = (c0 + 1u) < p.hidden_dim;
    uint c1 = ok1 ? (c0 + 1u) : c0;
    uint eid = topk_ids[ulong(tok) * ulong(p.topk) + ulong(slot)];
    ulong ob = (ulong(tok) * ulong(p.topk) + ulong(slot)) * ulong(p.hidden_dim);
    if (eid >= p.num_experts) {
        if (sl == 0u) {
            tmp[ob + ulong(c0)] = bfloat(0.0f);
            if (ok1) tmp[ob + ulong(c1)] = bfloat(0.0f);
        }
        return;
    }
    uint kw4 = p.inter_dim >> 5u;
    uint kg = (p.inter_dim + 127u) >> 7u;
    ulong kw = ulong(p.inter_dim >> 3u);
    ulong dr0 = ulong(eid) * ulong(p.hidden_dim) + ulong(c0);
    ulong dr1 = ulong(eid) * ulong(p.hidden_dim) + ulong(c1);
    device const bfloat* ds0 = dn_s + dr0 * ulong(kg);
    device const bfloat* ds1 = dn_s + dr1 * ulong(kg);
    device const bfloat4* h4 = (device const bfloat4*)(h + (ulong(tok) * ulong(p.topk) + ulong(slot)) * ulong(p.inter_dim));
    float a0 = 0.0f, a1 = 0.0f;
    if ((ulong(dn_p) & 15ul) == 0ul) {
        device const uint4* dw0 = (device const uint4*)(dn_p + dr0 * kw);
        device const uint4* dw1 = (device const uint4*)(dn_p + dr1 * kw);
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            float4 f0 = float4(h4[wi * 8u + 0u]), f1 = float4(h4[wi * 8u + 1u]);
            float4 f2 = float4(h4[wi * 8u + 2u]), f3 = float4(h4[wi * 8u + 3u]);
            float4 f4 = float4(h4[wi * 8u + 4u]), f5 = float4(h4[wi * 8u + 5u]);
            float4 f6 = float4(h4[wi * 8u + 6u]), f7 = float4(h4[wi * 8u + 7u]);
            uint4 d4a = dw0[wi];
            uint4 d4b = dw1[wi];
            float da = (laminar_dm::q4_sym_dot(d4a.x, f0, f1) + laminar_dm::q4_sym_dot(d4a.y, f2, f3))
                     + (laminar_dm::q4_sym_dot(d4a.z, f4, f5) + laminar_dm::q4_sym_dot(d4a.w, f6, f7));
            float db = (laminar_dm::q4_sym_dot(d4b.x, f0, f1) + laminar_dm::q4_sym_dot(d4b.y, f2, f3))
                     + (laminar_dm::q4_sym_dot(d4b.z, f4, f5) + laminar_dm::q4_sym_dot(d4b.w, f6, f7));
            a0 = fma(da, float(ds0[grp]), a0);
            a1 = fma(db, float(ds1[grp]), a1);
        }
    } else {
        device const uint2* dw0 = (device const uint2*)(dn_p + dr0 * kw);
        device const uint2* dw1 = (device const uint2*)(dn_p + dr1 * kw);
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            float4 f0 = float4(h4[wi * 8u + 0u]), f1 = float4(h4[wi * 8u + 1u]);
            float4 f2 = float4(h4[wi * 8u + 2u]), f3 = float4(h4[wi * 8u + 3u]);
            float4 f4 = float4(h4[wi * 8u + 4u]), f5 = float4(h4[wi * 8u + 5u]);
            float4 f6 = float4(h4[wi * 8u + 6u]), f7 = float4(h4[wi * 8u + 7u]);
            uint2 da0 = dw0[wi * 2u], da1 = dw0[wi * 2u + 1u];
            uint2 db0 = dw1[wi * 2u], db1 = dw1[wi * 2u + 1u];
            float da = (laminar_dm::q4_sym_dot(da0.x, f0, f1) + laminar_dm::q4_sym_dot(da0.y, f2, f3))
                     + (laminar_dm::q4_sym_dot(da1.x, f4, f5) + laminar_dm::q4_sym_dot(da1.y, f6, f7));
            float db = (laminar_dm::q4_sym_dot(db0.x, f0, f1) + laminar_dm::q4_sym_dot(db0.y, f2, f3))
                     + (laminar_dm::q4_sym_dot(db1.x, f4, f5) + laminar_dm::q4_sym_dot(db1.y, f6, f7));
            a0 = fma(da, float(ds0[grp]), a0);
            a1 = fma(db, float(ds1[grp]), a1);
        }
    }
    a0 += simd_shuffle_xor(a0, 8); a1 += simd_shuffle_xor(a1, 8);
    a0 += simd_shuffle_xor(a0, 4); a1 += simd_shuffle_xor(a1, 4);
    a0 += simd_shuffle_xor(a0, 2); a1 += simd_shuffle_xor(a1, 2);
    a0 += simd_shuffle_xor(a0, 1); a1 += simd_shuffle_xor(a1, 1);
    if (sl == 0u) {
        tmp[ob + ulong(c0)] = bfloat(a0);
        if (ok1) tmp[ob + ulong(c1)] = bfloat(a1);
    }
}

// --- Vectorized bfloat4 Weighted Combine for Per-Expert MoE Down-Proj (hidden_dim % 4 == 0) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_weighted_combine_fast_bf4(
    device const bfloat* tmp [[buffer(0)]],
    device const uint* topk_ids [[buffer(1)]],
    device const float* topk_w [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant laminar_dm::MoeInt4DnParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c4 = gid.x;
    uint tok = gid.y;
    uint hd4 = p.hidden_dim >> 2u;
    if (tok >= p.num_tokens || c4 >= hd4) return;
    float4 acc = float4(0.0f);
    ulong tb = ulong(tok) * ulong(p.topk);
    for (uint s = 0u; s < p.topk; ++s) {
        uint eid = topk_ids[tb + ulong(s)];
        if (eid >= p.num_experts) continue;
        float wt = topk_w[tb + ulong(s)];
        device const bfloat4* t4 = (device const bfloat4*)(tmp + (tb + ulong(s)) * ulong(p.hidden_dim));
        acc = fma(float4(wt), float4(t4[c4]), acc);
    }
    device bfloat4* y4 = (device bfloat4*)(y + ulong(tok) * ulong(p.hidden_dim));
    y4[c4] = bfloat4(acc);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_dn_fast_2r_u2(
    device const bfloat* h [[buffer(0)]],
    device const uint* dn_p [[buffer(1)]],
    device const bfloat* dn_s [[buffer(2)]],
    device const uint* topk_ids [[buffer(3)]],
    device const float* topk_w [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant laminar_dm::MoeInt4DnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint tok = tgid.y;
    uint c0 = tgid.x * 8u + sg * 2u;
    if (tok >= p.num_tokens || c0 >= p.hidden_dim) return;
    bool ok1 = (c0 + 1u) < p.hidden_dim;
    uint c1 = ok1 ? (c0 + 1u) : c0;
    uint kw2 = p.inter_dim >> 4u;
    ulong kw = ulong(p.inter_dim >> 3u);
    uint kg = (p.inter_dim + 127u) >> 7u;
    float tot0 = 0.0f, tot1 = 0.0f;
    for (uint s = 0u; s < p.topk; ++s) {
        uint eid = topk_ids[ulong(tok) * ulong(p.topk) + ulong(s)];
        if (eid >= p.num_experts) continue;
        float wt = topk_w[ulong(tok) * ulong(p.topk) + ulong(s)];
        ulong r0 = ulong(eid) * ulong(p.hidden_dim) + ulong(c0);
        ulong r1 = ulong(eid) * ulong(p.hidden_dim) + ulong(c1);
        device const uint2* dw0 = (device const uint2*)(dn_p + r0 * kw);
        device const uint2* dw1 = (device const uint2*)(dn_p + r1 * kw);
        device const bfloat* ds0 = dn_s + r0 * ulong(kg);
        device const bfloat* ds1 = dn_s + r1 * ulong(kg);
        device const bfloat4* h4 = (device const bfloat4*)(h + (ulong(tok) * ulong(p.topk) + ulong(s)) * ulong(p.inter_dim));
        float a0 = 0.0f, a1 = 0.0f;
        for (uint wi = lane; wi < kw2; wi += 32u) {
            uint grp = wi >> 3u;
            float4 h0 = float4(h4[wi * 4u + 0u]);
            float4 h1 = float4(h4[wi * 4u + 1u]);
            float4 h2 = float4(h4[wi * 4u + 2u]);
            float4 h3 = float4(h4[wi * 4u + 3u]);
            uint2 d2a = dw0[wi];
            uint2 d2b = dw1[wi];
            a0 = fma(laminar_dm::q4_sym_dot(d2a.x, h0, h1) + laminar_dm::q4_sym_dot(d2a.y, h2, h3), float(ds0[grp]), a0);
            a1 = fma(laminar_dm::q4_sym_dot(d2b.x, h0, h1) + laminar_dm::q4_sym_dot(d2b.y, h2, h3), float(ds1[grp]), a1);
        }
        tot0 = fma(wt, a0, tot0);
        tot1 = fma(wt, a1, tot1);
    }
    tot0 = simd_sum(tot0);
    tot1 = simd_sum(tot1);
    if (lane == 0u) {
        ulong ob = ulong(tok) * ulong(p.hidden_dim);
        y[ob + ulong(c0)] = bfloat(tot0);
        if (ok1) y[ob + ulong(c1)] = bfloat(tot1);
    }
}

// --- INT4-G128 MoE Vectorized CSR 2r x 8-token (M=2..512 GU & DN, halves TGs & activation reads) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_gu_csr_fast_u2(
    device const bfloat* x [[buffer(0)]],
    device const uint* gu_p [[buffer(1)]],
    device const bfloat* gu_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_dm::MoeInt4GuParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint u = tgid.y;
    if (u >= num_u[0]) return;
    uint lo = offs[u], hi = offs[u + 1u];
    uint c0 = tgid.x * 8u + sg * 2u;
    if (lo >= hi || c0 >= p.inter_dim) return;
    uint eid = uniq[u];
    if (eid >= p.num_experts) return;
    bool ok1 = (c0 + 1u) < p.inter_dim;
    uint c1 = ok1 ? (c0 + 1u) : c0;
    uint kw2 = p.hidden_dim >> 4u;
    ulong kw = ulong(p.hidden_dim >> 3u);
    uint kg = (p.hidden_dim + 127u) >> 7u;
    ulong two_i = ulong(p.inter_dim) * 2ul;
    ulong gr0 = ulong(eid) * two_i + ulong(c0);
    ulong gr1 = ulong(eid) * two_i + ulong(c1);
    ulong ur0 = gr0 + ulong(p.inter_dim);
    ulong ur1 = gr1 + ulong(p.inter_dim);
    device const uint2* gw0 = (device const uint2*)(gu_p + gr0 * kw);
    device const uint2* gw1 = (device const uint2*)(gu_p + gr1 * kw);
    device const uint2* uw0 = (device const uint2*)(gu_p + ur0 * kw);
    device const uint2* uw1 = (device const uint2*)(gu_p + ur1 * kw);
    device const bfloat* gs0 = gu_s + gr0 * ulong(kg);
    device const bfloat* gs1 = gu_s + gr1 * ulong(kg);
    device const bfloat* us0 = gu_s + ur0 * ulong(kg);
    device const bfloat* us1 = gu_s + ur1 * ulong(kg);
    for (uint ti = lo; ti < hi; ti += 8u) {
        uint cnt = min(8u, hi - ti);
        uint s_arr[8];
        ulong x_off[8];
        float ga0[8], ua0[8], ga1[8], ua1[8];
        for (uint k = 0u; k < cnt; ++k) {
            uint s = srt[ti + k];
            s_arr[k] = s;
            x_off[k] = ulong(s / p.topk) * ulong(p.hidden_dim);
            ga0[k] = 0.0f;
            ua0[k] = 0.0f;
            ga1[k] = 0.0f;
            ua1[k] = 0.0f;
        }
        for (uint wi = lane; wi < kw2; wi += 32u) {
            uint grp = wi >> 3u;
            uint2 g2a = gw0[wi];
            uint2 u2a = uw0[wi];
            uint2 g2b = gw1[wi];
            uint2 u2b = uw1[wi];
            float gsca = float(gs0[grp]);
            float usca = float(us0[grp]);
            float gscb = float(gs1[grp]);
            float uscb = float(us1[grp]);
            for (uint k = 0u; k < cnt; ++k) {
                device const bfloat4* x4 = (device const bfloat4*)(x + x_off[k]);
                float4 a0 = float4(x4[wi * 4u + 0u]), a1 = float4(x4[wi * 4u + 1u]);
                float4 a2 = float4(x4[wi * 4u + 2u]), a3 = float4(x4[wi * 4u + 3u]);
                ga0[k] = fma(laminar_dm::q4_sym_dot(g2a.x, a0, a1) + laminar_dm::q4_sym_dot(g2a.y, a2, a3), gsca, ga0[k]);
                ua0[k] = fma(laminar_dm::q4_sym_dot(u2a.x, a0, a1) + laminar_dm::q4_sym_dot(u2a.y, a2, a3), usca, ua0[k]);
                ga1[k] = fma(laminar_dm::q4_sym_dot(g2b.x, a0, a1) + laminar_dm::q4_sym_dot(g2b.y, a2, a3), gscb, ga1[k]);
                ua1[k] = fma(laminar_dm::q4_sym_dot(u2b.x, a0, a1) + laminar_dm::q4_sym_dot(u2b.y, a2, a3), uscb, ua1[k]);
            }
        }
        for (uint k = 0u; k < cnt; ++k) {
            float gv0 = simd_sum(ga0[k]);
            float uv0 = simd_sum(ua0[k]);
            float gv1 = simd_sum(ga1[k]);
            float uv1 = simd_sum(ua1[k]);
            if (lane == 0u) {
                ulong ob = ulong(s_arr[k]) * ulong(p.inter_dim);
                y[ob + ulong(c0)] = bfloat(laminar_dm::swiglu_act(gv0, uv0, p.swiglu_limit));
                if (ok1) y[ob + ulong(c1)] = bfloat(laminar_dm::swiglu_act(gv1, uv1, p.swiglu_limit));
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_dn_csr_fast_u2(
    device const bfloat* h [[buffer(0)]],
    device const uint* dn_p [[buffer(1)]],
    device const bfloat* dn_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_dm::MoeInt4DnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint u = tgid.y;
    if (u >= num_u[0]) return;
    uint lo = offs[u], hi = offs[u + 1u];
    uint c0 = tgid.x * 8u + sg * 2u;
    if (lo >= hi || c0 >= p.hidden_dim) return;
    uint eid = uniq[u];
    if (eid >= p.num_experts) return;
    bool ok1 = (c0 + 1u) < p.hidden_dim;
    uint c1 = ok1 ? (c0 + 1u) : c0;
    uint kw2 = p.inter_dim >> 4u;
    ulong kw = ulong(p.inter_dim >> 3u);
    uint kg = (p.inter_dim + 127u) >> 7u;
    ulong dr0 = ulong(eid) * ulong(p.hidden_dim) + ulong(c0);
    ulong dr1 = ulong(eid) * ulong(p.hidden_dim) + ulong(c1);
    device const uint2* dw0 = (device const uint2*)(dn_p + dr0 * kw);
    device const uint2* dw1 = (device const uint2*)(dn_p + dr1 * kw);
    device const bfloat* ds0 = dn_s + dr0 * ulong(kg);
    device const bfloat* ds1 = dn_s + dr1 * ulong(kg);
    for (uint ti = lo; ti < hi; ti += 8u) {
        uint cnt = min(8u, hi - ti);
        uint s_arr[8];
        float a0[8], a1[8];
        for (uint k = 0u; k < cnt; ++k) {
            s_arr[k] = srt[ti + k];
            a0[k] = 0.0f;
            a1[k] = 0.0f;
        }
        for (uint wi = lane; wi < kw2; wi += 32u) {
            uint grp = wi >> 3u;
            uint2 d2a = dw0[wi];
            uint2 d2b = dw1[wi];
            float dsca = float(ds0[grp]);
            float dscb = float(ds1[grp]);
            for (uint k = 0u; k < cnt; ++k) {
                device const bfloat4* h4 = (device const bfloat4*)(h + ulong(s_arr[k]) * ulong(p.inter_dim));
                float4 x0 = float4(h4[wi * 4u + 0u]), x1 = float4(h4[wi * 4u + 1u]);
                float4 x2 = float4(h4[wi * 4u + 2u]), x3 = float4(h4[wi * 4u + 3u]);
                a0[k] = fma(laminar_dm::q4_sym_dot(d2a.x, x0, x1) + laminar_dm::q4_sym_dot(d2a.y, x2, x3), dsca, a0[k]);
                a1[k] = fma(laminar_dm::q4_sym_dot(d2b.x, x0, x1) + laminar_dm::q4_sym_dot(d2b.y, x2, x3), dscb, a1[k]);
            }
        }
        for (uint k = 0u; k < cnt; ++k) {
            float v0 = simd_sum(a0[k]);
            float v1 = simd_sum(a1[k]);
            if (lane == 0u) {
                ulong ob = ulong(s_arr[k]) * ulong(p.hidden_dim);
                y[ob + ulong(c0)] = bfloat(v0);
                if (ok1) y[ob + ulong(c1)] = bfloat(v1);
            }
        }
    }
}

// --- INT4-G128 MoE CSR 16-lane sub-SG + 128-bit uint4 (M=2..64 GU & DN, 540+ GB/s SLC-cold) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_gu_csr_fast_u4_16l(
    device const bfloat* x [[buffer(0)]],
    device const uint* gu_p [[buffer(1)]],
    device const bfloat* gu_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_dm::MoeInt4GuParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint u = tgid.y;
    if (u >= num_u[0]) return;
    uint lo = offs[u], hi = offs[u + 1u];
    uint sub = lane >> 4u, sl = lane & 15u;
    uint c = tgid.x * 8u + sg * 2u + sub;
    if (lo >= hi || c >= p.inter_dim) return;
    uint eid = uniq[u];
    if (eid >= p.num_experts) return;
    uint kw4 = p.hidden_dim >> 5u;
    ulong kw = ulong(p.hidden_dim >> 3u);
    uint kg = (p.hidden_dim + 127u) >> 7u;
    ulong two_i = ulong(p.inter_dim) * 2ul;
    ulong gr = ulong(eid) * two_i + ulong(c);
    ulong ur = gr + ulong(p.inter_dim);
    device const uint4* gw = (device const uint4*)(gu_p + gr * kw);
    device const uint4* uw = (device const uint4*)(gu_p + ur * kw);
    device const bfloat* gs = gu_s + gr * ulong(kg);
    device const bfloat* us = gu_s + ur * ulong(kg);
    if (hi - lo == 1u) {
        uint s = srt[lo];
        device const bfloat4* x4 = (device const bfloat4*)(x + ulong(s / p.topk) * ulong(p.hidden_dim));
        float ga = 0.0f, ua = 0.0f;
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            uint4 g4 = gw[wi], u4 = uw[wi];
            float4 f0 = float4(x4[wi * 8u + 0u]), f1 = float4(x4[wi * 8u + 1u]);
            float4 f2 = float4(x4[wi * 8u + 2u]), f3 = float4(x4[wi * 8u + 3u]);
            float4 f4 = float4(x4[wi * 8u + 4u]), f5 = float4(x4[wi * 8u + 5u]);
            float4 f6 = float4(x4[wi * 8u + 6u]), f7 = float4(x4[wi * 8u + 7u]);
            float gd = (laminar_dm::q4_sym_dot(g4.x, f0, f1) + laminar_dm::q4_sym_dot(g4.y, f2, f3))
                     + (laminar_dm::q4_sym_dot(g4.z, f4, f5) + laminar_dm::q4_sym_dot(g4.w, f6, f7));
            float ud = (laminar_dm::q4_sym_dot(u4.x, f0, f1) + laminar_dm::q4_sym_dot(u4.y, f2, f3))
                     + (laminar_dm::q4_sym_dot(u4.z, f4, f5) + laminar_dm::q4_sym_dot(u4.w, f6, f7));
            ga = fma(gd, float(gs[grp]), ga);
            ua = fma(ud, float(us[grp]), ua);
        }
        ga += simd_shuffle_xor(ga, 8); ua += simd_shuffle_xor(ua, 8);
        ga += simd_shuffle_xor(ga, 4); ua += simd_shuffle_xor(ua, 4);
        ga += simd_shuffle_xor(ga, 2); ua += simd_shuffle_xor(ua, 2);
        ga += simd_shuffle_xor(ga, 1); ua += simd_shuffle_xor(ua, 1);
        if (sl == 0u) y[ulong(s) * ulong(p.inter_dim) + ulong(c)] = bfloat(laminar_dm::swiglu_act(ga, ua, p.swiglu_limit));
        return;
    }
    if (hi - lo == 2u) {
        uint s0 = srt[lo], s1 = srt[lo + 1u];
        device const bfloat4* x4_0 = (device const bfloat4*)(x + ulong(s0 / p.topk) * ulong(p.hidden_dim));
        device const bfloat4* x4_1 = (device const bfloat4*)(x + ulong(s1 / p.topk) * ulong(p.hidden_dim));
        float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            uint4 g4 = gw[wi], u4 = uw[wi];
            float gsc = float(gs[grp]), usc = float(us[grp]);
            float4 f0 = float4(x4_0[wi * 8u + 0u]), f1 = float4(x4_0[wi * 8u + 1u]);
            float4 f2 = float4(x4_0[wi * 8u + 2u]), f3 = float4(x4_0[wi * 8u + 3u]);
            float4 f4 = float4(x4_0[wi * 8u + 4u]), f5 = float4(x4_0[wi * 8u + 5u]);
            float4 f6 = float4(x4_0[wi * 8u + 6u]), f7 = float4(x4_0[wi * 8u + 7u]);
            ga0 = fma((laminar_dm::q4_sym_dot(g4.x, f0, f1) + laminar_dm::q4_sym_dot(g4.y, f2, f3))
                    + (laminar_dm::q4_sym_dot(g4.z, f4, f5) + laminar_dm::q4_sym_dot(g4.w, f6, f7)), gsc, ga0);
            ua0 = fma((laminar_dm::q4_sym_dot(u4.x, f0, f1) + laminar_dm::q4_sym_dot(u4.y, f2, f3))
                    + (laminar_dm::q4_sym_dot(u4.z, f4, f5) + laminar_dm::q4_sym_dot(u4.w, f6, f7)), usc, ua0);
            f0 = float4(x4_1[wi * 8u + 0u]); f1 = float4(x4_1[wi * 8u + 1u]);
            f2 = float4(x4_1[wi * 8u + 2u]); f3 = float4(x4_1[wi * 8u + 3u]);
            f4 = float4(x4_1[wi * 8u + 4u]); f5 = float4(x4_1[wi * 8u + 5u]);
            f6 = float4(x4_1[wi * 8u + 6u]); f7 = float4(x4_1[wi * 8u + 7u]);
            ga1 = fma((laminar_dm::q4_sym_dot(g4.x, f0, f1) + laminar_dm::q4_sym_dot(g4.y, f2, f3))
                    + (laminar_dm::q4_sym_dot(g4.z, f4, f5) + laminar_dm::q4_sym_dot(g4.w, f6, f7)), gsc, ga1);
            ua1 = fma((laminar_dm::q4_sym_dot(u4.x, f0, f1) + laminar_dm::q4_sym_dot(u4.y, f2, f3))
                    + (laminar_dm::q4_sym_dot(u4.z, f4, f5) + laminar_dm::q4_sym_dot(u4.w, f6, f7)), usc, ua1);
        }
        ga0 += simd_shuffle_xor(ga0, 8); ua0 += simd_shuffle_xor(ua0, 8);
        ga0 += simd_shuffle_xor(ga0, 4); ua0 += simd_shuffle_xor(ua0, 4);
        ga0 += simd_shuffle_xor(ga0, 2); ua0 += simd_shuffle_xor(ua0, 2);
        ga0 += simd_shuffle_xor(ga0, 1); ua0 += simd_shuffle_xor(ua0, 1);
        ga1 += simd_shuffle_xor(ga1, 8); ua1 += simd_shuffle_xor(ua1, 8);
        ga1 += simd_shuffle_xor(ga1, 4); ua1 += simd_shuffle_xor(ua1, 4);
        ga1 += simd_shuffle_xor(ga1, 2); ua1 += simd_shuffle_xor(ua1, 2);
        ga1 += simd_shuffle_xor(ga1, 1); ua1 += simd_shuffle_xor(ua1, 1);
        if (sl == 0u) {
            y[ulong(s0) * ulong(p.inter_dim) + ulong(c)] = bfloat(laminar_dm::swiglu_act(ga0, ua0, p.swiglu_limit));
            y[ulong(s1) * ulong(p.inter_dim) + ulong(c)] = bfloat(laminar_dm::swiglu_act(ga1, ua1, p.swiglu_limit));
        }
        return;
    }
    for (uint ti = lo; ti < hi; ti += 4u) {
        uint cnt = min(4u, hi - ti);
        uint s_arr[4];
        ulong x_off[4];
        float ga[4] = {0, 0, 0, 0}, ua[4] = {0, 0, 0, 0};
        for (uint k = 0u; k < cnt; ++k) {
            uint s = srt[ti + k];
            s_arr[k] = s;
            x_off[k] = ulong(s / p.topk) * ulong(p.hidden_dim);
        }
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            uint4 g4 = gw[wi], u4 = uw[wi];
            float gsc = float(gs[grp]), usc = float(us[grp]);
            for (uint k = 0u; k < cnt; ++k) {
                device const bfloat4* x4 = (device const bfloat4*)(x + x_off[k]);
                float4 f0 = float4(x4[wi * 8u + 0u]), f1 = float4(x4[wi * 8u + 1u]);
                float4 f2 = float4(x4[wi * 8u + 2u]), f3 = float4(x4[wi * 8u + 3u]);
                float4 f4 = float4(x4[wi * 8u + 4u]), f5 = float4(x4[wi * 8u + 5u]);
                float4 f6 = float4(x4[wi * 8u + 6u]), f7 = float4(x4[wi * 8u + 7u]);
                float gd = (laminar_dm::q4_sym_dot(g4.x, f0, f1) + laminar_dm::q4_sym_dot(g4.y, f2, f3))
                         + (laminar_dm::q4_sym_dot(g4.z, f4, f5) + laminar_dm::q4_sym_dot(g4.w, f6, f7));
                float ud = (laminar_dm::q4_sym_dot(u4.x, f0, f1) + laminar_dm::q4_sym_dot(u4.y, f2, f3))
                         + (laminar_dm::q4_sym_dot(u4.z, f4, f5) + laminar_dm::q4_sym_dot(u4.w, f6, f7));
                ga[k] = fma(gd, gsc, ga[k]);
                ua[k] = fma(ud, usc, ua[k]);
            }
        }
        for (uint k = 0u; k < cnt; ++k) {
            float g = ga[k], uv = ua[k];
            g += simd_shuffle_xor(g, 8); uv += simd_shuffle_xor(uv, 8);
            g += simd_shuffle_xor(g, 4); uv += simd_shuffle_xor(uv, 4);
            g += simd_shuffle_xor(g, 2); uv += simd_shuffle_xor(uv, 2);
            g += simd_shuffle_xor(g, 1); uv += simd_shuffle_xor(uv, 1);
            if (sl == 0u) y[ulong(s_arr[k]) * ulong(p.inter_dim) + ulong(c)] = bfloat(laminar_dm::swiglu_act(g, uv, p.swiglu_limit));
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_dn_csr_fast_u4_16l(
    device const bfloat* h [[buffer(0)]],
    device const uint* dn_p [[buffer(1)]],
    device const bfloat* dn_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_dm::MoeInt4DnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint u = tgid.y;
    if (u >= num_u[0]) return;
    uint lo = offs[u], hi = offs[u + 1u];
    uint sub = lane >> 4u, sl = lane & 15u;
    uint c0 = tgid.x * 16u + sg * 4u + sub * 2u;
    if (lo >= hi || c0 >= p.hidden_dim) return;
    uint eid = uniq[u];
    if (eid >= p.num_experts) return;
    bool ok1 = (c0 + 1u) < p.hidden_dim;
    uint c1 = ok1 ? (c0 + 1u) : c0;
    uint kw4 = p.inter_dim >> 5u;
    ulong kw = ulong(p.inter_dim >> 3u);
    uint kg = (p.inter_dim + 127u) >> 7u;
    ulong dr0 = ulong(eid) * ulong(p.hidden_dim) + ulong(c0);
    ulong dr1 = ulong(eid) * ulong(p.hidden_dim) + ulong(c1);
    device const uint4* dw0 = (device const uint4*)(dn_p + dr0 * kw);
    device const uint4* dw1 = (device const uint4*)(dn_p + dr1 * kw);
    device const bfloat* ds0 = dn_s + dr0 * ulong(kg);
    device const bfloat* ds1 = dn_s + dr1 * ulong(kg);
    if (hi - lo == 1u) {
        uint s = srt[lo];
        device const bfloat4* h4 = (device const bfloat4*)(h + ulong(s) * ulong(p.inter_dim));
        float a0 = 0.0f, a1 = 0.0f;
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            uint4 d0 = dw0[wi], d1 = dw1[wi];
            float4 f0 = float4(h4[wi * 8u + 0u]), f1 = float4(h4[wi * 8u + 1u]);
            float4 f2 = float4(h4[wi * 8u + 2u]), f3 = float4(h4[wi * 8u + 3u]);
            float4 f4 = float4(h4[wi * 8u + 4u]), f5 = float4(h4[wi * 8u + 5u]);
            float4 f6 = float4(h4[wi * 8u + 6u]), f7 = float4(h4[wi * 8u + 7u]);
            a0 = fma((laminar_dm::q4_sym_dot(d0.x, f0, f1) + laminar_dm::q4_sym_dot(d0.y, f2, f3))
                   + (laminar_dm::q4_sym_dot(d0.z, f4, f5) + laminar_dm::q4_sym_dot(d0.w, f6, f7)), float(ds0[grp]), a0);
            a1 = fma((laminar_dm::q4_sym_dot(d1.x, f0, f1) + laminar_dm::q4_sym_dot(d1.y, f2, f3))
                   + (laminar_dm::q4_sym_dot(d1.z, f4, f5) + laminar_dm::q4_sym_dot(d1.w, f6, f7)), float(ds1[grp]), a1);
        }
        a0 += simd_shuffle_xor(a0, 8); a1 += simd_shuffle_xor(a1, 8);
        a0 += simd_shuffle_xor(a0, 4); a1 += simd_shuffle_xor(a1, 4);
        a0 += simd_shuffle_xor(a0, 2); a1 += simd_shuffle_xor(a1, 2);
        a0 += simd_shuffle_xor(a0, 1); a1 += simd_shuffle_xor(a1, 1);
        if (sl == 0u) {
            ulong ob = ulong(s) * ulong(p.hidden_dim);
            y[ob + ulong(c0)] = bfloat(a0);
            if (ok1) y[ob + ulong(c1)] = bfloat(a1);
        }
        return;
    }
    for (uint ti = lo; ti < hi; ti += 4u) {
        uint cnt = min(4u, hi - ti);
        uint s_arr[4];
        float a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};
        for (uint k = 0u; k < cnt; ++k) s_arr[k] = srt[ti + k];
        for (uint wi = sl; wi < kw4; wi += 16u) {
            uint grp = wi >> 2u;
            uint4 d0 = dw0[wi], d1 = dw1[wi];
            float sc0 = float(ds0[grp]), sc1 = float(ds1[grp]);
            for (uint k = 0u; k < cnt; ++k) {
                device const bfloat4* h4 = (device const bfloat4*)(h + ulong(s_arr[k]) * ulong(p.inter_dim));
                float4 f0 = float4(h4[wi * 8u + 0u]), f1 = float4(h4[wi * 8u + 1u]);
                float4 f2 = float4(h4[wi * 8u + 2u]), f3 = float4(h4[wi * 8u + 3u]);
                float4 f4 = float4(h4[wi * 8u + 4u]), f5 = float4(h4[wi * 8u + 5u]);
                float4 f6 = float4(h4[wi * 8u + 6u]), f7 = float4(h4[wi * 8u + 7u]);
                a0[k] = fma((laminar_dm::q4_sym_dot(d0.x, f0, f1) + laminar_dm::q4_sym_dot(d0.y, f2, f3))
                          + (laminar_dm::q4_sym_dot(d0.z, f4, f5) + laminar_dm::q4_sym_dot(d0.w, f6, f7)), sc0, a0[k]);
                a1[k] = fma((laminar_dm::q4_sym_dot(d1.x, f0, f1) + laminar_dm::q4_sym_dot(d1.y, f2, f3))
                          + (laminar_dm::q4_sym_dot(d1.z, f4, f5) + laminar_dm::q4_sym_dot(d1.w, f6, f7)), sc1, a1[k]);
            }
        }
        for (uint k = 0u; k < cnt; ++k) {
            float v0 = a0[k], v1 = a1[k];
            v0 += simd_shuffle_xor(v0, 8); v1 += simd_shuffle_xor(v1, 8);
            v0 += simd_shuffle_xor(v0, 4); v1 += simd_shuffle_xor(v1, 4);
            v0 += simd_shuffle_xor(v0, 2); v1 += simd_shuffle_xor(v1, 2);
            v0 += simd_shuffle_xor(v0, 1); v1 += simd_shuffle_xor(v1, 1);
            if (sl == 0u) {
                ulong ob = ulong(s_arr[k]) * ulong(p.hidden_dim);
                y[ob + ulong(c0)] = bfloat(v0);
                if (ok1) y[ob + ulong(c1)] = bfloat(v1);
            }
        }
    }
}

";

pub(super) const INT4_MOE_M4_ENTRYPOINTS_MSL: &str = r"// --- Metal 4 CSR INT4-G128 MoE (BM=16 & BM=32 templated; zero s_g/s_u/s_c TGEMEM!) ---
template <uint BM>
static inline void moe_int4_gu_csr_m4_impl(
    device const bfloat* x,
    device const uint* gu_p,
    device const bfloat* gu_s,
    device const uint* uniq,
    device const uint* offs,
    device const uint* srt,
    device const uint* num_u,
    device bfloat* y,
    threadgroup bfloat* s_x,
    threadgroup bfloat* s_wg,
    threadgroup bfloat* s_wu,
    threadgroup uint* s_slot,
    laminar_dm::MoeInt4GuParams p,
    uint2 tgid,
    uint tid
) {
    uint u = tgid.y;
    if (u >= num_u[0]) return;
    uint lo = offs[u], hi = offs[u + 1u];
    uint cnt = hi - lo;
    uint n0 = tgid.x * 32u;
    if (cnt == 0u || n0 >= p.inter_dim) return;
    uint eid = uniq[u];
    if (eid >= p.num_experts) return;
    uint kw = p.hidden_dim >> 3u;
    uint kg = (p.hidden_dim + 127u) >> 7u;
    ulong two_i = ulong(p.inter_dim) * 2ul;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, 32u, 64u, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_x,  dextents<int, 2>(64, BM));
    auto tG = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_wg, dextents<int, 2>(64, 32));
    auto tU = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_wu, dextents<int, 2>(64, 32));

    uint wr_l = tid >> 2u;
    uint wc_l = (tid & 3u) * 16u;
    uint col_g = n0 + wr_l;
    bool col_ok = col_g < p.inter_dim;
    ulong gr = ulong(eid) * two_i + ulong(col_ok ? col_g : 0u);
    ulong ur = gr + ulong(p.inter_dim);
    constexpr uint REPS = BM / 16u;

    for (uint ti = 0u; ti < cnt; ti += BM) {
        uint bm = min(BM, cnt - ti);
        if (tid < BM) s_slot[tid] = (tid < bm) ? srt[lo + ti + tid] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto cg = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
        auto cu = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cg.get_capacity(); ++i) {
            if (cg.is_valid_element(i)) { cg[i] = 0.0f; cu[i] = 0.0f; }
        }
        for (uint k0 = 0u; k0 < p.hidden_dim; k0 += 64u) {
            #pragma unroll
            for (uint rep = 0u; rep < REPS; ++rep) {
                uint r = (tid >> 3u) + rep * 16u;
                uint c = (tid & 7u) * 8u;
                threadgroup bfloat4* sx4 = (threadgroup bfloat4*)(&s_x[r * 64u + c]);
                if (r < bm && k0 + c < p.hidden_dim) {
                    uint tok_id = s_slot[r] / p.topk;
                    device const bfloat4* xp = (device const bfloat4*)(x + ulong(tok_id) * ulong(p.hidden_dim) + ulong(k0 + c));
                    sx4[0] = xp[0]; sx4[1] = xp[1];
                } else {
                    sx4[0] = bfloat4(0.0bf); sx4[1] = bfloat4(0.0bf);
                }
            }
            threadgroup bfloat4* sg4 = (threadgroup bfloat4*)(&s_wg[wr_l * 64u + wc_l]);
            threadgroup bfloat4* su4 = (threadgroup bfloat4*)(&s_wu[wr_l * 64u + wc_l]);
            uint kc = k0 + wc_l;
            if (col_ok && kc < p.hidden_dim) {
                uint wi = kc >> 3u;
                uint grp = kc >> 7u;
                half gsc = half(float(gu_s[gr * ulong(kg) + ulong(grp)]));
                half usc = half(float(gu_s[ur * ulong(kg) + ulong(grp)]));
                uint2 gw2 = ((device const uint2*)(gu_p + gr * ulong(kw)))[wi >> 1u];
                uint2 uw2 = ((device const uint2*)(gu_p + ur * ulong(kw)))[wi >> 1u];
                uint gws[2] = {gw2.x, gw2.y};
                uint uws[2] = {uw2.x, uw2.y};
                #pragma unroll
                for (uint wj = 0u; wj < 2u; ++wj) {
                    uint gw = gws[wj];
                    uint uw = uws[wj];
                    ushort4 ga = ushort4((gw&0xfu)|0x6400u, ((gw>>4u)&0xfu)|0x6400u, ((gw>>8u)&0xfu)|0x6400u, ((gw>>12u)&0xfu)|0x6400u);
                    ushort4 gb = ushort4(((gw>>16u)&0xfu)|0x6400u, ((gw>>20u)&0xfu)|0x6400u, ((gw>>24u)&0xfu)|0x6400u, (gw>>28u)|0x6400u);
                    ushort4 ua = ushort4((uw&0xfu)|0x6400u, ((uw>>4u)&0xfu)|0x6400u, ((uw>>8u)&0xfu)|0x6400u, ((uw>>12u)&0xfu)|0x6400u);
                    ushort4 ub = ushort4(((uw>>16u)&0xfu)|0x6400u, ((uw>>20u)&0xfu)|0x6400u, ((uw>>24u)&0xfu)|0x6400u, (uw>>28u)|0x6400u);
                    sg4[wj * 2u]      = bfloat4((as_type<half4>(ga) - half4(1032.0h)) * gsc);
                    sg4[wj * 2u + 1u] = bfloat4((as_type<half4>(gb) - half4(1032.0h)) * gsc);
                    su4[wj * 2u]      = bfloat4((as_type<half4>(ua) - half4(1032.0h)) * usc);
                    su4[wj * 2u + 1u] = bfloat4((as_type<half4>(ub) - half4(1032.0h)) * usc);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) { sg4[j] = bfloat4(0.0bf); su4[j] = bfloat4(0.0bf); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tG, cg);
            op.run(tA, tU, cu);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < cg.get_capacity(); ++i) {
            if (cg.is_valid_element(i)) {
                auto ix = cg.get_multidimensional_index(i);
                uint lm = uint(ix[1]);
                uint ln = uint(ix[0]);
                if (lm < bm && n0 + ln < p.inter_dim) {
                    y[ulong(s_slot[lm]) * ulong(p.inter_dim) + ulong(n0 + ln)] =
                        bfloat(laminar_dm::swiglu_act(cg[i], cu[i], p.swiglu_limit));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <uint BM>
static inline void moe_int4_dn_csr_m4_impl(
    device const bfloat* h,
    device const uint* dn_p,
    device const bfloat* dn_s,
    device const uint* uniq,
    device const uint* offs,
    device const uint* srt,
    device const uint* num_u,
    device bfloat* y,
    threadgroup bfloat* s_h,
    threadgroup bfloat* s_w,
    threadgroup uint* s_slot,
    laminar_dm::MoeInt4DnParams p,
    uint2 tgid,
    uint tid
) {
    uint u = tgid.y;
    if (u >= num_u[0]) return;
    uint lo = offs[u], hi = offs[u + 1u];
    uint cnt = hi - lo;
    uint n0 = tgid.x * 32u;
    if (cnt == 0u || n0 >= p.hidden_dim) return;
    uint eid = uniq[u];
    if (eid >= p.num_experts) return;
    uint kw = p.inter_dim >> 3u;
    uint kg = (p.inter_dim + 127u) >> 7u;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, 32u, 64u, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_h, dextents<int, 2>(64, BM));
    auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_w, dextents<int, 2>(64, 32));

    uint wr_l = tid >> 2u;
    uint wc_l = (tid & 3u) * 16u;
    uint col_g = n0 + wr_l;
    bool col_ok = col_g < p.hidden_dim;
    ulong dr = ulong(eid) * ulong(p.hidden_dim) + ulong(col_ok ? col_g : 0u);
    constexpr uint REPS = BM / 16u;

    for (uint ti = 0u; ti < cnt; ti += BM) {
        uint bm = min(BM, cnt - ti);
        if (tid < BM) s_slot[tid] = (tid < bm) ? srt[lo + ti + tid] : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto cc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cc.get_capacity(); ++i) if (cc.is_valid_element(i)) cc[i] = 0.0f;
        for (uint k0 = 0u; k0 < p.inter_dim; k0 += 64u) {
            #pragma unroll
            for (uint rep = 0u; rep < REPS; ++rep) {
                uint r = (tid >> 3u) + rep * 16u;
                uint c = (tid & 7u) * 8u;
                threadgroup bfloat4* sh4 = (threadgroup bfloat4*)(&s_h[r * 64u + c]);
                if (r < bm && k0 + c < p.inter_dim) {
                    device const bfloat4* hp = (device const bfloat4*)(h + ulong(s_slot[r]) * ulong(p.inter_dim) + ulong(k0 + c));
                    sh4[0] = hp[0]; sh4[1] = hp[1];
                } else {
                    sh4[0] = bfloat4(0.0bf); sh4[1] = bfloat4(0.0bf);
                }
            }
            threadgroup bfloat4* sw4 = (threadgroup bfloat4*)(&s_w[wr_l * 64u + wc_l]);
            uint kc = k0 + wc_l;
            if (col_ok && kc < p.inter_dim) {
                uint wi = kc >> 3u;
                uint grp = kc >> 7u;
                half dsc = half(float(dn_s[dr * ulong(kg) + ulong(grp)]));
                uint2 dw2 = ((device const uint2*)(dn_p + dr * ulong(kw)))[wi >> 1u];
                uint dws[2] = {dw2.x, dw2.y};
                #pragma unroll
                for (uint wj = 0u; wj < 2u; ++wj) {
                    uint dw = dws[wj];
                    ushort4 da = ushort4((dw&0xfu)|0x6400u, ((dw>>4u)&0xfu)|0x6400u, ((dw>>8u)&0xfu)|0x6400u, ((dw>>12u)&0xfu)|0x6400u);
                    ushort4 db = ushort4(((dw>>16u)&0xfu)|0x6400u, ((dw>>20u)&0xfu)|0x6400u, ((dw>>24u)&0xfu)|0x6400u, (dw>>28u)|0x6400u);
                    sw4[wj * 2u]      = bfloat4((as_type<half4>(da) - half4(1032.0h)) * dsc);
                    sw4[wj * 2u + 1u] = bfloat4((as_type<half4>(db) - half4(1032.0h)) * dsc);
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) sw4[j] = bfloat4(0.0bf);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        #pragma clang loop unroll(full)
        for (int i = 0; i < cc.get_capacity(); ++i) {
            if (cc.is_valid_element(i)) {
                auto ix = cc.get_multidimensional_index(i);
                uint lm = uint(ix[1]);
                uint ln = uint(ix[0]);
                if (lm < bm && n0 + ln < p.hidden_dim) {
                    y[ulong(s_slot[lm]) * ulong(p.hidden_dim) + ulong(n0 + ln)] = bfloat(cc[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_gu_csr_m4(
    device const bfloat* x [[buffer(0)]],
    device const uint* gu_p [[buffer(1)]],
    device const bfloat* gu_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_dm::MoeInt4GuParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_x[16 * 64], s_wg[32 * 64], s_wu[32 * 64];
    threadgroup uint s_slot[16];
    moe_int4_gu_csr_m4_impl<16u>(x, gu_p, gu_s, uniq, offs, srt, num_u, y, s_x, s_wg, s_wu, s_slot, p, tgid, tid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_gu_csr_m4_32(
    device const bfloat* x [[buffer(0)]],
    device const uint* gu_p [[buffer(1)]],
    device const bfloat* gu_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_dm::MoeInt4GuParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_x[32 * 64], s_wg[32 * 64], s_wu[32 * 64];
    threadgroup uint s_slot[32];
    moe_int4_gu_csr_m4_impl<32u>(x, gu_p, gu_s, uniq, offs, srt, num_u, y, s_x, s_wg, s_wu, s_slot, p, tgid, tid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_dn_csr_m4(
    device const bfloat* h [[buffer(0)]],
    device const uint* dn_p [[buffer(1)]],
    device const bfloat* dn_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_dm::MoeInt4DnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_h[16 * 64], s_w[32 * 64];
    threadgroup uint s_slot[16];
    moe_int4_dn_csr_m4_impl<16u>(h, dn_p, dn_s, uniq, offs, srt, num_u, y, s_h, s_w, s_slot, p, tgid, tid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_int4_g128_dn_csr_m4_32(
    device const bfloat* h [[buffer(0)]],
    device const uint* dn_p [[buffer(1)]],
    device const bfloat* dn_s [[buffer(2)]],
    device const uint* uniq [[buffer(3)]],
    device const uint* offs [[buffer(4)]],
    device const uint* srt [[buffer(5)]],
    device const uint* num_u [[buffer(6)]],
    device bfloat* y [[buffer(7)]],
    constant laminar_dm::MoeInt4DnParams& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat s_h[32 * 64], s_w[32 * 64];
    threadgroup uint s_slot[32];
    moe_int4_dn_csr_m4_impl<32u>(h, dn_p, dn_s, uniq, offs, srt, num_u, y, s_h, s_w, s_slot, p, tgid, tid);
}
";
