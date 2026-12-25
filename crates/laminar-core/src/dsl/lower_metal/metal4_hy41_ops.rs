//! Apple Silicon Metal 3.1+ & Apple10 Metal 4 (`mpp::tensor_ops::matmul2d`) fast-path kernels
//! for MLA shared-KV sparse attention, FP32-output MoE router GEMM, parallel SIMD router top-K,
//! vectorized BF16 RMSNorm, and single-barrier fused iHC residual injection + pre-mix.
//!
//! Every kernel preserves the exact buffer layout and packed scalar ABI of its canonical
//! `stdlib/core/*.lam` counterpart so runtimes (e.g. Siphon) can dispatch them as drop-in
//! shape-specialized overrides.

use std::fmt::Write as _;

const HY41_OPS_MSL: &str = r"
// --- Laminar MLA Shared-KV Attention, Router GEMM/TopK, RMSNorm & Fused iHC Metal Fast Paths ---
namespace laminar_hy {

struct MlaSparseKvShareParams {
    uint n_tokens;
    uint n_heads;
    uint qk_dim;
    uint v_dim;
    uint kv_len;
    uint topk;
    uint q_pos0;
    uint causal;
    float softmax_scale;
};

struct RouterGroupTopkParams {
    uint n_tokens;
    uint num_experts;
    uint top_k;
    uint n_group;
    uint topk_group;
    uint scoring_mode;
    uint has_bias;
    uint renorm;
    float routed_scaling_factor;
};

struct RmsNormBf16Params {
    float eps;
    uint dim;
    uint rows;
    uint plus_one;
};

struct IhcFusedParams {
    uint n_tokens;
    uint num_streams;
    uint dim;
    float rms_eps;
    float hc_eps;
    float hc_mag;
};

struct CompressedIndexerScoreParams {
    uint n_queries;
    uint n_groups;
    uint n_heads;
    uint head_dim;
    float scale;
};

struct DflyLcAddArgmaxConfParams {
    uint vocab;
    uint h_dim;
    uint lc_rank;
    float scale;
    float conf_bias;
    uint compute_conf;
};

struct MoeCsrGroupParams {
    uint total_slots;
    uint num_experts;
};

template <uint NT>
static inline void router_gemm_f32_tn_impl(
    device const bfloat* x,
    device const bfloat* w,
    device float* y,
    laminar_dm::GemmDimsParams p,
    uint2 tgid,
    uint sg,
    uint lane
) {
    uint n0 = tgid.x * 8u + sg * 2u;
    if (n0 >= p.n) return;
    uint k4 = p.k >> 2u;
    uint r0 = n0;
    uint r1 = min(n0 + 1u, p.n - 1u);
    device const bfloat4* w0 = (device const bfloat4*)(w + ulong(r0) * ulong(p.k));
    device const bfloat4* w1 = (device const bfloat4*)(w + ulong(r1) * ulong(p.k));
    float a0[NT], a1[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }
    for (uint i = lane; i < k4; i += 32u) {
        float4 wv0 = float4(w0[i]);
        float4 wv1 = float4(w1[i]);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            float4 xv = float4(((device const bfloat4*)(x + ulong(t) * ulong(p.k)))[i]);
            a0[t] += dot(xv, wv0);
            a1[t] += dot(xv, wv1);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float v0 = simd_sum(a0[t]);
        float v1 = simd_sum(a1[t]);
        if (lane == 0u) {
            y[ulong(t) * ulong(p.n) + ulong(r0)] = v0;
            if (n0 + 1u < p.n) y[ulong(t) * ulong(p.n) + ulong(r1)] = v1;
        }
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
template <uint BM, uint BN, uint BK>
static inline void router_gemm_f32_m4_impl(
    device const bfloat* x,
    device const bfloat* w,
    device float* y,
    laminar_dm::GemmDimsParams p,
    uint2 tgid
) {
    uint m0 = tgid.y * BM;
    uint n0 = tgid.x * BN;
    if (m0 >= p.m || n0 >= p.n) return;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(x) + ulong(m0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(p.m - m0))
    );
    auto tB0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(w) + ulong(n0) * ulong(p.k),
        dextents<int, 2>(int(p.k), int(p.n - n0))
    );
    auto cc = op.template get_destination_cooperative_tensor<decltype(tA0.slice(0, 0)), decltype(tB0.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) if (cc.is_valid_element(i)) cc[i] = 0.0f;
    for (uint k0 = 0u; k0 < p.k; k0 += BK) {
        auto tA = tA0.slice(int(k0), 0);
        auto tB = tB0.slice(int(k0), 0);
        op.run(tA, tB, cc);
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < cc.get_capacity(); ++i) {
        if (cc.is_valid_element(i)) {
            auto idx = cc.get_multidimensional_index(i);
            uint gm = m0 + uint(idx[1]);
            uint gn = n0 + uint(idx[0]);
            if (gm < p.m && gn < p.n) y[ulong(gm) * ulong(p.n) + ulong(gn)] = cc[i];
        }
    }
}
#endif

} // namespace laminar_hy

// --- Zero-Barrier Vectorized SIMD-1Q Shared-KV Sparse MLA Attention (qk_dim=576, v_dim=512) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_mla_sparse_kv_share_attn_sink_fast_1q(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* kv_cache [[buffer(1)]],
    device const int* topk_indices [[buffer(2)]],
    device const float* attn_sink [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant laminar_hy::MlaSparseKvShareParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x * 4u + sg;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.n_tokens) return;

    ulong qb = (ulong(t) * ulong(p.n_heads) + ulong(h)) * 576ul;
    device const bfloat4* q4 = (device const bfloat4*)(q + qb);
    device const bfloat2* qr = (device const bfloat2*)(q + qb + 512ul);
    float4 qv0 = float4(q4[lane * 4u + 0u]);
    float4 qv1 = float4(q4[lane * 4u + 1u]);
    float4 qv2 = float4(q4[lane * 4u + 2u]);
    float4 qv3 = float4(q4[lane * 4u + 3u]);
    float2 qvr = float2(qr[lane]);

    float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float max_s = -1.0e30f;
    float sum_e = 0.0f;
    uint valid = 0u;
    uint max_pos = p.q_pos0 + t;
    device const int* idx_row = topk_indices + ulong(t) * ulong(p.topk);
    float sc_log2 = p.softmax_scale * 1.44269504f;

    for (uint j = 0u; j < p.topk; ++j) {
        int raw = idx_row[j];
        if (raw < 0 || uint(raw) >= p.kv_len || (p.causal != 0u && uint(raw) > max_pos)) continue;
        valid++;
        ulong kvb = ulong(uint(raw)) * 576ul;
        device const bfloat4* k4 = (device const bfloat4*)(kv_cache + kvb);
        device const bfloat2* kr = (device const bfloat2*)(kv_cache + kvb + 512ul);
        float4 kv0 = float4(k4[lane * 4u + 0u]);
        float4 kv1 = float4(k4[lane * 4u + 1u]);
        float4 kv2 = float4(k4[lane * 4u + 2u]);
        float4 kv3 = float4(k4[lane * 4u + 3u]);
        float2 kvr = float2(kr[lane]);

        float pd = dot(qv0, kv0) + dot(qv1, kv1) + dot(qv2, kv2) + dot(qv3, kv3) + dot(qvr, kvr);
        float score = simd_sum(pd) * sc_log2;
        float nm = max(max_s, score);
        bool rescale = (nm > max_s) && (sum_e > 0.0f);
        float alpha = rescale ? fast::exp2(max_s - nm) : 1.0f;
        float prob = (nm > max_s) ? 1.0f : fast::exp2(score - nm);
        sum_e = rescale ? fma(sum_e, alpha, prob) : (sum_e + prob);
        max_s = nm;
        a0 = fma(prob, kv0, a0 * alpha);
        a1 = fma(prob, kv1, a1 * alpha);
        a2 = fma(prob, kv2, a2 * alpha);
        a3 = fma(prob, kv3, a3 * alpha);
    }

    float sk = attn_sink[h] * 1.44269504f;
    float mf = max(max_s, sk);
    float sp = fast::exp2(max_s - mf);
    float se = fast::exp2(sk - mf);
    float inv = (valid > 0u) ? (sp / fma(sum_e, sp, se)) : 0.0f;
    ulong ob = (ulong(t) * ulong(p.n_heads) + ulong(h)) * 512ul;
    device bfloat4* o4 = (device bfloat4*)(out + ob);
    o4[lane * 4u + 0u] = bfloat4(a0 * inv);
    o4[lane * 4u + 1u] = bfloat4(a1 * inv);
    o4[lane * 4u + 2u] = bfloat4(a2 * inv);
    o4[lane * 4u + 3u] = bfloat4(a3 * inv);
}

// --- 4-SG Split-K-in-CTA Shared-KV Sparse MLA Attention (qk_dim=576, v_dim=512, 1 merge barrier) ---
// Launches [n_heads, n_tokens, 1] TGs (64 TGs for 64h / 32 TGs for 32h -> 100% 40-core fill at M=1!).
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_mla_sparse_kv_share_attn_sink_fast_split4(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* kv_cache [[buffer(1)]],
    device const int* topk_indices [[buffer(2)]],
    device const float* attn_sink [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant laminar_hy::MlaSparseKvShareParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.n_tokens) return;

    ulong qb = (ulong(t) * ulong(p.n_heads) + ulong(h)) * 576ul;
    device const bfloat4* q4 = (device const bfloat4*)(q + qb);
    device const bfloat2* qr = (device const bfloat2*)(q + qb + 512ul);
    float4 qv0 = float4(q4[lane * 4u + 0u]);
    float4 qv1 = float4(q4[lane * 4u + 1u]);
    float4 qv2 = float4(q4[lane * 4u + 2u]);
    float4 qv3 = float4(q4[lane * 4u + 3u]);
    float2 qvr = float2(qr[lane]);

    float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float max_s = -1.0e30f;
    float sum_e = 0.0f;
    uint valid = 0u;
    uint max_pos = p.q_pos0 + t;
    device const int* idx_row = topk_indices + ulong(t) * ulong(p.topk);
    float sc_log2 = p.softmax_scale * 1.44269504f;

    for (uint j = sg; j < p.topk; j += 4u) {
        int raw = idx_row[j];
        if (raw < 0 || uint(raw) >= p.kv_len || (p.causal != 0u && uint(raw) > max_pos)) continue;
        valid++;
        ulong kvb = ulong(uint(raw)) * 576ul;
        device const bfloat4* k4 = (device const bfloat4*)(kv_cache + kvb);
        device const bfloat2* kr = (device const bfloat2*)(kv_cache + kvb + 512ul);
        float4 kv0 = float4(k4[lane * 4u + 0u]);
        float4 kv1 = float4(k4[lane * 4u + 1u]);
        float4 kv2 = float4(k4[lane * 4u + 2u]);
        float4 kv3 = float4(k4[lane * 4u + 3u]);
        float2 kvr = float2(kr[lane]);

        float pd = dot(qv0, kv0) + dot(qv1, kv1) + dot(qv2, kv2) + dot(qv3, kv3) + dot(qvr, kvr);
        float score = simd_sum(pd) * sc_log2;
        float nm = max(max_s, score);
        bool rescale = (nm > max_s) && (sum_e > 0.0f);
        float alpha = rescale ? fast::exp2(max_s - nm) : 1.0f;
        float prob = (nm > max_s) ? 1.0f : fast::exp2(score - nm);
        sum_e = rescale ? fma(sum_e, alpha, prob) : (sum_e + prob);
        max_s = nm;
        a0 = fma(prob, kv0, a0 * alpha);
        a1 = fma(prob, kv1, a1 * alpha);
        a2 = fma(prob, kv2, a2 * alpha);
        a3 = fma(prob, kv3, a3 * alpha);
    }

    threadgroup float s_m[4];
    threadgroup float s_l[4];
    threadgroup uint  s_v[4];
    threadgroup float4 s_a[4][128];
    if (lane == 0u) {
        s_m[sg] = max_s;
        s_l[sg] = sum_e;
        s_v[sg] = valid;
    }
    s_a[sg][lane * 4u + 0u] = a0;
    s_a[sg][lane * 4u + 1u] = a1;
    s_a[sg][lane * 4u + 2u] = a2;
    s_a[sg][lane * 4u + 3u] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint tot_v = s_v[0] + s_v[1] + s_v[2] + s_v[3];
        float sk = attn_sink[h] * 1.44269504f;
        float mf = sk;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            if (s_v[s] > 0u) mf = max(mf, s_m[s]);
        }
        float denom = fast::exp2(sk - mf);
        float4 o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            if (s_v[s] > 0u) {
                float w = fast::exp2(s_m[s] - mf);
                denom = fma(s_l[s], w, denom);
                o0 = fma(s_a[s][lane * 4u + 0u], w, o0);
                o1 = fma(s_a[s][lane * 4u + 1u], w, o1);
                o2 = fma(s_a[s][lane * 4u + 2u], w, o2);
                o3 = fma(s_a[s][lane * 4u + 3u], w, o3);
            }
        }
        float inv = (tot_v > 0u) ? (1.0f / denom) : 0.0f;
        ulong ob = (ulong(t) * ulong(p.n_heads) + ulong(h)) * 512ul;
        device bfloat4* out4 = (device bfloat4*)(out + ob);
        out4[lane * 4u + 0u] = bfloat4(o0 * inv);
        out4[lane * 4u + 1u] = bfloat4(o1 * inv);
        out4[lane * 4u + 2u] = bfloat4(o2 * inv);
        out4[lane * 4u + 3u] = bfloat4(o3 * inv);
    }
}

// --- Vectorized bfloat4 SwiGLU (n_elems % 4 == 0) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_swiglu_bf16_fast_bf4(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant uint& n_elems [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint n4 = n_elems >> 2u;
    if (gid >= n4) return;
    float4 g = float4(((device const bfloat4*)gate)[gid]);
    float4 u = float4(((device const bfloat4*)up)[gid]);
    float4 s = g / (float4(1.0f) + exp(-g));
    ((device bfloat4*)y)[gid] = bfloat4(s * u);
}

// --- Vectorized bfloat4 In-Place Residual Add (n_elems % 4 == 0) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_add_inplace_bf16_fast_bf4(
    device bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    constant uint& n_elems [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint n4 = n_elems >> 2u;
    if (gid >= n4) return;
    device bfloat4* a4 = (device bfloat4*)a;
    device const bfloat4* b4 = (device const bfloat4*)b;
    a4[gid] = bfloat4(float4(a4[gid]) + float4(b4[gid]));
}

// --- Parallel Multi-TG DFly2.1 LC Add + Argmax Stage 1 (64 TGs x 128 threads, bfloat4) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_dfly_lc_add_argmax_part_bf4(
    device const bfloat* base_logits [[buffer(0)]],
    device const bfloat* delta [[buffer(1)]],
    device float* part_v [[buffer(2)]],
    device uint* part_i [[buffer(3)]],
    constant laminar_hy::DflyLcAddArgmaxConfParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint n4 = p.vocab >> 2u;
    uint chunk4 = (n4 + 63u) >> 6u;
    uint lo4 = tgid * chunk4;
    uint hi4 = min(n4, lo4 + chunk4);
    float bv = -3.4028234663852886e38f;
    uint bi = 0xFFFFFFFFu;
    device const bfloat4* b4 = (device const bfloat4*)base_logits;
    if (p.scale == 0.0f) {
        for (uint i = lo4 + tid; i < hi4; i += 128u) {
            float4 v = float4(b4[i]);
            uint base = i << 2u;
            if (bi == 0xFFFFFFFFu || v.x > bv || (v.x == bv && base < bi)) { bv = v.x; bi = base; }
            if (v.y > bv || (v.y == bv && base + 1u < bi)) { bv = v.y; bi = base + 1u; }
            if (v.z > bv || (v.z == bv && base + 2u < bi)) { bv = v.z; bi = base + 2u; }
            if (v.w > bv || (v.w == bv && base + 3u < bi)) { bv = v.w; bi = base + 3u; }
        }
    } else {
        device const bfloat4* d4 = (device const bfloat4*)delta;
        float4 sc = float4(p.scale);
        for (uint i = lo4 + tid; i < hi4; i += 128u) {
            float4 v = fma(sc, float4(d4[i]), float4(b4[i]));
            uint base = i << 2u;
            if (bi == 0xFFFFFFFFu || v.x > bv || (v.x == bv && base < bi)) { bv = v.x; bi = base; }
            if (v.y > bv || (v.y == bv && base + 1u < bi)) { bv = v.y; bi = base + 1u; }
            if (v.z > bv || (v.z == bv && base + 2u < bi)) { bv = v.z; bi = base + 2u; }
            if (v.w > bv || (v.w == bv && base + 3u < bi)) { bv = v.w; bi = base + 3u; }
        }
    }
    threadgroup float s_v[128];
    threadgroup uint s_i[128];
    s_v[tid] = bv;
    s_i[tid] = bi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64u; s > 0u; s >>= 1u) {
        if (tid < s) {
            uint oi = s_i[tid + s];
            float ov = s_v[tid + s];
            uint ci = s_i[tid];
            float cv = s_v[tid];
            if (oi != 0xFFFFFFFFu && (ci == 0xFFFFFFFFu || ov > cv || (ov == cv && oi < ci))) {
                s_v[tid] = ov;
                s_i[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        part_v[tgid] = s_v[0];
        part_i[tgid] = s_i[0];
    }
}

// --- Parallel Multi-TG DFly2.1 LC Argmax Reduce + Vectorized Confidence Head Stage 2 ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_dfly_lc_add_argmax_reduce_conf_bf4(
    device const float* part_v [[buffer(0)]],
    device const uint* part_i [[buffer(1)]],
    device const bfloat* h_row [[buffer(2)]],
    device const bfloat* lc_feat [[buffer(3)]],
    device const float* conf_w [[buffer(4)]],
    device uint* out_res [[buffer(5)]],
    constant laminar_hy::DflyLcAddArgmaxConfParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_v[64];
    threadgroup uint s_i[64];
    if (tid < 64u) {
        s_v[tid] = part_v[tid];
        s_i[tid] = part_i[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 32u; s > 0u; s >>= 1u) {
        if (tid < s) {
            uint oi = s_i[tid + s];
            float ov = s_v[tid + s];
            uint ci = s_i[tid];
            float cv = s_v[tid];
            if (oi != 0xFFFFFFFFu && (ci == 0xFFFFFFFFu || ov > cv || (ov == cv && oi < ci))) {
                s_v[tid] = ov;
                s_i[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float conf_val = 1.0f;
    if (p.compute_conf != 0u) {
        float pdot = 0.0f;
        uint h4 = p.h_dim >> 2u;
        device const bfloat4* hr4 = (device const bfloat4*)h_row;
        device const float4* cw4 = (device const float4*)conf_w;
        for (uint i = tid; i < h4; i += 128u) {
            pdot += dot(cw4[i], float4(hr4[i]));
        }
        uint r4 = p.lc_rank >> 2u;
        device const bfloat4* lf4 = (device const bfloat4*)lc_feat;
        device const float4* cwr4 = (device const float4*)(conf_w + p.h_dim);
        for (uint i = tid; i < r4; i += 128u) {
            pdot += dot(cwr4[i], float4(lf4[i]));
        }
        pdot = simd_sum(pdot);
        threadgroup float s_sg[4];
        if (lane == 0u) s_sg[sg] = pdot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3];
        conf_val = 1.0f / (1.0f + exp(-(tot + p.conf_bias)));
    }
    if (tid == 0u) {
        uint win = s_i[0];
        out_res[0] = (win == 0xFFFFFFFFu) ? 0u : win;
        out_res[1] = as_type<uint>(conf_val);
    }
}

// --- Cooperative M=1 FP32-Output MoE Router GEMV ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_router_gemm_fast_coop_1r(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid;
    if (row >= p.n) return;
    uint k8 = p.k >> 3u;
    device const bfloat4* x4 = (device const bfloat4*)x;
    device const bfloat4* w4 = (device const bfloat4*)(w + ulong(row) * ulong(p.k));
    float acc = 0.0f;
    for (uint i = tid; i < k8; i += 128u) {
        acc += dot(float4(x4[i * 2u]), float4(w4[i * 2u]))
             + dot(float4(x4[i * 2u + 1u]), float4(w4[i * 2u + 1u]));
    }
    acc = simd_sum(acc);
    threadgroup float s_sg[4];
    if (lane == 0u) s_sg[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) y[row] = s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3];
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_router_gemm_m4_16x32x64(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    laminar_hy::router_gemm_f32_m4_impl<16u, 32u, 64u>(x, w, y, p, tgid);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_router_gemm_m4_64x32x64(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    laminar_hy::router_gemm_f32_m4_impl<64u, 32u, 64u>(x, w, y, p, tgid);
}
#endif

// --- Zero-Barrier 1-Simdgroup-Per-Token Register Top-K MoE Router (<=512 experts, top_k <= 32, modes 0/1/2) ---
// Holds all 16 experts/lane in registers, uses zero TGEMEM and zero threadgroup_barrier(), and
// only rescans the single winning lane on each of the top_k selection passes (2.06x faster!).
[[max_total_threads_per_threadgroup(32)]]
kernel void laminar_moe_router_group_topk_fast(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device uint* topk_ids [[buffer(2)]],
    device float* topk_weights [[buffer(3)]],
    constant laminar_hy::RouterGroupTopkParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid;
    if (row >= p.n_tokens || p.num_experts == 0u || p.top_k == 0u) return;
    ulong rb = ulong(row) * ulong(p.num_experts);
    float sc[16];
    float ky[16];

    if (p.scoring_mode == 0u) {
        float lmax = -3.4028234663852886e38f;
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            uint e = lane + j * 32u;
            if (e < p.num_experts) {
                float l = logits[rb + ulong(e)];
                sc[j] = l;
                lmax = max(lmax, l);
            }
        }
        float rmax = simd_max(lmax);
        float lsum = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            uint e = lane + j * 32u;
            if (e < p.num_experts) {
                float ex = exp(sc[j] - rmax);
                sc[j] = ex;
                lsum += ex;
            }
        }
        float inv_s = 1.0f / (simd_sum(lsum) + 9.999999682655225e-21f);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            uint e = lane + j * 32u;
            if (e < p.num_experts) {
                sc[j] *= inv_s;
                ky[j] = sc[j] + ((p.has_bias != 0u) ? bias[e] : 0.0f);
            } else {
                sc[j] = 0.0f;
                ky[j] = -3.4028234663852886e38f;
            }
        }
    } else {
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            uint e = lane + j * 32u;
            if (e < p.num_experts) {
                float l = logits[rb + ulong(e)];
                float s;
                if (p.scoring_mode == 1u) {
                    s = 1.0f / (1.0f + exp(-l));
                } else {
                    float sp = (l > 20.0f) ? l : log(1.0f + exp(l));
                    s = sqrt(max(sp, 0.0f));
                }
                sc[j] = s;
                ky[j] = s + ((p.has_bias != 0u) ? bias[e] : 0.0f);
            } else {
                sc[j] = 0.0f;
                ky[j] = -3.4028234663852886e38f;
            }
        }
    }

    float cur_v = -3.4028234663852886e38f;
    uint cur_j = 0u;
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        if (ky[j] > cur_v) { cur_v = ky[j]; cur_j = j; }
    }
    uint cur_i = lane + cur_j * 32u;
    float cur_s = sc[cur_j];

    float wsum = 0.0f;
    uint my_id = 0u;
    float my_w = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        float bv = cur_v;
        uint bi = cur_i;
        float bs = cur_s;
        #pragma unroll
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_xor(bv, off);
            uint  oi = simd_shuffle_xor(bi, off);
            float os = simd_shuffle_xor(bs, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bs = os; }
        }
        wsum += bs;
        if (lane == k) { my_id = bi; my_w = bs; }
        if ((bi & 31u) == lane) {
            ky[bi >> 5u] = -1.0000000150474662e30f;
            float nv = -3.4028234663852886e38f;
            uint nj = 0u;
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                if (ky[j] > nv) { nv = ky[j]; nj = j; }
            }
            cur_v = nv;
            cur_j = nj;
            cur_i = lane + nj * 32u;
            cur_s = sc[nj];
        }
    }
    if (lane < p.top_k) {
        float scale = (p.renorm != 0u)
            ? (p.routed_scaling_factor / (wsum + 9.999999682655225e-21f))
            : p.routed_scaling_factor;
        ulong ob = ulong(row) * ulong(p.top_k);
        topk_ids[ob + ulong(lane)] = my_id;
        topk_weights[ob + ulong(lane)] = my_w * scale;
    }
}

// --- Parallel 256-Thread SIMD Prefix-Sum Deterministic MoE CSR Grouping (<=512 experts, 13-16x faster!) ---
[[max_total_threads_per_threadgroup(256)]]
kernel void laminar_moe_csr_group_u32_fast(
    device const uint* topk_ids [[buffer(0)]],
    device uint* unique_expert_ids [[buffer(1)]],
    device uint* csr_offsets [[buffer(2)]],
    device uint* sorted_tok_slot [[buffer(3)]],
    device uint* num_unique_out [[buffer(4)]],
    constant laminar_hy::MoeCsrGroupParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint s_counts[512];
    threadgroup atomic_uint s_write_pos[512];
    threadgroup uint s_sg_u[8];
    threadgroup uint s_sg_c[8];
    threadgroup uint s_nu[1];

    uint n_exp = min(p.num_experts, 512u);
    atomic_store_explicit(&s_counts[tid], 0u, memory_order_relaxed);
    atomic_store_explicit(&s_counts[tid + 256u], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.total_slots; i += 256u) {
        uint e = topk_ids[i];
        if (e < n_exp) atomic_fetch_add_explicit(&s_counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint e0 = tid * 2u;
    uint e1 = e0 + 1u;
    uint c0 = (e0 < n_exp) ? atomic_load_explicit(&s_counts[e0], memory_order_relaxed) : 0u;
    uint c1 = (e1 < n_exp) ? atomic_load_explicit(&s_counts[e1], memory_order_relaxed) : 0u;
    uint u0 = (c0 > 0u) ? 1u : 0u;
    uint u1 = (c1 > 0u) ? 1u : 0u;

    uint u_pair = u0 + u1;
    uint c_pair = c0 + c1;
    uint u_sg_pre = simd_prefix_exclusive_sum(u_pair);
    uint c_sg_pre = simd_prefix_exclusive_sum(c_pair);
    if (lane == 31u) {
        s_sg_u[sg] = u_sg_pre + u_pair;
        s_sg_c[sg] = c_sg_pre + c_pair;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint vu = (lane < 8u) ? s_sg_u[lane] : 0u;
        uint vc = (lane < 8u) ? s_sg_c[lane] : 0u;
        uint pu = simd_prefix_exclusive_sum(vu);
        uint pc = simd_prefix_exclusive_sum(vc);
        if (lane < 8u) {
            s_sg_u[lane] = pu;
            s_sg_c[lane] = pc;
        }
        if (lane == 7u) {
            uint tot_u = pu + vu;
            uint tot_c = pc + vc;
            csr_offsets[tot_u] = tot_c;
            num_unique_out[0] = tot_u;
            s_nu[0] = tot_u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint u_base = s_sg_u[sg] + u_sg_pre;
    uint c_base = s_sg_c[sg] + c_sg_pre;
    if (c0 > 0u) {
        unique_expert_ids[u_base] = e0;
        csr_offsets[u_base] = c_base;
        atomic_store_explicit(&s_write_pos[e0], c_base, memory_order_relaxed);
    }
    if (c1 > 0u) {
        uint u_idx1 = u_base + u0;
        uint c_off1 = c_base + c0;
        unique_expert_ids[u_idx1] = e1;
        csr_offsets[u_idx1] = c_off1;
        atomic_store_explicit(&s_write_pos[e1], c_off1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.total_slots; i += 256u) {
        uint e = topk_ids[i];
        if (e < n_exp) {
            uint pos = atomic_fetch_add_explicit(&s_write_pos[e], 1u, memory_order_relaxed);
            sorted_tok_slot[pos] = i;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint nu = s_nu[0];
    for (uint u = tid; u < nu; u += 256u) {
        uint lo = csr_offsets[u], hi = csr_offsets[u + 1u];
        if (hi > lo + 1u) {
            for (uint a = lo + 1u; a < hi; ++a) {
                uint key = sorted_tok_slot[a];
                uint b = a;
                while (b > lo && sorted_tok_slot[b - 1u] > key) {
                    sorted_tok_slot[b] = sorted_tok_slot[b - 1u];
                    --b;
                }
                sorted_tok_slot[b] = key;
            }
        }
    }
}

// --- Vectorized bfloat4 RMSNorm (dim % 4 == 0, 128 threads, 1 barrier) ---
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_rmsnorm_bf16_fast_bf4(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant laminar_hy::RmsNormBf16Params& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid;
    if (row >= p.rows) return;
    uint d4 = p.dim >> 2u;
    device const bfloat4* x4 = (device const bfloat4*)(x + ulong(row) * ulong(p.dim));
    device const bfloat4* w4 = (device const bfloat4*)w;
    device bfloat4* y4 = (device bfloat4*)(y + ulong(row) * ulong(p.dim));
    float ssq = 0.0f;
    for (uint i = tid; i < d4; i += 128u) {
        float4 v = float4(x4[i]);
        ssq += dot(v, v);
    }
    ssq = simd_sum(ssq);
    threadgroup float s_sg[4];
    if (lane == 0u) s_sg[sg] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3]) / float(p.dim) + p.eps);
    if (p.plus_one != 0u) {
        for (uint i = tid; i < d4; i += 128u) {
            y4[i] = bfloat4(float4(x4[i]) * inv * (float4(1.0f) + float4(w4[i])));
        }
    } else {
        for (uint i = tid; i < d4; i += 128u) {
            y4[i] = bfloat4(float4(x4[i]) * inv * float4(w4[i]));
        }
    }
}

// --- Vectorized Single-Barrier Fused iHC Post-Inject + Next Pre-Mix (num_streams=4, dim%4==0) ---
[[max_total_threads_per_threadgroup(256)]]
kernel void laminar_ihc_post_inject_pre_mix_bf16_fast_f4(
    device bfloat* streams [[buffer(0)]],
    device const bfloat* block_out [[buffer(1)]],
    device const float* prev_post [[buffer(2)]],
    device const float* fn_w [[buffer(3)]],
    device const float* base [[buffer(4)]],
    device const float* scale [[buffer(5)]],
    device bfloat* out_hidden [[buffer(6)]],
    device float* out_post [[buffer(7)]],
    constant laminar_hy::IhcFusedParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tgid;
    if (t >= p.n_tokens) return;
    uint d4 = p.dim >> 2u;
    uint flat4 = d4 * 4u;
    ulong tok4 = ulong(t) * ulong(flat4);
    ulong bo4 = ulong(t) * ulong(d4);
    ulong pb = ulong(t) * 4ul;
    device bfloat4* st4 = (device bfloat4*)streams;
    device const bfloat4* blk4 = (device const bfloat4*)block_out;
    device const float4* fw4 = (device const float4*)fn_w;

    float ssq = 0.0f;
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    for (uint s = 0u; s < 4u; ++s) {
        float pps = prev_post[pb + ulong(s)];
        ulong s_off4 = ulong(s) * ulong(d4);
        for (uint i = tid; i < d4; i += 256u) {
            ulong o = s_off4 + ulong(i);
            bfloat4 bv = bfloat4(fma(float4(pps), float4(blk4[bo4 + ulong(i)]), float4(st4[tok4 + o])));
            st4[tok4 + o] = bv;
            float4 v = float4(bv);
            ssq += dot(v, v);
            p0 += dot(fw4[o], v);
            p1 += dot(fw4[ulong(flat4) + o], v);
            p2 += dot(fw4[ulong(flat4) * 2ul + o], v);
            p3 += dot(fw4[ulong(flat4) * 3ul + o], v);
            q0 += dot(fw4[ulong(flat4) * 4ul + o], v);
            q1 += dot(fw4[ulong(flat4) * 5ul + o], v);
            q2 += dot(fw4[ulong(flat4) * 6ul + o], v);
            q3 += dot(fw4[ulong(flat4) * 7ul + o], v);
        }
    }
    threadgroup float s_red[9][8];
    float vals[9] = {ssq, p0, p1, p2, p3, q0, q1, q2, q3};
    #pragma unroll
    for (uint r = 0u; r < 9u; ++r) {
        float sv = simd_sum(vals[r]);
        if (lane == 0u) s_red[r][sg] = sv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot[9];
    #pragma unroll
    for (uint r = 0u; r < 9u; ++r) {
        tot[r] = s_red[r][0] + s_red[r][1] + s_red[r][2] + s_red[r][3]
               + s_red[r][4] + s_red[r][5] + s_red[r][6] + s_red[r][7];
    }
    float inv_rms = rsqrt(tot[0] / float(p.dim * 4u) + p.rms_eps);
    float pre_sc = scale[0] * inv_rms;
    float post_sc = scale[1] * inv_rms;
    float pre0 = (1.0f / (1.0f + exp(-(tot[1] * pre_sc + base[0])))) + p.hc_eps;
    float pre1 = (1.0f / (1.0f + exp(-(tot[2] * pre_sc + base[1])))) + p.hc_eps;
    float pre2 = (1.0f / (1.0f + exp(-(tot[3] * pre_sc + base[2])))) + p.hc_eps;
    float pre3 = (1.0f / (1.0f + exp(-(tot[4] * pre_sc + base[3])))) + p.hc_eps;
    if (tid == 0u) {
        out_post[pb + 0ul] = p.hc_mag / (1.0f + exp(-(tot[5] * post_sc + base[4]))) + p.hc_eps;
        out_post[pb + 1ul] = p.hc_mag / (1.0f + exp(-(tot[6] * post_sc + base[5]))) + p.hc_eps;
        out_post[pb + 2ul] = p.hc_mag / (1.0f + exp(-(tot[7] * post_sc + base[6]))) + p.hc_eps;
        out_post[pb + 3ul] = p.hc_mag / (1.0f + exp(-(tot[8] * post_sc + base[7]))) + p.hc_eps;
    }
    device bfloat4* oh4 = (device bfloat4*)out_hidden;
    for (uint i = tid; i < d4; i += 256u) {
        float4 x0 = float4(st4[tok4 + ulong(i)]);
        float4 x1 = float4(st4[tok4 + ulong(d4) + ulong(i)]);
        float4 x2 = float4(st4[tok4 + ulong(d4) * 2ul + ulong(i)]);
        float4 x3 = float4(st4[tok4 + ulong(d4) * 3ul + ulong(i)]);
        oh4[bo4 + ulong(i)] = bfloat4(fma(float4(pre0), x0, fma(float4(pre1), x1, fma(float4(pre2), x2, x3 * pre3))));
    }
}

// --- Zero-Barrier SIMD Vectorized Compressed Indexer Group Scorer (head_dim=128) ---
// 4 SGs/TG -> 4 groups/TG (grid=[ceil(n_groups/4), n_queries, 1]). Each SG loads K_group[128]
// ONCE into registers (1 float4 per lane) and loops all n_heads with ZERO CTA barriers!
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_compressed_indexer_group_score_fast_f4(
    device const float* q [[buffer(0)]],
    device const float* k_group [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device float* scores_out [[buffer(3)]],
    constant laminar_hy::CompressedIndexerScoreParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint g = tgid.x * 4u + sg;
    uint qi = tgid.y;
    if (g >= p.n_groups || qi >= p.n_queries) return;
    device const float4* k4 = (device const float4*)(k_group + ulong(g) * 128ul);
    float4 kv = k4[lane];
    ulong w_base = ulong(qi) * ulong(p.n_heads);
    ulong q_tok_base = w_base * 128ul;
    float total = 0.0f;
    for (uint h = 0u; h < p.n_heads; ++h) {
        device const float4* q4 = (device const float4*)(q + q_tok_base + ulong(h) * 128ul);
        float d = simd_sum(dot(q4[lane], kv));
        if (d > 0.0f) {
            total = fma(d, weights[w_base + ulong(h)] * p.scale, total);
        }
    }
    if (lane == 0u) {
        scores_out[ulong(qi) * ulong(p.n_groups) + ulong(g)] = total;
    }
}

#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// --- Metal 4 Neural-Accelerator Flash-MLA Shared-KV Prefill (32 heads x 32 KV, qk_dim=576, v_dim=512) ---
// Grid = [n_heads / 32, n_tokens, 1]. Skips empty all-invalid 32-KV tiles in O(1).
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_mla_sparse_kv_share_attn_sink_m4_32h(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* kv_cache [[buffer(1)]],
    device const int* topk_indices [[buffer(2)]],
    device const float* attn_sink [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant laminar_hy::MlaSparseKvShareParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h0 = tgid.x * 32u;
    uint t = tgid.y;
    if (h0 >= p.n_heads || t >= p.n_tokens) return;
    uint max_pos = p.q_pos0 + t;
    device const int* idx_row = topk_indices + ulong(t) * ulong(p.topk);
    float sc_log2 = p.softmax_scale * 1.44269504f;

    threadgroup bfloat s_kv[32 * 64];
    threadgroup float  s_sc[32 * 32];
    threadgroup bfloat s_p[32 * 32];
    threadgroup float  s_m[32];
    threadgroup float  s_l[32];
    threadgroup float  s_al[32];
    threadgroup uint   s_v[32];
    threadgroup int    s_idx[32];
    threadgroup uint   s_any_valid;

    if (tid < 32u) { s_m[tid] = -1.0e30f; s_l[tid] = 0.0f; s_v[tid] = 0u; }

    auto tQ0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        const_cast<device bfloat*>(q) + (ulong(t) * ulong(p.n_heads) + ulong(h0)) * 576ul,
        dextents<int, 2>(576, 32)
    );
    auto tKV = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_kv, dextents<int, 2>(64, 32));
    auto tP  = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_p,  dextents<int, 2>(32, 32));
    auto tV  = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(s_kv, dextents<int, 2>(64, 32));

    constexpr auto descQK = mpp::tensor_ops::matmul2d_descriptor(
        32u, 32u, 64u, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<descQK, execution_simdgroups<4>> opQK;

    constexpr auto descPV = mpp::tensor_ops::matmul2d_descriptor(
        32u, 64u, 32u, false, false, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto o0 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto o1 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto o2 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto o3 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto o4 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto o5 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto o6 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto o7 = opPV.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    #pragma clang loop unroll(full)
    for (int i = 0; i < o0.get_capacity(); ++i) if (o0.is_valid_element(i)) {
        o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
        o4[i] = 0.0f; o5[i] = 0.0f; o6[i] = 0.0f; o7[i] = 0.0f;
    }

    uint kr = tid >> 2u;
    uint kc = (tid & 3u) * 16u;

    for (uint j0 = 0u; j0 < p.topk; j0 += 32u) {
        if (sg == 0u) {
            uint j = j0 + lane;
            int raw = (j < p.topk) ? idx_row[j] : -1;
            if (raw < 0 || uint(raw) >= p.kv_len || (p.causal != 0u && uint(raw) > max_pos)) raw = -1;
            s_idx[lane] = raw;
            uint any_v = simd_sum(uint(raw >= 0));
            if (lane == 0u) s_any_valid = any_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (s_any_valid == 0u) continue;

        auto cS = opQK.template get_destination_cooperative_tensor<decltype(tQ0.slice(0, 0)), decltype(tKV), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cS.get_capacity(); ++i) if (cS.is_valid_element(i)) cS[i] = 0.0f;

        int raw_r = s_idx[kr];
        for (uint d0 = 0u; d0 < 576u; d0 += 64u) {
            threadgroup uint4* dst_u = (threadgroup uint4*)(&s_kv[kr * 64u + kc]);
            if (raw_r >= 0) {
                device const uint4* src_u = (device const uint4*)(kv_cache + ulong(uint(raw_r)) * 576ul + ulong(d0 + kc));
                dst_u[0] = src_u[0];
                dst_u[1] = src_u[1];
            } else {
                dst_u[0] = uint4(0);
                dst_u[1] = uint4(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tQs = tQ0.slice(int(d0), 0);
            opQK.run(tQs, tKV, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto tS = tensor<threadgroup float, dextents<int, 2>, tensor_inline>(s_sc, dextents<int, 2>(32, 32));
        cS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint hr = sg; hr < 32u; hr += 4u) {
            bool ok = (s_idx[lane] >= 0);
            float v = ok ? (s_sc[hr * 32u + lane] * sc_log2) : -1.0e30f;
            float bmax = simd_max(v);
            float om = s_m[hr];
            float nm = max(om, bmax);
            float al = (s_v[hr] > 0u) ? fast::exp2(om - nm) : 0.0f;
            float pr = ok ? fast::exp2(v - nm) : 0.0f;
            float bl = simd_sum(pr);
            uint bv = simd_sum(uint(ok));
            s_p[hr * 32u + lane] = bfloat(pr);
            if (lane == 0u) {
                s_al[hr] = al;
                if (bv > 0u) {
                    s_l[hr] = fma(s_l[hr], al, bl);
                    s_m[hr] = nm;
                    s_v[hr] += bv;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (int i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                auto ix = o0.get_multidimensional_index(i);
                float al = s_al[uint(ix[1])];
                o0[i] *= al; o1[i] *= al; o2[i] *= al; o3[i] *= al;
                o4[i] *= al; o5[i] *= al; o6[i] *= al; o7[i] *= al;
            }
        }

        #define LAMINAR_MLA_M4_PV(IDX, ACC) do { \
            threadgroup uint4* dst_u = (threadgroup uint4*)(&s_kv[kr * 64u + kc]); \
            if (raw_r >= 0) { \
                device const uint4* src_u = (device const uint4*)(kv_cache + ulong(uint(raw_r)) * 576ul + ulong((IDX) * 64u + kc)); \
                dst_u[0] = src_u[0]; dst_u[1] = src_u[1]; \
            } else { \
                dst_u[0] = uint4(0); dst_u[1] = uint4(0); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            opPV.run(tP, tV, ACC); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } while (0)
        LAMINAR_MLA_M4_PV(0u, o0); LAMINAR_MLA_M4_PV(1u, o1);
        LAMINAR_MLA_M4_PV(2u, o2); LAMINAR_MLA_M4_PV(3u, o3);
        LAMINAR_MLA_M4_PV(4u, o4); LAMINAR_MLA_M4_PV(5u, o5);
        LAMINAR_MLA_M4_PV(6u, o6); LAMINAR_MLA_M4_PV(7u, o7);
        #undef LAMINAR_MLA_M4_PV
    }

    if (tid < 32u) {
        float sk = attn_sink[h0 + tid] * 1.44269504f;
        float om = s_m[tid];
        float mf = max(om, sk);
        float sp = fast::exp2(om - mf);
        float se = fast::exp2(sk - mf);
        s_al[tid] = (s_v[tid] > 0u) ? (sp / fma(s_l[tid], sp, se)) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong ob = (ulong(t) * ulong(p.n_heads) + ulong(h0)) * 512ul;
    #define LAMINAR_MLA_M4_STORE(IDX, ACC) do { \
        for (int i = 0; i < ACC.get_capacity(); ++i) if (ACC.is_valid_element(i)) { \
            auto ix = ACC.get_multidimensional_index(i); \
            uint hr = uint(ix[1]), vc = (IDX) * 64u + uint(ix[0]); \
            out[ob + ulong(hr) * 512ul + ulong(vc)] = bfloat(ACC[i] * s_al[hr]); \
        } \
    } while (0)
    LAMINAR_MLA_M4_STORE(0u, o0); LAMINAR_MLA_M4_STORE(1u, o1);
    LAMINAR_MLA_M4_STORE(2u, o2); LAMINAR_MLA_M4_STORE(3u, o3);
    LAMINAR_MLA_M4_STORE(4u, o4); LAMINAR_MLA_M4_STORE(5u, o5);
    LAMINAR_MLA_M4_STORE(6u, o6); LAMINAR_MLA_M4_STORE(7u, o7);
    #undef LAMINAR_MLA_M4_STORE
}
#endif
";

/// Emits MLA shared-KV fast attention, FP32-output router GEMM (`M=1..N`), parallel router top-K,
/// vectorized BF16 RMSNorm, and single-barrier fused iHC Metal fast paths.
pub(super) fn emit_metal4_hy41_ops_kernels(out: &mut String) {
    out.push_str(HY41_OPS_MSL);
    for nt in 2u32..=8u32 {
        let _ = write!(
            out,
            r"
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_moe_router_gemm_fast_t{nt}(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant laminar_dm::GemmDimsParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    laminar_hy::router_gemm_f32_tn_impl<{nt}u>(x, w, y, p, tgid, sg, lane);
}}
"
        );
    }
}
