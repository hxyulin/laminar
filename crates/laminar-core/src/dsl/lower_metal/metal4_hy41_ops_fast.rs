//! Apple10 Metal 4 & MSL 3.1+ fast-path kernels for `Hy4.1-flash-INT4` and `DFly2.1` non-MoE
//! elementwise, Engram gated residual, compressed indexer key pooling, MLA KV/Q RoPE prep,
//! fused iHC post-inject + pre-mix + RMSNorm, and DFly2.1 LC embed/norm/concat ops.
//!
//! Drop-in override kernels preserve the exact buffer and packed scalar ABI of their canonical
//! `stdlib/core/dfly.lam` counterparts so runtimes (e.g. Siphon's `select_kernel_override`) can
//! dispatch them without caller changes.

const HY41_OPS_FAST_MSL: &str = r"
// --- Laminar Apple10 Metal 4 & MSL 3.1+ Hy4.1 / DFly2.1 Elementwise, Engram, RoPE & Indexer Fast Paths ---
namespace laminar_m4_hy41_fast {

struct EngramGatedResidualParams {
    uint n_toks;
    uint hc_mult;
    uint hidden;
    float eps;
};

struct CompressedIndexerKeyPoolRopeParams {
    uint n_groups;
    uint group_size;
    uint head_dim;
    uint rope_offset;
    uint rope_dim;
    uint tok_row_base;
    uint grp_row_base;
    uint first_group_pos;
    float eps;
    float rope_theta;
};

struct MlaKvRopePrepParams {
    uint n_toks;
    uint n_q;
    uint kv_lora;
    uint qk_nope;
    uint qk_rope;
    uint pos0;
    uint kv_dst_base;
    float rms_eps;
    float rope_theta;
};

struct IhcFusedRmsNormParams {
    uint n_tokens;
    uint num_streams;
    uint dim;
    float rms_eps;
    float hc_eps;
    float hc_mag;
    float norm_eps;
    uint plus_one;
    uint n_splits;
    float post_eps;
    uint post_plus_one;
    uint has_post_norm;
};

struct DflyLcEmbedNormConcatParams {
    uint slot_idx;
    uint tok_stride;
    uint hidden;
    float eps;
};

struct RmsNormAddInplaceParams {
    float eps;
    uint dim;
    uint rows;
    uint plus_one;
};

static inline float sub16_sum(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

template <uint HEADS_PER_SG>
static inline void mla_kv_rope_prep_impl(
    device const bfloat* q_buf,
    device const bfloat* kv_a,
    device const bfloat* kv_a_norm_w,
    device bfloat* kv_cache,
    device bfloat* q_abs,
    MlaKvRopePrepParams p,
    threadgroup float* s_sg,
    uint2 tgid,
    uint tid,
    uint sg,
    uint lane
) {
    uint t = tgid.y;
    if (t >= p.n_toks) return;
    uint heads_per_tg = 4u * HEADS_PER_SG;
    uint q_tgs = (p.n_q + heads_per_tg - 1u) / heads_per_tg;
    uint bx = tgid.x;
    if (bx > q_tgs) return;

    uint pos = p.pos0 + t;
    uint latent_dim = p.kv_lora + p.qk_rope;
    uint half_rope = p.qk_rope >> 1u;

    if (bx == q_tgs) {
        ulong src_base = ulong(t) * ulong(latent_dim);
        ulong dst_base = ulong(p.kv_dst_base + t) * ulong(latent_dim);
        uint d4 = p.kv_lora >> 2u;
        device const bfloat4* src4 = (device const bfloat4*)(kv_a + src_base);
        device const bfloat4* w4 = (device const bfloat4*)kv_a_norm_w;
        device bfloat4* dst4 = (device bfloat4*)(kv_cache + dst_base);

        float ssq = 0.0f;
        float4 c0 = float4(0.0f);
        if (d4 == 128u) {
            c0 = float4(src4[tid]);
            ssq = dot(c0, c0);
        } else {
            for (uint i = tid; i < d4; i += 128u) {
                float4 v = float4(src4[i]);
                ssq += dot(v, v);
            }
        }
        ssq = simd_sum(ssq);
        if (lane == 0u) s_sg[sg] = ssq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_rms = rsqrt((s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3]) / float(p.kv_lora) + p.rms_eps);

        if (d4 == 128u) {
            dst4[tid] = bfloat4(c0 * inv_rms * float4(w4[tid]));
        } else {
            for (uint i = tid; i < d4; i += 128u) {
                dst4[i] = bfloat4(float4(src4[i]) * inv_rms * float4(w4[i]));
            }
        }
        if (half_rope > 0u) {
            float log2_theta = log2(p.rope_theta);
            float inv_rope = -2.0f / float(p.qk_rope);
            device const bfloat2* kr_in = (device const bfloat2*)(kv_a + src_base + ulong(p.kv_lora));
            device bfloat2* kr_out = (device bfloat2*)(kv_cache + dst_base + ulong(p.kv_lora));
            for (uint i = tid; i < half_rope; i += 128u) {
                float freq = float(pos) * exp2((float(i) * inv_rope) * log2_theta);
                float cs;
                float sn = sincos(freq, cs);
                float2 x = float2(kr_in[i]);
                kr_out[i] = bfloat2(float2(x.x * cs - x.y * sn, fma(x.x, sn, x.y * cs)));
            }
        }
    } else {
        if (half_rope == 0u) return;
        uint h0 = (bx * 4u + sg) * HEADS_PER_SG;
        if (h0 >= p.n_q) return;
        uint qk_dim = p.qk_nope + p.qk_rope;
        float log2_theta = log2(p.rope_theta);
        float inv_rope = -2.0f / float(p.qk_rope);
        for (uint i = lane; i < half_rope; i += 32u) {
            float freq = float(pos) * exp2((float(i) * inv_rope) * log2_theta);
            float cs;
            float sn = sincos(freq, cs);
            #pragma unroll
            for (uint dh = 0u; dh < HEADS_PER_SG; ++dh) {
                uint h = h0 + dh;
                if (h < p.n_q) {
                    ulong qs = (ulong(t) * ulong(p.n_q) + ulong(h)) * ulong(qk_dim) + ulong(p.qk_nope);
                    ulong qd = (ulong(t) * ulong(p.n_q) + ulong(h)) * ulong(latent_dim) + ulong(p.kv_lora);
                    float2 x = float2(((device const bfloat2*)(q_buf + qs))[i]);
                    ((device bfloat2*)(q_abs + qd))[i] = bfloat2(float2(x.x * cs - x.y * sn, fma(x.x, sn, x.y * cs)));
                }
            }
        }
    }
}

} // namespace laminar_m4_hy41_fast

// =========================================================================
// 1. Vectorized Multi-Stream Single-Barrier Engram Gated Residual (hidden % 4 == 0)
//    Exact ABI of `laminar_engram_gated_residual_bf16`.
//    Grid = [n_toks, hc_mult, 1], Block = [256, 1, 1].
//    Factors k_inv_rms * q_inv_rms out of the dot reduction -> 1 pass, 1 barrier (vs 39),
//    4x parallel streams/token, register-cached vv & qv for hidden <= 4096.
// =========================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void laminar_engram_gated_residual_bf16_fast(
    device const bfloat* val_proj [[buffer(0)]],
    device const bfloat* key_projs [[buffer(1)]],
    device const float* val_bias [[buffer(2)]],
    device const float* key_biases [[buffer(3)]],
    device const float* norm_key [[buffer(4)]],
    device const float* norm_query [[buffer(5)]],
    device const float* pre_gamma [[buffer(6)]],
    device const float* hc_scales [[buffer(7)]],
    device const uint* active_mask [[buffer(8)]],
    device bfloat* streams [[buffer(9)]],
    constant laminar_m4_hy41_fast::EngramGatedResidualParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tgid.x;
    uint s = tgid.y;
    if (t >= p.n_toks || s >= p.hc_mult || p.hidden == 0u) return;
    if (active_mask[t] == 0u) return;

    uint d4 = p.hidden >> 2u;
    ulong h4 = ulong(d4);
    ulong val_base4 = ulong(t) * h4;
    ulong s_param_base4 = ulong(s) * h4;
    ulong key_base4 = (ulong(s) * ulong(p.n_toks) + ulong(t)) * h4;
    ulong st_base4 = (ulong(t) * ulong(p.hc_mult) + ulong(s)) * h4;

    device const bfloat4* vp4 = (device const bfloat4*)val_proj + val_base4;
    device const bfloat4* kp4 = (device const bfloat4*)key_projs + key_base4;
    device const float4* vb4 = (device const float4*)val_bias;
    device const float4* kb4 = (device const float4*)key_biases + s_param_base4;
    device const float4* nk4 = (device const float4*)norm_key + s_param_base4;
    device const float4* nq4 = (device const float4*)norm_query + s_param_base4;
    device const float4* pg4 = (device const float4*)pre_gamma;
    device const float4* hs4 = (device const float4*)hc_scales + s_param_base4;
    device bfloat4* st4 = (device bfloat4*)streams + st_base4;

    float v_sq = 0.0f;
    float k_sq = 0.0f;
    float q_sq = 0.0f;
    float raw_dot = 0.0f;
    float4 c_vv[4];
    float4 c_qv[4];
    uint n_cached = 0u;
    for (uint i = tid; i < d4; i += 256u) {
        float4 vv = float4(vp4[i]) + vb4[i];
        float4 kv = float4(kp4[i]) + kb4[i];
        float4 qv = float4(st4[i]);
        v_sq += dot(vv, vv);
        k_sq += dot(kv, kv);
        q_sq += dot(qv, qv);
        raw_dot += dot(kv * nk4[i], qv * nq4[i]);
        if (n_cached < 4u) {
            c_vv[n_cached] = vv;
            c_qv[n_cached] = qv;
            n_cached++;
        }
    }

    threadgroup float s_red[4][8];
    float r0 = simd_sum(v_sq);
    float r1 = simd_sum(k_sq);
    float r2 = simd_sum(q_sq);
    float r3 = simd_sum(raw_dot);
    if (lane == 0u) {
        s_red[0][sg] = r0;
        s_red[1][sg] = r1;
        s_red[2][sg] = r2;
        s_red[3][sg] = r3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float v_tot = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3]
                + s_red[0][4] + s_red[0][5] + s_red[0][6] + s_red[0][7];
    float k_tot = s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3]
                + s_red[1][4] + s_red[1][5] + s_red[1][6] + s_red[1][7];
    float q_tot = s_red[2][0] + s_red[2][1] + s_red[2][2] + s_red[2][3]
                + s_red[2][4] + s_red[2][5] + s_red[2][6] + s_red[2][7];
    float d_tot = s_red[3][0] + s_red[3][1] + s_red[3][2] + s_red[3][3]
                + s_red[3][4] + s_red[3][5] + s_red[3][6] + s_red[3][7];

    float inv_h = 1.0f / float(p.hidden);
    float v_inv_rms = rsqrt(v_tot * inv_h + p.eps);
    float k_inv_rms = rsqrt(k_tot * inv_h + p.eps);
    float q_inv_rms = rsqrt(q_tot * inv_h + p.eps);
    float g_raw = d_tot * k_inv_rms * q_inv_rms * rsqrt(float(p.hidden));
    float g_mag = sqrt(max(fabs(g_raw), 1e-6f));
    float g_signed = (g_raw < 0.0f) ? -g_mag : g_mag;
    float gate = 1.0f / (1.0f + exp(-g_signed));

    uint ci = 0u;
    for (uint i = tid; i < d4; i += 256u) {
        float4 vv = (ci < 4u) ? c_vv[ci] : (float4(vp4[i]) + vb4[i]);
        float4 qv = (ci < 4u) ? c_qv[ci] : float4(st4[i]);
        ci++;
        float4 main_d = (vv * v_inv_rms) * pg4[i];
        st4[i] = bfloat4(fma(float4(gate) + hs4[i], main_d, qv));
    }
}

// =========================================================================
// 2. Coalesced 16-Lane Sub-SG Compressed Indexer Key Pool + RoPE F32 (head_dim == 128)
//    Exact ABI of `laminar_compressed_indexer_key_pool_rope_f32`.
//    Grid = [n_groups, 1, 1], Block = [512, 1, 1] (32 sub-SGs of 16 lanes).
//    Loads each row of w_v & w_g ONCE with 100% coalesced float4 bursts across 16 lanes
//    (eliminating 4x redundant 512B-strided uncoalesced loads).
// =========================================================================
[[max_total_threads_per_threadgroup(512)]]
kernel void laminar_compressed_indexer_key_pool_rope_f32_fast(
    device const float* tok_keys [[buffer(0)]],
    device const float* w_v [[buffer(1)]],
    device const float* w_g [[buffer(2)]],
    device const float* pos_bias [[buffer(3)]],
    device const float* norm_w [[buffer(4)]],
    device float* grp_keys [[buffer(5)]],
    constant laminar_m4_hy41_fast::CompressedIndexerKeyPoolRopeParams& p [[buffer(6)]],
    uint gi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (gi >= p.n_groups || p.group_size == 0u) return;
    threadgroup float s_buf[128];
    threadgroup float s_sg[32];

    uint sub = tid >> 4u;
    uint sl  = tid & 15u;
    ulong tk_base4 = ulong(p.tok_row_base + gi * p.group_size) * 32ul;
    device const float4* tk4 = (device const float4*)tok_keys + tk_base4;
    device const float4* wv4 = (device const float4*)w_v;
    device const float4* wg4 = (device const float4*)w_g;

    float my_ssq = 0.0f;
    if (p.group_size == 4u) {
        float4 kv0a = tk4[sl],       kv0b = tk4[sl + 16u];
        float4 kv1a = tk4[32u + sl], kv1b = tk4[48u + sl];
        float4 kv2a = tk4[64u + sl], kv2b = tk4[80u + sl];
        float4 kv3a = tk4[96u + sl], kv3b = tk4[112u + sl];
        for (uint d = sub; d < 128u; d += 32u) {
            ulong r4 = ulong(d) * 32ul;
            float4 wva = wv4[r4 + sl], wvb = wv4[r4 + sl + 16u];
            float4 wga = wg4[r4 + sl], wgb = wg4[r4 + sl + 16u];
            float vd0 = laminar_m4_hy41_fast::sub16_sum(dot(wva, kv0a) + dot(wvb, kv0b));
            float gd0 = laminar_m4_hy41_fast::sub16_sum(dot(wga, kv0a) + dot(wgb, kv0b));
            float vd1 = laminar_m4_hy41_fast::sub16_sum(dot(wva, kv1a) + dot(wvb, kv1b));
            float gd1 = laminar_m4_hy41_fast::sub16_sum(dot(wga, kv1a) + dot(wgb, kv1b));
            float vd2 = laminar_m4_hy41_fast::sub16_sum(dot(wva, kv2a) + dot(wvb, kv2b));
            float gd2 = laminar_m4_hy41_fast::sub16_sum(dot(wga, kv2a) + dot(wgb, kv2b));
            float vd3 = laminar_m4_hy41_fast::sub16_sum(dot(wva, kv3a) + dot(wvb, kv3b));
            float gd3 = laminar_m4_hy41_fast::sub16_sum(dot(wga, kv3a) + dot(wgb, kv3b));
            if (sl == 0u) {
                gd0 += pos_bias[0u * 128u + d];
                gd1 += pos_bias[1u * 128u + d];
                gd2 += pos_bias[2u * 128u + d];
                gd3 += pos_bias[3u * 128u + d];
                float mg = max(max(gd0, gd1), max(gd2, gd3));
                float e0 = exp(gd0 - mg);
                float e1 = exp(gd1 - mg);
                float e2 = exp(gd2 - mg);
                float e3 = exp(gd3 - mg);
                float pooled = (e0 * vd0 + e1 * vd1 + e2 * vd2 + e3 * vd3) / (e0 + e1 + e2 + e3);
                s_buf[d] = pooled;
                my_ssq = fma(pooled, pooled, my_ssq);
            }
        }
    } else {
        for (uint d = sub; d < 128u; d += 32u) {
            ulong r4 = ulong(d) * 32ul;
            float4 wva = wv4[r4 + sl], wvb = wv4[r4 + sl + 16u];
            float4 wga = wg4[r4 + sl], wgb = wg4[r4 + sl + 16u];
            float max_g = 0.0f;
            float sum_e = 0.0f;
            float acc_v = 0.0f;
            for (uint r = 0u; r < p.group_size; ++r) {
                ulong k4 = ulong(r) * 32ul;
                float4 kva = tk4[k4 + sl], kvb = tk4[k4 + sl + 16u];
                float vd = laminar_m4_hy41_fast::sub16_sum(dot(wva, kva) + dot(wvb, kvb));
                float gd = laminar_m4_hy41_fast::sub16_sum(dot(wga, kva) + dot(wgb, kvb));
                if (sl == 0u) {
                    gd += pos_bias[ulong(r) * 128ul + ulong(d)];
                    float nm = (r == 0u) ? gd : max(max_g, gd);
                    float resc = (r == 0u) ? 0.0f : exp(max_g - nm);
                    float ev = exp(gd - nm);
                    sum_e = fma(sum_e, resc, ev);
                    acc_v = fma(acc_v, resc, ev * vd);
                    max_g = nm;
                }
            }
            if (sl == 0u) {
                float pooled = acc_v / sum_e;
                s_buf[d] = pooled;
                my_ssq = fma(pooled, pooled, my_ssq);
            }
        }
    }

    if (sl == 0u) s_sg[sub] = my_ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        float tot_sq = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 32u; ++s) tot_sq += s_sg[s];
        float inv_rms = rsqrt(tot_sq * (1.0f / 128.0f) + p.eps);
        s_buf[tid] = float(bfloat(s_buf[tid] * inv_rms * norm_w[tid]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong out_base = ulong(p.grp_row_base + gi) * 128ul;
    if (tid < p.rope_offset) {
        grp_keys[out_base + ulong(tid)] = s_buf[tid];
    }
    uint half_rope = p.rope_dim >> 1u;
    if (half_rope > 0u && tid < half_rope) {
        float pos = float(ulong(p.first_group_pos + gi) * ulong(p.group_size));
        float freq = pos * exp2((-float(tid << 1u) / float(p.rope_dim)) * log2(p.rope_theta));
        float cs;
        float sn = sincos(freq, cs);
        uint idx0 = p.rope_offset + (tid << 1u);
        float x0 = s_buf[idx0];
        float x1 = s_buf[idx0 + 1u];
        grp_keys[out_base + ulong(idx0)] = x0 * cs - x1 * sn;
        grp_keys[out_base + ulong(idx0 + 1u)] = fma(x0, sn, x1 * cs);
    }
}

// =========================================================================
// 3. Vectorized Coalesced MLA KV RMSNorm + Interleaved RoPE Prep
//    Exact ABI of `laminar_mla_kv_rope_prep_bf16` (kv_lora % 4 == 0, qk_nope % 2 == 0, qk_rope % 2 == 0).
//    - `_fast_h1`: 4 heads/TG, Grid = [ceil(n_q / 4) + 1, n_toks, 1], Block = [128, 1, 1] (optimal M = 1..8)
//    - `_fast_h4`: 16 heads/TG, Grid = [ceil(n_q / 16) + 1, n_toks, 1], Block = [128, 1, 1] (optimal M >= 16)
// =========================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_mla_kv_rope_prep_bf16_fast_h1(
    device const bfloat* q_buf [[buffer(0)]],
    device const bfloat* kv_a [[buffer(1)]],
    device const bfloat* kv_a_norm_w [[buffer(2)]],
    device bfloat* kv_cache [[buffer(3)]],
    device bfloat* q_abs [[buffer(4)]],
    constant laminar_m4_hy41_fast::MlaKvRopePrepParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_sg[4];
    laminar_m4_hy41_fast::mla_kv_rope_prep_impl<1u>(
        q_buf, kv_a, kv_a_norm_w, kv_cache, q_abs, p, s_sg, tgid, tid, sg, lane
    );
}

[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_mla_kv_rope_prep_bf16_fast_h4(
    device const bfloat* q_buf [[buffer(0)]],
    device const bfloat* kv_a [[buffer(1)]],
    device const bfloat* kv_a_norm_w [[buffer(2)]],
    device bfloat* kv_cache [[buffer(3)]],
    device bfloat* q_abs [[buffer(4)]],
    constant laminar_m4_hy41_fast::MlaKvRopePrepParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_sg[4];
    laminar_m4_hy41_fast::mla_kv_rope_prep_impl<4u>(
        q_buf, kv_a, kv_a_norm_w, kv_cache, q_abs, p, s_sg, tgid, tid, sg, lane
    );
}

// =========================================================================
// 4a. Fused Single-TG iHC Post-Inject + Pre-Mix + RMSNorm (num_streams=4, dim % 4 == 0)
//     Grid = [n_tokens, 1, 1], Block = [512, 1, 1]. Zero scratch buffer; replaces 2 dispatches
//     and 1 inter-kernel barrier while keeping out_hidden bit-exact before RMSNorm.
// =========================================================================
[[max_total_threads_per_threadgroup(512)]]
kernel void laminar_ihc_post_inject_pre_mix_rmsnorm_bf16_fast_f4(
    device bfloat* streams [[buffer(0)]],
    device const bfloat* block_out [[buffer(1)]],
    device const float* prev_post [[buffer(2)]],
    device const float* fn_w [[buffer(3)]],
    device const float* base [[buffer(4)]],
    device const float* scale [[buffer(5)]],
    device bfloat* out_hidden [[buffer(6)]],
    device float* out_post [[buffer(7)]],
    device const bfloat* norm_w [[buffer(8)]],
    device bfloat* out_normed [[buffer(9)]],
    device const bfloat* post_norm_w [[buffer(10)]],
    constant laminar_m4_hy41_fast::IhcFusedRmsNormParams& p [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tgid;
    if (t >= p.n_tokens || p.dim == 0u) return;
    uint d4 = p.dim >> 2u;
    uint flat4 = d4 * 4u;
    ulong tok4 = ulong(t) * ulong(flat4);
    ulong bo4 = ulong(t) * ulong(d4);
    ulong pb = ulong(t) * 4ul;
    device bfloat4* st4 = (device bfloat4*)streams;
    device const bfloat4* blk4 = (device const bfloat4*)block_out;
    device const float4* fw4 = (device const float4*)fn_w;
    device const bfloat4* pnw4 = (device const bfloat4*)post_norm_w;

    float inv_post_rms = 1.0f;
    if (p.has_post_norm != 0u) {
        float psq = 0.0f;
        for (uint i = tid; i < d4; i += 512u) {
            float4 bv = float4(blk4[bo4 + ulong(i)]);
            psq += dot(bv, bv);
        }
        float psv = simd_sum(psq);
        threadgroup float s_psg[16];
        if (lane == 0u) s_psg[sg] = psv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ptot = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) ptot += s_psg[k];
        inv_post_rms = rsqrt(ptot / float(p.dim) + p.post_eps);
    }

    float pp[4] = {
        prev_post[pb + 0ul],
        prev_post[pb + 1ul],
        prev_post[pb + 2ul],
        prev_post[pb + 3ul]
    };
    float ssq = 0.0f;
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    for (uint o = tid; o < flat4; o += 512u) {
        uint s = o / d4;
        uint i = o - s * d4;
        float4 bin = float4(blk4[bo4 + ulong(i)]);
        if (p.has_post_norm != 0u) {
            float4 pw = (p.post_plus_one != 0u) ? (float4(1.0f) + float4(pnw4[i])) : float4(pnw4[i]);
            bin = float4(bfloat4(bin * inv_post_rms * pw));
        }
        bfloat4 bv = bfloat4(fma(float4(pp[s]), bin, float4(st4[tok4 + ulong(o)])));
        st4[tok4 + ulong(o)] = bv;
        float4 v = float4(bv);
        ssq += dot(v, v);
        p0 += dot(fw4[ulong(o)], v);
        p1 += dot(fw4[ulong(flat4) + ulong(o)], v);
        p2 += dot(fw4[ulong(flat4) * 2ul + ulong(o)], v);
        p3 += dot(fw4[ulong(flat4) * 3ul + ulong(o)], v);
        q0 += dot(fw4[ulong(flat4) * 4ul + ulong(o)], v);
        q1 += dot(fw4[ulong(flat4) * 5ul + ulong(o)], v);
        q2 += dot(fw4[ulong(flat4) * 6ul + ulong(o)], v);
        q3 += dot(fw4[ulong(flat4) * 7ul + ulong(o)], v);
    }

    threadgroup float s_red[9][16];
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
        float acc = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) acc += s_red[r][k];
        tot[r] = acc;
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
    float4 c_mix[2];
    uint nc = 0u;
    float norm_ssq = 0.0f;
    for (uint i = tid; i < d4; i += 512u) {
        float4 x0 = float4(st4[tok4 + ulong(i)]);
        float4 x1 = float4(st4[tok4 + ulong(d4) + ulong(i)]);
        float4 x2 = float4(st4[tok4 + ulong(d4) * 2ul + ulong(i)]);
        float4 x3 = float4(st4[tok4 + ulong(d4) * 3ul + ulong(i)]);
        bfloat4 mbf = bfloat4(fma(float4(pre0), x0, fma(float4(pre1), x1, fma(float4(pre2), x2, x3 * pre3))));
        oh4[bo4 + ulong(i)] = mbf;
        float4 mv = float4(mbf);
        norm_ssq += dot(mv, mv);
        if (nc < 2u) {
            c_mix[nc] = mv;
            nc++;
        }
    }
    float nsv = simd_sum(norm_ssq);
    threadgroup float s_nsg[16];
    if (lane == 0u) s_nsg[sg] = nsv;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ntot = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 16u; ++k) ntot += s_nsg[k];
    float inv_norm = rsqrt(ntot / float(p.dim) + p.norm_eps);

    device const bfloat4* nw4 = (device const bfloat4*)norm_w;
    device bfloat4* on4 = (device bfloat4*)out_normed;
    uint ci = 0u;
    if (p.plus_one != 0u) {
        for (uint i = tid; i < d4; i += 512u) {
            float4 mv = (ci < 2u) ? c_mix[ci] : float4(oh4[bo4 + ulong(i)]);
            ci++;
            on4[bo4 + ulong(i)] = bfloat4(mv * inv_norm * (float4(1.0f) + float4(nw4[i])));
        }
    } else {
        for (uint i = tid; i < d4; i += 512u) {
            float4 mv = (ci < 2u) ? c_mix[ci] : float4(oh4[bo4 + ulong(i)]);
            ci++;
            on4[bo4 + ulong(i)] = bfloat4(mv * inv_norm * float4(nw4[i]));
        }
    }
}

// =========================================================================
// 4b. Multi-Core 2-Stage Split-D Fused iHC + RMSNorm (optimal for M = 1..8 cold fn_w)
//     Stage 1: Grid = [n_splits, n_tokens, 1], Block = [128, 1, 1] -> updates streams & writes
//              [n_tokens, n_splits, 9] FP32 partials (spreads 393 KB fn_w across 8 cores!).
//     Stage 2: Grid = [n_tokens, 1, 1], Block = [256, 1, 1] -> reduces partials + writes
//              out_post, out_hidden, and out_normed.
// =========================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_ihc_post_inject_pre_mix_rmsnorm_split_s1_f4(
    device bfloat* streams [[buffer(0)]],
    device const bfloat* block_out [[buffer(1)]],
    device const float* prev_post [[buffer(2)]],
    device const float* fn_w [[buffer(3)]],
    device float* partials [[buffer(4)]],
    device const bfloat* post_norm_w [[buffer(5)]],
    constant laminar_m4_hy41_fast::IhcFusedRmsNormParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint sp = tgid.x;
    uint nsp = p.n_splits;
    uint t = tgid.y;
    if (t >= p.n_tokens || sp >= nsp || nsp == 0u || p.dim == 0u) return;

    uint d4 = p.dim >> 2u;
    uint flat4 = d4 * 4u;
    ulong tok4 = ulong(t) * ulong(flat4);
    ulong bo4 = ulong(t) * ulong(d4);
    ulong pb = ulong(t) * 4ul;
    device bfloat4* st4 = (device bfloat4*)streams;
    device const bfloat4* blk4 = (device const bfloat4*)block_out;
    device const float4* fw4 = (device const float4*)fn_w;
    device const bfloat4* pnw4 = (device const bfloat4*)post_norm_w;

    float inv_post_rms = 1.0f;
    if (p.has_post_norm != 0u) {
        float psq = 0.0f;
        for (uint i = tid; i < d4; i += 128u) {
            float4 bv = float4(blk4[bo4 + ulong(i)]);
            psq += dot(bv, bv);
        }
        float psv = simd_sum(psq);
        threadgroup float s_psg[4];
        if (lane == 0u) s_psg[sg] = psv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ptot = s_psg[0] + s_psg[1] + s_psg[2] + s_psg[3];
        inv_post_rms = rsqrt(ptot / float(p.dim) + p.post_eps);
    }

    uint chunk = (flat4 + nsp - 1u) / nsp;
    uint lo = sp * chunk;
    uint hi = min(lo + chunk, flat4);

    float pp[4] = {
        prev_post[pb + 0ul],
        prev_post[pb + 1ul],
        prev_post[pb + 2ul],
        prev_post[pb + 3ul]
    };
    float ssq = 0.0f;
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    for (uint o = lo + tid; o < hi; o += 128u) {
        uint s = o / d4;
        uint i = o - s * d4;
        float4 bin = float4(blk4[bo4 + ulong(i)]);
        if (p.has_post_norm != 0u) {
            float4 pw = (p.post_plus_one != 0u) ? (float4(1.0f) + float4(pnw4[i])) : float4(pnw4[i]);
            bin = float4(bfloat4(bin * inv_post_rms * pw));
        }
        bfloat4 bv = bfloat4(fma(float4(pp[s]), bin, float4(st4[tok4 + ulong(o)])));
        st4[tok4 + ulong(o)] = bv;
        float4 v = float4(bv);
        ssq += dot(v, v);
        p0 += dot(fw4[ulong(o)], v);
        p1 += dot(fw4[ulong(flat4) + ulong(o)], v);
        p2 += dot(fw4[ulong(flat4) * 2ul + ulong(o)], v);
        p3 += dot(fw4[ulong(flat4) * 3ul + ulong(o)], v);
        q0 += dot(fw4[ulong(flat4) * 4ul + ulong(o)], v);
        q1 += dot(fw4[ulong(flat4) * 5ul + ulong(o)], v);
        q2 += dot(fw4[ulong(flat4) * 6ul + ulong(o)], v);
        q3 += dot(fw4[ulong(flat4) * 7ul + ulong(o)], v);
    }

    threadgroup float s_red[9][4];
    float vals[9] = {ssq, p0, p1, p2, p3, q0, q1, q2, q3};
    #pragma unroll
    for (uint r = 0u; r < 9u; ++r) {
        float sv = simd_sum(vals[r]);
        if (lane == 0u) s_red[r][sg] = sv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 9u) {
        partials[(ulong(t) * ulong(nsp) + ulong(sp)) * 9ul + ulong(tid)] =
            s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3];
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void laminar_ihc_post_inject_pre_mix_rmsnorm_split_s2_f4(
    device const bfloat* streams [[buffer(0)]],
    device const float* partials [[buffer(1)]],
    device const float* base [[buffer(2)]],
    device const float* scale [[buffer(3)]],
    device bfloat* out_hidden [[buffer(4)]],
    device float* out_post [[buffer(5)]],
    device const bfloat* norm_w [[buffer(6)]],
    device bfloat* out_normed [[buffer(7)]],
    constant laminar_m4_hy41_fast::IhcFusedRmsNormParams& p [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tgid;
    uint nsp = p.n_splits;
    if (t >= p.n_tokens || nsp == 0u || p.dim == 0u) return;

    float tot[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    ulong base_p = ulong(t) * ulong(nsp) * 9ul;
    for (uint sp = 0u; sp < nsp; ++sp) {
        #pragma unroll
        for (uint r = 0u; r < 9u; ++r) {
            tot[r] += partials[base_p + ulong(sp) * 9ul + ulong(r)];
        }
    }

    float inv_rms = rsqrt(tot[0] / float(p.dim * 4u) + p.rms_eps);
    float pre_sc = scale[0] * inv_rms;
    float post_sc = scale[1] * inv_rms;
    float pre0 = (1.0f / (1.0f + exp(-(tot[1] * pre_sc + base[0])))) + p.hc_eps;
    float pre1 = (1.0f / (1.0f + exp(-(tot[2] * pre_sc + base[1])))) + p.hc_eps;
    float pre2 = (1.0f / (1.0f + exp(-(tot[3] * pre_sc + base[2])))) + p.hc_eps;
    float pre3 = (1.0f / (1.0f + exp(-(tot[4] * pre_sc + base[3])))) + p.hc_eps;
    ulong pb = ulong(t) * 4ul;
    if (tid == 0u) {
        out_post[pb + 0ul] = p.hc_mag / (1.0f + exp(-(tot[5] * post_sc + base[4]))) + p.hc_eps;
        out_post[pb + 1ul] = p.hc_mag / (1.0f + exp(-(tot[6] * post_sc + base[5]))) + p.hc_eps;
        out_post[pb + 2ul] = p.hc_mag / (1.0f + exp(-(tot[7] * post_sc + base[6]))) + p.hc_eps;
        out_post[pb + 3ul] = p.hc_mag / (1.0f + exp(-(tot[8] * post_sc + base[7]))) + p.hc_eps;
    }

    uint d4 = p.dim >> 2u;
    ulong tok4 = ulong(t) * ulong(d4 * 4u);
    ulong bo4 = ulong(t) * ulong(d4);
    device const bfloat4* st4 = (device const bfloat4*)streams;
    device bfloat4* oh4 = (device bfloat4*)out_hidden;
    float4 c_mix[4];
    uint nc = 0u;
    float norm_ssq = 0.0f;
    for (uint i = tid; i < d4; i += 256u) {
        float4 x0 = float4(st4[tok4 + ulong(i)]);
        float4 x1 = float4(st4[tok4 + ulong(d4) + ulong(i)]);
        float4 x2 = float4(st4[tok4 + ulong(d4) * 2ul + ulong(i)]);
        float4 x3 = float4(st4[tok4 + ulong(d4) * 3ul + ulong(i)]);
        bfloat4 mbf = bfloat4(fma(float4(pre0), x0, fma(float4(pre1), x1, fma(float4(pre2), x2, x3 * pre3))));
        oh4[bo4 + ulong(i)] = mbf;
        float4 mv = float4(mbf);
        norm_ssq += dot(mv, mv);
        if (nc < 4u) {
            c_mix[nc] = mv;
            nc++;
        }
    }
    float nsv = simd_sum(norm_ssq);
    threadgroup float s_nsg[8];
    if (lane == 0u) s_nsg[sg] = nsv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float ntot = s_nsg[0] + s_nsg[1] + s_nsg[2] + s_nsg[3]
               + s_nsg[4] + s_nsg[5] + s_nsg[6] + s_nsg[7];
    float inv_norm = rsqrt(ntot / float(p.dim) + p.norm_eps);

    device const bfloat4* nw4 = (device const bfloat4*)norm_w;
    device bfloat4* on4 = (device bfloat4*)out_normed;
    uint ci = 0u;
    if (p.plus_one != 0u) {
        for (uint i = tid; i < d4; i += 256u) {
            float4 mv = (ci < 4u) ? c_mix[ci] : float4(oh4[bo4 + ulong(i)]);
            ci++;
            on4[bo4 + ulong(i)] = bfloat4(mv * inv_norm * (float4(1.0f) + float4(nw4[i])));
        }
    } else {
        for (uint i = tid; i < d4; i += 256u) {
            float4 mv = (ci < 4u) ? c_mix[ci] : float4(oh4[bo4 + ulong(i)]);
            ci++;
            on4[bo4 + ulong(i)] = bfloat4(mv * inv_norm * float4(nw4[i]));
        }
    }
}

// =========================================================================
// 5. Vectorized bfloat4 DFly2.1 LC Embed + RMSNorm + Concat (hidden % 4 == 0)
//    Exact ABI of `laminar_dfly_lc_embed_norm_concat_bf16`.
//    Grid = [1, 1, 1], Block = [256, 1, 1], 1 barrier + register-cached embed_bf16.
// =========================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void laminar_dfly_lc_embed_norm_concat_bf16_fast_bf4(
    device const uint* tok_ids [[buffer(0)]],
    device const bfloat* embed_bf16 [[buffer(1)]],
    device const bfloat* embed_norm [[buffer(2)]],
    device const bfloat* normed_h [[buffer(3)]],
    device bfloat* lc_in [[buffer(4)]],
    constant laminar_m4_hy41_fast::DflyLcEmbedNormConcatParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tgid >= 1u || p.hidden == 0u) return;
    uint tok = tok_ids[ulong(p.slot_idx) * ulong(p.tok_stride)];
    uint d4 = p.hidden >> 2u;
    device const bfloat4* emb4 = (device const bfloat4*)(embed_bf16 + ulong(tok) * ulong(p.hidden));
    device const bfloat4* enw4 = (device const bfloat4*)embed_norm;
    device const bfloat4* nh4 = (device const bfloat4*)(normed_h + ulong(p.slot_idx) * ulong(p.hidden));
    device bfloat4* out_lo = (device bfloat4*)lc_in;
    device bfloat4* out_hi = (device bfloat4*)(lc_in + ulong(p.hidden));

    float4 c_ev[4];
    uint nc = 0u;
    float ssq = 0.0f;
    for (uint i = tid; i < d4; i += 256u) {
        out_lo[i] = nh4[i];
        float4 ev = float4(emb4[i]);
        ssq += dot(ev, ev);
        if (nc < 4u) {
            c_ev[nc] = ev;
            nc++;
        }
    }
    ssq = simd_sum(ssq);
    threadgroup float s_sg[8];
    if (lane == 0u) s_sg[sg] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3]
                     + s_sg[4] + s_sg[5] + s_sg[6] + s_sg[7]) / float(p.hidden) + p.eps);

    uint ci = 0u;
    for (uint i = tid; i < d4; i += 256u) {
        float4 ev = (ci < 4u) ? c_ev[ci] : float4(emb4[i]);
        ci++;
        out_hi[i] = bfloat4(ev * inv * float4(enw4[i]));
    }
}

// =========================================================================
// 6. Fused Vectorized bfloat4 Post-Block RMSNorm + Residual Add-Inplace (dim % 4 == 0)
//    Eliminates 10 back-to-back (rmsnorm + add_inplace) barrier pairs per DFly2.1 round:
//    `residual[row] += rmsnorm(x[row], w)` with exact intermediate BF16 norm rounding.
//    Grid = [rows, 1, 1], Block = [128, 1, 1].
// =========================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_rmsnorm_add_inplace_bf16_fast_bf4(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* residual [[buffer(2)]],
    constant laminar_m4_hy41_fast::RmsNormAddInplaceParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid;
    if (row >= p.rows || p.dim == 0u) return;
    uint d4 = p.dim >> 2u;
    device const bfloat4* x4 = (device const bfloat4*)(x + ulong(row) * ulong(p.dim));
    device const bfloat4* w4 = (device const bfloat4*)w;
    device bfloat4* r4 = (device bfloat4*)(residual + ulong(row) * ulong(p.dim));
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
            bfloat4 nv = bfloat4(float4(x4[i]) * inv * (float4(1.0f) + float4(w4[i])));
            r4[i] = bfloat4(float4(r4[i]) + float4(nv));
        }
    } else {
        for (uint i = tid; i < d4; i += 128u) {
            bfloat4 nv = bfloat4(float4(x4[i]) * inv * float4(w4[i]));
            r4[i] = bfloat4(float4(r4[i]) + float4(nv));
        }
    }
}
";

/// Emits Apple10 Metal 4 & MSL 3.1+ fast-path kernels for Hy4.1 Engram gated residual,
/// compressed indexer key pooling + RoPE, MLA KV/Q RoPE prep, fused iHC + RMSNorm (both
/// single-TG and multi-core split-D), DFly2.1 LC embed/norm/concat, and fused RMSNorm + add.
pub(super) fn emit_metal4_hy41_ops_fast_kernels(out: &mut String) {
    out.push_str(HY41_OPS_FAST_MSL);
}
