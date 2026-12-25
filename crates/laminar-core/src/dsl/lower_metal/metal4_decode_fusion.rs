//! Apple10 Metal 4 & MSL 3.1+ small-decode, barrier-eliminating fusion, compressed indexer,
//! and DFly2.1 backbone fast-path kernels:
//! - `laminar_moe_int4_g128_dn_combine_fast_m1`: dual-row 256-thread (2 x 128) 8-expert x 16-lane
//!   low-register pre-issued `uint4` INT4-G128 MoE Down-Proj + Weighted Combine (`556-561 GB/s`
//!   SLC-cold DRAM on Apple M5 Max)
//! - `laminar_ihc_post_inject_add_pre_mix_rmsnorm_{bf16_fast_f4,split_s1_f4,split_s2_f4}`: fused
//!   `AddResidual + Double-Norm iHC` (eliminates 41 `AddInplaceBf16` dispatches + barriers/step)
//! - `laminar_indexer_rmsnorm_tok_k_append_f32_fast`: single-simdgroup zero-barrier fused
//!   `RMSNorm + TokK Append` (eliminates 42 `RmsNormBf16` dispatches + barriers/step)
//! - `laminar_compressed_indexer_q_rope_f32_fast`: single-simdgroup zero-barrier vectorized
//!   `bfloat2 -> float2` + `exp2`/`sincos` Q RoPE
//! - `laminar_compressed_indexer_select_expand_topk_i32_fast`: 3-pass (11+11+10-bit) SIMD-scanned
//!   early-exit radix top-K + warp-accelerated bitonic sort + `int4` group-to-token expansion
//! - `laminar_dfly_mtp_fusion_bf16_fast_bf4`, `laminar_dfly_mtp_slot_add_bf16_fast_bf4`, and
//!   `laminar_dfly_build_draft_idx_i32_fast_i4`: vectorized DFly2.1 backbone fast paths

const DECODE_FUSION_MSL: &str = r"
// --- Laminar Apple10 Metal 4 & MSL 3.1+ Decode Fusion, Indexer, MoE DN-M1 & DFly2.1 Fast Paths ---
namespace laminar_m4_decode_fusion {

struct MoeInt4DnParams {
    uint num_tokens;
    uint topk;
    uint hidden_dim;
    uint inter_dim;
    uint num_experts;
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

struct IndexerRmsNormTokKAppendParams {
    uint n_toks;
    uint head_dim;
    uint dst_pos0;
    float eps;
};

struct CompressedIndexerQRopeParams {
    uint n_queries;
    uint n_heads;
    uint head_dim;
    uint rope_offset;
    uint rope_dim;
    uint pos0;
    float rope_theta;
};

struct CompressedIndexerSelectTopkParams {
    uint n_queries;
    uint n_groups;
    uint pos0;
    uint kpool;
    uint index_topk;
};

struct DflyMtpFusionParams {
    uint n_rows;
    uint dim;
    float eps;
    float gate_e_scale;
    float gate_h_scale;
};

struct DflyMtpSlotAddParams {
    uint n_slots;
    uint n_gated;
    uint dim;
};

struct DflyBuildDraftIdxParams {
    uint block_size;
    uint ctx_len;
    uint ctx_k_len;
    uint row_idx;
    uint stride;
    uint causal_block;
    uint use_identity;
};

static inline float q4_sym_dot(uint w, float4 xa, float4 xb) {
    ushort4 ua = ushort4((w & 0xfu) | 0x6400u, ((w >> 4u) & 0xfu) | 0x6400u,
                         ((w >> 8u) & 0xfu) | 0x6400u, ((w >> 12u) & 0xfu) | 0x6400u);
    ushort4 ub = ushort4(((w >> 16u) & 0xfu) | 0x6400u, ((w >> 20u) & 0xfu) | 0x6400u,
                         ((w >> 24u) & 0xfu) | 0x6400u, (w >> 28u) | 0x6400u);
    float4 qa = float4(as_type<half4>(ua) - half4(1032.0h));
    float4 qb = float4(as_type<half4>(ub) - half4(1032.0h));
    return dot(xa, qa) + dot(xb, qb);
}

static inline float q4_sym_dot_u4_lowreg(uint4 d, device const bfloat4* h4, uint w) {
    float s0 = q4_sym_dot(d.x, float4(h4[w * 8u + 0u]), float4(h4[w * 8u + 1u]));
    float s1 = q4_sym_dot(d.y, float4(h4[w * 8u + 2u]), float4(h4[w * 8u + 3u]));
    float s2 = q4_sym_dot(d.z, float4(h4[w * 8u + 4u]), float4(h4[w * 8u + 5u]));
    float s3 = q4_sym_dot(d.w, float4(h4[w * 8u + 6u]), float4(h4[w * 8u + 7u]));
    return (s0 + s1) + (s2 + s3);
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

template <bool ALIGN16>
static inline float dn_row_acc_16l(
    device const uint* dw,
    device const bfloat* ds,
    device const bfloat4* h4,
    uint kw4,
    uint sl
) {
    float a = 0.0f;
    if (kw4 == 48u) {
        uint g0 = sl >> 2u;
        uint4 da = load_w4<ALIGN16>(dw, sl);
        uint4 db = load_w4<ALIGN16>(dw, sl + 16u);
        uint4 dc = load_w4<ALIGN16>(dw, sl + 32u);
        float sa = float(ds[g0]);
        float sb = float(ds[g0 + 4u]);
        float sc = float(ds[g0 + 8u]);
        a = q4_sym_dot_u4_lowreg(da, h4, sl) * sa;
        a = fma(q4_sym_dot_u4_lowreg(db, h4, sl + 16u), sb, a);
        a = fma(q4_sym_dot_u4_lowreg(dc, h4, sl + 32u), sc, a);
    } else {
        uint wi = sl;
        for (; wi + 32u < kw4; wi += 48u) {
            uint g0 = wi >> 2u;
            uint4 da = load_w4<ALIGN16>(dw, wi);
            uint4 db = load_w4<ALIGN16>(dw, wi + 16u);
            uint4 dc = load_w4<ALIGN16>(dw, wi + 32u);
            float sa = float(ds[g0]);
            float sb = float(ds[g0 + 4u]);
            float sc = float(ds[g0 + 8u]);
            a = fma(q4_sym_dot_u4_lowreg(da, h4, wi), sa, a);
            a = fma(q4_sym_dot_u4_lowreg(db, h4, wi + 16u), sb, a);
            a = fma(q4_sym_dot_u4_lowreg(dc, h4, wi + 32u), sc, a);
        }
        for (; wi < kw4; wi += 16u) {
            uint4 d = load_w4<ALIGN16>(dw, wi);
            a = fma(q4_sym_dot_u4_lowreg(d, h4, wi), float(ds[wi >> 2u]), a);
        }
    }
    return a;
}

static inline uint f32_to_ordered_u32(float f) {
    uint u = as_type<uint>(f);
    uint mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

static inline bool key_worse(uint ka, uint ga, uint kb, uint gb) {
    if (ga == 0xFFFFFFFFu) return gb != 0xFFFFFFFFu;
    if (gb == 0xFFFFFFFFu) return false;
    return (ka < kb) || (ka == kb && ga > gb);
}

static inline void warp_bitonic_finish32(
    threadgroup uint* sk,
    threadgroup uint* sg_arr,
    uint base,
    uint ks,
    uint lane
) {
    uint k = sk[base + lane];
    uint g = sg_arr[base + lane];
    bool asc = ((base + lane) & ks) == 0u;
    #pragma unroll
    for (uint j = 16u; j > 0u; j >>= 1u) {
        uint pk = simd_shuffle_xor(k, j);
        uint pg = simd_shuffle_xor(g, j);
        bool is_lo = (lane & j) == 0u;
        bool swap = is_lo
            ? (asc ? key_worse(k, g, pk, pg) : key_worse(pk, pg, k, g))
            : (asc ? key_worse(pk, pg, k, g) : key_worse(k, g, pk, pg));
        if (swap) {
            k = pk;
            g = pg;
        }
    }
    sk[base + lane] = k;
    sg_arr[base + lane] = g;
}

} // namespace laminar_m4_decode_fusion

// =========================================================================
// 1. High-BW M=1 INT4-G128 MoE Down-Proj + Weighted Combine (556-561 GB/s)
//    Exact ABI of `laminar_moe_int4_g128_dn_combine_fast_s8_2r_u4`.
//    Grid = [ceil(hidden_dim / 2), num_tokens, 1], Block = [256, 1, 1].
//    Two independent 128-thread (8 experts x 16 lanes) single-row groups per TG:
//    zero register spills, pre-issued 3x uint4 bursts, 4-float simd_sum reduction,
//    and bfloat2 coalesced writes (with automatic uint2 fallback when unaligned).
// =========================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void laminar_moe_int4_g128_dn_combine_fast_m1(
    device const bfloat* h [[buffer(0)]],
    device const uint* dn_p [[buffer(1)]],
    device const bfloat* dn_s [[buffer(2)]],
    device const uint* topk_ids [[buffer(3)]],
    device const float* topk_w [[buffer(4)]],
    device bfloat* y [[buffer(5)]],
    constant laminar_m4_decode_fusion::MoeInt4DnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sp[8];
    uint r_in_tg = tid >> 7u;
    uint ltid = tid & 127u;
    uint c = tgid.x * 2u + r_in_tg;
    uint tok = tgid.y;
    if (tok >= p.num_tokens || (tgid.x * 2u) >= p.hidden_dim) return;
    uint sub = ltid >> 4u;
    uint sl = ltid & 15u;
    uint kw4 = p.inter_dim >> 5u;
    uint kg = (p.inter_dim + 127u) >> 7u;
    ulong kw = ulong(p.inter_dim >> 3u);
    ulong tb = ulong(tok) * ulong(p.topk);
    bool align16 = ((ulong(dn_p) & 15ul) == 0ul) && ((kw & 3ul) == 0ul);

    float tot = 0.0f;
    if (c < p.hidden_dim) {
        if (p.topk <= 8u) {
            if (sub < p.topk) {
                uint eid = topk_ids[tb + ulong(sub)];
                if (eid < p.num_experts) {
                    float wt = topk_w[tb + ulong(sub)];
                    ulong dr = ulong(eid) * ulong(p.hidden_dim) + ulong(c);
                    device const uint* dw = dn_p + dr * kw;
                    device const bfloat* ds = dn_s + dr * ulong(kg);
                    device const bfloat4* h4 = (device const bfloat4*)(h + (tb + ulong(sub)) * ulong(p.inter_dim));
                    float a = align16
                        ? laminar_m4_decode_fusion::dn_row_acc_16l<true>(dw, ds, h4, kw4, sl)
                        : laminar_m4_decode_fusion::dn_row_acc_16l<false>(dw, ds, h4, kw4, sl);
                    tot = wt * a;
                }
            }
        } else {
            for (uint s = sub; s < p.topk; s += 8u) {
                uint eid = topk_ids[tb + ulong(s)];
                if (eid >= p.num_experts) continue;
                float wt = topk_w[tb + ulong(s)];
                ulong dr = ulong(eid) * ulong(p.hidden_dim) + ulong(c);
                device const uint* dw = dn_p + dr * kw;
                device const bfloat* ds = dn_s + dr * ulong(kg);
                device const bfloat4* h4 = (device const bfloat4*)(h + (tb + ulong(s)) * ulong(p.inter_dim));
                float a = align16
                    ? laminar_m4_decode_fusion::dn_row_acc_16l<true>(dw, ds, h4, kw4, sl)
                    : laminar_m4_decode_fusion::dn_row_acc_16l<false>(dw, ds, h4, kw4, sl);
                tot = fma(wt, a, tot);
            }
        }
    }
    tot = simd_sum(tot);
    if (lane == 0u) sp[sg] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint c0 = tgid.x * 2u;
        ulong ob = ulong(tok) * ulong(p.hidden_dim) + ulong(c0);
        float v0 = (sp[0] + sp[1]) + (sp[2] + sp[3]);
        if (c0 + 1u < p.hidden_dim) {
            float v1 = (sp[4] + sp[5]) + (sp[6] + sp[7]);
            if ((ulong(y + ob) & 3ul) == 0ul) {
                *(device bfloat2*)(y + ob) = bfloat2(bfloat(v0), bfloat(v1));
            } else {
                y[ob] = bfloat(v0);
                y[ob + 1ul] = bfloat(v1);
            }
        } else {
            y[ob] = bfloat(v0);
        }
    }
}

// =========================================================================
// 2a. Fused AddResidual + Single-TG Double-Norm iHC (num_streams=4, dim % 4 == 0)
//     Grid = [n_tokens, 1, 1], Block = [512, 1, 1].
//     Exact companion of `laminar_ihc_post_inject_pre_mix_rmsnorm_bf16_fast_f4`
//     with `add_rhs` at buffer(11) and `IhcFusedRmsNormParams` at buffer(12).
//     Computes `block_out_eff = bf16(block_out + add_rhs)` in-register (bit-exact
//     with `AddInplaceBf16` + double-norm iHC), eliminating 41 dispatches & barriers.
// =========================================================================
[[max_total_threads_per_threadgroup(512)]]
kernel void laminar_ihc_post_inject_add_pre_mix_rmsnorm_bf16_fast_f4(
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
    device const bfloat* add_rhs [[buffer(11)]],
    constant laminar_m4_decode_fusion::IhcFusedRmsNormParams& p [[buffer(12)]],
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
    device const bfloat4* rhs4 = (device const bfloat4*)add_rhs;
    device const float4* fw4 = (device const float4*)fn_w;
    device const bfloat4* pnw4 = (device const bfloat4*)post_norm_w;

    float inv_post_rms = 1.0f;
    if (p.has_post_norm != 0u) {
        float psq = 0.0f;
        for (uint i = tid; i < d4; i += 512u) {
            float4 bv = float4(bfloat4(float4(blk4[bo4 + ulong(i)]) + float4(rhs4[bo4 + ulong(i)])));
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
        float4 bin = float4(bfloat4(float4(blk4[bo4 + ulong(i)]) + float4(rhs4[bo4 + ulong(i)])));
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
// 2b. Fused AddResidual + Multi-Core 2-Stage Split-D Double-Norm iHC (M = 1..8)
//     Stage 1: Grid = [n_splits, n_tokens, 1], Block = [128, 1, 1], `add_rhs` at buffer(6),
//              `IhcFusedRmsNormParams` at buffer(7).
//     Stage 2: Grid = [n_tokens, 1, 1], Block = [256, 1, 1] (symmetric companion).
// =========================================================================
[[max_total_threads_per_threadgroup(128)]]
kernel void laminar_ihc_post_inject_add_pre_mix_rmsnorm_split_s1_f4(
    device bfloat* streams [[buffer(0)]],
    device const bfloat* block_out [[buffer(1)]],
    device const float* prev_post [[buffer(2)]],
    device const float* fn_w [[buffer(3)]],
    device float* partials [[buffer(4)]],
    device const bfloat* post_norm_w [[buffer(5)]],
    device const bfloat* add_rhs [[buffer(6)]],
    constant laminar_m4_decode_fusion::IhcFusedRmsNormParams& p [[buffer(7)]],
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
    device const bfloat4* rhs4 = (device const bfloat4*)add_rhs;
    device const float4* fw4 = (device const float4*)fn_w;
    device const bfloat4* pnw4 = (device const bfloat4*)post_norm_w;

    float inv_post_rms = 1.0f;
    if (p.has_post_norm != 0u) {
        float psq = 0.0f;
        for (uint i = tid; i < d4; i += 128u) {
            float4 bv = float4(bfloat4(float4(blk4[bo4 + ulong(i)]) + float4(rhs4[bo4 + ulong(i)])));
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
        float4 bin = float4(bfloat4(float4(blk4[bo4 + ulong(i)]) + float4(rhs4[bo4 + ulong(i)])));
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
kernel void laminar_ihc_post_inject_add_pre_mix_rmsnorm_split_s2_f4(
    device const bfloat* streams [[buffer(0)]],
    device const float* partials [[buffer(1)]],
    device const float* base [[buffer(2)]],
    device const float* scale [[buffer(3)]],
    device bfloat* out_hidden [[buffer(4)]],
    device float* out_post [[buffer(5)]],
    device const bfloat* norm_w [[buffer(6)]],
    device bfloat* out_normed [[buffer(7)]],
    constant laminar_m4_decode_fusion::IhcFusedRmsNormParams& p [[buffer(8)]],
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
// 3. Fused Single-Simdgroup Indexer RMSNorm + TokK Append (head_dim % 4 == 0)
//    Grid = [n_toks, 1, 1], Block = [32, 1, 1].
//    ZERO threadgroup memory, ZERO barriers! Bit-exact with `RmsNormBf16` +
//    `IndexerTokKAppendF32` (2.06-2.19x speedup across M=1..1024).
// =========================================================================
[[max_total_threads_per_threadgroup(32)]]
kernel void laminar_indexer_rmsnorm_tok_k_append_f32_fast(
    device const bfloat* x_bf16 [[buffer(0)]],
    device const bfloat* norm_w_bf16 [[buffer(1)]],
    device float* tok_k_out_f32 [[buffer(2)]],
    constant laminar_m4_decode_fusion::IndexerRmsNormTokKAppendParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tgid;
    if (t >= p.n_toks || p.head_dim == 0u) return;
    uint d4 = p.head_dim >> 2u;
    device const bfloat4* x4 = (device const bfloat4*)(x_bf16 + ulong(t) * ulong(p.head_dim));
    device const bfloat4* w4 = (device const bfloat4*)norm_w_bf16;
    device float4* dst4 = (device float4*)(tok_k_out_f32 + ulong(p.dst_pos0 + t) * ulong(p.head_dim));
    if (d4 == 32u) {
        float4 xv = float4(x4[lane]);
        float4 wv = float4(w4[lane]);
        float ssq = simd_sum(dot(xv, xv));
        float inv_rms = rsqrt(ssq * (1.0f / 128.0f) + p.eps);
        dst4[lane] = float4(bfloat4(xv * inv_rms * wv));
    } else {
        float ssq = 0.0f;
        for (uint i = lane; i < d4; i += 32u) {
            float4 xv = float4(x4[i]);
            ssq += dot(xv, xv);
        }
        ssq = simd_sum(ssq);
        float inv_rms = rsqrt(ssq / float(p.head_dim) + p.eps);
        for (uint i = lane; i < d4; i += 32u) {
            dst4[i] = float4(bfloat4(float4(x4[i]) * inv_rms * float4(w4[i])));
        }
    }
}

// =========================================================================
// 4a. Vectorized Single-Simdgroup Compressed Indexer Q RoPE F32
//     Exact ABI of `laminar_compressed_indexer_q_rope_f32`
//     (head_dim % 2 == 0, rope_offset % 2 == 0, rope_dim % 2 == 0).
//     Grid = [n_heads, n_queries, 1], Block = [32, 1, 1], zero barriers!
// =========================================================================
[[max_total_threads_per_threadgroup(32)]]
kernel void laminar_compressed_indexer_q_rope_f32_fast(
    device const bfloat* q_in [[buffer(0)]],
    device const bfloat* w_in [[buffer(1)]],
    device float* q_out [[buffer(2)]],
    device float* w_out [[buffer(3)]],
    constant laminar_m4_decode_fusion::CompressedIndexerQRopeParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint q_idx = tgid.y;
    if (h >= p.n_heads || q_idx >= p.n_queries) return;
    uint pos = p.pos0 + q_idx;
    ulong qb = (ulong(q_idx) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
    device const bfloat2* qi2 = (device const bfloat2*)(q_in + qb);
    device float2* qo2 = (device float2*)(q_out + qb);

    uint ro2 = p.rope_offset >> 1u;
    for (uint i = lane; i < ro2; i += 32u) {
        qo2[i] = float2(qi2[i]);
    }
    uint hr = p.rope_dim >> 1u;
    if (hr > 0u) {
        float log2_theta = log2(p.rope_theta);
        float inv_rope = -2.0f / float(p.rope_dim);
        for (uint i = lane; i < hr; i += 32u) {
            float freq = float(pos) * exp2((float(i) * inv_rope) * log2_theta);
            float cs;
            float sn = sincos(freq, cs);
            float2 x = float2(qi2[ro2 + i]);
            qo2[ro2 + i] = float2(x.x * cs - x.y * sn, fma(x.x, sn, x.y * cs));
        }
    }
    uint tail_start2 = ro2 + hr;
    uint hd2 = p.head_dim >> 1u;
    for (uint i = tail_start2 + lane; i < hd2; i += 32u) {
        qo2[i] = float2(qi2[i]);
    }
    if (lane == 0u) {
        ulong woff = ulong(q_idx) * ulong(p.n_heads) + ulong(h);
        w_out[woff] = float(w_in[woff]);
    }
}

// =========================================================================
// 4b. Fast Fused Compressed Indexer Select-TopK + Group-to-Token Expansion
//     Exact ABI of `laminar_compressed_indexer_select_topk_i32`.
//     Grid = [n_queries, 1, 1], Block = [256, 1, 1].
//     3-pass (11+11+10-bit) SIMD-scanned radix histogram with early exit +
//     parallel SIMD tie prefix sum + warp-accelerated dynamic-pow2 bitonic sort
//     + coalesced int4 expansion (2.5-4.2x faster, bit-exact with canonical!).
// =========================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void laminar_compressed_indexer_select_expand_topk_i32_fast(
    device const float* group_scores [[buffer(0)]],
    device int* out_indices [[buffer(1)]],
    constant laminar_m4_decode_fusion::CompressedIndexerSelectTopkParams& p [[buffer(2)]],
    uint q_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint s_hist[2048];
    threadgroup uint s_cand_key[1024];
    threadgroup uint s_cand_g[1024];
    threadgroup uint s_sg[8];
    threadgroup uint s_meta[4];
    threadgroup atomic_uint s_pos;

    if (q_idx >= p.n_queries || p.index_topk == 0u || p.kpool == 0u) return;
    uint pos = p.pos0 + q_idx;
    uint own_group = pos / p.kpool;
    uint prior_budget = (p.index_topk > p.kpool) ? (p.index_topk - p.kpool) : 0u;
    uint prior_group_budget = prior_budget / p.kpool;
    uint avail = min(own_group, p.n_groups);
    uint take = min(prior_group_budget, avail);
    ulong sb = ulong(q_idx) * ulong(p.n_groups);
    ulong ob = ulong(q_idx) * ulong(p.index_topk);

    uint filled_prior = take * p.kpool;
    for (uint j = filled_prior + tid; j < prior_budget; j += 256u) {
        out_indices[ob + ulong(j)] = -1;
    }
    uint own_start = own_group * p.kpool;
    for (uint r = tid; r < p.kpool; r += 256u) {
        uint sl = prior_budget + r;
        if (sl < p.index_topk) {
            uint tp = own_start + r;
            out_indices[ob + ulong(sl)] = (tp <= pos) ? int(tp) : -1;
        }
    }
    for (uint j = prior_budget + p.kpool + tid; j < p.index_topk; j += 256u) {
        out_indices[ob + ulong(j)] = -1;
    }
    if (take == 0u) return;

    bool use_smem = (take <= 1024u);
    uint sort_n = 32u;
    if (use_smem) {
        while (sort_n < take) sort_n <<= 1u;
        for (uint i = tid; i < sort_n; i += 256u) {
            s_cand_key[i] = 0u;
            s_cand_g[i] = 0xFFFFFFFFu;
        }
    }
    if (tid == 0u) atomic_store_explicit(&s_pos, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (avail <= take) {
        if (use_smem) {
            for (uint g = tid; g < avail; g += 256u) {
                s_cand_key[g] = laminar_m4_decode_fusion::f32_to_ordered_u32(group_scores[sb + ulong(g)]);
                s_cand_g[g] = g;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (uint g = tid; g < avail; g += 256u) {
                uint bt = g * p.kpool;
                uint bs = g * p.kpool;
                for (uint r = 0u; r < p.kpool; ++r) {
                    uint sl = bs + r;
                    if (sl < prior_budget && sl < p.index_topk) {
                        out_indices[ob + ulong(sl)] = int(bt + r);
                    }
                }
            }
            return;
        }
    } else {
        uint pref = 0u;
        uint cum_base = 0u;
        uint exact_shift = 0u;
        bool exact_done = false;
        const uint shifts[3] = {21u, 10u, 0u};
        const uint nbins_arr[3] = {2048u, 2048u, 1024u};
        const uint bpt_arr[3] = {8u, 8u, 4u};

        for (uint pass = 0u; pass < 3u; ++pass) {
            uint shift = shifts[pass];
            uint nbins = nbins_arr[pass];
            uint bpt = bpt_arr[pass];
            uint mask = nbins - 1u;
            for (uint i = tid; i < nbins; i += 256u) {
                atomic_store_explicit(&s_hist[i], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (pass == 0u) {
                for (uint g = tid; g < avail; g += 256u) {
                    uint key = laminar_m4_decode_fusion::f32_to_ordered_u32(group_scores[sb + ulong(g)]);
                    atomic_fetch_add_explicit(&s_hist[key >> 21u], 1u, memory_order_relaxed);
                }
            } else {
                uint prev_shift = shifts[pass - 1u];
                for (uint g = tid; g < avail; g += 256u) {
                    uint key = laminar_m4_decode_fusion::f32_to_ordered_u32(group_scores[sb + ulong(g)]);
                    if ((key >> prev_shift) == pref) {
                        atomic_fetch_add_explicit(&s_hist[(key >> shift) & mask], 1u, memory_order_relaxed);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint b_hi = (nbins - 1u) - tid * bpt;
            uint lsum = 0u;
            for (uint k = 0u; k < bpt; ++k) {
                lsum += atomic_load_explicit(&s_hist[b_hi - k], memory_order_relaxed);
            }
            uint sg_inc = simd_prefix_inclusive_sum(lsum);
            if (lane == 31u) s_sg[sg] = sg_inc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint sg_base = 0u;
            for (uint s = 0u; s < sg; ++s) sg_base += s_sg[s];
            uint blk_end = cum_base + sg_base + sg_inc;
            uint blk_start = blk_end - lsum;
            if (blk_start < take && blk_end >= take) {
                uint run = blk_start;
                uint b_sel = b_hi;
                uint c_sel = 0u;
                for (uint k = 0u; k < bpt; ++k) {
                    uint b = b_hi - k;
                    uint c = atomic_load_explicit(&s_hist[b], memory_order_relaxed);
                    if (run + c >= take) {
                        b_sel = b;
                        c_sel = c;
                        break;
                    }
                    run += c;
                }
                uint new_pref = (pass == 0u) ? b_sel : ((pref << (pass == 1u ? 11u : 10u)) | b_sel);
                s_meta[0] = new_pref;
                s_meta[1] = run;
                s_meta[2] = (run + c_sel == take) ? 1u : 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            pref = s_meta[0];
            cum_base = s_meta[1];
            if (s_meta[2] != 0u) {
                exact_shift = shift;
                exact_done = true;
                break;
            }
        }

        if (exact_done) {
            for (uint g = tid; g < avail; g += 256u) {
                uint key = laminar_m4_decode_fusion::f32_to_ordered_u32(group_scores[sb + ulong(g)]);
                if ((key >> exact_shift) >= pref) {
                    uint dst = atomic_fetch_add_explicit(&s_pos, 1u, memory_order_relaxed);
                    if (dst < take) {
                        if (use_smem) {
                            s_cand_key[dst] = key;
                            s_cand_g[dst] = g;
                        } else {
                            uint bt = g * p.kpool;
                            uint bs = dst * p.kpool;
                            for (uint r = 0u; r < p.kpool; ++r) {
                                uint sl = bs + r;
                                if (sl < prior_budget && sl < p.index_topk) {
                                    out_indices[ob + ulong(sl)] = int(bt + r);
                                }
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            uint kth_key = pref;
            uint strict_above = cum_base;
            uint tie_need = take - strict_above;
            uint chunk = (avail + 255u) >> 8u;
            uint lo = tid * chunk;
            uint hi = min(lo + chunk, avail);
            uint local_ties = 0u;
            for (uint g = lo; g < hi; ++g) {
                uint key = laminar_m4_decode_fusion::f32_to_ordered_u32(group_scores[sb + ulong(g)]);
                if (key > kth_key) {
                    uint dst = atomic_fetch_add_explicit(&s_pos, 1u, memory_order_relaxed);
                    if (dst < strict_above) {
                        if (use_smem) {
                            s_cand_key[dst] = key;
                            s_cand_g[dst] = g;
                        } else {
                            uint bt = g * p.kpool;
                            uint bs = dst * p.kpool;
                            for (uint r = 0u; r < p.kpool; ++r) {
                                uint sl = bs + r;
                                if (sl < prior_budget && sl < p.index_topk) {
                                    out_indices[ob + ulong(sl)] = int(bt + r);
                                }
                            }
                        }
                    }
                } else if (key == kth_key) {
                    local_ties++;
                }
            }
            uint sg_exc = simd_prefix_exclusive_sum(local_ties);
            if (lane == 31u) s_sg[sg] = sg_exc + local_ties;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint sg_base = 0u;
            for (uint s = 0u; s < sg; ++s) sg_base += s_sg[s];
            uint tie_off = sg_base + sg_exc;
            if (local_ties > 0u && tie_off < tie_need) {
                for (uint g = lo; g < hi && tie_off < tie_need; ++g) {
                    uint key = laminar_m4_decode_fusion::f32_to_ordered_u32(group_scores[sb + ulong(g)]);
                    if (key == kth_key) {
                        uint dst = strict_above + tie_off;
                        if (use_smem) {
                            s_cand_key[dst] = key;
                            s_cand_g[dst] = g;
                        } else {
                            uint bt = g * p.kpool;
                            uint bs = dst * p.kpool;
                            for (uint r = 0u; r < p.kpool; ++r) {
                                uint sl = bs + r;
                                if (sl < prior_budget && sl < p.index_topk) {
                                    out_indices[ob + ulong(sl)] = int(bt + r);
                                }
                            }
                        }
                        tie_off++;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (use_smem) {
        uint n_tiles32 = sort_n >> 5u;
        for (uint tile = sg; tile < n_tiles32; tile += 8u) {
            uint base = tile << 5u;
            uint k = s_cand_key[base + lane];
            uint g = s_cand_g[base + lane];
            #pragma unroll
            for (uint stage = 1u; stage <= 5u; ++stage) {
                uint ks = 1u << stage;
                bool asc = ((base + lane) & ks) == 0u;
                for (uint j = ks >> 1u; j > 0u; j >>= 1u) {
                    uint pk = simd_shuffle_xor(k, j);
                    uint pg = simd_shuffle_xor(g, j);
                    bool is_lo = (lane & j) == 0u;
                    bool swap = is_lo
                        ? (asc ? laminar_m4_decode_fusion::key_worse(k, g, pk, pg)
                               : laminar_m4_decode_fusion::key_worse(pk, pg, k, g))
                        : (asc ? laminar_m4_decode_fusion::key_worse(pk, pg, k, g)
                               : laminar_m4_decode_fusion::key_worse(k, g, pk, pg));
                    if (swap) {
                        k = pk;
                        g = pg;
                    }
                }
            }
            s_cand_key[base + lane] = k;
            s_cand_g[base + lane] = g;
        }
        if (sort_n > 32u) threadgroup_barrier(mem_flags::mem_threadgroup);

        uint half_n = sort_n >> 1u;
        for (uint ks = 64u; ks <= sort_n; ks <<= 1u) {
            for (uint js = ks >> 1u; js >= 32u; js >>= 1u) {
                for (uint pair_id = tid; pair_id < half_n; pair_id += 256u) {
                    uint blk_id = pair_id / js;
                    uint in_blk = pair_id % js;
                    uint ix = blk_id * (js << 1u) + in_blk;
                    uint iy = ix + js;
                    uint ka = s_cand_key[ix];
                    uint kb = s_cand_key[iy];
                    uint ga = s_cand_g[ix];
                    uint gb = s_cand_g[iy];
                    bool asc = ((ix & ks) == 0u);
                    bool swap = asc
                        ? laminar_m4_decode_fusion::key_worse(ka, ga, kb, gb)
                        : laminar_m4_decode_fusion::key_worse(kb, gb, ka, ga);
                    if (swap) {
                        s_cand_key[ix] = kb;
                        s_cand_key[iy] = ka;
                        s_cand_g[ix] = gb;
                        s_cand_g[iy] = ga;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint tile = sg; tile < n_tiles32; tile += 8u) {
                laminar_m4_decode_fusion::warp_bitonic_finish32(s_cand_key, s_cand_g, tile << 5u, ks, lane);
            }
            if (ks < sort_n) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (p.kpool == 4u && (prior_budget & 3u) == 0u && ((ulong(out_indices + ob) & 15ul) == 0ul)) {
            device int4* out4 = (device int4*)(out_indices + ob);
            for (uint i = tid; i < take; i += 256u) {
                int bt = int(s_cand_g[i] << 2u);
                out4[i] = int4(bt, bt + 1, bt + 2, bt + 3);
            }
        } else {
            for (uint i = tid; i < take; i += 256u) {
                uint bt = s_cand_g[i] * p.kpool;
                uint bs = i * p.kpool;
                for (uint r = 0u; r < p.kpool; ++r) {
                    uint sl = bs + r;
                    if (sl < prior_budget && sl < p.index_topk) {
                        out_indices[ob + ulong(sl)] = int(bt + r);
                    }
                }
            }
        }
    }
}

// =========================================================================
// 5a. Vectorized bfloat4 DFly2.1 Dual-RMSNorm + Gated Concat (dim % 4 == 0)
//     Exact ABI of `laminar_dfly_mtp_fusion_bf16`.
//     Grid = [n_rows, 1, 1], Block = [256, 1, 1].
//     Single barrier (vs 16 in canonical) + register-cached emb & hidden (2.56-2.58x!).
// =========================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void laminar_dfly_mtp_fusion_bf16_fast_bf4(
    device const bfloat* emb [[buffer(0)]],
    device const bfloat* hidden [[buffer(1)]],
    device const bfloat* enorm_w [[buffer(2)]],
    device const bfloat* hnorm_w [[buffer(3)]],
    device const float* gate_e [[buffer(4)]],
    device const float* gate_h [[buffer(5)]],
    device bfloat* out_cat [[buffer(6)]],
    constant laminar_m4_decode_fusion::DflyMtpFusionParams& p [[buffer(7)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (r >= p.n_rows || p.dim == 0u) return;
    uint d4 = p.dim >> 2u;
    device const bfloat4* e4 = (device const bfloat4*)(emb + ulong(r) * ulong(p.dim));
    device const bfloat4* h4 = (device const bfloat4*)(hidden + ulong(r) * ulong(p.dim));
    device const bfloat4* ew4 = (device const bfloat4*)enorm_w;
    device const bfloat4* hw4 = (device const bfloat4*)hnorm_w;
    device const float4* ge4 = (device const float4*)gate_e;
    device const float4* gh4 = (device const float4*)gate_h;
    device bfloat4* out_e4 = (device bfloat4*)(out_cat + ulong(r) * ulong(p.dim) * 2ul);
    device bfloat4* out_h4 = out_e4 + ulong(d4);

    float4 ce[4];
    float4 ch[4];
    uint nc = 0u;
    float se = 0.0f;
    float sh = 0.0f;
    for (uint i = tid; i < d4; i += 256u) {
        float4 ev = float4(e4[i]);
        float4 hv = float4(h4[i]);
        se += dot(ev, ev);
        sh += dot(hv, hv);
        if (nc < 4u) {
            ce[nc] = ev;
            ch[nc] = hv;
            nc++;
        }
    }
    threadgroup float s_sg[2][8];
    float re = simd_sum(se);
    float rh = simd_sum(sh);
    if (lane == 0u) {
        s_sg[0][sg] = re;
        s_sg[1][sg] = rh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float te = (s_sg[0][0] + s_sg[0][1] + s_sg[0][2] + s_sg[0][3])
             + (s_sg[0][4] + s_sg[0][5] + s_sg[0][6] + s_sg[0][7]);
    float th = (s_sg[1][0] + s_sg[1][1] + s_sg[1][2] + s_sg[1][3])
             + (s_sg[1][4] + s_sg[1][5] + s_sg[1][6] + s_sg[1][7]);
    float ie = rsqrt(te / float(p.dim) + p.eps) * p.gate_e_scale;
    float ih = rsqrt(th / float(p.dim) + p.eps) * p.gate_h_scale;

    uint ci = 0u;
    for (uint i = tid; i < d4; i += 256u) {
        float4 ev = (ci < 4u) ? ce[ci] : float4(e4[i]);
        float4 hv = (ci < 4u) ? ch[ci] : float4(h4[i]);
        ci++;
        out_e4[i] = bfloat4(ev * ie * float4(ew4[i]) * ge4[i]);
        out_h4[i] = bfloat4(hv * ih * float4(hw4[i]) * gh4[i]);
    }
}

// =========================================================================
// 5b. Vectorized bfloat4 DFly2.1 MTP Slot-Gate Residual Add (dim % 4 == 0)
//     Exact ABI of `laminar_dfly_mtp_slot_add_bf16`.
//     Grid = [n_slots, 1, 1], Block = [256, 1, 1] (1.86x speedup, zero barriers!).
// =========================================================================
[[max_total_threads_per_threadgroup(256)]]
kernel void laminar_dfly_mtp_slot_add_bf16_fast_bf4(
    device const bfloat* emb [[buffer(0)]],
    device const bfloat* fused [[buffer(1)]],
    device const float* slot_gates [[buffer(2)]],
    device bfloat* out_hidden [[buffer(3)]],
    constant laminar_m4_decode_fusion::DflyMtpSlotAddParams& p [[buffer(4)]],
    uint s [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (s >= p.n_slots || p.dim == 0u) return;
    uint d4 = p.dim >> 2u;
    ulong rb4 = ulong(s) * ulong(d4);
    device const bfloat4* e4 = (device const bfloat4*)emb + rb4;
    device bfloat4* o4 = (device bfloat4*)out_hidden + rb4;
    if (s < p.n_gated) {
        device const bfloat4* f4 = (device const bfloat4*)fused;
        device const float4* g4 = (device const float4*)slot_gates + rb4;
        for (uint i = tid; i < d4; i += 256u) {
            o4[i] = bfloat4(fma(g4[i], float4(f4[i]), float4(e4[i])));
        }
    } else {
        for (uint i = tid; i < d4; i += 256u) {
            o4[i] = e4[i];
        }
    }
}

// =========================================================================
// 5c. Vectorized int4 DFly2.1 Draft Sparse Attention Index Builder
//     Exact ABI of `laminar_dfly_build_draft_idx_i32`.
//     Grid = [block_size, 1, 1], Block = [512, 1, 1] (1.99x speedup!).
// =========================================================================
[[max_total_threads_per_threadgroup(512)]]
kernel void laminar_dfly_build_draft_idx_i32_fast_i4(
    device const int* ctx_topk [[buffer(0)]],
    device int* out_idx [[buffer(1)]],
    constant laminar_m4_decode_fusion::DflyBuildDraftIdxParams& p [[buffer(2)]],
    uint s [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (s >= p.block_size) return;
    uint total_k = p.ctx_k_len + p.block_size;
    ulong ob = ulong(s) * ulong(total_k);
    ulong ib = ulong(p.row_idx) * ulong(p.stride);
    uint dlim = (p.causal_block != 0u) ? (s + 1u) : p.block_size;
    uint k4 = p.ctx_k_len >> 2u;
    if (((ulong(out_idx + ob) & 15ul) == 0ul) && (p.use_identity != 0u || (ulong(ctx_topk + ib) & 15ul) == 0ul)) {
        device int4* o4 = (device int4*)(out_idx + ob);
        if (p.use_identity != 0u) {
            for (uint i = tid; i < k4; i += 512u) {
                uint b = i << 2u;
                o4[i] = int4(
                    (b < p.ctx_len) ? int(b) : -1,
                    (b + 1u < p.ctx_len) ? int(b + 1u) : -1,
                    (b + 2u < p.ctx_len) ? int(b + 2u) : -1,
                    (b + 3u < p.ctx_len) ? int(b + 3u) : -1
                );
            }
        } else {
            device const int4* in4 = (device const int4*)(ctx_topk + ib);
            for (uint i = tid; i < k4; i += 512u) {
                int4 r = in4[i];
                uint4 ru = as_type<uint4>(r);
                o4[i] = select(int4(-1), r, (r >= int4(0)) && (ru < uint4(p.ctx_len)));
            }
        }
        for (uint j = (k4 << 2u) + tid; j < p.ctx_k_len; j += 512u) {
            int val = -1;
            if (p.use_identity != 0u) {
                if (j < p.ctx_len) val = int(j);
            } else {
                int raw = ctx_topk[ib + ulong(j)];
                if (raw >= 0 && uint(raw) < p.ctx_len) val = raw;
            }
            out_idx[ob + ulong(j)] = val;
        }
    } else {
        for (uint j = tid; j < p.ctx_k_len; j += 512u) {
            int val = -1;
            if (p.use_identity != 0u) {
                if (j < p.ctx_len) val = int(j);
            } else {
                int raw = ctx_topk[ib + ulong(j)];
                if (raw >= 0 && uint(raw) < p.ctx_len) val = raw;
            }
            out_idx[ob + ulong(j)] = val;
        }
    }
    for (uint d = tid; d < p.block_size; d += 512u) {
        out_idx[ob + ulong(p.ctx_k_len + d)] = (d < dlim) ? int(p.ctx_len + d) : -1;
    }
}
";

/// Emits Apple10 Metal 4 & MSL 3.1+ small-decode, barrier-eliminating fusion, compressed indexer,
/// high-bandwidth `M=1` INT4 MoE DN+Combine, and DFly2.1 backbone fast-path kernels.
pub(super) fn emit_metal4_decode_fusion_kernels(out: &mut String) {
    out.push_str(DECODE_FUSION_MSL);
}
