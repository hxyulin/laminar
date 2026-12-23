//! MSL 3.1+ (Metal 3.1 & Apple10 Metal 4.0) low-batch verify (`T = 1..11`) fast-path kernels for
//! `T16` (`K = 2, 3`, `S = 10`, `"T16Q"` Quad `half4` LUT, pre-rotated activations) routed MoE and
//! `BF16 -> F16` 256-point orthonormal FWHT:
//! - `laminar_t16_k{2,3}_gu_verify_quad_r2` (`bfloat` input -> `bfloat` `expert_hidden`)
//! - `laminar_t16_k{2,3}_w2_ep_verify_quad_r4` (`bfloat` input -> `bfloat` `slot_out`)
//! - `laminar_t16_k{2,3}_gu_verify_quad_r2_f16` (`half` input -> `bfloat` `expert_hidden`)
//! - `laminar_t16_k{2,3}_w2_ep_verify_quad_r4_f16` (`half` input -> `bfloat` `slot_out`)
//! - `laminar_fwht256_bf16_to_f16` (`bfloat` input -> `half` output, matching `laminar_fwht256_bf16` ABI)
//!
//! Uses direct-read `R=2` Gate+Up+SwiGLU and expert-parallel `R=4` W2 with compile-time unrolled
//! `BC = 1..=4` plus 1x-weight-read split-row `BC = 5..=8` hot-expert paths (zero spills).

use std::fmt::Write as _;

const METAL4_T16_VERIFY_MSL: &str = r"
// --- Laminar MSL 3.1+ T16 (K=2, 3, Quad-LUT) Verify Fast Paths & BF16->F16 FWHT-256 ---
struct LaminarT16VerifyGuParams {
    uint num_tokens;
    uint topk;
    uint hidden_dim;
    uint inter_dim;
    uint group_shift;
    float swiglu_limit;
};

struct LaminarT16VerifyW2Params {
    uint num_tokens;
    uint topk;
    uint latent_dim;
    uint hidden_dim;
    uint group_shift;
};

struct LaminarFwht256Params {
    uint rows;
    uint k;
};

namespace laminar_m4_t16_verify {

constant float kT16VerifyInvRms = 0.0192275058f;
constant float kT16VerifyGaussInvRms = 0.022765245f;
constant uint kT16QuadLutMagic = 0x54313651u;
constant uint kT16Pair12LutMagic = 0x54313250u;
constant uint kT16Pair12I8LutMagic = 0x54313243u;

static inline float silu_f32(float x) {
    return x / (1.0f + exp(-x));
}

static inline float t16_load_scale_f32(device const uchar* base, ulong elem_idx, bool is_ue4m4) {
    if (is_ue4m4) {
        uchar b = base[elem_idx];
        return (b == 0u) ? 0.0f : float(as_type<half>(ushort((uint(b) << 6u) + 0x1000u)));
    }
    return float(((device const half*)base)[elem_idx]);
}

static inline bfloat swiglu_bf16(float gv, float uv, float limit) {
    if (limit > 0.0f) {
        gv = min(gv, limit);
        uv = clamp(uv, -limit, limit);
    }
    return bfloat(silu_f32(gv) * uv);
}

static inline uint fast_div_topk(uint tsv, uint topk, float inv_topk) {
    if (tsv < 0x00800000u) {
        uint q = uint(float(tsv) * inv_topk);
        return ((q + 1u) * topk <= tsv) ? (q + 1u) : ((q * topk > tsv) ? (q - 1u) : q);
    }
    return tsv / topk;
}

static inline device const uchar* resolve_lut_bytes(
    device const uchar* cb_u8,
    uint group_shift,
    thread uint& lut_kind
) {
    uint magic = *(device const uint*)cb_u8;
    if (magic == kT16Pair12I8LutMagic) {
        lut_kind = 2u;
        return cb_u8 + 16u;
    }
    if (magic == kT16Pair12LutMagic || (group_shift & 0x20000000u) != 0u) {
        lut_kind = 1u;
        return (magic == kT16Pair12LutMagic) ? (cb_u8 + 16u) : cb_u8;
    }
    lut_kind = 0u;
    return (magic == kT16QuadLutMagic) ? (cb_u8 + 16u) : cb_u8;
}

static inline half4 load_act_h4(device const bfloat* ptr) {
    return half4(*(device const bfloat4*)ptr);
}

static inline half4 load_act_h4(device const half* ptr) {
    return *(device const half4*)ptr;
}

template <uint K_TOTAL>
static inline void extract_pair(
    device const uint* w32,
    uint lane,
    thread uint& win0,
    thread uint& win1
) {
    constexpr uint kWords = 4u * K_TOTAL;
    uint bit_off = lane * (4u * K_TOTAL);
    uint w0 = bit_off >> 5u;
    uint w1 = (w0 + 1u == kWords) ? 0u : (w0 + 1u);
    uint sh = bit_off & 31u;
    ulong pair = (ulong(w32[w1]) << 32ul) | ulong(w32[w0]);
    uint w = uint(pair >> sh);
    win0 = w;
    win1 = w >> (2u * K_TOTAL);
}

template <uint K_TOTAL, uint LUT_KIND>
static inline void decode8_lut(
    uint win0,
    uint win1,
    device const uchar* lut_bytes,
    thread half4& v0,
    thread half4& v1
) {
    if (LUT_KIND == 2u) {
        device const char2* plut = (device const char2*)lut_bytes;
        v0 = half4(half2(plut[win0 & 0x1FFFu]), half2(plut[(win0 >> K_TOTAL) & 0x1FFFu]));
        v1 = half4(half2(plut[win1 & 0x1FFFu]), half2(plut[(win1 >> K_TOTAL) & 0x1FFFu]));
    } else if (LUT_KIND == 1u) {
        device const half2* plut = (device const half2*)lut_bytes;
        v0 = half4(plut[win0 & 0x1FFFu], plut[(win0 >> K_TOTAL) & 0x1FFFu]);
        v1 = half4(plut[win1 & 0x1FFFu], plut[(win1 >> K_TOTAL) & 0x1FFFu]);
    } else {
        constexpr uint kQuadMask = (1u << (10u + K_TOTAL + (K_TOTAL / 2u))) - 1u;
        device const half4* qlut = (device const half4*)lut_bytes;
        v0 = qlut[win0 & kQuadMask];
        v1 = qlut[win1 & kQuadMask];
    }
}

// Direct-Read R=2 Quad/Pair12-LUT Gate+Up+SwiGLU (BC = 1..=4)
template <uint K_TOTAL, uint BC, typename ActT, uint LUT_KIND>
static inline void gu_run_bc(
    device const ActT* x,
    device const uint* sorted_tok_slot,
    device const uchar* gq0,
    device const uchar* gs0,
    device const uchar* uq0,
    device const uchar* us0,
    device const uchar* lut_bytes,
    device bfloat* expert_hidden,
    uint pos,
    uint topk,
    float inv_topk,
    uint hidden_dim,
    uint inter_dim,
    uint out_n0,
    uint row1_ok,
    ulong rb,
    ulong rs,
    uint n_chunks,
    uint group_shift,
    float swiglu_limit,
    uint lane
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;
    const uint gshift = group_shift & 0x1fffffffu;
    uint ts[BC];
    device const ActT* xp[BC];
    float ag0[BC], ag1[BC], au0[BC], au1[BC];
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        ts[t] = sorted_tok_slot[pos + t];
        uint tok = fast_div_topk(ts[t], topk, inv_topk);
        xp[t] = x + ulong(tok) * ulong(hidden_dim) + lane * 8u;
        ag0[t] = 0.0f; ag1[t] = 0.0f; au0[t] = 0.0f; au1[t] = 0.0f;
    }
    ulong r1b = ulong(row1_ok) * rb;
    ulong r1s = ulong(row1_ok) * rs;
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        uint s_idx = (c0 + lane * 8u) >> gshift;
        ulong ch_off = ulong(ch) * kChBytes;
        half4 x0[BC], x1[BC];
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) {
            x0[t] = load_act_h4(xp[t] + c0);
            x1[t] = load_act_h4(xp[t] + c0 + 4u);
        }
        uint w0, w1;
        half4 wg0, wg1, wu0, wu1;

        // Row 0
        extract_pair<K_TOTAL>((device const uint*)(gq0 + ch_off), lane, w0, w1);
        decode8_lut<K_TOTAL, LUT_KIND>(w0, w1, lut_bytes, wg0, wg1);
        float sg0 = t16_load_scale_f32(gs0, ulong(s_idx), is_ue4m4);
        extract_pair<K_TOTAL>((device const uint*)(uq0 + ch_off), lane, w0, w1);
        decode8_lut<K_TOTAL, LUT_KIND>(w0, w1, lut_bytes, wu0, wu1);
        float su0 = t16_load_scale_f32(us0, ulong(s_idx), is_ue4m4);
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) {
            ag0[t] = fma(float(dot(wg0, x0[t]) + dot(wg1, x1[t])), sg0, ag0[t]);
            au0[t] = fma(float(dot(wu0, x0[t]) + dot(wu1, x1[t])), su0, au0[t]);
        }

        // Row 1
        extract_pair<K_TOTAL>((device const uint*)(gq0 + r1b + ch_off), lane, w0, w1);
        decode8_lut<K_TOTAL, LUT_KIND>(w0, w1, lut_bytes, wg0, wg1);
        float sg1 = t16_load_scale_f32(gs0, r1s + ulong(s_idx), is_ue4m4);
        extract_pair<K_TOTAL>((device const uint*)(uq0 + r1b + ch_off), lane, w0, w1);
        decode8_lut<K_TOTAL, LUT_KIND>(w0, w1, lut_bytes, wu0, wu1);
        float su1 = t16_load_scale_f32(us0, r1s + ulong(s_idx), is_ue4m4);
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) {
            ag1[t] = fma(float(dot(wg0, x0[t]) + dot(wg1, x1[t])), sg1, ag1[t]);
            au1[t] = fma(float(dot(wu0, x0[t]) + dot(wu1, x1[t])), su1, au1[t]);
        }
    }
    constexpr float inv_rms = (LUT_KIND == 2u) ? kT16VerifyGaussInvRms : kT16VerifyInvRms;
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        float gv0 = simd_sum(ag0[t]) * inv_rms;
        float uv0 = simd_sum(au0[t]) * inv_rms;
        float gv1 = simd_sum(ag1[t]) * inv_rms;
        float uv1 = simd_sum(au1[t]) * inv_rms;
        if (lane == 0u) {
            ulong base = ulong(ts[t]) * ulong(inter_dim) + ulong(out_n0);
            expert_hidden[base] = swiglu_bf16(gv0, uv0, swiglu_limit);
            if (row1_ok != 0u) {
                expert_hidden[base + 1ul] = swiglu_bf16(gv1, uv1, swiglu_limit);
            }
        }
    }
}

// Single-row-at-a-time 1x-weight-read path for hot experts (BC in 5..=8, <= 16 float accs).
template <uint K_TOTAL, uint BC, typename ActT, uint LUT_KIND>
static inline void gu_run_bc_1r(
    device const ActT* x,
    device const uint* sorted_tok_slot,
    device const uchar* gq_row,
    device const uchar* gs_row,
    device const uchar* uq_row,
    device const uchar* us_row,
    device const uchar* lut_bytes,
    device bfloat* expert_hidden,
    uint pos,
    uint topk,
    float inv_topk,
    uint hidden_dim,
    uint inter_dim,
    uint out_n,
    uint n_chunks,
    uint group_shift,
    float swiglu_limit,
    uint lane
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;
    const uint gshift = group_shift & 0x1fffffffu;
    uint ts[BC];
    device const ActT* xp[BC];
    float ag[BC], au[BC];
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        ts[t] = sorted_tok_slot[pos + t];
        uint tok = fast_div_topk(ts[t], topk, inv_topk);
        xp[t] = x + ulong(tok) * ulong(hidden_dim) + lane * 8u;
        ag[t] = 0.0f; au[t] = 0.0f;
    }
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        uint s_idx = (c0 + lane * 8u) >> gshift;
        ulong ch_off = ulong(ch) * kChBytes;
        uint w0, w1;
        half4 wg0, wg1, wu0, wu1;
        extract_pair<K_TOTAL>((device const uint*)(gq_row + ch_off), lane, w0, w1);
        decode8_lut<K_TOTAL, LUT_KIND>(w0, w1, lut_bytes, wg0, wg1);
        float sg = t16_load_scale_f32(gs_row, ulong(s_idx), is_ue4m4);
        extract_pair<K_TOTAL>((device const uint*)(uq_row + ch_off), lane, w0, w1);
        decode8_lut<K_TOTAL, LUT_KIND>(w0, w1, lut_bytes, wu0, wu1);
        float su = t16_load_scale_f32(us_row, ulong(s_idx), is_ue4m4);
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) {
            half4 x0 = load_act_h4(xp[t] + c0);
            half4 x1 = load_act_h4(xp[t] + c0 + 4u);
            ag[t] = fma(float(dot(wg0, x0) + dot(wg1, x1)), sg, ag[t]);
            au[t] = fma(float(dot(wu0, x0) + dot(wu1, x1)), su, au[t]);
        }
    }
    constexpr float inv_rms = (LUT_KIND == 2u) ? kT16VerifyGaussInvRms : kT16VerifyInvRms;
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        float gv = simd_sum(ag[t]) * inv_rms;
        float uv = simd_sum(au[t]) * inv_rms;
        if (lane == 0u) {
            expert_hidden[ulong(ts[t]) * ulong(inter_dim) + ulong(out_n)] =
                swiglu_bf16(gv, uv, swiglu_limit);
        }
    }
}

template <uint K_TOTAL, uint BC, typename ActT, uint LUT_KIND>
static inline void gu_run_bc_hot(
    device const ActT* x,
    device const uint* sorted_tok_slot,
    device const uchar* gq0,
    device const uchar* gs0,
    device const uchar* uq0,
    device const uchar* us0,
    device const uchar* lut_bytes,
    device bfloat* expert_hidden,
    uint pos,
    uint topk,
    float inv_topk,
    uint hidden_dim,
    uint inter_dim,
    uint out_n0,
    uint row1_ok,
    ulong rb,
    ulong rs,
    uint n_chunks,
    uint group_shift,
    float swiglu_limit,
    uint lane
) {
    const ulong rs_bytes = ((group_shift & 0x80000000u) != 0u) ? rs : (rs << 1ul);
    gu_run_bc_1r<K_TOTAL, BC, ActT, LUT_KIND>(
        x, sorted_tok_slot, gq0, gs0, uq0, us0, lut_bytes, expert_hidden,
        pos, topk, inv_topk, hidden_dim, inter_dim, out_n0, n_chunks, group_shift, swiglu_limit, lane
    );
    if (row1_ok != 0u) {
        gu_run_bc_1r<K_TOTAL, BC, ActT, LUT_KIND>(
            x, sorted_tok_slot, gq0 + rb, gs0 + rs_bytes, uq0 + rb, us0 + rs_bytes, lut_bytes, expert_hidden,
            pos, topk, inv_topk, hidden_dim, inter_dim, out_n0 + 1u, n_chunks, group_shift, swiglu_limit, lane
        );
    }
}

template <uint K_TOTAL, typename ActT, uint LUT_KIND>
static inline void gu_verify_body(
    device const ActT* x,
    device const uint* sorted_tok_slot,
    device const uchar* gq0,
    device const uchar* gs0,
    device const uchar* uq0,
    device const uchar* us0,
    device const uchar* lut_bytes,
    device bfloat* expert_hidden,
    uint start,
    uint end,
    uint out_n0,
    uint row1_ok,
    ulong rb,
    ulong rs,
    uint n_chunks,
    constant LaminarT16VerifyGuParams& p,
    float inv_topk,
    uint lane
) {
    uint pos = start;
    while (pos + 8u <= end) {
        gu_run_bc_hot<K_TOTAL, 8u, ActT, LUT_KIND>(
            x, sorted_tok_slot, gq0, gs0, uq0, us0, lut_bytes, expert_hidden,
            pos, p.topk, inv_topk, p.hidden_dim, p.inter_dim, out_n0, row1_ok,
            rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
        pos += 8u;
    }
    uint rem = end - pos;
    if (rem == 7u) {
        gu_run_bc_hot<K_TOTAL, 7u, ActT, LUT_KIND>(
            x, sorted_tok_slot, gq0, gs0, uq0, us0, lut_bytes, expert_hidden,
            pos, p.topk, inv_topk, p.hidden_dim, p.inter_dim, out_n0, row1_ok,
            rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
    } else if (rem == 6u) {
        gu_run_bc_hot<K_TOTAL, 6u, ActT, LUT_KIND>(
            x, sorted_tok_slot, gq0, gs0, uq0, us0, lut_bytes, expert_hidden,
            pos, p.topk, inv_topk, p.hidden_dim, p.inter_dim, out_n0, row1_ok,
            rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
    } else if (rem == 5u) {
        gu_run_bc_hot<K_TOTAL, 5u, ActT, LUT_KIND>(
            x, sorted_tok_slot, gq0, gs0, uq0, us0, lut_bytes, expert_hidden,
            pos, p.topk, inv_topk, p.hidden_dim, p.inter_dim, out_n0, row1_ok,
            rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
    } else if (rem == 4u) {
        gu_run_bc<K_TOTAL, 4u, ActT, LUT_KIND>(
            x, sorted_tok_slot, gq0, gs0, uq0, us0, lut_bytes, expert_hidden,
            pos, p.topk, inv_topk, p.hidden_dim, p.inter_dim, out_n0, row1_ok,
            rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
    } else if (rem == 3u) {
        gu_run_bc<K_TOTAL, 3u, ActT, LUT_KIND>(
            x, sorted_tok_slot, gq0, gs0, uq0, us0, lut_bytes, expert_hidden,
            pos, p.topk, inv_topk, p.hidden_dim, p.inter_dim, out_n0, row1_ok,
            rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
    } else if (rem == 2u) {
        gu_run_bc<K_TOTAL, 2u, ActT, LUT_KIND>(
            x, sorted_tok_slot, gq0, gs0, uq0, us0, lut_bytes, expert_hidden,
            pos, p.topk, inv_topk, p.hidden_dim, p.inter_dim, out_n0, row1_ok,
            rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
    } else if (rem == 1u) {
        gu_run_bc<K_TOTAL, 1u, ActT, LUT_KIND>(
            x, sorted_tok_slot, gq0, gs0, uq0, us0, lut_bytes, expert_hidden,
            pos, p.topk, inv_topk, p.hidden_dim, p.inter_dim, out_n0, row1_ok,
            rb, rs, n_chunks, p.group_shift, p.swiglu_limit, lane
        );
    }
}

template <uint K_TOTAL, typename ActT>
static inline void gu_verify_quad_r2_run(
    device const ActT* x,
    device const uint* unique_expert_ids,
    device const uint* csr_offsets,
    device const uint* sorted_tok_slot,
    device const uint* num_unique_out,
    device const uchar* w_gate_q,
    device const half* w_gate_s,
    device const uchar* w_up_q,
    device const half* w_up_s,
    device const uchar* cb_u8,
    device bfloat* expert_hidden,
    constant LaminarT16VerifyGuParams& p,
    uint2 tgid,
    uint sg,
    uint lane
) {
    uint u = tgid.y;
    if (u >= num_unique_out[0] || p.num_tokens == 0u || p.topk == 0u) return;
    uint start = csr_offsets[u];
    uint end = csr_offsets[u + 1u];
    if (start >= end) return;
    uint out_n0 = (tgid.x * 4u + sg) * 2u;
    if (out_n0 >= p.inter_dim) return;
    uint row1_ok = ((out_n0 + 1u) < p.inter_dim) ? 1u : 0u;

    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    const bool is_ue4m4 = (p.group_shift & 0x80000000u) != 0u;
    const uint gshift = p.group_shift & 0x1fffffffu;
    uint expert_id = unique_expert_ids[u];
    uint n_chunks = p.hidden_dim >> 8u;
    ulong rb = ulong(n_chunks) * kChBytes;
    ulong rs = ulong(p.hidden_dim >> gshift);
    ulong rs_bytes = is_ue4m4 ? rs : (rs << 1ul);
    ulong erow = ulong(expert_id) * ulong(p.inter_dim) + ulong(out_n0);
    device const uchar* gq0 = w_gate_q + erow * rb;
    device const uchar* gs0 = (device const uchar*)w_gate_s + erow * rs_bytes;
    device const uchar* uq0 = w_up_q + erow * rb;
    device const uchar* us0 = (device const uchar*)w_up_s + erow * rs_bytes;
    uint lut_kind;
    device const uchar* lut_bytes = resolve_lut_bytes(cb_u8, p.group_shift, lut_kind);
    float inv_topk = 1.0f / float(p.topk);

    if (lut_kind == 2u) {
        gu_verify_body<K_TOTAL, ActT, 2u>(
            x, sorted_tok_slot, gq0, gs0, uq0, us0, lut_bytes, expert_hidden,
            start, end, out_n0, row1_ok, rb, rs, n_chunks, p, inv_topk, lane
        );
    } else if (lut_kind == 1u) {
        gu_verify_body<K_TOTAL, ActT, 1u>(
            x, sorted_tok_slot, gq0, gs0, uq0, us0, lut_bytes, expert_hidden,
            start, end, out_n0, row1_ok, rb, rs, n_chunks, p, inv_topk, lane
        );
    } else {
        gu_verify_body<K_TOTAL, ActT, 0u>(
            x, sorted_tok_slot, gq0, gs0, uq0, us0, lut_bytes, expert_hidden,
            start, end, out_n0, row1_ok, rb, rs, n_chunks, p, inv_topk, lane
        );
    }
}

// Expert-Parallel R=4 Quad/Pair12-LUT W2 (BC = 1..=4)
template <uint K_TOTAL, uint BC, typename ActT, uint LUT_KIND>
static inline void w2_run_bc(
    device const ActT* eh_rot,
    device const float* topk_weights,
    device const uint* sorted_tok_slot,
    device const uchar* q0,
    device const uchar* s0,
    device const uchar* lut_bytes,
    device bfloat* slot_out,
    uint pos,
    uint latent_dim,
    uint hidden_dim,
    uint out_d0,
    uint rem_d,
    ulong rb,
    ulong rs,
    uint n_chunks,
    uint group_shift,
    uint lane
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;
    const uint gshift = group_shift & 0x1fffffffu;
    uint ts[BC];
    float tw[BC];
    device const ActT* hp[BC];
    float a0[BC], a1[BC], a2[BC], a3[BC];
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        ts[t] = sorted_tok_slot[pos + t];
        tw[t] = topk_weights[ts[t]] * ((LUT_KIND == 2u) ? kT16VerifyGaussInvRms : kT16VerifyInvRms);
        hp[t] = eh_rot + ulong(ts[t]) * ulong(hidden_dim) + lane * 8u;
        a0[t] = 0.0f; a1[t] = 0.0f; a2[t] = 0.0f; a3[t] = 0.0f;
    }
    ulong r1b = (rem_d > 1u) ? rb : 0ul;
    ulong r2b = (rem_d > 2u) ? (2ul * rb) : 0ul;
    ulong r3b = (rem_d > 3u) ? (3ul * rb) : 0ul;
    ulong r1s = (rem_d > 1u) ? rs : 0ul;
    ulong r2s = (rem_d > 2u) ? (2ul * rs) : 0ul;
    ulong r3s = (rem_d > 3u) ? (3ul * rs) : 0ul;

    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        uint s_idx = (c0 + lane * 8u) >> gshift;
        ulong ch_off = ulong(ch) * kChBytes;
        half4 x0[BC], x1[BC];
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) {
            x0[t] = load_act_h4(hp[t] + c0);
            x1[t] = load_act_h4(hp[t] + c0 + 4u);
        }
        uint w0, w1;
        half4 d0, d1;

        extract_pair<K_TOTAL>((device const uint*)(q0 + ch_off), lane, w0, w1);
        decode8_lut<K_TOTAL, LUT_KIND>(w0, w1, lut_bytes, d0, d1);
        float sc0 = t16_load_scale_f32(s0, ulong(s_idx), is_ue4m4);
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) a0[t] = fma(float(dot(d0, x0[t]) + dot(d1, x1[t])), sc0, a0[t]);

        extract_pair<K_TOTAL>((device const uint*)(q0 + r1b + ch_off), lane, w0, w1);
        decode8_lut<K_TOTAL, LUT_KIND>(w0, w1, lut_bytes, d0, d1);
        float sc1 = t16_load_scale_f32(s0, r1s + ulong(s_idx), is_ue4m4);
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) a1[t] = fma(float(dot(d0, x0[t]) + dot(d1, x1[t])), sc1, a1[t]);

        extract_pair<K_TOTAL>((device const uint*)(q0 + r2b + ch_off), lane, w0, w1);
        decode8_lut<K_TOTAL, LUT_KIND>(w0, w1, lut_bytes, d0, d1);
        float sc2 = t16_load_scale_f32(s0, r2s + ulong(s_idx), is_ue4m4);
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) a2[t] = fma(float(dot(d0, x0[t]) + dot(d1, x1[t])), sc2, a2[t]);

        extract_pair<K_TOTAL>((device const uint*)(q0 + r3b + ch_off), lane, w0, w1);
        decode8_lut<K_TOTAL, LUT_KIND>(w0, w1, lut_bytes, d0, d1);
        float sc3 = t16_load_scale_f32(s0, r3s + ulong(s_idx), is_ue4m4);
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) a3[t] = fma(float(dot(d0, x0[t]) + dot(d1, x1[t])), sc3, a3[t]);
    }
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        float v0 = simd_sum(a0[t]) * tw[t];
        float v1 = simd_sum(a1[t]) * tw[t];
        float v2 = simd_sum(a2[t]) * tw[t];
        float v3 = simd_sum(a3[t]) * tw[t];
        if (lane == 0u) {
            ulong dst = ulong(ts[t]) * ulong(latent_dim) + ulong(out_d0);
            if (rem_d >= 4u) {
                *(device bfloat4*)(slot_out + dst) = bfloat4(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
            } else {
                slot_out[dst] = bfloat(v0);
                if (rem_d > 1u) slot_out[dst + 1ul] = bfloat(v1);
                if (rem_d > 2u) slot_out[dst + 2ul] = bfloat(v2);
            }
        }
    }
}

// 2-row-at-a-time 1x-weight-read W2 path for hot experts (BC in 5..=8, <= 16 float accs).
template <uint K_TOTAL, uint BC, typename ActT, uint LUT_KIND>
static inline void w2_run_bc_2r(
    device const ActT* eh_rot,
    device const float* topk_weights,
    device const uint* sorted_tok_slot,
    device const uchar* q0,
    device const uchar* s0,
    device const uchar* lut_bytes,
    device bfloat* slot_out,
    uint pos,
    uint latent_dim,
    uint hidden_dim,
    uint out_d0,
    uint row1_ok,
    ulong rb,
    ulong rs,
    uint n_chunks,
    uint group_shift,
    uint lane
) {
    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    const bool is_ue4m4 = (group_shift & 0x80000000u) != 0u;
    const uint gshift = group_shift & 0x1fffffffu;
    uint ts[BC];
    float tw[BC];
    device const ActT* hp[BC];
    float a0[BC], a1[BC];
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        ts[t] = sorted_tok_slot[pos + t];
        tw[t] = topk_weights[ts[t]] * ((LUT_KIND == 2u) ? kT16VerifyGaussInvRms : kT16VerifyInvRms);
        hp[t] = eh_rot + ulong(ts[t]) * ulong(hidden_dim) + lane * 8u;
        a0[t] = 0.0f; a1[t] = 0.0f;
    }
    ulong r1b = ulong(row1_ok) * rb;
    ulong r1s = ulong(row1_ok) * rs;
    for (uint ch = 0u; ch < n_chunks; ++ch) {
        uint c0 = ch << 8u;
        uint s_idx = (c0 + lane * 8u) >> gshift;
        ulong ch_off = ulong(ch) * kChBytes;
        uint w0, w1;
        half4 d0, d1, d2, d3;
        extract_pair<K_TOTAL>((device const uint*)(q0 + ch_off), lane, w0, w1);
        decode8_lut<K_TOTAL, LUT_KIND>(w0, w1, lut_bytes, d0, d1);
        float sc0 = t16_load_scale_f32(s0, ulong(s_idx), is_ue4m4);
        extract_pair<K_TOTAL>((device const uint*)(q0 + r1b + ch_off), lane, w0, w1);
        decode8_lut<K_TOTAL, LUT_KIND>(w0, w1, lut_bytes, d2, d3);
        float sc1 = t16_load_scale_f32(s0, r1s + ulong(s_idx), is_ue4m4);
        #pragma unroll
        for (uint t = 0u; t < BC; ++t) {
            half4 x0 = load_act_h4(hp[t] + c0);
            half4 x1 = load_act_h4(hp[t] + c0 + 4u);
            a0[t] = fma(float(dot(d0, x0) + dot(d1, x1)), sc0, a0[t]);
            a1[t] = fma(float(dot(d2, x0) + dot(d3, x1)), sc1, a1[t]);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < BC; ++t) {
        float v0 = simd_sum(a0[t]) * tw[t];
        float v1 = simd_sum(a1[t]) * tw[t];
        if (lane == 0u) {
            ulong dst = ulong(ts[t]) * ulong(latent_dim) + ulong(out_d0);
            if (row1_ok != 0u) {
                *(device bfloat2*)(slot_out + dst) = bfloat2(bfloat(v0), bfloat(v1));
            } else {
                slot_out[dst] = bfloat(v0);
            }
        }
    }
}

template <uint K_TOTAL, uint BC, typename ActT, uint LUT_KIND>
static inline void w2_run_bc_hot(
    device const ActT* eh_rot,
    device const float* topk_weights,
    device const uint* sorted_tok_slot,
    device const uchar* q0,
    device const uchar* s0,
    device const uchar* lut_bytes,
    device bfloat* slot_out,
    uint pos,
    uint latent_dim,
    uint hidden_dim,
    uint out_d0,
    uint rem_d,
    ulong rb,
    ulong rs,
    uint n_chunks,
    uint group_shift,
    uint lane
) {
    const ulong rs_bytes = ((group_shift & 0x80000000u) != 0u) ? rs : (rs << 1ul);
    w2_run_bc_2r<K_TOTAL, BC, ActT, LUT_KIND>(
        eh_rot, topk_weights, sorted_tok_slot, q0, s0, lut_bytes, slot_out,
        pos, latent_dim, hidden_dim, out_d0, (rem_d > 1u) ? 1u : 0u,
        rb, rs, n_chunks, group_shift, lane
    );
    if (rem_d > 2u) {
        w2_run_bc_2r<K_TOTAL, BC, ActT, LUT_KIND>(
            eh_rot, topk_weights, sorted_tok_slot, q0 + 2ul * rb, s0 + 2ul * rs_bytes, lut_bytes, slot_out,
            pos, latent_dim, hidden_dim, out_d0 + 2u, (rem_d > 3u) ? 1u : 0u,
            rb, rs, n_chunks, group_shift, lane
        );
    }
}

template <uint K_TOTAL, typename ActT, uint LUT_KIND>
static inline void w2_verify_body(
    device const ActT* eh_rot,
    device const float* topk_weights,
    device const uint* sorted_tok_slot,
    device const uchar* q0,
    device const uchar* s0,
    device const uchar* lut_bytes,
    device bfloat* slot_out,
    uint start,
    uint end,
    uint out_d0,
    uint rem_d,
    ulong rb,
    ulong rs,
    uint n_chunks,
    constant LaminarT16VerifyW2Params& p,
    uint lane
) {
    uint pos = start;
    while (pos + 8u <= end) {
        w2_run_bc_hot<K_TOTAL, 8u, ActT, LUT_KIND>(
            eh_rot, topk_weights, sorted_tok_slot, q0, s0, lut_bytes, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rem_d, rb, rs, n_chunks, p.group_shift, lane
        );
        pos += 8u;
    }
    uint rem = end - pos;
    if (rem == 7u) {
        w2_run_bc_hot<K_TOTAL, 7u, ActT, LUT_KIND>(
            eh_rot, topk_weights, sorted_tok_slot, q0, s0, lut_bytes, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rem_d, rb, rs, n_chunks, p.group_shift, lane
        );
    } else if (rem == 6u) {
        w2_run_bc_hot<K_TOTAL, 6u, ActT, LUT_KIND>(
            eh_rot, topk_weights, sorted_tok_slot, q0, s0, lut_bytes, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rem_d, rb, rs, n_chunks, p.group_shift, lane
        );
    } else if (rem == 5u) {
        w2_run_bc_hot<K_TOTAL, 5u, ActT, LUT_KIND>(
            eh_rot, topk_weights, sorted_tok_slot, q0, s0, lut_bytes, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rem_d, rb, rs, n_chunks, p.group_shift, lane
        );
    } else if (rem == 4u) {
        w2_run_bc<K_TOTAL, 4u, ActT, LUT_KIND>(
            eh_rot, topk_weights, sorted_tok_slot, q0, s0, lut_bytes, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rem_d, rb, rs, n_chunks, p.group_shift, lane
        );
    } else if (rem == 3u) {
        w2_run_bc<K_TOTAL, 3u, ActT, LUT_KIND>(
            eh_rot, topk_weights, sorted_tok_slot, q0, s0, lut_bytes, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rem_d, rb, rs, n_chunks, p.group_shift, lane
        );
    } else if (rem == 2u) {
        w2_run_bc<K_TOTAL, 2u, ActT, LUT_KIND>(
            eh_rot, topk_weights, sorted_tok_slot, q0, s0, lut_bytes, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rem_d, rb, rs, n_chunks, p.group_shift, lane
        );
    } else if (rem == 1u) {
        w2_run_bc<K_TOTAL, 1u, ActT, LUT_KIND>(
            eh_rot, topk_weights, sorted_tok_slot, q0, s0, lut_bytes, slot_out,
            pos, p.latent_dim, p.hidden_dim, out_d0, rem_d, rb, rs, n_chunks, p.group_shift, lane
        );
    }
}

template <uint K_TOTAL, typename ActT>
static inline void w2_ep_verify_quad_r4_run(
    device const ActT* eh_rot,
    device const float* topk_weights,
    device const uint* unique_expert_ids,
    device const uint* csr_offsets,
    device const uint* sorted_tok_slot,
    device const uint* num_unique_out,
    device const uchar* w2_q,
    device const half* w2_s,
    device const uchar* cb_u8,
    device bfloat* slot_out,
    constant LaminarT16VerifyW2Params& p,
    uint2 tgid,
    uint sg,
    uint lane
) {
    uint u = tgid.y;
    if (u >= num_unique_out[0] || p.num_tokens == 0u || p.topk == 0u) return;
    uint start = csr_offsets[u];
    uint end = csr_offsets[u + 1u];
    if (start >= end) return;
    uint out_d0 = (tgid.x * 4u + sg) * 4u;
    if (out_d0 >= p.latent_dim) return;
    uint rem_d = min(4u, p.latent_dim - out_d0);

    constexpr ulong kChBytes = 16ul * ulong(K_TOTAL);
    const bool is_ue4m4 = (p.group_shift & 0x80000000u) != 0u;
    const uint gshift = p.group_shift & 0x1fffffffu;
    uint expert_id = unique_expert_ids[u];
    uint n_chunks = p.hidden_dim >> 8u;
    ulong rb = ulong(n_chunks) * kChBytes;
    ulong rs = ulong(p.hidden_dim >> gshift);
    ulong rs_bytes = is_ue4m4 ? rs : (rs << 1ul);
    ulong erow = ulong(expert_id) * ulong(p.latent_dim) + ulong(out_d0);
    device const uchar* q0 = w2_q + erow * rb;
    device const uchar* s0 = (device const uchar*)w2_s + erow * rs_bytes;
    uint lut_kind;
    device const uchar* lut_bytes = resolve_lut_bytes(cb_u8, p.group_shift, lut_kind);

    if (lut_kind == 2u) {
        w2_verify_body<K_TOTAL, ActT, 2u>(
            eh_rot, topk_weights, sorted_tok_slot, q0, s0, lut_bytes, slot_out,
            start, end, out_d0, rem_d, rb, rs, n_chunks, p, lane
        );
    } else if (lut_kind == 1u) {
        w2_verify_body<K_TOTAL, ActT, 1u>(
            eh_rot, topk_weights, sorted_tok_slot, q0, s0, lut_bytes, slot_out,
            start, end, out_d0, rem_d, rb, rs, n_chunks, p, lane
        );
    } else {
        w2_verify_body<K_TOTAL, ActT, 0u>(
            eh_rot, topk_weights, sorted_tok_slot, q0, s0, lut_bytes, slot_out,
            start, end, out_d0, rem_d, rb, rs, n_chunks, p, lane
        );
    }
}

} // namespace laminar_m4_t16_verify

// Batched 256-point orthonormal FWHT (BF16 -> F16, 1 simdgroup = 32 lanes per 256-element chunk).
// Exact ABI match to `laminar_fwht256_bf16`, eliminating downstream `bfloat4 -> half4` casts.
kernel void laminar_fwht256_bf16_to_f16(
    device const bfloat* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant LaminarFwht256Params& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint chunk = tgid.x;
    uint row = tgid.y;
    if (row >= p.rows || chunk >= (p.k >> 8u)) return;

    ulong base = ulong(row) * ulong(p.k) + (ulong(chunk) << 8ul) + (ulong(lane) << 3ul);
    float4 lo4 = float4(*(device const bfloat4*)(src + base));
    float4 hi4 = float4(*(device const bfloat4*)(src + base + 4ul));
    float v[8] = { lo4.x, lo4.y, lo4.z, lo4.w, hi4.x, hi4.y, hi4.z, hi4.w };

    // Local radix-2 Walsh-Hadamard stages (stride 1, 2, 4 within 8 elements).
    float a, b;
    a = v[0]; b = v[1]; v[0] = a + b; v[1] = a - b;
    a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b;
    a = v[4]; b = v[5]; v[4] = a + b; v[5] = a - b;
    a = v[6]; b = v[7]; v[6] = a + b; v[7] = a - b;

    a = v[0]; b = v[2]; v[0] = a + b; v[2] = a - b;
    a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b;
    a = v[4]; b = v[6]; v[4] = a + b; v[6] = a - b;
    a = v[5]; b = v[7]; v[5] = a + b; v[7] = a - b;

    a = v[0]; b = v[4]; v[0] = a + b; v[4] = a - b;
    a = v[1]; b = v[5]; v[1] = a + b; v[5] = a - b;
    a = v[2]; b = v[6]; v[2] = a + b; v[6] = a - b;
    a = v[3]; b = v[7]; v[3] = a + b; v[7] = a - b;

    // Cross-lane XOR butterfly stages (stride 8, 16, 32, 64, 128).
    #pragma unroll
    for (uint s = 0u; s < 5u; ++s) {
        uint bit = 1u << s;
        bool lo = ((lane & bit) == 0u);
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            float peer = simd_shuffle_xor(v[i], bit);
            v[i] = lo ? (v[i] + peer) : (peer - v[i]);
        }
    }

    *(device half4*)(dst + base) = half4(
        v[0] * 0.0625f, v[1] * 0.0625f, v[2] * 0.0625f, v[3] * 0.0625f
    );
    *(device half4*)(dst + base + 4ul) = half4(
        v[4] * 0.0625f, v[5] * 0.0625f, v[6] * 0.0625f, v[7] * 0.0625f
    );
}
";

/// Emits the canonical MSL 3.1+ `T16` (`K=2, 3`, `"T16Q"` Quad-LUT) low-batch verify fast-path
/// kernels (`bf16` and `f16` activation inputs) and `laminar_fwht256_bf16_to_f16` into `out`.
pub(super) fn emit_metal4_t16_verify_kernels(out: &mut String) {
    out.push_str(METAL4_T16_VERIFY_MSL);
    for (suffix, act_ty) in [("", "bfloat"), ("_f16", "half")] {
        for k_bits in [2u32, 3u32] {
            let _ = write!(
                out,
                r"
kernel void laminar_t16_k{k_bits}_gu_verify_quad_r2{suffix}(
    device const {act_ty}* x [[buffer(0)]],
    device const uint* unique_expert_ids [[buffer(1)]],
    device const uint* csr_offsets [[buffer(2)]],
    device const uint* sorted_tok_slot [[buffer(3)]],
    device const uint* num_unique_out [[buffer(4)]],
    device const uchar* w_gate_q [[buffer(5)]],
    device const half* w_gate_s [[buffer(6)]],
    device const uchar* w_up_q [[buffer(7)]],
    device const half* w_up_s [[buffer(8)]],
    device const uchar* cb_u8 [[buffer(9)]],
    device bfloat* expert_hidden [[buffer(10)]],
    constant LaminarT16VerifyGuParams& p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    laminar_m4_t16_verify::gu_verify_quad_r2_run<{k_bits}u, {act_ty}>(
        x, unique_expert_ids, csr_offsets, sorted_tok_slot, num_unique_out,
        w_gate_q, w_gate_s, w_up_q, w_up_s, cb_u8, expert_hidden, p, tgid, sg, lane
    );
}}
"
            );
        }
        for k_bits in [2u32, 3u32] {
            let _ = write!(
                out,
                r"
kernel void laminar_t16_k{k_bits}_w2_ep_verify_quad_r4{suffix}(
    device const {act_ty}* eh_rot [[buffer(0)]],
    device const float* topk_weights [[buffer(1)]],
    device const uint* unique_expert_ids [[buffer(2)]],
    device const uint* csr_offsets [[buffer(3)]],
    device const uint* sorted_tok_slot [[buffer(4)]],
    device const uint* num_unique_out [[buffer(5)]],
    device const uchar* w2_q [[buffer(6)]],
    device const half* w2_s [[buffer(7)]],
    device const uchar* cb_u8 [[buffer(8)]],
    device bfloat* slot_out [[buffer(9)]],
    constant LaminarT16VerifyW2Params& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    laminar_m4_t16_verify::w2_ep_verify_quad_r4_run<{k_bits}u, {act_ty}>(
        eh_rot, topk_weights, unique_expert_ids, csr_offsets, sorted_tok_slot, num_unique_out,
        w2_q, w2_s, cb_u8, slot_out, p, tgid, sg, lane
    );
}}
"
            );
        }
    }
}
