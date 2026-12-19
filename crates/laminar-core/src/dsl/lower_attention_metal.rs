//! Apple Silicon Metal Shading Language (MSL 3.1 + Metal 4.0 Neural Accelerator) lowering for
//! [`crate::dsl::attention_ir::AttentionSpec`].
//!
//! Preserves 100% of:
//! - Metal 4.0 Neural Accelerator (`#if __METAL_VERSION__ >= 400`) FlashAttention (`BKV=128/64`,
//!   OOB-safe `sTail` partial/ring-wrap staging, 4-token-per-TG NVFP4 Mode A & long-context
//!   4-SG in-TG split NVFP4 Mode B).
//! - Fast-math-safe branchless ALU E2M1/E4M3 decoders (`::e2m1_u16_to_h4`,
//!   `e4m3_pos_to_half_alu`, `unpack32_nvfp4_to_half4_alu`) preventing FP16 overflow under
//!   `MTLMathModeFast`.
//! - High-throughput MSL 3.1 fallbacks (`simdgroup_matrix` 8x8 FlashAttention, zero-TG-mem
//!   4-SG u4 BF16 Split-K, 4-SG TG-shared NVFP4 Split-K, 32-lane vectorized SplitkReduce,
//!   4-SG online sparse/dense MQA).

use std::fmt::Write as _;

use crate::dsl::{
    attention_ir::{
        AttentionBatchMode, AttentionOp, AttentionSpec, OutputGateKind, PosEncKind, QkNormKind,
    },
    spec::{KernelProgram, QuantEncoding},
    tile_ir::TileParam,
};

/// Shared MSL device helpers for `AttentionSpec` (emitted once per TU when any
/// `KernelBody::AttentionDesc` kernel is present).
const ATTENTION_METAL_PRELUDE: &str = r"namespace laminar_attn_metal {

inline void qk_norm_rope_kv_append_bf16_impl(
    device bfloat* q,
    device bfloat* k,
    device const bfloat* v,
    device bfloat* kv_k,
    device bfloat* kv_v,
    uint h_idx,
    uint row_idx,
    uint pos,
    ulong kv_slot_base,
    uint tid,
    uint n_q,
    uint n_kv,
    uint head_dim,
    float eps,
    float rope_theta,
    uint use_rope,
    uint kv_cap,
    uint is_ring,
    threadgroup float* s_sg
) {
    uint half_d = head_dim >> 1u;
    bool active = (tid < half_d);

    bool is_q = (h_idx < n_q);
    uint h = is_q ? h_idx : (h_idx - n_q);
    device bfloat* vec = is_q
        ? (q + (ulong(row_idx) * ulong(n_q) + ulong(h)) * ulong(head_dim))
        : (k + (ulong(row_idx) * ulong(n_kv) + ulong(h)) * ulong(head_dim));

    float x0 = active ? float(vec[tid]) : 0.0f;
    float x1 = active ? float(vec[tid + half_d]) : 0.0f;

    float ss = simd_sum(x0 * x0 + x1 * x1);
    if ((tid & 31u) == 0u) s_sg[tid >> 5u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!active) return;
    float inv = rsqrt((s_sg[0] + s_sg[1]) / float(head_dim) + eps);
    x0 *= inv;
    x1 *= inv;

    if (use_rope != 0u) {
        float fpos = float(pos);
        float freq = fpos / pow(rope_theta, float(2u * tid) / float(head_dim));
        float cs = cos(freq);
        float sn = sin(freq);
        float r0 = x0 * cs - x1 * sn;
        float r1 = x1 * cs + x0 * sn;
        x0 = r0;
        x1 = r1;
    }

    vec[tid] = bfloat(x0);
    vec[tid + half_d] = bfloat(x1);

    if (!is_q) {
        uint slot = (is_ring != 0u) ? (pos % kv_cap) : pos;
        ulong dst_off = kv_slot_base + (ulong(slot) * ulong(n_kv) + ulong(h)) * ulong(head_dim);
        ulong v_off = (ulong(row_idx) * ulong(n_kv) + ulong(h)) * ulong(head_dim);
        kv_k[dst_off + tid] = bfloat(x0);
        kv_k[dst_off + tid + half_d] = bfloat(x1);
        kv_v[dst_off + tid] = v[v_off + tid];
        kv_v[dst_off + tid + half_d] = v[v_off + tid + half_d];
    }
}

inline void qk_norm_kv_append_nvfp4_impl(
    device bfloat* q,
    device bfloat* k,
    device const bfloat* v,
    device uchar* kv_k_u8,
    device uchar* kv_k_sc,
    device uchar* kv_v_u8,
    device uchar* kv_v_sc,
    uint h_idx,
    uint row_idx,
    ulong tok_idx,
    uint tid,
    uint n_q,
    uint n_kv,
    uint head_dim,
    float eps,
    threadgroup float* s_sg,
    threadgroup float* s_buf,
    threadgroup float* s_vbuf
) {
    bool active = (tid < head_dim);
    bool is_q = (h_idx < n_q);
    uint h = is_q ? h_idx : (h_idx - n_q);
    device bfloat* vec = is_q
        ? (q + (ulong(row_idx) * ulong(n_q) + ulong(h)) * ulong(head_dim))
        : (k + (ulong(row_idx) * ulong(n_kv) + ulong(h)) * ulong(head_dim));

    float raw = active ? float(vec[tid]) : 0.0f;
    float ss = simd_sum(raw * raw);
    if ((tid & 31u) == 0u) s_sg[tid >> 5u] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((s_sg[0] + s_sg[1] + s_sg[2] + s_sg[3]) / float(head_dim) + eps);
    float normed = raw * inv;
    if (active) vec[tid] = bfloat(normed);

    if (is_q) return;

    if (tid < 128u) {
        s_buf[tid] = active ? normed : 0.0f;
        ulong v_off = (ulong(row_idx) * ulong(n_kv) + ulong(h)) * ulong(head_dim);
        s_vbuf[tid] = active ? float(v[v_off + tid]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong slot_h = tok_idx * ulong(n_kv) + ulong(h);
    if (tid < 16u) {
        bool is_v = (tid >= 8u);
        uint blk = tid & 7u;
        threadgroup const float* src = is_v ? &s_vbuf[blk * 16u] : &s_buf[blk * 16u];
        device uchar* dst_u8 = (is_v ? kv_v_u8 : kv_k_u8) + slot_h * 64ul + ulong(blk) * 8ul;
        device uchar* dst_sc = (is_v ? kv_v_sc : kv_k_sc) + slot_h * 8ul + ulong(blk);
        float amax = 0.0f;
        for (uint j = 0u; j < 16u; ++j) amax = max(amax, fabs(src[j]));
        uchar sc_b = ::f32_to_fp8_e4m3_bits(max(amax / 6.0f, 1.0f / 512.0f));
        float inv_sc = 1.0f / ::e4m3_to_f32(sc_b);
        *dst_sc = sc_b;
        for (uint j = 0u; j < 8u; ++j) {
            uchar n0 = ::f32_to_e2m1_nibble(src[2u * j] * inv_sc);
            uchar n1 = ::f32_to_e2m1_nibble(src[2u * j + 1u] * inv_sc);
            dst_u8[j] = uchar(n0 | (n1 << 4u));
        }
    }
}

// Pure-ALU branchless FP4 E2M1 (4 nibbles in low 16 bits) -> half4.
// Directly constructs IEEE FP16 bits (no 16384.0h scale factor that MTLMathModeFast
// could reassociate with E4M3 scale >= 4.0h and overflow FP16 > 65504.0h).
inline half4 e2m1_u16_to_half4_alu(uint w16) {
    return ::e2m1_u16_to_h4(ushort4(
        ushort(w16 & 0x000Fu),
        ushort((w16 >> 4u) & 0x000Fu),
        ushort((w16 >> 8u) & 0x000Fu),
        ushort((w16 >> 12u) & 0x000Fu)
    ));
}

// Pure-ALU positive FP8 E4M3 (7-bit magnitude) -> half. Exact for all 0..127.
inline half e4m3_pos_to_half_alu(uint b) {
    b &= 0x7Fu;
    uint exp4 = b >> 3u;
    uint mant = b & 7u;
    ushort norm_bits = ushort(((exp4 + 8u) << 10u) | (mant << 7u));
    return (exp4 == 0u) ? (half(mant) * half(0.001953125h)) : as_type<half>(norm_bits);
}

// Unpacks 32 NVFP4 elements (16 bytes = uint4, 2 E4M3 scales = ushort) -> 8 x half4 in TG memory.
inline void unpack32_nvfp4_to_half4_alu(threadgroup half4* sw4, uint4 wv, ushort sc_pair) {
    half4 s0 = half4(e4m3_pos_to_half_alu(sc_pair));
    half4 s1 = half4(e4m3_pos_to_half_alu(sc_pair >> 8u));
    sw4[0] = e2m1_u16_to_half4_alu(wv.x)        * s0;
    sw4[1] = e2m1_u16_to_half4_alu(wv.x >> 16u) * s0;
    sw4[2] = e2m1_u16_to_half4_alu(wv.y)        * s0;
    sw4[3] = e2m1_u16_to_half4_alu(wv.y >> 16u) * s0;
    sw4[4] = e2m1_u16_to_half4_alu(wv.z)        * s1;
    sw4[5] = e2m1_u16_to_half4_alu(wv.z >> 16u) * s1;
    sw4[6] = e2m1_u16_to_half4_alu(wv.w)        * s1;
    sw4[7] = e2m1_u16_to_half4_alu(wv.w >> 16u) * s1;
}

// Shared 4-SG u4 GQA-16 BF16 Split-K SIMD loop (0 TG memory, 4 Q heads/SG).
inline void gqa_attn_bf16_splitk_4sg_impl(
    device const bfloat* q,
    device const bfloat* kv_k_b,
    device const bfloat* kv_v_b,
    device float* part_o,
    device float* part_ml,
    uint kvh,
    uint row_idx,
    uint q_pos,
    uint sp,
    uint sg,
    uint lane,
    uint n_q,
    uint n_kv,
    float scale,
    uint window,
    uint kv_cap,
    uint is_ring,
    uint n_splits
) {
    uint gqa = n_q / n_kv;
    uint qh0 = kvh * gqa;
    uint start_pos = (window > 0u && q_pos + 1u > window) ? (q_pos + 1u - window) : 0u;
    uint end_pos = q_pos + 1u;
    uint kv_len = end_pos - start_pos;
    uint chunk = (kv_len + n_splits - 1u) / n_splits;
    uint s_start = start_pos + sp * chunk;
    uint s_end = min(end_pos, s_start + chunk);

    float scale_log2 = scale * 1.4426950408889634f;
    float4 qv[4], o_acc[4];
    float m_run[4], l_run[4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint r = sg * 4u + i;
        ulong q_off = (ulong(row_idx) * ulong(n_q) + ulong(qh0 + r)) * 128ul + ulong(lane) * 4ul;
        qv[i] = (r < gqa) ? (float4(*(device const bfloat4*)(q + q_off)) * scale_log2) : float4(0.0f);
        o_acc[i] = float4(0.0f);
        m_run[i] = -1e30f;
        l_run[i] = 0.0f;
    }

    uint p_idx = s_start;
    for (; p_idx + 3u < s_end; p_idx += 4u) {
        uint s0 = (is_ring != 0u) ? ((p_idx + 0u) % kv_cap) : (p_idx + 0u);
        uint s1 = (is_ring != 0u) ? ((p_idx + 1u) % kv_cap) : (p_idx + 1u);
        uint s2 = (is_ring != 0u) ? ((p_idx + 2u) % kv_cap) : (p_idx + 2u);
        uint s3 = (is_ring != 0u) ? ((p_idx + 3u) % kv_cap) : (p_idx + 3u);
        ulong o0 = (ulong(s0) * ulong(n_kv) + ulong(kvh)) * 128ul + ulong(lane) * 4ul;
        ulong o1 = (ulong(s1) * ulong(n_kv) + ulong(kvh)) * 128ul + ulong(lane) * 4ul;
        ulong o2 = (ulong(s2) * ulong(n_kv) + ulong(kvh)) * 128ul + ulong(lane) * 4ul;
        ulong o3 = (ulong(s3) * ulong(n_kv) + ulong(kvh)) * 128ul + ulong(lane) * 4ul;

        float4 k0 = float4(*(device const bfloat4*)(kv_k_b + o0));
        float4 k1 = float4(*(device const bfloat4*)(kv_k_b + o1));
        float4 k2 = float4(*(device const bfloat4*)(kv_k_b + o2));
        float4 k3 = float4(*(device const bfloat4*)(kv_k_b + o3));
        float4 v0 = float4(*(device const bfloat4*)(kv_v_b + o0));
        float4 v1 = float4(*(device const bfloat4*)(kv_v_b + o1));
        float4 v2 = float4(*(device const bfloat4*)(kv_v_b + o2));
        float4 v3 = float4(*(device const bfloat4*)(kv_v_b + o3));

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            float sc0 = simd_sum(dot(qv[i], k0)), sc1 = simd_sum(dot(qv[i], k1));
            float sc2 = simd_sum(dot(qv[i], k2)), sc3 = simd_sum(dot(qv[i], k3));
            float m_new = max(m_run[i], max(max(sc0, sc1), max(sc2, sc3)));
            float alpha = exp2(m_run[i] - m_new);
            float pw0 = exp2(sc0 - m_new), pw1 = exp2(sc1 - m_new);
            float pw2 = exp2(sc2 - m_new), pw3 = exp2(sc3 - m_new);
            float4 acc = o_acc[i] * alpha;
            acc = fma(v0, float4(pw0), acc); acc = fma(v1, float4(pw1), acc);
            acc = fma(v2, float4(pw2), acc); acc = fma(v3, float4(pw3), acc);
            o_acc[i] = acc;
            l_run[i] = fma(l_run[i], alpha, (pw0 + pw1) + (pw2 + pw3));
            m_run[i] = m_new;
        }
    }
    for (; p_idx < s_end; ++p_idx) {
        uint s0 = (is_ring != 0u) ? (p_idx % kv_cap) : p_idx;
        ulong o0 = (ulong(s0) * ulong(n_kv) + ulong(kvh)) * 128ul + ulong(lane) * 4ul;
        float4 k0 = float4(*(device const bfloat4*)(kv_k_b + o0));
        float4 v0 = float4(*(device const bfloat4*)(kv_v_b + o0));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i) {
            float sc0 = simd_sum(dot(qv[i], k0));
            float m_new = max(m_run[i], sc0);
            float alpha = exp2(m_run[i] - m_new);
            float pw0 = exp2(sc0 - m_new);
            o_acc[i] = fma(v0, float4(pw0), o_acc[i] * alpha);
            l_run[i] = fma(l_run[i], alpha, pw0);
            m_run[i] = m_new;
        }
    }

    constexpr float LN2 = 0.6931471805599453f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint r = sg * 4u + i;
        if (r < gqa) {
            ulong slot_out = (ulong(row_idx) * ulong(n_q) + ulong(qh0 + r)) * ulong(n_splits) + ulong(sp);
            *(device float4*)(part_o + slot_out * 128ul + ulong(lane) * 4ul) = o_acc[i];
            if (lane == 0u) {
                part_ml[slot_out * 2ul] = (l_run[i] > 0.0f) ? (m_run[i] * LN2) : -1e30f;
                part_ml[slot_out * 2ul + 1ul] = l_run[i];
            }
        }
    }
}

// Shared 4-SG TG-shared ALU-dequant BKV=16 NVFP4 Split-K loop (16x dequant reuse across 16 Q heads).
inline void gqa_attn_nvfp4_splitk_4sg_impl(
    device const bfloat* q,
    device const uchar* kv_k_u8,
    device const uchar* kv_k_sc,
    device const uchar* kv_v_u8,
    device const uchar* kv_v_sc,
    device float* part_o,
    device float* part_ml,
    uint kvh,
    uint row_idx,
    uint sp,
    uint end_pos,
    ulong tok_base,
    uint tid,
    uint sg,
    uint lane,
    uint n_q,
    uint n_kv,
    float scale,
    uint n_splits,
    threadgroup half* sK,
    threadgroup half* sV
) {
    uint gqa = n_q / n_kv;
    uint qh0 = kvh * gqa;
    uint chunk = (end_pos + n_splits - 1u) / n_splits;
    uint s_start = sp * chunk;
    uint s_end = min(end_pos, s_start + chunk);

    float scale_log2 = scale * 1.4426950408889634f;
    float4 qv[4], o_acc[4];
    float m_run[4], l_run[4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint r = sg * 4u + i;
        ulong q_off = (ulong(row_idx) * ulong(n_q) + ulong(qh0 + r)) * 128ul + ulong(lane) * 4ul;
        qv[i] = (r < gqa) ? (float4(*(device const bfloat4*)(q + q_off)) * scale_log2) : float4(0.0f);
        o_acc[i] = float4(0.0f);
        m_run[i] = -1e30f;
        l_run[i] = 0.0f;
    }

    bool is_v = (tid >= 64u);
    uint lt = tid & 63u;
    uint dq_r = lt >> 2u;
    uint dq_q = lt & 3u;

    for (uint k0 = s_start; k0 < s_end; k0 += 16u) {
        uint p_idx = k0 + dq_r;
        threadgroup half4* sw4 = (threadgroup half4*)((is_v ? sV : sK) + dq_r * 128u + dq_q * 32u);
        if (p_idx < s_end) {
            ulong slot_h = (tok_base + ulong(p_idx)) * ulong(n_kv) + ulong(kvh);
            device const uchar* su = is_v ? kv_v_u8 : kv_k_u8;
            device const uchar* ss = is_v ? kv_v_sc : kv_k_sc;
            uint4 wv = *(device const uint4*)(su + slot_h * 64ul + ulong(dq_q) * 16ul);
            ushort sc_pair = *(device const ushort*)(ss + slot_h * 8ul + ulong(dq_q) * 2ul);
            unpack32_nvfp4_to_half4_alu(sw4, wv, sc_pair);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint cnt = min(16u, s_end - k0);
        uint r = 0u;
        for (; r + 3u < cnt; r += 4u) {
            float4 k0v = float4(*(threadgroup const half4*)(sK + (r + 0u) * 128u + lane * 4u));
            float4 k1v = float4(*(threadgroup const half4*)(sK + (r + 1u) * 128u + lane * 4u));
            float4 k2v = float4(*(threadgroup const half4*)(sK + (r + 2u) * 128u + lane * 4u));
            float4 k3v = float4(*(threadgroup const half4*)(sK + (r + 3u) * 128u + lane * 4u));
            float4 v0v = float4(*(threadgroup const half4*)(sV + (r + 0u) * 128u + lane * 4u));
            float4 v1v = float4(*(threadgroup const half4*)(sV + (r + 1u) * 128u + lane * 4u));
            float4 v2v = float4(*(threadgroup const half4*)(sV + (r + 2u) * 128u + lane * 4u));
            float4 v3v = float4(*(threadgroup const half4*)(sV + (r + 3u) * 128u + lane * 4u));
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                float sc0 = simd_sum(dot(qv[i], k0v)), sc1 = simd_sum(dot(qv[i], k1v));
                float sc2 = simd_sum(dot(qv[i], k2v)), sc3 = simd_sum(dot(qv[i], k3v));
                float m_new = max(m_run[i], max(max(sc0, sc1), max(sc2, sc3)));
                float alpha = exp2(m_run[i] - m_new);
                float pw0 = exp2(sc0 - m_new), pw1 = exp2(sc1 - m_new);
                float pw2 = exp2(sc2 - m_new), pw3 = exp2(sc3 - m_new);
                float4 acc = o_acc[i] * alpha;
                acc = fma(v0v, float4(pw0), acc); acc = fma(v1v, float4(pw1), acc);
                acc = fma(v2v, float4(pw2), acc); acc = fma(v3v, float4(pw3), acc);
                o_acc[i] = acc;
                l_run[i] = fma(l_run[i], alpha, (pw0 + pw1) + (pw2 + pw3));
                m_run[i] = m_new;
            }
        }
        for (; r < cnt; ++r) {
            float4 k0v = float4(*(threadgroup const half4*)(sK + r * 128u + lane * 4u));
            float4 v0v = float4(*(threadgroup const half4*)(sV + r * 128u + lane * 4u));
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                float sc0 = simd_sum(dot(qv[i], k0v));
                float m_new = max(m_run[i], sc0);
                float alpha = exp2(m_run[i] - m_new);
                float pw0 = exp2(sc0 - m_new);
                o_acc[i] = fma(v0v, float4(pw0), o_acc[i] * alpha);
                l_run[i] = fma(l_run[i], alpha, pw0);
                m_run[i] = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr float LN2 = 0.6931471805599453f;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i) {
        uint r = sg * 4u + i;
        if (r < gqa) {
            ulong slot_out = (ulong(row_idx) * ulong(n_q) + ulong(qh0 + r)) * ulong(n_splits) + ulong(sp);
            *(device float4*)(part_o + slot_out * 128ul + ulong(lane) * 4ul) = o_acc[i];
            if (lane == 0u) {
                part_ml[slot_out * 2ul] = (l_run[i] > 0.0f) ? (m_run[i] * LN2) : -1e30f;
                part_ml[slot_out * 2ul + 1ul] = l_run[i];
            }
        }
    }
}

} // namespace laminar_attn_metal
";

/// Emits the shared `laminar_attn_metal` helper namespace once per translation unit.
pub fn emit_attention_metal_prelude(out: &mut String) {
    out.push('\n');
    out.push_str(ATTENTION_METAL_PRELUDE);
}

fn kv_decode_metal(enc: QuantEncoding, expr: &str) -> String {
    match enc {
        QuantEncoding::Fp8E4m3 => format!("::e4m3_to_f32({expr})"),
        _ => format!("float({expr})"),
    }
}

fn kv_encode_metal(enc: QuantEncoding, expr: &str) -> String {
    match enc {
        QuantEncoding::Bf16 => format!("bfloat({expr})"),
        QuantEncoding::F16 => format!("half({expr})"),
        QuantEncoding::Fp8E4m3 => format!("::f32_to_fp8_e4m3_bits({expr})"),
        _ => expr.to_owned(),
    }
}

/// Lowers an [`AttentionSpec`] into an Apple Silicon Metal `kernel void` function.
///
/// Returns the default threadgroup dispatch grid `[gx, gy, gz]`.
#[expect(
    clippy::too_many_lines,
    reason = "Preserves exact Metal 4.0 NA FlashAttention, OOB-safe sTail partial tiles, fast-math-safe E2M1 dequant, and MSL 3.1 fallbacks across all 6 AttentionOp variants."
)]
pub fn emit_attention_desc_metal(
    out: &mut String,
    sym: &str,
    spec: &AttentionSpec,
    _program: &KernelProgram,
) -> [u32; 3] {
    let params = spec.full_cuda_params();
    let mut buffers: Vec<(&str, QuantEncoding, bool)> = Vec::new();
    let mut scalars: Vec<(&str, QuantEncoding)> = Vec::new();
    for p in &params {
        match p {
            TileParam::Buffer {
                name,
                encoding,
                read_only,
                ..
            } => buffers.push((name.as_str(), *encoding, *read_only)),
            TileParam::Scalar { name, encoding } => scalars.push((name.as_str(), *encoding)),
        }
    }

    let is_batched = spec.batch_mode == AttentionBatchMode::BatchedIndirect;
    let _ = writeln!(
        out,
        "\n// Composable Attention IR ({}, kv={}, pos={}, mask={}, qk_norm={}, gate={}, batch={}) | Apple Silicon Metal",
        spec.op.keyword(),
        spec.kv_enc,
        spec.pos_enc.keyword(),
        spec.mask.keyword(),
        spec.qk_norm.keyword(),
        spec.output_gate.keyword(),
        spec.batch_mode.keyword(),
    );
    if !scalars.is_empty() {
        let _ = writeln!(out, "struct {sym}_params {{");
        for &(sname, enc) in &scalars {
            let mty = match enc {
                QuantEncoding::I32 => "int",
                QuantEncoding::U32 => "uint",
                QuantEncoding::F32 => "float",
                other => other.metal_storage_type(),
            };
            let _ = writeln!(out, "    {mty} {sname};");
        }
        let _ = writeln!(out, "}};\n");
    }

    let mut sig_parts = Vec::with_capacity(buffers.len() + 6);
    for (idx, &(bname, enc, ro)) in buffers.iter().enumerate() {
        let const_q = if ro { "const " } else { "" };
        let mty = enc.metal_storage_type();
        sig_parts.push(format!("device {const_q}{mty}* {bname} [[buffer({idx})]]"));
    }
    if !scalars.is_empty() {
        let param_buf_idx = buffers.len();
        sig_parts.push(format!(
            "constant {sym}_params& p [[buffer({param_buf_idx})]]"
        ));
    }
    sig_parts.push("uint3 tgid [[threadgroup_position_in_grid]]".to_owned());
    sig_parts.push("uint3 ntg [[threadgroups_per_grid]]".to_owned());
    sig_parts.push("uint tid [[thread_index_in_threadgroup]]".to_owned());
    sig_parts.push("uint sg [[simdgroup_index_in_threadgroup]]".to_owned());
    sig_parts.push("uint lane [[thread_index_in_simdgroup]]".to_owned());

    let _ = writeln!(
        out,
        "kernel void {sym}(\n    {}\n) {{\n    (void)tgid; (void)ntg; (void)tid; (void)sg; (void)lane;",
        sig_parts.join(",\n    ")
    );

    match spec.op {
        AttentionOp::QkNormKvAppend => {
            if spec.kv_enc == QuantEncoding::Nvfp4 {
                if is_batched {
                    let _ = writeln!(
                        out,
                        "    uint h_idx = tgid.x;\n\
                             uint b = tgid.y;\n\
                             if (b >= p.batch || h_idx >= p.n_q + p.n_kv) return;\n\
                             threadgroup float s_sg[4];\n\
                             threadgroup float s_buf[128];\n\
                             threadgroup float s_vbuf[128];\n\
                             laminar_attn_metal::qk_norm_kv_append_nvfp4_impl(\n\
                                 q, k, v, kv_k_u8, kv_k_sc, kv_v_u8, kv_v_sc,\n\
                                 h_idx, b, ulong(slot_tok_offsets[b]) + ulong(pos_ids[b]), tid,\n\
                                 p.n_q, p.n_kv, p.head_dim, p.eps, s_sg, s_buf, s_vbuf\n\
                             );\n\
                         }}"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "    uint h_idx = tgid.x;\n\
                             uint t = tgid.y;\n\
                             if (t >= p.n_toks || h_idx >= p.n_q + p.n_kv) return;\n\
                             threadgroup float s_sg[4];\n\
                             threadgroup float s_buf[128];\n\
                             threadgroup float s_vbuf[128];\n\
                             laminar_attn_metal::qk_norm_kv_append_nvfp4_impl(\n\
                                 q, k, v, kv_k_u8, kv_k_sc, kv_v_u8, kv_v_sc,\n\
                                 h_idx, t, ulong(p.pos0 + t), tid,\n\
                                 p.n_q, p.n_kv, p.head_dim, p.eps, s_sg, s_buf, s_vbuf\n\
                             );\n\
                         }}"
                    );
                }
                return [(spec.num_q_heads + spec.num_kv_heads) as u32, 1, 1];
            }

            if spec.kv_enc == QuantEncoding::Bf16
                && spec.qk_norm == QkNormKind::Weightless
                && matches!(spec.pos_enc, PosEncKind::RopeHalfSplit | PosEncKind::None)
            {
                if is_batched {
                    let _ = writeln!(
                        out,
                        "    uint h_idx = tgid.x;\n\
                             uint b = tgid.y;\n\
                             if (b >= p.batch || h_idx >= p.n_q + p.n_kv) return;\n\
                             threadgroup float s_sg[2];\n\
                             laminar_attn_metal::qk_norm_rope_kv_append_bf16_impl(\n\
                                 q, k, v, kv_k, kv_v, h_idx, b, pos_ids[b],\n\
                                 ulong(b) * ulong(p.slot_kv_stride), tid,\n\
                                 p.n_q, p.n_kv, p.head_dim, p.eps, p.rope_theta, p.use_rope, p.kv_cap, p.is_ring, s_sg\n\
                             );\n\
                         }}"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "    uint h_idx = tgid.x;\n\
                             uint t = tgid.y;\n\
                             if (t >= p.n_toks || h_idx >= p.n_q + p.n_kv) return;\n\
                             threadgroup float s_sg[2];\n\
                             laminar_attn_metal::qk_norm_rope_kv_append_bf16_impl(\n\
                                 q, k, v, kv_k, kv_v, h_idx, t, p.pos0 + t, 0ul, tid,\n\
                                 p.n_q, p.n_kv, p.head_dim, p.eps, p.rope_theta, p.use_rope, p.kv_cap, p.is_ring, s_sg\n\
                             );\n\
                         }}"
                    );
                }
                return [(spec.num_q_heads + spec.num_kv_heads) as u32, 1, 1];
            }

            // Generalized path for F16/FP8 KV, Standard/OnePlusW QK-norm, or Interleaved RoPE.
            let row_lim = if is_batched { "p.batch" } else { "p.n_toks" };
            let pos_expr = if is_batched {
                "pos_ids[row]"
            } else {
                "p.pos0 + row"
            };
            let slot_base = if is_batched {
                "ulong(row) * ulong(p.slot_kv_stride)"
            } else {
                "0ul"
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
                QkNormKind::Weightless => "    float ss = simd_sum(x0 * x0 + x1 * x1);\n\
                     if ((tid & 31u) == 0u) s_sg[tid >> 5u] = ss;\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     float inv = rsqrt((s_sg[0] + s_sg[1]) / float(p.head_dim) + p.eps);\n\
                     x0 *= inv; x1 *= inv;\n"
                    .to_owned(),
                QkNormKind::Standard => "    float ss = simd_sum(x0 * x0 + x1 * x1);\n\
                     if ((tid & 31u) == 0u) s_sg[tid >> 5u] = ss;\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     float inv = rsqrt((s_sg[0] + s_sg[1]) / float(p.head_dim) + p.eps);\n\
                     device const bfloat* nw = is_q ? q_norm_w : k_norm_w;\n\
                     x0 *= inv * float(nw[i0]); x1 *= inv * float(nw[i1]);\n"
                    .to_owned(),
                QkNormKind::OnePlusW => "    float ss = simd_sum(x0 * x0 + x1 * x1);\n\
                     if ((tid & 31u) == 0u) s_sg[tid >> 5u] = ss;\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     float inv = rsqrt((s_sg[0] + s_sg[1]) / float(p.head_dim) + p.eps);\n\
                     device const bfloat* nw = is_q ? q_norm_w : k_norm_w;\n\
                     x0 *= inv * (1.0f + float(nw[i0])); x1 *= inv * (1.0f + float(nw[i1]));\n"
                    .to_owned(),
            };
            let key_enc0 = kv_encode_metal(spec.kv_enc, "x0");
            let key_enc1 = kv_encode_metal(spec.kv_enc, "x1");
            let val_enc0 = kv_encode_metal(spec.kv_enc, "float(v[v_off + i0])");
            let val_enc1 = kv_encode_metal(spec.kv_enc, "float(v[v_off + i1])");
            let _ = writeln!(
                out,
                "    uint h_idx = tgid.x;\n\
                     uint row = tgid.y;\n\
                     uint half_d = p.head_dim >> 1u;\n\
                     if (row >= {row_lim} || h_idx >= p.n_q + p.n_kv) return;\n\
                     bool active = (tid < half_d);\n\
                     threadgroup float s_sg[2];\n\
                     bool is_q = (h_idx < p.n_q);\n\
                     uint h = is_q ? h_idx : (h_idx - p.n_q);\n\
                     device bfloat* vec = is_q\n\
                         ? (q + (ulong(row) * ulong(p.n_q) + ulong(h)) * ulong(p.head_dim))\n\
                         : (k + (ulong(row) * ulong(p.n_kv) + ulong(h)) * ulong(p.head_dim));\n\
                     uint i0 = {idx0}, i1 = {idx1};\n\
                     float x0 = active ? float(vec[i0]) : 0.0f;\n\
                     float x1 = active ? float(vec[i1]) : 0.0f;\n\
                 {norm_block}\
                     if (!active) return;\n\
                     uint pos = {pos_expr};\n\
                     if (p.use_rope != 0u) {{\n\
                         float freq = float(pos) / pow(p.rope_theta, float(2u * tid) / float(p.head_dim));\n\
                         float cs = cos(freq), sn = sin(freq);\n\
                         float r0 = x0 * cs - x1 * sn;\n\
                         float r1 = x1 * cs + x0 * sn;\n\
                         x0 = r0; x1 = r1;\n\
                     }}\n\
                     vec[i0] = bfloat(x0);\n\
                     vec[i1] = bfloat(x1);\n\
                     if (!is_q) {{\n\
                         uint slot = (p.is_ring != 0u) ? (pos % p.kv_cap) : pos;\n\
                         ulong dst_off = {slot_base} + (ulong(slot) * ulong(p.n_kv) + ulong(h)) * ulong(p.head_dim);\n\
                         ulong v_off = (ulong(row) * ulong(p.n_kv) + ulong(h)) * ulong(p.head_dim);\n\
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
            if spec.kv_enc == QuantEncoding::Bf16 && !is_batched {
                // Exact Apple Metal 4.0 NA FlashAttention (BKV=128 + OOB-safe sTail partial/ring-wrap) + MSL 3.1 simdgroup_matrix fallback.
                out.push_str(METAL_GQA_ATTN_BF16_SINGLE_BODY);
                return [spec.num_kv_heads as u32, 1, 1];
            }
            if spec.kv_enc == QuantEncoding::Bf16 && is_batched {
                // Exact batched 4-SG x 8-Q-head SIMD GQA attention.
                out.push_str(METAL_GQA_ATTN_BF16_BATCHED_BODY);
                return [spec.num_kv_heads as u32, 1, 1];
            }

            // Generalized F16 / FP8_E4M3 GQA attention path.
            let row_lim = if is_batched { "p.batch" } else { "p.n_toks" };
            let pos_expr = if is_batched {
                "pos_ids[row]"
            } else {
                "p.pos0 + row"
            };
            let slot_off = if is_batched {
                "ulong(row) * ulong(p.slot_kv_stride)"
            } else {
                "0ul"
            };
            let dec_k = kv_decode_metal(spec.kv_enc, "kv_k[kv_base + ulong(d)]");
            let dec_v = kv_decode_metal(spec.kv_enc, "kv_v[kv_base + ulong(d)]");
            let gate_expr = if spec.output_gate == OutputGateKind::SigmoidGate {
                "if (p.use_gate != 0u) res *= ::sigmoid_f32(float(gate[q_base + ulong(d)]));"
            } else {
                "(void)gate;"
            };
            let _ = writeln!(
                out,
                "    uint kvh = tgid.x;\n\
                     uint row = tgid.y;\n\
                     if (kvh >= p.n_kv || row >= {row_lim}) return;\n\
                     uint gqa = p.n_q / p.n_kv;\n\
                     uint qh0 = kvh * gqa;\n\
                     uint q_pos = {pos_expr};\n\
                     uint start_pos = (p.window > 0u && q_pos + 1u > p.window) ? (q_pos + 1u - p.window) : 0u;\n\
                     uint end_pos = q_pos + 1u;\n\
                     ulong slot_base = {slot_off};\n\
                     for (uint r = sg; r < gqa; r += 4u) {{\n\
                         uint qh = qh0 + r;\n\
                         ulong q_base = (ulong(row) * ulong(p.n_q) + ulong(qh)) * ulong(p.head_dim);\n\
                         float m_run = -1e30f, l_run = 0.0f;\n\
                         float o_acc[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n\
                         for (uint p_idx = start_pos; p_idx < end_pos; ++p_idx) {{\n\
                             uint slot = (p.is_ring != 0u) ? (p_idx % p.kv_cap) : p_idx;\n\
                             ulong kv_base = slot_base + (ulong(slot) * ulong(p.n_kv) + ulong(kvh)) * ulong(p.head_dim);\n\
                             float dot_v = 0.0f;\n\
                             for (uint d = lane; d < p.head_dim; d += 32u) {{\n\
                                 dot_v = fma(float(q[q_base + ulong(d)]) * p.scale, {dec_k}, dot_v);\n\
                             }}\n\
                             float sc = simd_sum(dot_v);\n\
                             float m_new = max(m_run, sc);\n\
                             float alpha = exp(m_run - m_new);\n\
                             float pw = exp(sc - m_new);\n\
                             for (uint j = 0u; j < 4u; ++j) {{\n\
                                 uint d = lane + j * 32u;\n\
                                 if (d < p.head_dim) o_acc[j] = fma(pw, {dec_v}, o_acc[j] * alpha);\n\
                             }}\n\
                             l_run = fma(l_run, alpha, pw);\n\
                             m_run = m_new;\n\
                         }}\n\
                         for (uint j = 0u; j < 4u; ++j) {{\n\
                             uint d = lane + j * 32u;\n\
                             if (d < p.head_dim) {{\n\
                                 float res = (l_run > 0.0f) ? (o_acc[j] / l_run) : 0.0f;\n\
                                 {gate_expr}\n\
                                 out_y[q_base + ulong(d)] = bfloat(res);\n\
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
                        "    uint kvh = tgid.x;\n\
                             uint b = tgid.y;\n\
                             uint sp = tgid.z;\n\
                             if (kvh >= p.n_kv || b >= p.batch || sp >= p.n_splits) return;\n\
                             threadgroup half sK[16 * 128];\n\
                             threadgroup half sV[16 * 128];\n\
                             laminar_attn_metal::gqa_attn_nvfp4_splitk_4sg_impl(\n\
                                 q, kv_k_u8, kv_k_sc, kv_v_u8, kv_v_sc, part_o, part_ml,\n\
                                 kvh, b, sp, pos_ids[b] + 1u, ulong(slot_tok_offsets[b]), tid, sg, lane,\n\
                                 p.n_q, p.n_kv, p.scale, p.n_splits, sK, sV\n\
                             );\n\
                         }}"
                    );
                } else {
                    // Exact Metal 4.0 NA Mode A (prefill/verify BKV=64) + Mode B (long-ctx decode BKV=16) + Mode C (4-SG ALU-dequant fallback).
                    out.push_str(METAL_GQA_SPLITK_NVFP4_SINGLE_BODY);
                }
                return [spec.num_kv_heads as u32, 1, spec.num_splits as u32];
            }

            if spec.kv_enc == QuantEncoding::Bf16 {
                if is_batched {
                    let _ = writeln!(
                        out,
                        "    uint kvh = tgid.x;\n\
                             uint b = tgid.y;\n\
                             uint sp = tgid.z;\n\
                             if (kvh >= p.n_kv || b >= p.batch || sp >= p.n_splits) return;\n\
                             ulong slot_base = ulong(b) * ulong(p.slot_kv_stride);\n\
                             laminar_attn_metal::gqa_attn_bf16_splitk_4sg_impl(\n\
                                 q, kv_k + slot_base, kv_v + slot_base, part_o, part_ml,\n\
                                 kvh, b, pos_ids[b], sp, sg, lane,\n\
                                 p.n_q, p.n_kv, p.scale, p.window, p.kv_cap, p.is_ring, p.n_splits\n\
                             );\n\
                         }}"
                    );
                } else {
                    // Exact Metal 4.0 NA Split-K (BKV=64 + OOB-safe sTail) + zero-TG-mem 4-SG u4 fallback.
                    out.push_str(METAL_GQA_SPLITK_BF16_SINGLE_BODY);
                }
                return [spec.num_kv_heads as u32, 1, spec.num_splits as u32];
            }

            // Generalized F16 / FP8_E4M3 Split-K path.
            let row_lim = if is_batched { "p.batch" } else { "p.n_toks" };
            let pos_expr = if is_batched {
                "pos_ids[row]"
            } else {
                "p.pos0 + row"
            };
            let slot_off = if is_batched {
                "ulong(row) * ulong(p.slot_kv_stride)"
            } else {
                "0ul"
            };
            let dec_k = kv_decode_metal(spec.kv_enc, "kv_k[kv_off + ulong(j)]");
            let dec_v = kv_decode_metal(spec.kv_enc, "kv_v[kv_off + ulong(j)]");
            let _ = writeln!(
                out,
                "    uint kvh = tgid.x;\n\
                     uint row = tgid.y;\n\
                     uint sp = tgid.z;\n\
                     if (kvh >= p.n_kv || row >= {row_lim} || sp >= p.n_splits) return;\n\
                     uint gqa = p.n_q / p.n_kv;\n\
                     uint qh0 = kvh * gqa;\n\
                     uint q_pos = {pos_expr};\n\
                     uint start_pos = (p.window > 0u && q_pos + 1u > p.window) ? (q_pos + 1u - p.window) : 0u;\n\
                     uint end_pos = q_pos + 1u;\n\
                     uint kv_len = end_pos - start_pos;\n\
                     uint chunk = (kv_len + p.n_splits - 1u) / p.n_splits;\n\
                     uint s_start = start_pos + sp * chunk;\n\
                     uint s_end = min(end_pos, s_start + chunk);\n\
                     ulong slot_base = {slot_off};\n\
                     for (uint r = sg; r < gqa; r += 4u) {{\n\
                         uint qh = qh0 + r;\n\
                         ulong q_off = (ulong(row) * ulong(p.n_q) + ulong(qh)) * ulong(p.head_dim) + ulong(lane) * 4ul;\n\
                         float qv[4];\n\
                         for (uint j = 0u; j < 4u; ++j) qv[j] = float(q[q_off + ulong(j)]) * p.scale;\n\
                         float m_run = -1e30f, l_run = 0.0f;\n\
                         float o_run[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n\
                         for (uint p_idx = s_start; p_idx < s_end; ++p_idx) {{\n\
                             uint slot = (p.is_ring != 0u) ? (p_idx % p.kv_cap) : p_idx;\n\
                             ulong kv_off = slot_base + (ulong(slot) * ulong(p.n_kv) + ulong(kvh)) * ulong(p.head_dim) + ulong(lane) * 4ul;\n\
                             float dot_loc = 0.0f;\n\
                             for (uint j = 0u; j < 4u; ++j) dot_loc = fma(qv[j], {dec_k}, dot_loc);\n\
                             float sc = simd_sum(dot_loc);\n\
                             float m_new = max(m_run, sc);\n\
                             float alpha = exp(m_run - m_new);\n\
                             float pw = exp(sc - m_new);\n\
                             for (uint j = 0u; j < 4u; ++j) o_run[j] = fma({dec_v}, pw, o_run[j] * alpha);\n\
                             l_run = fma(l_run, alpha, pw);\n\
                             m_run = m_new;\n\
                         }}\n\
                         ulong slot_out = (ulong(row) * ulong(p.n_q) + ulong(qh)) * ulong(p.n_splits) + ulong(sp);\n\
                         for (uint j = 0u; j < 4u; ++j) part_o[slot_out * ulong(p.head_dim) + ulong(lane) * 4ul + ulong(j)] = o_run[j];\n\
                         if (lane == 0u) {{\n\
                             part_ml[slot_out * 2ul] = (l_run > 0.0f) ? m_run : -1e30f;\n\
                             part_ml[slot_out * 2ul + 1ul] = l_run;\n\
                         }}\n\
                     }}\n\
                 }}"
            );
            [spec.num_kv_heads as u32, 1, spec.num_splits as u32]
        }

        AttentionOp::SplitkReduce => {
            let _ = writeln!(
                out,
                "    uint qh = tgid.x;\n\
                     uint t = tgid.y;\n\
                     if (qh >= p.n_q || t >= p.n_toks) return;\n\
                     if (p.head_dim == 128u) {{\n\
                         if (sg != 0u) return;\n\
                         ulong base_slot = (ulong(t) * ulong(p.n_q) + ulong(qh)) * ulong(p.n_splits);\n\
                         float m_max = -1e30f;\n\
                         for (uint sp = lane; sp < p.n_splits; sp += 32u) {{\n\
                             float l_sp = part_ml[(base_slot + ulong(sp)) * 2ul + 1ul];\n\
                             if (l_sp > 0.0f) m_max = max(m_max, part_ml[(base_slot + ulong(sp)) * 2ul]);\n\
                         }}\n\
                         m_max = simd_max(m_max);\n\
                         threadgroup float sW[256];\n\
                         float l_loc = 0.0f;\n\
                         for (uint sp = lane; sp < p.n_splits; sp += 32u) {{\n\
                             float l_sp = part_ml[(base_slot + ulong(sp)) * 2ul + 1ul];\n\
                             float w = (l_sp > 0.0f) ? exp(part_ml[(base_slot + ulong(sp)) * 2ul] - m_max) : 0.0f;\n\
                             if (sp < 256u) sW[sp] = w;\n\
                             l_loc = fma(l_sp, w, l_loc);\n\
                         }}\n\
                         float l_tot = simd_sum(l_loc);\n\
                         simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                         float4 o_tot = float4(0.0f);\n\
                         for (uint sp = 0u; sp < p.n_splits; ++sp) {{\n\
                             float w = (sp < 256u) ? sW[sp] : (\n\
                                 (part_ml[(base_slot + ulong(sp)) * 2ul + 1ul] > 0.0f)\n\
                                     ? exp(part_ml[(base_slot + ulong(sp)) * 2ul] - m_max) : 0.0f\n\
                             );\n\
                             if (w > 0.0f) {{\n\
                                 float4 po = *(device const float4*)(part_o + (base_slot + ulong(sp)) * 128ul + ulong(lane) * 4ul);\n\
                                 o_tot = fma(po, float4(w), o_tot);\n\
                             }}\n\
                         }}\n\
                         float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;\n\
                         float4 res = o_tot * inv_l;\n\
                         ulong q_off = (ulong(t) * ulong(p.n_q) + ulong(qh)) * 128ul + ulong(lane) * 4ul;\n\
                         if (p.use_gate != 0u) {{\n\
                             float4 gv = float4(*(device const bfloat4*)(gate + q_off));\n\
                             res *= float4(\n\
                                 ::sigmoid_f32(gv.x),\n\
                                 ::sigmoid_f32(gv.y),\n\
                                 ::sigmoid_f32(gv.z),\n\
                                 ::sigmoid_f32(gv.w)\n\
                             );\n\
                         }}\n\
                         *(device bfloat4*)(out_y + q_off) = bfloat4(res);\n\
                         return;\n\
                     }}\n\
                     if (tid >= p.head_dim) return;\n\
                     ulong base_slot = (ulong(t) * ulong(p.n_q) + ulong(qh)) * ulong(p.n_splits);\n\
                     float m_max = -1e30f;\n\
                     for (uint sp = 0u; sp < p.n_splits; ++sp) {{\n\
                         float l_sp = part_ml[(base_slot + ulong(sp)) * 2ul + 1ul];\n\
                         if (l_sp > 0.0f) m_max = max(m_max, part_ml[(base_slot + ulong(sp)) * 2ul]);\n\
                     }}\n\
                     float o_tot = 0.0f, l_tot = 0.0f;\n\
                     for (uint sp = 0u; sp < p.n_splits; ++sp) {{\n\
                         float l_sp = part_ml[(base_slot + ulong(sp)) * 2ul + 1ul];\n\
                         if (l_sp > 0.0f) {{\n\
                             float w = exp(part_ml[(base_slot + ulong(sp)) * 2ul] - m_max);\n\
                             o_tot = fma(part_o[(base_slot + ulong(sp)) * ulong(p.head_dim) + ulong(tid)], w, o_tot);\n\
                             l_tot = fma(l_sp, w, l_tot);\n\
                         }}\n\
                     }}\n\
                     ulong q_off = (ulong(t) * ulong(p.n_q) + ulong(qh)) * ulong(p.head_dim) + ulong(tid);\n\
                     float res = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;\n\
                     if (p.use_gate != 0u) res *= ::sigmoid_f32(float(gate[q_off]));\n\
                     out_y[q_off] = bfloat(res);\n\
                 }}"
            );
            [spec.num_q_heads as u32, 1, 1]
        }

        AttentionOp::DsaKvAppend => {
            if spec.kv_enc == QuantEncoding::Nvfp4 {
                let _ = writeln!(
                    out,
                    "    uint tok = tgid.x;\n\
                         uint is_v = tgid.y;\n\
                         if (tok >= p.num_tokens) return;\n\
                         ulong src_off = ulong(tok) * ulong(p.qkv_stride)\n\
                             + ulong((is_v == 0u) ? p.k_offset : p.v_offset)\n\
                             + ulong(lane) * 8ul;\n\
                         bfloat4 x0 = *(device const bfloat4*)(qkv + src_off);\n\
                         bfloat4 x1 = *(device const bfloat4*)(qkv + src_off + 4ul);\n\
                         float vals[8] = {{\n\
                             float(x0.x), float(x0.y), float(x0.z), float(x0.w),\n\
                             float(x1.x), float(x1.y), float(x1.z), float(x1.w)\n\
                         }};\n\
                         float am = 0.0f;\n\
                         for (int i = 0; i < 8; ++i) am = fmax(am, fabs(vals[i]));\n\
                         am = fmax(am, simd_shuffle_xor(am, 1));\n\
                         half sc_h = half(am * (1.0f / 6.0f));\n\
                         float sc = float(sc_h);\n\
                         float inv_sc = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;\n\
                         uchar4 packed;\n\
                         packed.x = ::f32_to_e2m1_nibble(vals[0] * inv_sc) | (::f32_to_e2m1_nibble(vals[1] * inv_sc) << 4u);\n\
                         packed.y = ::f32_to_e2m1_nibble(vals[2] * inv_sc) | (::f32_to_e2m1_nibble(vals[3] * inv_sc) << 4u);\n\
                         packed.z = ::f32_to_e2m1_nibble(vals[4] * inv_sc) | (::f32_to_e2m1_nibble(vals[5] * inv_sc) << 4u);\n\
                         packed.w = ::f32_to_e2m1_nibble(vals[6] * inv_sc) | (::f32_to_e2m1_nibble(vals[7] * inv_sc) << 4u);\n\
                         ulong pos = ulong(p.start_pos + tok);\n\
                         device uchar* dst_q = (is_v == 0u) ? k_q : v_q;\n\
                         device half* dst_s = (is_v == 0u) ? k_s : v_s;\n\
                         *(device uchar4*)(dst_q + pos * 128ul + ulong(lane) * 4ul) = packed;\n\
                         if ((lane & 1u) == 0u) dst_s[pos * 16ul + (lane >> 1u)] = sc_h;\n\
                     }}"
                );
                [1, 2, 1]
            } else {
                let _ = writeln!(
                    out,
                    "    uint d = tgid.x * 256u + tid;\n\
                         uint t = tgid.y;\n\
                         if (d >= p.head_dim || t >= p.num_tokens) return;\n\
                         ulong src = ulong(t) * ulong(p.qkv_stride);\n\
                         ulong dst = ulong(p.start_pos + t) * ulong(p.head_dim) + ulong(d);\n\
                         k_cache[dst] = qkv[src + p.k_offset + d];\n\
                         v_cache[dst] = qkv[src + p.v_offset + d];\n\
                     }}"
                );
                [(spec.head_dim as u32).div_ceil(256).max(1), 1, 1]
            }
        }

        AttentionOp::MqaAttn => {
            let kv_loop = if spec.kv_enc == QuantEncoding::Nvfp4 {
                "    uint s_col = lane >> 1u;\n\
                     for (uint idx = sg_id; idx < n_attend; idx += 4u) {\n\
                         uint k_pos = use_sparse ? row_topk[idx] : idx;\n\
                         uchar4 kp = *(device const uchar4*)(k_q + ulong(k_pos) * 128ul + lane * 4u);\n\
                         float ks = float(k_s[ulong(k_pos) * 16ul + s_col]);\n\
                         float4 k0 = float4(laminar_metal::E2M1_LUT[kp.x & 0xFu], laminar_metal::E2M1_LUT[kp.x >> 4u], laminar_metal::E2M1_LUT[kp.y & 0xFu], laminar_metal::E2M1_LUT[kp.y >> 4u]);\n\
                         float4 k1 = float4(laminar_metal::E2M1_LUT[kp.z & 0xFu], laminar_metal::E2M1_LUT[kp.z >> 4u], laminar_metal::E2M1_LUT[kp.w & 0xFu], laminar_metal::E2M1_LUT[kp.w >> 4u]);\n\
                         float score = simd_sum((dot(q0, k0) + dot(q1, k1)) * ks);\n\
                         float new_m = max(m_max, score);\n\
                         float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - new_m);\n\
                         float beta = exp(score - new_m);\n\
                         uchar4 vp = *(device const uchar4*)(v_q + ulong(k_pos) * 128ul + lane * 4u);\n\
                         float bvs = beta * float(v_s[ulong(k_pos) * 16ul + s_col]);\n\
                         float4 v0 = float4(laminar_metal::E2M1_LUT[vp.x & 0xFu], laminar_metal::E2M1_LUT[vp.x >> 4u], laminar_metal::E2M1_LUT[vp.y & 0xFu], laminar_metal::E2M1_LUT[vp.y >> 4u]);\n\
                         float4 v1 = float4(laminar_metal::E2M1_LUT[vp.z & 0xFu], laminar_metal::E2M1_LUT[vp.z >> 4u], laminar_metal::E2M1_LUT[vp.w & 0xFu], laminar_metal::E2M1_LUT[vp.w >> 4u]);\n\
                         acc0 = acc0 * alpha + v0 * bvs;\n\
                         acc1 = acc1 * alpha + v1 * bvs;\n\
                         l_sum = l_sum * alpha + beta;\n\
                         m_max = new_m;\n\
                     }"
            } else {
                "    for (uint idx = sg_id; idx < n_attend; idx += 4u) {\n\
                         uint k_pos = use_sparse ? row_topk[idx] : idx;\n\
                         device const bfloat* kp = k_cache + ulong(k_pos) * 256ul;\n\
                         bfloat4 k0_b = *(device const bfloat4*)(kp + lane * 8u);\n\
                         bfloat4 k1_b = *(device const bfloat4*)(kp + lane * 8u + 4u);\n\
                         float dot_v = q0.x * float(k0_b.x) + q0.y * float(k0_b.y) + q0.z * float(k0_b.z) + q0.w * float(k0_b.w)\n\
                                     + q1.x * float(k1_b.x) + q1.y * float(k1_b.y) + q1.z * float(k1_b.z) + q1.w * float(k1_b.w);\n\
                         float score = simd_sum(dot_v);\n\
                         float new_m = max(m_max, score);\n\
                         float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - new_m);\n\
                         float beta = exp(score - new_m);\n\
                         device const bfloat* vp = v_cache + ulong(k_pos) * 256ul;\n\
                         bfloat4 v0_b = *(device const bfloat4*)(vp + lane * 8u);\n\
                         bfloat4 v1_b = *(device const bfloat4*)(vp + lane * 8u + 4u);\n\
                         float4 v0 = float4(float(v0_b.x), float(v0_b.y), float(v0_b.z), float(v0_b.w));\n\
                         float4 v1 = float4(float(v1_b.x), float(v1_b.y), float(v1_b.z), float(v1_b.w));\n\
                         acc0 = acc0 * alpha + v0 * beta;\n\
                         acc1 = acc1 * alpha + v1 * beta;\n\
                         l_sum = l_sum * alpha + beta;\n\
                         m_max = new_m;\n\
                     }"
            };
            let _ = writeln!(
                out,
                "    uint sg_id = sg;\n\
                     uint head = tgid.x;\n\
                     uint row = tgid.y;\n\
                     if (head >= p.n_heads || row >= p.num_tokens) return;\n\
                     uint q_pos = p.start_pos + row;\n\
                     bool use_sparse = (q_pos >= p.topk);\n\
                     uint n_attend = use_sparse ? p.topk : (q_pos + 1u);\n\
                     device const uint* row_topk = topk_indices + ulong(row) * ulong(p.topk);\n\
                     device const bfloat* qp = qkv + ulong(row) * ulong(p.qkv_stride) + ulong(head) * 256ul;\n\
                     bfloat4 q0_b = *(device const bfloat4*)(qp + lane * 8u);\n\
                     bfloat4 q1_b = *(device const bfloat4*)(qp + lane * 8u + 4u);\n\
                     float4 q0 = float4(float(q0_b.x), float(q0_b.y), float(q0_b.z), float(q0_b.w)) * p.scale;\n\
                     float4 q1 = float4(float(q1_b.x), float(q1_b.y), float(q1_b.z), float(q1_b.w)) * p.scale;\n\
                     float m_max = -INFINITY;\n\
                     float l_sum = 0.0f;\n\
                     float4 acc0 = float4(0.0f);\n\
                     float4 acc1 = float4(0.0f);\n\
                 {kv_loop}\n\
                     threadgroup float tg_m[4];\n\
                     threadgroup float tg_l[4];\n\
                     threadgroup float tg_o[4][256];\n\
                     if (lane == 0u) {{ tg_m[sg_id] = m_max; tg_l[sg_id] = l_sum; }}\n\
                     *(threadgroup float4*)(&tg_o[sg_id][lane * 8u]) = acc0;\n\
                     *(threadgroup float4*)(&tg_o[sg_id][lane * 8u + 4u]) = acc1;\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     if (sg_id == 0u) {{\n\
                         float g_m = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));\n\
                         float g_l = 0.0f;\n\
                         float4 g_o0 = float4(0.0f), g_o1 = float4(0.0f);\n\
                         for (uint s = 0; s < 4u; ++s) {{\n\
                             if (tg_l[s] > 0.0f) {{\n\
                                 float w = exp(tg_m[s] - g_m);\n\
                                 g_l += tg_l[s] * w;\n\
                                 g_o0 += (*(threadgroup float4*)(&tg_o[s][lane * 8u])) * w;\n\
                                 g_o1 += (*(threadgroup float4*)(&tg_o[s][lane * 8u + 4u])) * w;\n\
                             }}\n\
                         }}\n\
                         float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;\n\
                         g_o0 *= inv_l; g_o1 *= inv_l;\n\
                         device bfloat* op = out + ulong(row) * ulong(p.n_heads) * 256ul + ulong(head) * 256ul;\n\
                         *(device bfloat4*)(op + lane * 8u) = bfloat4(bfloat(g_o0.x), bfloat(g_o0.y), bfloat(g_o0.z), bfloat(g_o0.w));\n\
                         *(device bfloat4*)(op + lane * 8u + 4u) = bfloat4(bfloat(g_o1.x), bfloat(g_o1.y), bfloat(g_o1.z), bfloat(g_o1.w));\n\
                     }}\n\
                 }}"
            );
            [spec.num_q_heads as u32, 1, 1]
        }
        AttentionOp::DflashQkNormKvAppend => {
            let _ = writeln!(
                out,
                "    uint h_idx = tgid.x;\n\
                     uint t = tgid.y;\n\
                     uint half_d = p.head_dim >> 1u;\n\
                     if (t >= p.n_toks) return;\n\
                     bool is_q = (p.do_q != 0u) && (h_idx < p.n_q);\n\
                     if (!is_q && ((p.do_q != 0u) ? (h_idx >= p.n_q + p.n_kv) : (h_idx >= p.n_kv))) return;\n\
                     bool active = (tid < half_d);\n\
                     uint h = is_q ? h_idx : ((p.do_q != 0u) ? (h_idx - p.n_q) : h_idx);\n\
                     device bfloat* vec = is_q\n\
                         ? (q + (ulong(t) * ulong(p.n_q) + ulong(h)) * ulong(p.head_dim))\n\
                         : (k + (ulong(t) * ulong(p.n_kv) + ulong(h)) * ulong(p.head_dim));\n\
                     device const bfloat* nw = is_q ? q_norm_w : k_norm_w;\n\
                     float x0 = active ? float(vec[tid]) : 0.0f;\n\
                     float x1 = active ? float(vec[tid + half_d]) : 0.0f;\n\
                     threadgroup float s_sg[2];\n\
                     float ss = simd_sum(x0 * x0 + x1 * x1);\n\
                     if ((tid & 31u) == 0u) s_sg[tid >> 5u] = ss;\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     if (!active) return;\n\
                     float inv = rsqrt((s_sg[0] + s_sg[1]) / float(p.head_dim) + p.eps);\n\
                     x0 = x0 * inv * float(nw[tid]);\n\
                     x1 = x1 * inv * float(nw[tid + half_d]);\n\
                     float pos = float(p.pos0 + t);\n\
                     float freq = pos / pow(p.rope_theta, float(2u * tid) / float(p.head_dim));\n\
                     float cs = cos(freq);\n\
                     float sn = sin(freq);\n\
                     float r0 = x0 * cs - x1 * sn;\n\
                     float r1 = x1 * cs + x0 * sn;\n\
                     vec[tid] = bfloat(r0);\n\
                     vec[tid + half_d] = bfloat(r1);\n\
                     if (!is_q && p.write_kv != 0u) {{\n\
                         uint slot = (p.pos0 + t) % p.kv_cap;\n\
                         ulong dst_off = (ulong(slot) * ulong(p.n_kv) + ulong(h)) * ulong(p.head_dim);\n\
                         ulong v_off = (ulong(t) * ulong(p.n_kv) + ulong(h)) * ulong(p.head_dim);\n\
                         kv_k[dst_off + tid] = bfloat(r0);\n\
                         kv_k[dst_off + tid + half_d] = bfloat(r1);\n\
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
                "    uint qh = tgid.x;\n\
                     uint t = tgid.y;\n\
                     if (qh >= p.n_q || t >= p.blk_len) return;\n\
                     uint kvh = qh / (p.n_q / p.n_kv);\n\
                     uint q_pos = p.ctx_len + t;\n\
                     uint ctx_start = (q_pos + 1u > p.window) ? (q_pos + 1u - p.window) : 0u;\n\
                     ulong q_off = (ulong(t) * ulong(p.n_q) + ulong(qh)) * ulong(p.head_dim) + ulong(lane) * 4ul;\n\
                     float4 qv = float4(*(device const bfloat4*)(q + q_off)) * p.scale;\n\
                     float m_run = -1e30f;\n\
                     float l_run = 0.0f;\n\
                     float4 o_run = float4(0.0f);\n\
                     for (uint p_idx = ctx_start; p_idx < p.ctx_len; ++p_idx) {{\n\
                         uint slot = p_idx % p.kv_cap;\n\
                         ulong kv_off = (ulong(slot) * ulong(p.n_kv) + ulong(kvh)) * ulong(p.head_dim) + ulong(lane) * 4ul;\n\
                         float4 kv = float4(*(device const bfloat4*)(kv_k + kv_off));\n\
                         float4 vv = float4(*(device const bfloat4*)(kv_v + kv_off));\n\
                         float score = simd_sum(dot(qv, kv));\n\
                         float m_new = max(m_run, score);\n\
                         float alpha = exp(m_run - m_new);\n\
                         float pw = exp(score - m_new);\n\
                         o_run = o_run * alpha + vv * pw;\n\
                         l_run = l_run * alpha + pw;\n\
                         m_run = m_new;\n\
                     }}\n\
                     for (uint b_idx = 0u; b_idx < p.blk_len; ++b_idx) {{\n\
                         ulong kv_off = (ulong(b_idx) * ulong(p.n_kv) + ulong(kvh)) * ulong(p.head_dim) + ulong(lane) * 4ul;\n\
                         float4 kv = float4(*(device const bfloat4*)(k_blk + kv_off));\n\
                         float4 vv = float4(*(device const bfloat4*)(v_blk + kv_off));\n\
                         float score = simd_sum(dot(qv, kv));\n\
                         float m_new = max(m_run, score);\n\
                         float alpha = exp(m_run - m_new);\n\
                         float pw = exp(score - m_new);\n\
                         o_run = o_run * alpha + vv * pw;\n\
                         l_run = l_run * alpha + pw;\n\
                         m_run = m_new;\n\
                     }}\n\
                     float4 res = (l_run > 0.0f) ? (o_run / l_run) : float4(0.0f);\n\
                     *(device bfloat4*)(out_y + q_off) = bfloat4(res);\n\
                 }}"
            );
            [spec.num_q_heads as u32, 1, 1]
        }
        AttentionOp::DsaIndexerScores => {
            let k_load = match spec.kv_enc {
                QuantEncoding::Fp8E4m3 => {
                    "    device const uchar* kc = idx_k_q + ulong(k_pos) * 128ul;\n\
                         uchar4 kb = *(device const uchar4*)(kc + lane * 4u);\n\
                         float ks = idx_k_s[k_pos];\n\
                         float4 kf = float4(::e4m3_to_f32(kb.x), ::e4m3_to_f32(kb.y), ::e4m3_to_f32(kb.z), ::e4m3_to_f32(kb.w)) * ks;"
                }
                QuantEncoding::Int4G32 => {
                    "    device const uchar* kc = idx_k_q + ulong(k_pos) * 64ul;\n\
                         ushort packed = *(device const ushort*)(kc + lane * 2u);\n\
                         float ks = float(idx_k_s[ulong(k_pos) * 4ul + (lane >> 3u)]);\n\
                         float4 kf = float4(float(int(packed & 0xfu) - 8), float(int((packed >> 4u) & 0xfu) - 8), float(int((packed >> 8u) & 0xfu) - 8), float(int((packed >> 12u) & 0xfu) - 8)) * ks;"
                }
                _ => {
                    "    device const bfloat* kc = idx_k_cache + ulong(k_pos) * 128ul;\n\
                         bfloat4 kv = *(device const bfloat4*)(kc + lane * 4u);\n\
                         float4 kf = float4(float(kv.x), float(kv.y), float(kv.z), float(kv.w));"
                }
            };
            let _ = writeln!(
                out,
                "    uint sg_id = sg;\n\
                     uint row = tgid.y;\n\
                     uint k_pos = tgid.x * 4u + sg_id;\n\
                     if (row >= p.num_tokens) return;\n\
                     uint q_pos = p.start_pos + row;\n\
                     if (k_pos > q_pos) return;\n\
                     if (k_pos == q_pos) {{\n\
                         if (lane == 0u) scores[ulong(row) * ulong(p.score_stride) + k_pos] = 3.402823e38f;\n\
                         return;\n\
                     }}\n\
                 {k_load}\n\
                     device const bfloat* qr = q_idx + ulong(row) * 512ul;\n\
                     device const bfloat* wr = kw + ulong(row) * ulong(p.kw_stride) + 128ul;\n\
                     float total = 0.0f;\n\
                     for (uint h = 0u; h < 4u; ++h) {{\n\
                         bfloat4 qv = *(device const bfloat4*)(qr + h * 128u + lane * 4u);\n\
                         float dot = simd_sum(float(qv.x) * kf.x + float(qv.y) * kf.y + float(qv.z) * kf.z + float(qv.w) * kf.w);\n\
                         float w = float(wr[h]) * p.weights_scale;\n\
                         total += w * max(0.0f, dot);\n\
                     }}\n\
                     if (lane == 0u) scores[ulong(row) * ulong(p.score_stride) + k_pos] = total;\n\
                 }}"
            );
            [512, 1, 1]
        }
        AttentionOp::DsaIdxKNormAppend => {
            let _ = writeln!(
                out,
                "    uint row = tgid.x;\n\
                     if (row >= p.num_tokens) return;\n\
                     threadgroup float s_sum[4];\n\
                     float xv = float(kw[ulong(row) * ulong(p.kw_stride) + tid]);\n\
                     float ws = simd_sum(xv);\n\
                     if (lane == 0u) s_sum[sg] = ws;\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     float m = (s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / 128.0f);\n\
                     float d = xv - m;\n\
                     float wsq = simd_sum(d * d);\n\
                     if (lane == 0u) s_sum[sg] = wsq;\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     float inv_std = rsqrt((s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3]) * (1.0f / 128.0f) + p.eps);\n\
                     float y = fma(d * inv_std, float(k_norm_w[tid]), float(k_norm_b[tid]));\n\
                     float amax = simd_max(fabs(y));\n\
                     half sc_h = half(max(amax * (1.0f / 7.0f), 1e-12f));\n\
                     float sc = float(sc_h);\n\
                     ulong dst_pos = ulong(p.start_pos) + ulong(row);\n\
                     if (lane == 0u) idx_k_s[dst_pos * 4ul + sg] = sc_h;\n\
                     uint q_u = uint(clamp(rint(y / sc), -7.0f, 7.0f) + 8.0f);\n\
                     uint peer = simd_shuffle_xor(q_u, 1u);\n\
                     if ((tid & 1u) == 0u) idx_k_q[dst_pos * 64ul + (tid >> 1u)] = uchar((q_u & 0xfu) | ((peer & 0xfu) << 4u));\n\
                 }}"
            );
            [1, 1, 1]
        }
        AttentionOp::DsaIndexerTopk => {
            let _ = writeln!(
                out,
                "    uint row = tgid.x;\n\
                     uint sg_id = sg;\n\
                     if (row >= p.num_tokens) return;\n\
                     uint n_keys = p.start_pos + row + 1u;\n\
                     if (n_keys <= p.topk) return;\n\
                     device const float* row_scores = scores + ulong(row) * ulong(p.score_stride);\n\
                     device uint* out_ids = topk_indices + ulong(row) * ulong(p.topk);\n\
                     threadgroup uint tg_cnt[8];\n\
                     threadgroup atomic_uint out_cursor;\n\
                     uint lo = 0u, hi = 0xFFFFFFFFu;\n\
                     while (lo < hi) {{\n\
                         uint mid = lo + ((hi - lo) >> 1) + 1u;\n\
                         uint local_c = 0u;\n\
                         for (uint k = tid; k < n_keys; k += 256u) {{\n\
                             if (laminar_metal::float_to_ordered_u32(row_scores[k]) >= mid) local_c += 1u;\n\
                         }}\n\
                         uint s = simd_sum(local_c);\n\
                         if (lane == 0u) tg_cnt[sg_id] = s;\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                         uint total = 0u;\n\
                         for (uint i = 0u; i < 8u; ++i) total += tg_cnt[i];\n\
                         if (total >= p.topk) lo = mid; else hi = mid - 1u;\n\
                         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     }}\n\
                     if (tid == 0u) atomic_store_explicit(&out_cursor, 0u, memory_order_relaxed);\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     for (uint k = tid; k < n_keys; k += 256u) {{\n\
                         if (laminar_metal::float_to_ordered_u32(row_scores[k]) > lo) {{\n\
                             uint pos = atomic_fetch_add_explicit(&out_cursor, 1u, memory_order_relaxed);\n\
                             if (pos < p.topk) out_ids[pos] = k;\n\
                         }}\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     for (uint k = tid; k < n_keys; k += 256u) {{\n\
                         if (laminar_metal::float_to_ordered_u32(row_scores[k]) == lo) {{\n\
                             uint pos = atomic_fetch_add_explicit(&out_cursor, 1u, memory_order_relaxed);\n\
                             if (pos < p.topk) out_ids[pos] = k;\n\
                         }}\n\
                     }}\n\
                 }}"
            );
            [1, 1, 1]
        }
    }
}

const METAL_GQA_ATTN_BF16_SINGLE_BODY: &str = r"#if __METAL_VERSION__ >= 400
    threadgroup bfloat sTail[2 * 16 * 128];
    uint kvh = tgid.x;
    uint t = tgid.y * 2u + sg;
    if (kvh >= p.n_kv || t >= p.n_toks) return;

    uint gqa = p.n_q / p.n_kv;
    uint qh0 = kvh * gqa;
    uint q_pos = p.pos0 + t;
    uint start_pos = (p.window > 0u && q_pos + 1u > p.window) ? (q_pos + 1u - p.window) : 0u;
    uint end_pos = q_pos + 1u;

    if (p.head_dim == 128u && gqa >= 1u && gqa <= 16u) {
        constexpr uint BKV = 128u;
        auto tQ = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            const_cast<device bfloat*>(q) + (ulong(t) * ulong(p.n_q) + ulong(qh0)) * 128ul,
            dextents<int, 2>(128, int(gqa))
        );
        constexpr auto dQK = mpp::tensor_ops::matmul2d_descriptor(
            16, BKV, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply
        );
        mpp::tensor_ops::matmul2d<dQK, execution_simdgroup> opQK;
        constexpr auto dPV = mpp::tensor_ops::matmul2d_descriptor(
            16, 128, BKV, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
        );
        mpp::tensor_ops::matmul2d<dPV, execution_simdgroup> opPV;

        int kv_stride = int(p.n_kv * 128u);
        auto cP = opPV.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto tV_dummy = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            const_cast<device bfloat*>(kv_v), dextents<int, 2>(kv_stride, int(BKV))
        );
        auto cO = opPV.get_destination_cooperative_tensor<decltype(cP), decltype(tV_dummy), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) cO[i] = 0.0f;
        }

        float m_run0 = -1e30f, m_run1 = -1e30f;
        float l_run0 = 0.0f,   l_run1 = 0.0f;
        float scale_log2 = p.scale * 1.4426950408889634f;

        uint k0 = start_pos;
        while (k0 < end_pos) {
            uint slot0 = (p.is_ring != 0u) ? (k0 % p.kv_cap) : k0;
            uint step = min(BKV, end_pos - k0);
            if (p.is_ring != 0u) step = min(step, p.kv_cap - slot0);

            ulong kv_base = (ulong(slot0) * ulong(p.n_kv) + ulong(kvh)) * 128ul;
            if (step == BKV) {
                auto tK = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
                    const_cast<device bfloat*>(kv_k) + kv_base, dextents<int, 2>(kv_stride, int(BKV))
                );
                auto cS = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
                opQK.run(tQ, tK, cS);

                float m0 = -1e30f, m1 = -1e30f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < cS.get_capacity(); ++i) {
                    if (cS.is_valid_element(i)) {
                        auto idx = cS.get_multidimensional_index(i);
                        float sv = cS[i] * scale_log2;
                        cS[i] = sv;
                        if (uint(idx[1]) < 8u) m0 = max(m0, sv);
                        else                   m1 = max(m1, sv);
                    }
                }
                m0 = max(m0, simd_shuffle_xor(m0, 1)); m0 = max(m0, simd_shuffle_xor(m0, 8));
                m1 = max(m1, simd_shuffle_xor(m1, 1)); m1 = max(m1, simd_shuffle_xor(m1, 8));

                float m_new0 = max(m_run0, m0);
                float m_new1 = max(m_run1, m1);
                float alpha0 = (m_run0 > -1e29f) ? exp2(m_run0 - m_new0) : 0.0f;
                float alpha1 = (m_run1 > -1e29f) ? exp2(m_run1 - m_new1) : 0.0f;

                float l0 = 0.0f, l1 = 0.0f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < cS.get_capacity(); ++i) {
                    if (cS.is_valid_element(i)) {
                        auto idx = cS.get_multidimensional_index(i);
                        float sv = cS[i];
                        if (uint(idx[1]) < 8u) {
                            float pw = (sv > -1e29f) ? exp2(sv - m_new0) : 0.0f;
                            cP[i] = bfloat(pw);
                            l0 += pw;
                        } else {
                            float pw = (sv > -1e29f) ? exp2(sv - m_new1) : 0.0f;
                            cP[i] = bfloat(pw);
                            l1 += pw;
                        }
                    }
                }
                l0 += simd_shuffle_xor(l0, 1); l0 += simd_shuffle_xor(l0, 8);
                l1 += simd_shuffle_xor(l1, 1); l1 += simd_shuffle_xor(l1, 8);
                l_run0 = fma(l_run0, alpha0, l0);
                l_run1 = fma(l_run1, alpha1, l1);
                m_run0 = m_new0;
                m_run1 = m_new1;

                #pragma clang loop unroll(full)
                for (int i = 0; i < cO.get_capacity(); ++i) {
                    if (cO.is_valid_element(i)) {
                        auto idx = cO.get_multidimensional_index(i);
                        cO[i] *= (uint(idx[1]) < 8u) ? alpha0 : alpha1;
                    }
                }

                auto tV = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
                    const_cast<device bfloat*>(kv_v) + kv_base, dextents<int, 2>(kv_stride, int(BKV))
                );
                opPV.run(cP, tV, cO);
            } else {
                constexpr auto dQK16 = mpp::tensor_ops::matmul2d_descriptor(
                    16, 16, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply
                );
                mpp::tensor_ops::matmul2d<dQK16, execution_simdgroup> opQK16;
                constexpr auto dPV16 = mpp::tensor_ops::matmul2d_descriptor(
                    16, 128, 16, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply
                );
                mpp::tensor_ops::matmul2d<dPV16, execution_simdgroup> opPV16;
                auto cP16 = opPV16.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
                threadgroup bfloat* sT = sTail + (sg & 1u) * (16u * 128u);
                auto tTail = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sT, dextents<int, 2>(128, 16));

                for (uint r0 = 0u; r0 < step; r0 += 16u) {
                    uint rem = min(16u, step - r0);
                    for (uint r = 0u; r < 16u; ++r) {
                        bfloat4 kv = (r < rem)
                            ? *(device const bfloat4*)(kv_k + kv_base + ulong(r0 + r) * ulong(kv_stride) + ulong(lane) * 4ul)
                            : bfloat4(0.0bf);
                        *(threadgroup bfloat4*)(sT + r * 128u + lane * 4u) = kv;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    auto cS16 = opQK16.get_destination_cooperative_tensor<decltype(tQ), decltype(tTail), float>();
                    opQK16.run(tQ, tTail, cS16);
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint r = 0u; r < 16u; ++r) {
                        bfloat4 vv = (r < rem)
                            ? *(device const bfloat4*)(kv_v + kv_base + ulong(r0 + r) * ulong(kv_stride) + ulong(lane) * 4ul)
                            : bfloat4(0.0bf);
                        *(threadgroup bfloat4*)(sT + r * 128u + lane * 4u) = vv;
                    }

                    float m0 = -1e30f, m1 = -1e30f;
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < cS16.get_capacity(); ++i) {
                        if (cS16.is_valid_element(i)) {
                            auto idx = cS16.get_multidimensional_index(i);
                            float sv = (uint(idx[0]) < rem) ? (cS16[i] * scale_log2) : -1e30f;
                            cS16[i] = sv;
                            if (uint(idx[1]) < 8u) m0 = max(m0, sv); else m1 = max(m1, sv);
                        }
                    }
                    m0 = max(m0, simd_shuffle_xor(m0, 1)); m0 = max(m0, simd_shuffle_xor(m0, 8));
                    m1 = max(m1, simd_shuffle_xor(m1, 1)); m1 = max(m1, simd_shuffle_xor(m1, 8));

                    float m_new0 = max(m_run0, m0), m_new1 = max(m_run1, m1);
                    float alpha0 = (m_run0 > -1e29f) ? exp2(m_run0 - m_new0) : 0.0f;
                    float alpha1 = (m_run1 > -1e29f) ? exp2(m_run1 - m_new1) : 0.0f;
                    float l0 = 0.0f, l1 = 0.0f;
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < cS16.get_capacity(); ++i) {
                        if (cS16.is_valid_element(i)) {
                            auto idx = cS16.get_multidimensional_index(i);
                            float sv = cS16[i];
                            if (uint(idx[1]) < 8u) { float pw = (sv > -1e29f) ? exp2(sv - m_new0) : 0.0f; cP16[i] = bfloat(pw); l0 += pw; }
                            else                   { float pw = (sv > -1e29f) ? exp2(sv - m_new1) : 0.0f; cP16[i] = bfloat(pw); l1 += pw; }
                        }
                    }
                    l0 += simd_shuffle_xor(l0, 1); l0 += simd_shuffle_xor(l0, 8);
                    l1 += simd_shuffle_xor(l1, 1); l1 += simd_shuffle_xor(l1, 8);
                    l_run0 = fma(l_run0, alpha0, l0); l_run1 = fma(l_run1, alpha1, l1);
                    m_run0 = m_new0; m_run1 = m_new1;

                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    auto cO16 = opPV16.get_destination_cooperative_tensor<decltype(cP16), decltype(tTail), float>();
                    opPV16.run(cP16, tTail, cO16);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < cO.get_capacity(); ++i) {
                        if (cO.is_valid_element(i)) {
                            auto idx = cO.get_multidimensional_index(i);
                            cO[i] = fma(cO[i], (uint(idx[1]) < 8u) ? alpha0 : alpha1, cO16[i]);
                        }
                    }
                }
            }
            k0 += step;
        }

        float inv_l0 = (l_run0 > 0.0f) ? (1.0f / l_run0) : 0.0f;
        float inv_l1 = (l_run1 > 0.0f) ? (1.0f / l_run1) : 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                uint r = uint(idx[1]);
                uint col = uint(idx[0]);
                if (r < gqa) {
                    float res = cO[i] * ((r < 8u) ? inv_l0 : inv_l1);
                    ulong q_off = (ulong(t) * ulong(p.n_q) + ulong(qh0 + r)) * 128ul + ulong(col);
                    if (p.use_gate != 0u) res *= ::sigmoid_f32(float(gate[q_off]));
                    out_y[q_off] = bfloat(res);
                }
            }
        }
        return;
    }

    for (uint r = 0u; r < gqa; ++r) {
        uint qh = qh0 + r;
        ulong q_base = (ulong(t) * ulong(p.n_q) + ulong(qh)) * ulong(p.head_dim);
        float m_run = -1e30f, l_run = 0.0f;
        float o_val = 0.0f;
        for (uint p_idx = start_pos; p_idx < end_pos; ++p_idx) {
            uint slot = (p.is_ring != 0u) ? (p_idx % p.kv_cap) : p_idx;
            ulong kv_base = (ulong(slot) * ulong(p.n_kv) + ulong(kvh)) * ulong(p.head_dim);
            float dot_acc = 0.0f;
            for (uint d = lane; d < p.head_dim; d += 32u) {
                dot_acc = fma(float(q[q_base + d]) * p.scale, float(kv_k[kv_base + d]), dot_acc);
            }
            float score = simd_sum(dot_acc);
            float m_new = max(m_run, score);
            float alpha = exp(m_run - m_new);
            float pw = exp(score - m_new);
            if (lane < p.head_dim) o_val = fma(pw, float(kv_v[kv_base + lane]), o_val * alpha);
            l_run = fma(l_run, alpha, pw);
            m_run = m_new;
        }
        if (lane < p.head_dim) {
            float res = (l_run > 0.0f) ? (o_val / l_run) : 0.0f;
            if (p.use_gate != 0u) res *= ::sigmoid_f32(float(gate[q_base + lane]));
            out_y[q_base + lane] = bfloat(res);
        }
    }
#else
    uint kvh = tgid.x;
    uint t0 = tgid.y * 2u;
    if (kvh >= p.n_kv || t0 >= p.n_toks) return;

    uint gqa = p.n_q / p.n_kv;
    uint qh0 = kvh * gqa;
    uint t_cnt = min(2u, p.n_toks - t0);

    uint q_pos_first = p.pos0 + t0;
    uint q_pos_last  = p.pos0 + t0 + t_cnt - 1u;
    uint tile_start = (p.window > 0u && q_pos_first + 1u > p.window) ? (q_pos_first + 1u - p.window) : 0u;
    uint tile_end   = q_pos_last + 1u;

    threadgroup half sQ[32 * 128];
    threadgroup half sKV[32 * 128];
    threadgroup float sS[32 * 32];
    threadgroup half sP[32 * 32];
    threadgroup float sM[32];
    threadgroup float sL[32];
    threadgroup float sDiag[4 * 64];

    for (uint idx4 = tid; idx4 < 1024u; idx4 += 128u) {
        uint row = idx4 >> 5u;
        uint col4 = idx4 & 31u;
        uint qt = row >> 4u;
        uint r  = row & 15u;
        half4 v = half4(0.0h);
        if (qt < t_cnt && r < gqa) {
            ulong q_off = (ulong(t0 + qt) * ulong(p.n_q) + ulong(qh0 + r)) * 128ul + ulong(col4) * 4ul;
            v = half4(float4(*(device const bfloat4*)(q + q_off)));
        }
        *(threadgroup half4*)(sQ + row * 128u + col4 * 4u) = v;
    }
    if (tid < 32u) { sM[tid] = -1e30f; sL[tid] = 0.0f; }
    for (uint idx = tid; idx < 256u; idx += 128u) sDiag[idx] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 o_acc[16];
    #pragma clang loop unroll(full)
    for (uint dt = 0u; dt < 16u; ++dt) o_acc[dt] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint sg_row0 = sg * 8u;
    uint sm_qt = sg >> 1u;
    uint sm_qpos = p.pos0 + t0 + sm_qt;
    uint sm_start = (p.window > 0u && sm_qpos + 1u > p.window) ? (sm_qpos + 1u - p.window) : 0u;
    uint sm_end   = (sm_qt < t_cnt) ? (sm_qpos + 1u) : 0u;
    float scale_log2 = p.scale * 1.4426950408889634f;

    uint ld_col4 = tid & 31u;
    uint ld_r0   = tid >> 5u;

    for (uint k0 = tile_start; k0 < tile_end; k0 += 32u) {
        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 8u; ++ri) {
            uint r = ri * 4u + ld_r0;
            uint p_idx = k0 + r;
            half4 kv = half4(0.0h);
            if (p_idx < tile_end) {
                uint slot = (p.is_ring != 0u) ? (p_idx % p.kv_cap) : p_idx;
                ulong kv_off = (ulong(slot) * ulong(p.n_kv) + ulong(kvh)) * 128ul + ulong(ld_col4) * 4ul;
                kv = half4(float4(*(device const bfloat4*)(kv_k + kv_off)));
            }
            *(threadgroup half4*)(sKV + r * 128u + ld_col4 * 4u) = kv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kk = 0u; kk < 128u; kk += 8u) {
            simdgroup_half8x8 qa, kb0, kb1, kb2, kb3;
            simdgroup_load(qa,  sQ  + sg_row0 * 128u + kk, 128u);
            simdgroup_load(kb0, sKV + 0u  * 128u + kk, 128u, ulong2(0, 0), true);
            simdgroup_load(kb1, sKV + 8u  * 128u + kk, 128u, ulong2(0, 0), true);
            simdgroup_load(kb2, sKV + 16u * 128u + kk, 128u, ulong2(0, 0), true);
            simdgroup_load(kb3, sKV + 24u * 128u + kk, 128u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, qa, kb0, s0);
            simdgroup_multiply_accumulate(s1, qa, kb1, s1);
            simdgroup_multiply_accumulate(s2, qa, kb2, s2);
            simdgroup_multiply_accumulate(s3, qa, kb3, s3);
        }
        simdgroup_store(s0, sS + sg_row0 * 32u + 0u,  32u);
        simdgroup_store(s1, sS + sg_row0 * 32u + 8u,  32u);
        simdgroup_store(s2, sS + sg_row0 * 32u + 16u, 32u);
        simdgroup_store(s3, sS + sg_row0 * 32u + 24u, 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint lr = lane >> 2u;
        uint lc0 = (lane & 3u) * 8u;
        uint grow = sg_row0 + lr;
        float vals[8];
        float m_loc = -1e30f;
        bool interior = (k0 >= sm_start) && (k0 + 32u <= sm_end);
        if (interior) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                float sv = sS[grow * 32u + lc0 + j] * scale_log2;
                vals[j] = sv; m_loc = max(m_loc, sv);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; ++j) {
                uint p_idx = k0 + lc0 + j;
                float sv = (p_idx >= sm_start && p_idx < sm_end) ? (sS[grow * 32u + lc0 + j] * scale_log2) : -1e30f;
                vals[j] = sv; m_loc = max(m_loc, sv);
            }
        }
        float m_blk = max(m_loc, simd_shuffle_xor(m_loc, 1));
        m_blk = max(m_blk, simd_shuffle_xor(m_blk, 2));
        float m_old = sM[grow];
        float m_new = max(m_old, m_blk);
        float alpha = (m_old > -1e29f && m_new > -1e29f) ? exp2(m_old - m_new) : 0.0f;
        if (m_blk <= -1e29f) { m_new = m_old; alpha = 1.0f; }
        float l_loc = 0.0f;
        threadgroup half4* sp4 = (threadgroup half4*)(sP + grow * 32u + lc0);
        if (m_blk > -1e29f) {
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 8u; j += 4u) {
                float4 pw = float4(
                    (vals[j+0] > -1e29f) ? exp2(vals[j+0] - m_new) : 0.0f,
                    (vals[j+1] > -1e29f) ? exp2(vals[j+1] - m_new) : 0.0f,
                    (vals[j+2] > -1e29f) ? exp2(vals[j+2] - m_new) : 0.0f,
                    (vals[j+3] > -1e29f) ? exp2(vals[j+3] - m_new) : 0.0f
                );
                l_loc += (pw.x + pw.y) + (pw.z + pw.w);
                sp4[j >> 2u] = half4(pw);
            }
        } else {
            sp4[0] = half4(0.0h); sp4[1] = half4(0.0h);
        }
        float l_blk = l_loc + simd_shuffle_xor(l_loc, 1);
        l_blk = l_blk + simd_shuffle_xor(l_blk, 2);
        if ((lane & 3u) == 0u) {
            sM[grow] = m_new;
            sL[grow] = sL[grow] * alpha + l_blk;
            sDiag[sg * 64u + lr * 8u + lr] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint ri = 0u; ri < 8u; ++ri) {
            uint r = ri * 4u + ld_r0;
            uint p_idx = k0 + r;
            half4 vv = half4(0.0h);
            if (p_idx < tile_end) {
                uint slot = (p.is_ring != 0u) ? (p_idx % p.kv_cap) : p_idx;
                ulong kv_off = (ulong(slot) * ulong(p.n_kv) + ulong(kvh)) * 128ul + ulong(ld_col4) * 4ul;
                vv = half4(float4(*(device const bfloat4*)(kv_v + kv_off)));
            }
            *(threadgroup half4*)(sKV + r * 128u + ld_col4 * 4u) = vv;
        }
        simdgroup_float8x8 dmat;
        simdgroup_load(dmat, sDiag + sg * 64u, 8u);
        #pragma clang loop unroll(full)
        for (uint dt = 0u; dt < 16u; ++dt) simdgroup_multiply(o_acc[dt], dmat, o_acc[dt]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 pm0, pm1, pm2, pm3;
        simdgroup_load(pm0, sP + sg_row0 * 32u + 0u,  32u);
        simdgroup_load(pm1, sP + sg_row0 * 32u + 8u,  32u);
        simdgroup_load(pm2, sP + sg_row0 * 32u + 16u, 32u);
        simdgroup_load(pm3, sP + sg_row0 * 32u + 24u, 32u);
        #pragma clang loop unroll(full)
        for (uint dt = 0u; dt < 16u; ++dt) {
            simdgroup_half8x8 vm0, vm1, vm2, vm3;
            simdgroup_load(vm0, sKV + 0u  * 128u + dt * 8u, 128u);
            simdgroup_load(vm1, sKV + 8u  * 128u + dt * 8u, 128u);
            simdgroup_load(vm2, sKV + 16u * 128u + dt * 8u, 128u);
            simdgroup_load(vm3, sKV + 24u * 128u + dt * 8u, 128u);
            simdgroup_multiply_accumulate(o_acc[dt], pm0, vm0, o_acc[dt]);
            simdgroup_multiply_accumulate(o_acc[dt], pm1, vm1, o_acc[dt]);
            simdgroup_multiply_accumulate(o_acc[dt], pm2, vm2, o_acc[dt]);
            simdgroup_multiply_accumulate(o_acc[dt], pm3, vm3, o_acc[dt]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sOut = (threadgroup float*)sQ;
    for (uint half_d = 0u; half_d < 2u; ++half_d) {
        #pragma clang loop unroll(full)
        for (uint dt = 0u; dt < 8u; ++dt) {
            simdgroup_store(o_acc[half_d * 8u + dt], sOut + sg_row0 * 64u + dt * 8u, 64u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx4 = tid; idx4 < 512u; idx4 += 128u) {
            uint row = idx4 >> 4u;
            uint col4 = idx4 & 15u;
            uint qt = row >> 4u;
            uint r  = row & 15u;
            if (qt < t_cnt && r < gqa) {
                float inv_l = (sL[row] > 0.0f) ? (1.0f / sL[row]) : 0.0f;
                float4 ov = *(threadgroup float4*)(sOut + row * 64u + col4 * 4u) * inv_l;
                ulong q_off = (ulong(t0 + qt) * ulong(p.n_q) + ulong(qh0 + r)) * 128ul + ulong(half_d * 64u + col4 * 4u);
                if (p.use_gate != 0u) {
                    float4 gv = float4(*(device const bfloat4*)(gate + q_off));
                    ov *= float4(
                        ::sigmoid_f32(gv.x),
                        ::sigmoid_f32(gv.y),
                        ::sigmoid_f32(gv.z),
                        ::sigmoid_f32(gv.w)
                    );
                }
                *(device bfloat4*)(out_y + q_off) = bfloat4(ov);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif
}
";

const METAL_GQA_ATTN_BF16_BATCHED_BODY: &str = r"    uint kvh = tgid.x;
    uint b = tgid.y;
    if (kvh >= p.n_kv || b >= p.batch) return;

    uint gqa = p.n_q / p.n_kv;
    uint qh0 = kvh * gqa;
    uint q_pos = pos_ids[b];
    uint start_pos = (p.window > 0u && q_pos + 1u > p.window) ? (q_pos + 1u - p.window) : 0u;
    uint end_pos = q_pos + 1u;
    uint kv_len = end_pos - start_pos;
    ulong slot_base = ulong(b) * ulong(p.slot_kv_stride);
    device const bfloat* kv_k_b = kv_k + slot_base;
    device const bfloat* kv_v_b = kv_v + slot_base;

    uint sg_k = sg >> 1u;
    uint sg_q = sg & 1u;
    float scale_log2 = p.scale * 1.4426950408889634f;
    float4 qv[8], o_acc[8];
    float m_run[8], l_run[8];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) {
        uint r = sg_q * 8u + i;
        ulong q_off = (ulong(b) * ulong(p.n_q) + ulong(qh0 + r)) * 128ul + ulong(lane) * 4ul;
        qv[i] = (r < gqa) ? (float4(*(device const bfloat4*)(q + q_off)) * scale_log2) : float4(0.0f);
        o_acc[i] = float4(0.0f);
        m_run[i] = -1e30f;
        l_run[i] = 0.0f;
    }

    uint chunk = (kv_len + 3u) >> 2u;
    uint s_start = start_pos + sg_k * chunk;
    uint s_end = min(end_pos, s_start + chunk);
    uint p_idx = s_start;
    for (; p_idx + 1u < s_end; p_idx += 2u) {
        uint s0 = (p.is_ring != 0u) ? (p_idx % p.kv_cap) : p_idx;
        uint s1 = (p.is_ring != 0u) ? ((p_idx + 1u) % p.kv_cap) : (p_idx + 1u);
        ulong o0 = (ulong(s0) * ulong(p.n_kv) + ulong(kvh)) * 128ul + ulong(lane) * 4ul;
        ulong o1 = (ulong(s1) * ulong(p.n_kv) + ulong(kvh)) * 128ul + ulong(lane) * 4ul;
        float4 k0 = float4(*(device const bfloat4*)(kv_k_b + o0));
        float4 k1 = float4(*(device const bfloat4*)(kv_k_b + o1));
        float4 v0 = float4(*(device const bfloat4*)(kv_v_b + o0));
        float4 v1 = float4(*(device const bfloat4*)(kv_v_b + o1));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            float sc0 = simd_sum(dot(qv[i], k0));
            float sc1 = simd_sum(dot(qv[i], k1));
            float m_new = max(m_run[i], max(sc0, sc1));
            float alpha = exp2(m_run[i] - m_new);
            float pw0 = exp2(sc0 - m_new);
            float pw1 = exp2(sc1 - m_new);
            o_acc[i] = fma(v1, float4(pw1), fma(v0, float4(pw0), o_acc[i] * alpha));
            l_run[i] = fma(l_run[i], alpha, pw0 + pw1);
            m_run[i] = m_new;
        }
    }
    if (p_idx < s_end) {
        uint s0 = (p.is_ring != 0u) ? (p_idx % p.kv_cap) : p_idx;
        ulong o0 = (ulong(s0) * ulong(p.n_kv) + ulong(kvh)) * 128ul + ulong(lane) * 4ul;
        float4 k0 = float4(*(device const bfloat4*)(kv_k_b + o0));
        float4 v0 = float4(*(device const bfloat4*)(kv_v_b + o0));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 8u; ++i) {
            float sc0 = simd_sum(dot(qv[i], k0));
            float m_new = max(m_run[i], sc0);
            float alpha = exp2(m_run[i] - m_new);
            float pw0 = exp2(sc0 - m_new);
            o_acc[i] = fma(v0, float4(pw0), o_acc[i] * alpha);
            l_run[i] = fma(l_run[i], alpha, pw0);
            m_run[i] = m_new;
        }
    }

    threadgroup float sO[4 * 8 * 128];
    threadgroup float sM[4 * 16];
    threadgroup float sL[4 * 16];
    if (lane == 0u) {
        for (uint i = 0u; i < 8u; ++i) {
            sM[sg_k * 16u + sg_q * 8u + i] = m_run[i];
            sL[sg_k * 16u + sg_q * 8u + i] = l_run[i];
        }
    }
    for (uint pass = 0u; pass < 2u; ++pass) {
        if (sg_q == pass) {
            for (uint i = 0u; i < 8u; ++i) *(threadgroup float4*)(sO + (sg_k * 8u + i) * 128u + lane * 4u) = o_acc[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 8u * 128u; idx += 256u) {
            uint i = idx >> 7u, d = idx & 127u, r = pass * 8u + i;
            if (r < gqa) {
                float m_tot = -1e30f;
                for (uint k = 0u; k < 4u; ++k) if (sL[k * 16u + r] > 0.0f) m_tot = max(m_tot, sM[k * 16u + r]);
                float o_tot = 0.0f, l_tot = 0.0f;
                for (uint k = 0u; k < 4u; ++k) {
                    float lk = sL[k * 16u + r];
                    if (lk > 0.0f) {
                        float w = exp2(sM[k * 16u + r] - m_tot);
                        o_tot = fma(sO[(k * 8u + i) * 128u + d], w, o_tot);
                        l_tot = fma(lk, w, l_tot);
                    }
                }
                float res = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
                ulong q_off = (ulong(b) * ulong(p.n_q) + ulong(qh0 + r)) * 128ul + ulong(d);
                if (p.use_gate != 0u) res *= ::sigmoid_f32(float(gate[q_off]));
                out_y[q_off] = bfloat(res);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
";

const METAL_GQA_SPLITK_BF16_SINGLE_BODY: &str = r"    uint kvh = tgid.x;
    uint sp = tgid.z;
    if (kvh >= p.n_kv || sp >= p.n_splits) return;
    uint gqa = p.n_q / p.n_kv;
    uint qh0 = kvh * gqa;
    constexpr float LN2 = 0.6931471805599453f;

#if __METAL_VERSION__ >= 400
    threadgroup bfloat sTail[4 * 16 * 128];
    if (p.n_toks >= 4u && p.head_dim == 128u && gqa <= 16u) {
        uint t = tgid.y * 4u + sg;
        if (t >= p.n_toks) return;

        uint q_pos = p.pos0 + t;
        uint start_pos = (p.window > 0u && q_pos + 1u > p.window) ? (q_pos + 1u - p.window) : 0u;
        uint end_pos = q_pos + 1u;
        uint kv_len = end_pos - start_pos;
        uint chunk = (kv_len + p.n_splits - 1u) / p.n_splits;
        uint s_start = start_pos + sp * chunk;
        uint s_end = min(end_pos, s_start + chunk);

        if (s_start >= s_end) {
            for (uint r = 0u; r < gqa; ++r) {
                ulong slot_out = (ulong(t) * ulong(p.n_q) + ulong(qh0 + r)) * ulong(p.n_splits) + ulong(sp);
                *(device float4*)(part_o + slot_out * 128ul + ulong(lane) * 4ul) = float4(0.0f);
                if (lane == 0u) { part_ml[slot_out * 2ul] = -1e30f; part_ml[slot_out * 2ul + 1ul] = 0.0f; }
            }
            return;
        }

        constexpr uint BKV = 64u;
        auto tQ = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            const_cast<device bfloat*>(q) + (ulong(t) * ulong(p.n_q) + ulong(qh0)) * 128ul,
            dextents<int, 2>(128, int(gqa))
        );
        constexpr auto dQK = mpp::tensor_ops::matmul2d_descriptor(
            16, BKV, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply
        );
        mpp::tensor_ops::matmul2d<dQK, execution_simdgroup> opQK;
        constexpr auto dPV = mpp::tensor_ops::matmul2d_descriptor(
            16, 128, BKV, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
        );
        mpp::tensor_ops::matmul2d<dPV, execution_simdgroup> opPV;

        int kv_stride = int(p.n_kv * 128u);
        auto cP = opPV.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
        auto tV_dummy = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            const_cast<device bfloat*>(kv_v), dextents<int, 2>(kv_stride, int(BKV))
        );
        auto cO = opPV.get_destination_cooperative_tensor<decltype(cP), decltype(tV_dummy), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

        float m_run0 = -1e30f, m_run1 = -1e30f;
        float l_run0 = 0.0f,   l_run1 = 0.0f;
        float scale_log2 = p.scale * 1.4426950408889634f;

        uint k0 = s_start;
        while (k0 < s_end) {
            uint slot0 = (p.is_ring != 0u) ? (k0 % p.kv_cap) : k0;
            uint step = min(BKV, s_end - k0);
            if (p.is_ring != 0u) step = min(step, p.kv_cap - slot0);

            ulong kv_base = (ulong(slot0) * ulong(p.n_kv) + ulong(kvh)) * 128ul;
            if (step == BKV) {
                auto tK = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
                    const_cast<device bfloat*>(kv_k) + kv_base, dextents<int, 2>(kv_stride, int(BKV))
                );
                auto cS = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
                opQK.run(tQ, tK, cS);

                float m0 = -1e30f, m1 = -1e30f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < cS.get_capacity(); ++i) {
                    if (cS.is_valid_element(i)) {
                        auto idx = cS.get_multidimensional_index(i);
                        float sv = cS[i] * scale_log2; cS[i] = sv;
                        if (uint(idx[1]) < 8u) m0 = max(m0, sv); else m1 = max(m1, sv);
                    }
                }
                m0 = max(m0, simd_shuffle_xor(m0, 1)); m0 = max(m0, simd_shuffle_xor(m0, 8));
                m1 = max(m1, simd_shuffle_xor(m1, 1)); m1 = max(m1, simd_shuffle_xor(m1, 8));

                float m_new0 = max(m_run0, m0), m_new1 = max(m_run1, m1);
                float alpha0 = (m_run0 > -1e29f) ? exp2(m_run0 - m_new0) : 0.0f;
                float alpha1 = (m_run1 > -1e29f) ? exp2(m_run1 - m_new1) : 0.0f;
                float l0 = 0.0f, l1 = 0.0f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < cS.get_capacity(); ++i) {
                    if (cS.is_valid_element(i)) {
                        auto idx = cS.get_multidimensional_index(i);
                        float sv = cS[i];
                        if (uint(idx[1]) < 8u) { float pw = (sv > -1e29f) ? exp2(sv - m_new0) : 0.0f; cP[i] = bfloat(pw); l0 += pw; }
                        else                   { float pw = (sv > -1e29f) ? exp2(sv - m_new1) : 0.0f; cP[i] = bfloat(pw); l1 += pw; }
                    }
                }
                l0 += simd_shuffle_xor(l0, 1); l0 += simd_shuffle_xor(l0, 8);
                l1 += simd_shuffle_xor(l1, 1); l1 += simd_shuffle_xor(l1, 8);
                l_run0 = fma(l_run0, alpha0, l0); l_run1 = fma(l_run1, alpha1, l1);
                m_run0 = m_new0; m_run1 = m_new1;

                #pragma clang loop unroll(full)
                for (int i = 0; i < cO.get_capacity(); ++i) {
                    if (cO.is_valid_element(i)) {
                        auto idx = cO.get_multidimensional_index(i);
                        cO[i] *= (uint(idx[1]) < 8u) ? alpha0 : alpha1;
                    }
                }
                auto tV = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
                    const_cast<device bfloat*>(kv_v) + kv_base, dextents<int, 2>(kv_stride, int(BKV))
                );
                opPV.run(cP, tV, cO);
            } else {
                constexpr auto dQK16 = mpp::tensor_ops::matmul2d_descriptor(
                    16, 16, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply
                );
                mpp::tensor_ops::matmul2d<dQK16, execution_simdgroup> opQK16;
                constexpr auto dPV16 = mpp::tensor_ops::matmul2d_descriptor(
                    16, 128, 16, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply
                );
                mpp::tensor_ops::matmul2d<dPV16, execution_simdgroup> opPV16;
                auto cP16 = opPV16.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
                threadgroup bfloat* sT = sTail + sg * (16u * 128u);
                auto tTail = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(sT, dextents<int, 2>(128, 16));

                for (uint r0 = 0u; r0 < step; r0 += 16u) {
                    uint rem = min(16u, step - r0);
                    for (uint r = 0u; r < 16u; ++r) {
                        bfloat4 kv = (r < rem)
                            ? *(device const bfloat4*)(kv_k + kv_base + ulong(r0 + r) * ulong(kv_stride) + ulong(lane) * 4ul)
                            : bfloat4(0.0bf);
                        *(threadgroup bfloat4*)(sT + r * 128u + lane * 4u) = kv;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    auto cS16 = opQK16.get_destination_cooperative_tensor<decltype(tQ), decltype(tTail), float>();
                    opQK16.run(tQ, tTail, cS16);
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint r = 0u; r < 16u; ++r) {
                        bfloat4 vv = (r < rem)
                            ? *(device const bfloat4*)(kv_v + kv_base + ulong(r0 + r) * ulong(kv_stride) + ulong(lane) * 4ul)
                            : bfloat4(0.0bf);
                        *(threadgroup bfloat4*)(sT + r * 128u + lane * 4u) = vv;
                    }

                    float m0 = -1e30f, m1 = -1e30f;
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < cS16.get_capacity(); ++i) {
                        if (cS16.is_valid_element(i)) {
                            auto idx = cS16.get_multidimensional_index(i);
                            float sv = (uint(idx[0]) < rem) ? (cS16[i] * scale_log2) : -1e30f;
                            cS16[i] = sv;
                            if (uint(idx[1]) < 8u) m0 = max(m0, sv); else m1 = max(m1, sv);
                        }
                    }
                    m0 = max(m0, simd_shuffle_xor(m0, 1)); m0 = max(m0, simd_shuffle_xor(m0, 8));
                    m1 = max(m1, simd_shuffle_xor(m1, 1)); m1 = max(m1, simd_shuffle_xor(m1, 8));

                    float m_new0 = max(m_run0, m0), m_new1 = max(m_run1, m1);
                    float alpha0 = (m_run0 > -1e29f) ? exp2(m_run0 - m_new0) : 0.0f;
                    float alpha1 = (m_run1 > -1e29f) ? exp2(m_run1 - m_new1) : 0.0f;
                    float l0 = 0.0f, l1 = 0.0f;
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < cS16.get_capacity(); ++i) {
                        if (cS16.is_valid_element(i)) {
                            auto idx = cS16.get_multidimensional_index(i);
                            float sv = cS16[i];
                            if (uint(idx[1]) < 8u) { float pw = (sv > -1e29f) ? exp2(sv - m_new0) : 0.0f; cP16[i] = bfloat(pw); l0 += pw; }
                            else                   { float pw = (sv > -1e29f) ? exp2(sv - m_new1) : 0.0f; cP16[i] = bfloat(pw); l1 += pw; }
                        }
                    }
                    l0 += simd_shuffle_xor(l0, 1); l0 += simd_shuffle_xor(l0, 8);
                    l1 += simd_shuffle_xor(l1, 1); l1 += simd_shuffle_xor(l1, 8);
                    l_run0 = fma(l_run0, alpha0, l0); l_run1 = fma(l_run1, alpha1, l1);
                    m_run0 = m_new0; m_run1 = m_new1;

                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    auto cO16 = opPV16.get_destination_cooperative_tensor<decltype(cP16), decltype(tTail), float>();
                    opPV16.run(cP16, tTail, cO16);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < cO.get_capacity(); ++i) {
                        if (cO.is_valid_element(i)) {
                            auto idx = cO.get_multidimensional_index(i);
                            cO[i] = fma(cO[i], (uint(idx[1]) < 8u) ? alpha0 : alpha1, cO16[i]);
                        }
                    }
                }
            }
            k0 += step;
        }

        uint r0_lane = 0u;
        #pragma clang loop unroll(full)
        for (int i = 0; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                uint r = uint(idx[1]), col = uint(idx[0]);
                if (i == 0) r0_lane = r;
                if (r < gqa) {
                    ulong slot_out = (ulong(t) * ulong(p.n_q) + ulong(qh0 + r)) * ulong(p.n_splits) + ulong(sp);
                    part_o[slot_out * 128ul + ulong(col)] = cO[i];
                }
            }
        }
        if ((lane & 9u) == 0u) {
            if (r0_lane < gqa) {
                ulong s0 = (ulong(t) * ulong(p.n_q) + ulong(qh0 + r0_lane)) * ulong(p.n_splits) + ulong(sp);
                part_ml[s0 * 2ul] = (l_run0 > 0.0f) ? (m_run0 * LN2) : -1e30f;
                part_ml[s0 * 2ul + 1ul] = l_run0;
            }
            if (r0_lane + 8u < gqa) {
                ulong s1 = (ulong(t) * ulong(p.n_q) + ulong(qh0 + r0_lane + 8u)) * ulong(p.n_splits) + ulong(sp);
                part_ml[s1 * 2ul] = (l_run1 > 0.0f) ? (m_run1 * LN2) : -1e30f;
                part_ml[s1 * 2ul + 1ul] = l_run1;
            }
        }
        return;
    }
#endif

    uint t = tgid.y;
    if (t >= p.n_toks) return;
    laminar_attn_metal::gqa_attn_bf16_splitk_4sg_impl(
        q, kv_k, kv_v, part_o, part_ml,
        kvh, t, p.pos0 + t, sp, sg, lane,
        p.n_q, p.n_kv, p.scale, p.window, p.kv_cap, p.is_ring, p.n_splits
    );
}
";

const METAL_GQA_SPLITK_NVFP4_SINGLE_BODY: &str = r"    uint kvh = tgid.x;
    uint sp = tgid.z;
    if (kvh >= p.n_kv || sp >= p.n_splits) return;
    uint gqa = p.n_q / p.n_kv;
    uint qh0 = kvh * gqa;
    constexpr float LN2 = 0.6931471805599453f;

    // Single shared 16 KB TG buffer reused across all execution modes (2 TGs/core).
    threadgroup half sKV_shared[64 * 128];

#if __METAL_VERSION__ >= 400
    // Mode A: Prefill & DFlash-2 Verify (n_toks >= 4) -> 4 tokens/TG sharing 1 [64, 128] half dequant tile.
    if (p.n_toks >= 4u && p.head_dim == 128u && gqa <= 16u) {
        uint t0 = tgid.y * 4u;
        if (t0 >= p.n_toks) return;
        uint t_cnt = min(4u, p.n_toks - t0);
        uint t = t0 + sg;
        bool sg_active = (sg < t_cnt);

        uint tile_end = p.pos0 + t0 + t_cnt;
        uint chunk = (tile_end + p.n_splits - 1u) / p.n_splits;
        uint s_start = sp * chunk;
        uint s_end = min(tile_end, s_start + chunk);

        if (s_start >= s_end) {
            if (sg_active) {
                for (uint r = 0u; r < gqa; ++r) {
                    ulong slot_out = (ulong(t) * ulong(p.n_q) + ulong(qh0 + r)) * ulong(p.n_splits) + ulong(sp);
                    *(device float4*)(part_o + slot_out * 128ul + ulong(lane) * 4ul) = float4(0.0f);
                    if (lane == 0u) { part_ml[slot_out * 2ul] = -1e30f; part_ml[slot_out * 2ul + 1ul] = 0.0f; }
                }
            }
            return;
        }

        uint my_end = sg_active ? min(s_end, p.pos0 + t + 1u) : 0u;
        ulong q_t = sg_active ? ulong(t) : ulong(t0);

        constexpr uint BKV = 64u;
        auto tQ = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            const_cast<device bfloat*>(q) + (q_t * ulong(p.n_q) + ulong(qh0)) * 128ul,
            dextents<int, 2>(128, int(gqa))
        );
        auto tKV = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(sKV_shared, dextents<int, 2>(128, int(BKV)));

        constexpr auto dQK = mpp::tensor_ops::matmul2d_descriptor(
            16, BKV, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply
        );
        mpp::tensor_ops::matmul2d<dQK, execution_simdgroup> opQK;
        constexpr auto dPV = mpp::tensor_ops::matmul2d_descriptor(
            16, 128, BKV, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
        );
        mpp::tensor_ops::matmul2d<dPV, execution_simdgroup> opPV;

        auto cP = opPV.get_left_input_cooperative_tensor<half, half, float>();
        auto cO = opPV.get_destination_cooperative_tensor<decltype(cP), decltype(tKV), float>();
        #pragma clang loop unroll(full)
        for (int i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

        float m_run0 = -1e30f, m_run1 = -1e30f;
        float l_run0 = 0.0f,   l_run1 = 0.0f;
        float scale_log2 = p.scale * 1.4426950408889634f;

        uint dq_r0 = tid >> 2u;
        uint dq_q  = tid & 3u;

        for (uint k0 = s_start; k0 < s_end; k0 += BKV) {
            #pragma clang loop unroll(full)
            for (uint r = dq_r0; r < BKV; r += 32u) {
                uint p_idx = k0 + r;
                threadgroup half4* sw4 = (threadgroup half4*)(sKV_shared + r * 128u + dq_q * 32u);
                if (p_idx < s_end) {
                    ulong slot_h = ulong(p_idx) * ulong(p.n_kv) + ulong(kvh);
                    uint4 wv = *(device const uint4*)(kv_k_u8 + slot_h * 64ul + ulong(dq_q) * 16ul);
                    ushort sc_pair = *(device const ushort*)(kv_k_sc + slot_h * 8ul + ulong(dq_q) * 2ul);
                    laminar_attn_metal::unpack32_nvfp4_to_half4_alu(sw4, wv, sc_pair);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 8u; ++j) sw4[j] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto cS = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(tKV), float>();
            if (sg_active && k0 < my_end) opQK.run(tQ, tKV, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint r = dq_r0; r < BKV; r += 32u) {
                uint p_idx = k0 + r;
                threadgroup half4* sw4 = (threadgroup half4*)(sKV_shared + r * 128u + dq_q * 32u);
                if (p_idx < s_end) {
                    ulong slot_h = ulong(p_idx) * ulong(p.n_kv) + ulong(kvh);
                    uint4 wv = *(device const uint4*)(kv_v_u8 + slot_h * 64ul + ulong(dq_q) * 16ul);
                    ushort sc_pair = *(device const ushort*)(kv_v_sc + slot_h * 8ul + ulong(dq_q) * 2ul);
                    laminar_attn_metal::unpack32_nvfp4_to_half4_alu(sw4, wv, sc_pair);
                } else {
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 8u; ++j) sw4[j] = half4(0.0h);
                }
            }

            if (sg_active && k0 < my_end) {
                uint valid_cnt = min(BKV, my_end - k0);
                float m0 = -1e30f, m1 = -1e30f;
                if (valid_cnt == BKV) {
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < cS.get_capacity(); ++i) {
                        if (cS.is_valid_element(i)) {
                            auto idx = cS.get_multidimensional_index(i);
                            float sv = cS[i] * scale_log2; cS[i] = sv;
                            if (uint(idx[1]) < 8u) m0 = max(m0, sv); else m1 = max(m1, sv);
                        }
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (int i = 0; i < cS.get_capacity(); ++i) {
                        if (cS.is_valid_element(i)) {
                            auto idx = cS.get_multidimensional_index(i);
                            float sv = (uint(idx[0]) < valid_cnt) ? (cS[i] * scale_log2) : -1e30f; cS[i] = sv;
                            if (uint(idx[1]) < 8u) m0 = max(m0, sv); else m1 = max(m1, sv);
                        }
                    }
                }
                m0 = max(m0, simd_shuffle_xor(m0, 1)); m0 = max(m0, simd_shuffle_xor(m0, 8));
                m1 = max(m1, simd_shuffle_xor(m1, 1)); m1 = max(m1, simd_shuffle_xor(m1, 8));
                float m_new0 = max(m_run0, m0), m_new1 = max(m_run1, m1);
                float alpha0 = (m_run0 > -1e29f) ? exp2(m_run0 - m_new0) : 0.0f;
                float alpha1 = (m_run1 > -1e29f) ? exp2(m_run1 - m_new1) : 0.0f;
                float l0 = 0.0f, l1 = 0.0f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < cS.get_capacity(); ++i) {
                    if (cS.is_valid_element(i)) {
                        auto idx = cS.get_multidimensional_index(i);
                        float sv = cS[i];
                        if (uint(idx[1]) < 8u) { float pw = (sv > -1e29f) ? exp2(sv - m_new0) : 0.0f; cP[i] = half(pw); l0 += pw; }
                        else                   { float pw = (sv > -1e29f) ? exp2(sv - m_new1) : 0.0f; cP[i] = half(pw); l1 += pw; }
                    }
                }
                l0 += simd_shuffle_xor(l0, 1); l0 += simd_shuffle_xor(l0, 8);
                l1 += simd_shuffle_xor(l1, 1); l1 += simd_shuffle_xor(l1, 8);
                l_run0 = fma(l_run0, alpha0, l0); l_run1 = fma(l_run1, alpha1, l1);
                m_run0 = m_new0; m_run1 = m_new1;

                #pragma clang loop unroll(full)
                for (int i = 0; i < cO.get_capacity(); ++i) {
                    if (cO.is_valid_element(i)) {
                        auto idx = cO.get_multidimensional_index(i);
                        cO[i] *= (uint(idx[1]) < 8u) ? alpha0 : alpha1;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_active && k0 < my_end) opPV.run(cP, tKV, cO);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sg_active) {
            uint r0_lane = 0u;
            #pragma clang loop unroll(full)
            for (int i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    uint r = uint(idx[1]), col = uint(idx[0]);
                    if (i == 0) r0_lane = r;
                    if (r < gqa) {
                        ulong slot_out = (ulong(t) * ulong(p.n_q) + ulong(qh0 + r)) * ulong(p.n_splits) + ulong(sp);
                        part_o[slot_out * 128ul + ulong(col)] = cO[i];
                    }
                }
            }
            if ((lane & 9u) == 0u) {
                if (r0_lane < gqa) {
                    ulong s0 = (ulong(t) * ulong(p.n_q) + ulong(qh0 + r0_lane)) * ulong(p.n_splits) + ulong(sp);
                    part_ml[s0 * 2ul] = (l_run0 > 0.0f) ? (m_run0 * LN2) : -1e30f;
                    part_ml[s0 * 2ul + 1ul] = l_run0;
                }
                if (r0_lane + 8u < gqa) {
                    ulong s1 = (ulong(t) * ulong(p.n_q) + ulong(qh0 + r0_lane + 8u)) * ulong(p.n_splits) + ulong(sp);
                    part_ml[s1 * 2ul] = (l_run1 > 0.0f) ? (m_run1 * LN2) : -1e30f;
                    part_ml[s1 * 2ul + 1ul] = l_run1;
                }
            }
        }
        return;
    }

    // Mode B: Long-context Decode (n_toks < 4, end_pos > 8192) -> 4-SG in-TG split NA matmul2d BKV=16 + V prefetch.
    {
        uint t = tgid.y;
        if (t >= p.n_toks) return;
        uint end_pos = p.pos0 + t + 1u;
        if (end_pos > 8192u && p.head_dim == 128u && gqa <= 16u) {
            uint chunk = (end_pos + p.n_splits - 1u) / p.n_splits;
            uint s_start = sp * chunk;
            uint s_end = min(end_pos, s_start + chunk);
            if (s_start >= s_end) {
                for (uint r = 0u; r < gqa; ++r) {
                    ulong slot_out = (ulong(t) * ulong(p.n_q) + ulong(qh0 + r)) * ulong(p.n_splits) + ulong(sp);
                    part_o[slot_out * 128ul + ulong(tid)] = 0.0f;
                    if (tid == 0u) { part_ml[slot_out * 2ul] = -1e30f; part_ml[slot_out * 2ul + 1ul] = 0.0f; }
                }
                return;
            }

            constexpr uint BKV = 16u;
            threadgroup half* sKV = sKV_shared + sg * (BKV * 128u);

            auto tQ = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
                const_cast<device bfloat*>(q) + (ulong(t) * ulong(p.n_q) + ulong(qh0)) * 128ul,
                dextents<int, 2>(128, int(gqa))
            );
            auto tKV = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(sKV, dextents<int, 2>(128, int(BKV)));

            constexpr auto dQK = mpp::tensor_ops::matmul2d_descriptor(
                16, BKV, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply
            );
            mpp::tensor_ops::matmul2d<dQK, execution_simdgroup> opQK;
            constexpr auto dPV = mpp::tensor_ops::matmul2d_descriptor(
                16, 128, BKV, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
            );
            mpp::tensor_ops::matmul2d<dPV, execution_simdgroup> opPV;

            auto cP = opPV.get_left_input_cooperative_tensor<half, half, float>();
            auto cO = opPV.get_destination_cooperative_tensor<decltype(cP), decltype(tKV), float>();
            #pragma clang loop unroll(full)
            for (int i = 0; i < cO.get_capacity(); ++i) if (cO.is_valid_element(i)) cO[i] = 0.0f;

            float m_run0 = -1e30f, m_run1 = -1e30f;
            float l_run0 = 0.0f,   l_run1 = 0.0f;
            float scale_log2 = p.scale * 1.4426950408889634f;
            uint dq_r0 = lane >> 2u;
            uint dq_q  = lane & 3u;

            for (uint k0 = s_start + sg * BKV; k0 < s_end; k0 += 4u * BKV) {
                uint4 v_wv0 = uint4(0u), v_wv1 = uint4(0u);
                ushort v_sc0 = 0u, v_sc1 = 0u;
                uint p0 = k0 + dq_r0;
                uint p1 = k0 + dq_r0 + 8u;
                threadgroup half4* sw4_0 = (threadgroup half4*)(sKV + dq_r0 * 128u + dq_q * 32u);
                threadgroup half4* sw4_1 = (threadgroup half4*)(sKV + (dq_r0 + 8u) * 128u + dq_q * 32u);
                if (p0 < s_end) {
                    ulong sh = ulong(p0) * ulong(p.n_kv) + ulong(kvh);
                    uint4 kwv = *(device const uint4*)(kv_k_u8 + sh * 64ul + ulong(dq_q) * 16ul);
                    ushort ksc = *(device const ushort*)(kv_k_sc + sh * 8ul + ulong(dq_q) * 2ul);
                    v_wv0 = *(device const uint4*)(kv_v_u8 + sh * 64ul + ulong(dq_q) * 16ul);
                    v_sc0 = *(device const ushort*)(kv_v_sc + sh * 8ul + ulong(dq_q) * 2ul);
                    laminar_attn_metal::unpack32_nvfp4_to_half4_alu(sw4_0, kwv, ksc);
                } else {
                    for (uint j = 0u; j < 8u; ++j) sw4_0[j] = half4(0.0h);
                }
                if (p1 < s_end) {
                    ulong sh = ulong(p1) * ulong(p.n_kv) + ulong(kvh);
                    uint4 kwv = *(device const uint4*)(kv_k_u8 + sh * 64ul + ulong(dq_q) * 16ul);
                    ushort ksc = *(device const ushort*)(kv_k_sc + sh * 8ul + ulong(dq_q) * 2ul);
                    v_wv1 = *(device const uint4*)(kv_v_u8 + sh * 64ul + ulong(dq_q) * 16ul);
                    v_sc1 = *(device const ushort*)(kv_v_sc + sh * 8ul + ulong(dq_q) * 2ul);
                    laminar_attn_metal::unpack32_nvfp4_to_half4_alu(sw4_1, kwv, ksc);
                } else {
                    for (uint j = 0u; j < 8u; ++j) sw4_1[j] = half4(0.0h);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);

                auto cS = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(tKV), float>();
                opQK.run(tQ, tKV, cS);
                simdgroup_barrier(mem_flags::mem_threadgroup);

                if (p0 < s_end) laminar_attn_metal::unpack32_nvfp4_to_half4_alu(sw4_0, v_wv0, v_sc0);
                else            for (uint j = 0u; j < 8u; ++j) sw4_0[j] = half4(0.0h);
                if (p1 < s_end) laminar_attn_metal::unpack32_nvfp4_to_half4_alu(sw4_1, v_wv1, v_sc1);
                else            for (uint j = 0u; j < 8u; ++j) sw4_1[j] = half4(0.0h);

                uint valid_cnt = min(BKV, s_end - k0);
                float m0 = -1e30f, m1 = -1e30f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < cS.get_capacity(); ++i) {
                    if (cS.is_valid_element(i)) {
                        auto idx = cS.get_multidimensional_index(i);
                        float sv = (uint(idx[0]) < valid_cnt) ? (cS[i] * scale_log2) : -1e30f;
                        cS[i] = sv;
                        if (uint(idx[1]) < 8u) m0 = max(m0, sv); else m1 = max(m1, sv);
                    }
                }
                m0 = max(m0, simd_shuffle_xor(m0, 1)); m0 = max(m0, simd_shuffle_xor(m0, 8));
                m1 = max(m1, simd_shuffle_xor(m1, 1)); m1 = max(m1, simd_shuffle_xor(m1, 8));
                float m_new0 = max(m_run0, m0), m_new1 = max(m_run1, m1);
                float alpha0 = (m_run0 > -1e29f) ? exp2(m_run0 - m_new0) : 0.0f;
                float alpha1 = (m_run1 > -1e29f) ? exp2(m_run1 - m_new1) : 0.0f;
                float l0 = 0.0f, l1 = 0.0f;
                #pragma clang loop unroll(full)
                for (int i = 0; i < cS.get_capacity(); ++i) {
                    if (cS.is_valid_element(i)) {
                        auto idx = cS.get_multidimensional_index(i);
                        float sv = cS[i];
                        if (uint(idx[1]) < 8u) { float pw = (sv > -1e29f) ? exp2(sv - m_new0) : 0.0f; cP[i] = half(pw); l0 += pw; }
                        else                   { float pw = (sv > -1e29f) ? exp2(sv - m_new1) : 0.0f; cP[i] = half(pw); l1 += pw; }
                    }
                }
                l0 += simd_shuffle_xor(l0, 1); l0 += simd_shuffle_xor(l0, 8);
                l1 += simd_shuffle_xor(l1, 1); l1 += simd_shuffle_xor(l1, 8);
                l_run0 = fma(l_run0, alpha0, l0); l_run1 = fma(l_run1, alpha1, l1);
                m_run0 = m_new0; m_run1 = m_new1;

                #pragma clang loop unroll(full)
                for (int i = 0; i < cO.get_capacity(); ++i) {
                    if (cO.is_valid_element(i)) {
                        auto idx = cO.get_multidimensional_index(i);
                        cO[i] *= (uint(idx[1]) < 8u) ? alpha0 : alpha1;
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                opPV.run(cP, tKV, cO);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            uint r0_lane = 0u;
            #pragma clang loop unroll(full)
            for (int i = 0; i < cO.get_capacity(); ++i) {
                if (i == 0 && cO.is_valid_element(i)) r0_lane = uint(cO.get_multidimensional_index(i)[1]);
            }
            threadgroup float* sO_buf = (threadgroup float*)sKV_shared;
            threadgroup float* sM_sg  = sO_buf + 4u * 4u * 128u;
            threadgroup float* sL_sg  = sM_sg + 4u * 16u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if ((lane & 9u) == 0u) {
                sM_sg[sg * 16u + r0_lane]      = (l_run0 > 0.0f) ? (m_run0 * LN2) : -1e30f;
                sL_sg[sg * 16u + r0_lane]      = l_run0;
                sM_sg[sg * 16u + r0_lane + 8u] = (l_run1 > 0.0f) ? (m_run1 * LN2) : -1e30f;
                sL_sg[sg * 16u + r0_lane + 8u] = l_run1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint pass = 0u; pass < 4u; ++pass) {
                uint r_lo = pass * 4u, r_hi = r_lo + 4u;
                #pragma clang loop unroll(full)
                for (int i = 0; i < cO.get_capacity(); ++i) {
                    if (cO.is_valid_element(i)) {
                        auto idx = cO.get_multidimensional_index(i);
                        uint r = uint(idx[1]), col = uint(idx[0]);
                        if (r >= r_lo && r < r_hi) sO_buf[(sg * 4u + (r - r_lo)) * 128u + col] = cO[i];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint ri = 0u; ri < 4u; ++ri) {
                    uint r = r_lo + ri;
                    if (r < gqa) {
                        float m_tot = -1e30f;
                        for (uint w = 0u; w < 4u; ++w) if (sL_sg[w * 16u + r] > 0.0f) m_tot = max(m_tot, sM_sg[w * 16u + r]);
                        float o_tot = 0.0f, l_tot = 0.0f;
                        for (uint w = 0u; w < 4u; ++w) {
                            float lw = sL_sg[w * 16u + r];
                            if (lw > 0.0f) {
                                float ws = exp(sM_sg[w * 16u + r] - m_tot);
                                o_tot = fma(sO_buf[(w * 4u + ri) * 128u + tid], ws, o_tot);
                                l_tot = fma(lw, ws, l_tot);
                            }
                        }
                        ulong slot_out = (ulong(t) * ulong(p.n_q) + ulong(qh0 + r)) * ulong(p.n_splits) + ulong(sp);
                        part_o[slot_out * 128ul + ulong(tid)] = o_tot;
                        if (tid == 0u) {
                            part_ml[slot_out * 2ul] = (l_tot > 0.0f) ? m_tot : -1e30f;
                            part_ml[slot_out * 2ul + 1ul] = l_tot;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            return;
        }
    }
#endif

    // Mode C: Short/4K Decode on Metal 4.0 and all n_toks on MSL 3.1.
    uint t = tgid.y;
    if (t >= p.n_toks) return;
    laminar_attn_metal::gqa_attn_nvfp4_splitk_4sg_impl(
        q, kv_k_u8, kv_k_sc, kv_v_u8, kv_v_sc, part_o, part_ml,
        kvh, t, sp, p.pos0 + t + 1u, 0ul, tid, sg, lane,
        p.n_q, p.n_kv, p.scale, p.n_splits, sKV_shared, sKV_shared + 16u * 128u
    );
}
";
