//! Apple Silicon Metal (MSL 3.1/4.0) lowering for QTIP V=2 (`PAIR1`, `S=6` 64-state tail-biting
//! bitshift trellis) O(1)-parallel decode and MoE CSR kernels (`K in {3, 4, 5, 6, 7}`).
//!
//! Uses the canonical 512 B `constant ushort` Gaussian inverse-CDF `f16` table (staged into 1 KB
//! `threadgroup float` or decoded directly from `512 B` `constant`/`threadgroup half`) plus 2-op
//! `qtip_mix` hash and `metal::reverse_bits` window extraction.

use std::fmt::Write as _;

use super::lower_qtip_cuda::QTIP_GAUSS_LUT_256_F16_BITS;

/// Emits self-contained `laminar_qtip_metal` helpers for O(1)-parallel `QTIP V=2`
/// (`S=6` 64-state tail-biting bitshift trellis, `K in {3, 4, 5, 6, 7}`) decode on Apple Silicon.
pub(crate) fn emit_qtip_v2_decode_helpers_metal(out: &mut String) {
    out.push_str(
        "\n// --- Laminar QTIP V=2 (PAIR1, S=6) O(1)-Parallel Metal Decode Helpers ---\n\
         namespace laminar_qtip_metal {\n\
         constant ushort kQtipGaussLut256F16[256] = {\n",
    );
    for row in QTIP_GAUSS_LUT_256_F16_BITS.as_chunks::<8>().0 {
        let _ = writeln!(
            out,
            "    0x{:04x}u, 0x{:04x}u, 0x{:04x}u, 0x{:04x}u, 0x{:04x}u, 0x{:04x}u, 0x{:04x}u, 0x{:04x}u,",
            row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7]
        );
    }
    out.push_str(
        r"};

inline uint qtip_mix(uint key) {
    uint h = key * 0x9E3779B1u + 0x85EBCA77u;
    h ^= h >> 15u;
    h *= 0x2C1B3C6Du;
    return h ^ (h >> 12u);
}

inline void qtip_load_lut_tg_f16(threadgroup half s_lut[256], uint tid, uint stride) {
    for (uint i = tid; i < 256u; i += stride) {
        s_lut[i] = as_type<half>(kQtipGaussLut256F16[i]);
    }
}

inline float2 qtip_v2_decode_pair_const(uint key) {
    uint h = qtip_mix(key);
    return float2(
        float(as_type<half>(kQtipGaussLut256F16[h & 0xffu])),
        float(as_type<half>(kQtipGaussLut256F16[(h >> 8u) & 0xffu]))
    );
}

inline float2 qtip_v2_decode_pair_tg(uint key, threadgroup const half* s_lut) {
    uint h = qtip_mix(key);
    return float2(float(s_lut[h & 0xffu]), float(s_lut[(h >> 8u) & 0xffu]));
}

// Extracts the (6 + 4*K)-bit MSB-first tail-biting window for 4 V=2 steps (8 weights) of `lane` (K in 3..=6).
template <uint K>
inline uint qtip_v2_extract_win(device const uint* w32, uint lane) {
    constexpr uint kTotalBits = 128u * K;
    constexpr uint kWords = 4u * K;
    constexpr uint kWinBits = 6u + 4u * K;
    uint bit_off = (lane == 0u) ? (kTotalBits - 6u) : (lane * (4u * K) - 6u);
    uint w0 = bit_off >> 5u;
    uint w1 = (w0 + 1u == kWords) ? 0u : (w0 + 1u);
    uint sh = bit_off & 31u;
    // Note: sh is always 2 (mod 4) for lane >= 1 and 26 for lane == 0, so sh in [2, 30] (never 0).
    uint raw_lsb = (w32[w0] >> sh) | (w32[w1] << (32u - sh));
    return reverse_bits(raw_lsb) >> (32u - kWinBits);
}

// Extracts the 34-bit MSB-first tail-biting window for 4 V=2 steps (8 weights) of `lane` at K=7.
inline ulong qtip_v2_extract_win_k7(device const uint* w32, uint lane) {
    uint bit_off = (lane == 0u) ? 890u : (lane * 28u - 6u);
    uint w0 = bit_off >> 5u;
    uint w1 = (w0 + 1u == 28u) ? 0u : (w0 + 1u);
    uint sh = bit_off & 31u;
    ulong raw64 = ((ulong(w32[w1]) << 32u) | ulong(w32[w0])) >> sh;
    uint rev_lo = reverse_bits(uint(raw64 & 0xfffffffful));
    uint rev_hi = reverse_bits(uint(raw64 >> 32u));
    return (ulong(rev_lo) << 2u) | ulong(rev_hi >> 30u);
}

template <uint K, typename WinT>
inline void qtip_v2_decode8_tg(
    WinT win,
    threadgroup const half* s_lut,
    float sc,
    thread float w[8]
) {
    constexpr uint kMask = (1u << (6u + K)) - 1u;
    float2 p0 = qtip_v2_decode_pair_tg(uint(win >> (3u * K)) & kMask, s_lut);
    float2 p1 = qtip_v2_decode_pair_tg(uint(win >> (2u * K)) & kMask, s_lut);
    float2 p2 = qtip_v2_decode_pair_tg(uint(win >> K) & kMask, s_lut);
    float2 p3 = qtip_v2_decode_pair_tg(uint(win) & kMask, s_lut);
    w[0] = p0.x * sc; w[1] = p0.y * sc;
    w[2] = p1.x * sc; w[3] = p1.y * sc;
    w[4] = p2.x * sc; w[5] = p2.y * sc;
    w[6] = p3.x * sc; w[7] = p3.y * sc;
}

} // namespace laminar_qtip_metal
",
    );
}

/// Emits an Apple Silicon Metal CSR multi-token (`T_TILE=8`) weight-reuse Gate+Up+SwiGLU kernel
/// for `QTIP V=2` (`k_bits in {3, 4, 5, 6, 7}`, `512 B` `threadgroup half` LUT).
///
/// Matches the exact ABI of `laminar_moe_absvq*_gate_up_swiglu_csr` on Metal.
pub(crate) fn emit_qtip_v2_moe_gate_up_swiglu_csr_metal(
    out: &mut String,
    sym: &str,
    k_bits: u32,
    sig: &str,
    inter_dim: usize,
    top_k: usize,
) -> [u32; 3] {
    assert!(
        matches!(k_bits, 3..=7),
        "QTIP V=2 only supports k_bits in 3..=7, got {k_bits}"
    );
    let ch_bytes = 16u32 * k_bits;
    let win_ty = if k_bits == 7 { "ulong" } else { "uint" };
    let extract_win = if k_bits == 7 {
        "laminar_qtip_metal::qtip_v2_extract_win_k7".to_owned()
    } else {
        format!("laminar_qtip_metal::qtip_v2_extract_win<{k_bits}u>")
    };
    let _ = writeln!(
        out,
        "\n// QTIP V=2 (K={k_bits}, {ch_bytes}B/256w) Metal CSR Multi-Token (T_TILE=8) Gate+Up+SwiGLU (512B TG LUT)\n\
         kernel void {sym}(\n\
             {sig}\n\
         ) {{\n\
             (void)cb_u8;\n\
             uint u = tgid.y;\n\
             if (u >= num_unique_out[0] || p.num_tokens == 0u || p.topk == 0u) return;\n\
             uint start = csr_offsets[u];\n\
             uint end = csr_offsets[u + 1u];\n\
             if (start >= end) return;\n\
             threadgroup half s_lut[256];\n\
             laminar_qtip_metal::qtip_load_lut_tg_f16(s_lut, tid, 128u);\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             uint out_n = tgid.x * 4u + sg;\n\
             if (out_n >= p.inter_dim) return;\n\
             uint expert_id = unique_expert_ids[u];\n\
             uint n_chunks = p.hidden_dim >> 8u;\n\
             uint row_bytes = n_chunks * {ch_bytes}u;\n\
             uint row_scales = p.hidden_dim >> p.group_shift;\n\
             ulong expert_row = ulong(expert_id) * ulong(p.inter_dim) + ulong(out_n);\n\
             device const uchar* gq_ptr = w_gate_q + expert_row * ulong(row_bytes);\n\
             device const half* gs_ptr = w_gate_s + expert_row * ulong(row_scales);\n\
             device const uchar* uq_ptr = w_up_q + expert_row * ulong(row_bytes);\n\
             device const half* us_ptr = w_up_s + expert_row * ulong(row_scales);\n\
             uint idx = start;\n\
             while (idx < end) {{\n\
                 uint bc = min(8u, end - idx);\n\
                 uint ts[8];\n\
                 for (uint t = 0u; t < bc; ++t) ts[t] = sorted_tok_slot[idx + t];\n\
                 float ag[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};\n\
                 float au[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};\n\
                 for (uint ch = 0u; ch < n_chunks; ++ch) {{\n\
                     uint c0 = ch << 8u;\n\
                     uint s_idx = (c0 + lane * 8u) >> p.group_shift;\n\
                     device const uint* g_ch = (device const uint*)(gq_ptr + ulong(ch) * {ch_bytes}ul);\n\
                     {win_ty} g_win = {extract_win}(g_ch, lane);\n\
                     float g_sc = float(gs_ptr[s_idx]);\n\
                     float wg[8];\n\
                     laminar_qtip_metal::qtip_v2_decode8_tg<{k_bits}u>(g_win, s_lut, g_sc, wg);\n\
                     device const uint* u_ch = (device const uint*)(uq_ptr + ulong(ch) * {ch_bytes}ul);\n\
                     {win_ty} u_win = {extract_win}(u_ch, lane);\n\
                     float u_sc = float(us_ptr[s_idx]);\n\
                     float wu[8];\n\
                     laminar_qtip_metal::qtip_v2_decode8_tg<{k_bits}u>(u_win, s_lut, u_sc, wu);\n\
                     for (uint t = 0u; t < bc; ++t) {{\n\
                         device const bfloat* xt = x + ulong(ts[t] / p.topk) * ulong(p.hidden_dim) + c0 + lane * 8u;\n\
                         bfloat4 a0 = *(device const bfloat4*)(xt);\n\
                         bfloat4 a1 = *(device const bfloat4*)(xt + 4u);\n\
                         float rx[8] = {{ float(a0.x), float(a0.y), float(a0.z), float(a0.w), float(a1.x), float(a1.y), float(a1.z), float(a1.w) }};\n\
                         if (p.pre_rotated == 0u) laminar_moe_metal::fwht256_simd(rx, lane);\n\
                         ag[t] += laminar_moe_metal::dot8_f32(wg, rx);\n\
                         au[t] += laminar_moe_metal::dot8_f32(wu, rx);\n\
                     }}\n\
                 }}\n\
                 for (uint t = 0u; t < bc; ++t) {{\n\
                     float gv = simd_sum(ag[t]);\n\
                     float uv = simd_sum(au[t]);\n\
                     if (lane == 0u) {{\n\
                         if (p.swiglu_limit > 0.0f) {{ gv = min(gv, p.swiglu_limit); uv = clamp(uv, -p.swiglu_limit, p.swiglu_limit); }}\n\
                         expert_hidden[ulong(ts[t]) * ulong(p.inter_dim) + ulong(out_n)] = bfloat(::silu_f32(gv) * uv);\n\
                     }}\n\
                 }}\n\
                 idx += bc;\n\
             }}\n\
         }}"
    );
    [
        u32::try_from(inter_dim.div_ceil(4)).unwrap_or(1).max(1),
        u32::try_from(top_k).unwrap_or(1).max(1),
        1,
    ]
}

/// Emits an Apple Silicon Metal 0-atomic deterministic CSR multi-token (`T_TILE=8`) W2+Combine
/// kernel for `QTIP V=2` (`k_bits in {3, 4, 5, 6, 7}`, `512 B` `threadgroup half` LUT).
///
/// Matches the exact ABI of `laminar_moe_absvq*_w2_combine_csr` on Metal.
pub(crate) fn emit_qtip_v2_moe_down_combine_csr_metal(
    out: &mut String,
    sym: &str,
    k_bits: u32,
    sig: &str,
    hidden_dim: usize,
) -> [u32; 3] {
    assert!(
        matches!(k_bits, 3..=7),
        "QTIP V=2 only supports k_bits in 3..=7, got {k_bits}"
    );
    let ch_bytes = 16u32 * k_bits;
    let win_ty = if k_bits == 7 { "ulong" } else { "uint" };
    let extract_win = if k_bits == 7 {
        "laminar_qtip_metal::qtip_v2_extract_win_k7".to_owned()
    } else {
        format!("laminar_qtip_metal::qtip_v2_extract_win<{k_bits}u>")
    };
    let _ = writeln!(
        out,
        "\n// QTIP V=2 (K={k_bits}, {ch_bytes}B/256w) Metal CSR Multi-Token (T_TILE=8) 0-Atomic W2+Combine (512B TG LUT)\n\
         kernel void {sym}(\n\
             {sig}\n\
         ) {{\n\
             (void)cb_u8;\n\
             uint t_base = tgid.y * 8u;\n\
             if (t_base >= p.num_tokens || p.topk == 0u) return;\n\
             threadgroup half s_lut[256];\n\
             threadgroup float s_tot[4][8];\n\
             laminar_qtip_metal::qtip_load_lut_tg_f16(s_lut, tid, 128u);\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             uint out_d = tgid.x * 4u + sg;\n\
             if (out_d >= p.latent_dim) return;\n\
             uint tc = min(8u, p.num_tokens - t_base);\n\
             uint t_end = t_base + tc;\n\
             if (lane < 8u) s_tot[sg][lane] = 0.0f;\n\
             simdgroup_barrier(mem_flags::mem_threadgroup);\n\
             uint n_uniq = num_unique_out[0];\n\
             uint n_chunks = p.hidden_dim >> 8u;\n\
             uint row_bytes = n_chunks * {ch_bytes}u;\n\
             uint row_scales = p.hidden_dim >> p.group_shift;\n\
             for (uint u = 0u; u < n_uniq; ++u) {{\n\
                 uint expert_id = unique_expert_ids[u];\n\
                 uint start = csr_offsets[u];\n\
                 uint end = csr_offsets[u + 1u];\n\
                 ulong expert_row = ulong(expert_id) * ulong(p.latent_dim) + ulong(out_d);\n\
                 device const uchar* q_ptr = w2_q + expert_row * ulong(row_bytes);\n\
                 device const half* s_ptr = w2_s + expert_row * ulong(row_scales);\n\
                 uint idx = start;\n\
                 while (idx < end) {{\n\
                     uint ts[8];\n\
                     uint lt[8];\n\
                     uint bc = 0u;\n\
                     while (idx < end && bc < 8u) {{\n\
                         uint tsv = sorted_tok_slot[idx++];\n\
                         uint tok = tsv / p.topk;\n\
                         if (tok >= t_base && tok < t_end) {{\n\
                             ts[bc] = tsv;\n\
                             lt[bc] = tok - t_base;\n\
                             bc += 1u;\n\
                         }}\n\
                     }}\n\
                     if (bc == 0u) break;\n\
                     float acc[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};\n\
                     for (uint ch = 0u; ch < n_chunks; ++ch) {{\n\
                         uint c0 = ch << 8u;\n\
                         device const uint* ch_q = (device const uint*)(q_ptr + ulong(ch) * {ch_bytes}ul);\n\
                         {win_ty} win = {extract_win}(ch_q, lane);\n\
                         uint s_idx = (c0 + lane * 8u) >> p.group_shift;\n\
                         float sc = float(s_ptr[s_idx]);\n\
                         float wv[8];\n\
                         laminar_qtip_metal::qtip_v2_decode8_tg<{k_bits}u>(win, s_lut, sc, wv);\n\
                         for (uint t = 0u; t < bc; ++t) {{\n\
                             device const bfloat* ht = expert_hidden + ulong(ts[t]) * ulong(p.hidden_dim) + c0 + lane * 8u;\n\
                             bfloat4 a0 = *(device const bfloat4*)(ht);\n\
                             bfloat4 a1 = *(device const bfloat4*)(ht + 4u);\n\
                             float x[8] = {{ float(a0.x), float(a0.y), float(a0.z), float(a0.w), float(a1.x), float(a1.y), float(a1.z), float(a1.w) }};\n\
                             if (p.pre_rotated == 0u) laminar_moe_metal::fwht256_simd(x, lane);\n\
                             acc[t] += laminar_moe_metal::dot8_f32(wv, x);\n\
                         }}\n\
                     }}\n\
                     for (uint t = 0u; t < bc; ++t) {{\n\
                         float v = simd_sum(acc[t]);\n\
                         if (lane == 0u) s_tot[sg][lt[t]] = fma(v, topk_weights[ts[t]], s_tot[sg][lt[t]]);\n\
                     }}\n\
                 }}\n\
             }}\n\
             simdgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (lane < tc) {{\n\
                 latent_out[ulong(t_base + lane) * ulong(p.latent_dim) + ulong(out_d)] = bfloat(s_tot[sg][lane]);\n\
             }}\n\
         }}"
    );
    [
        u32::try_from(hidden_dim.div_ceil(4)).unwrap_or(1).max(1),
        1,
        1,
    ]
}
