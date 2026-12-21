//! Apple Silicon Metal (MSL 3.1/4.0) lowering for canonical **`T16` Lookup-Free INT8 Trellis**
//! (`0 B` LUT, `S=10` 1,024-state tail-biting bitshift trellis, `MUL=0x9597`, `K in {3, 4, 5, 6, 7}`)
//! O(1)-parallel decode and MoE CSR kernels.
//!
//! Zero LUT memory (`0 B` `constant`/`threadgroup` tables) and zero `reverse_bits` (natural
//! LSB-first circular windows). Exact ABI parity to `laminar_moe_qtip_v2_k*` on Metal.

use std::fmt::Write as _;

/// Emits self-contained `laminar_t16_metal` helpers for `0 B` LUT `T16` (`S=10`, `MUL=0x9597`,
/// `K in {3, 4, 5, 6, 7}`) O(1)-parallel decode on Apple Silicon.
pub(crate) fn emit_t16_decode_helpers_metal(out: &mut String) {
    out.push_str(
        r"
// --- Laminar T16 (0B LUT, S=10, MUL=0x9597) O(1)-Parallel Metal Decode Helpers ---
namespace laminar_t16_metal {
constant uint kT16Mul = 0x9597u;
constant float kT16InvRms = 0.0192275058f;

inline float t16_decode_unit_f32(uint st) {
    uint p = (st * kT16Mul) & 0xffffu;
    uint u8 = ((p & 0xffu) + (p >> 8u) + 1u) >> 1u;
    int i8 = int(char(u8 ^ 0x80u));
    return float(i8) * kT16InvRms;
}

template <uint K_TOTAL>
inline void t16_s10_extract_pair(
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
    if (K_TOTAL <= 6u) {
        uint w = (sh == 0u) ? w32[w0] : ((w32[w0] >> sh) | (w32[w1] << (32u - sh)));
        win0 = w;
        win1 = w >> (2u * K_TOTAL);
    } else if (K_TOTAL == 7u) {
        ulong raw64 = ((ulong(w32[w1]) << 32u) | ulong(w32[w0])) >> sh;
        win0 = uint(raw64);
        win1 = uint(raw64 >> 14u);
    } else {
        uint word0 = w32[lane];
        uint word1 = w32[(lane + 1u) & 31u];
        win0 = word0;
        win1 = (word0 >> 16u) | (word1 << 16u);
    }
}

template <uint K_TOTAL>
inline void t16_s10_decode8_f32(uint win0, uint win1, float sc, thread float w[8]) {
    constexpr uint kLo = K_TOTAL / 2u;
    constexpr uint kMask = 0x3ffu;
    w[0] = t16_decode_unit_f32(win0 & kMask) * sc;
    w[1] = t16_decode_unit_f32((win0 >> kLo) & kMask) * sc;
    w[2] = t16_decode_unit_f32((win0 >> K_TOTAL) & kMask) * sc;
    w[3] = t16_decode_unit_f32((win0 >> (K_TOTAL + kLo)) & kMask) * sc;
    w[4] = t16_decode_unit_f32(win1 & kMask) * sc;
    w[5] = t16_decode_unit_f32((win1 >> kLo) & kMask) * sc;
    w[6] = t16_decode_unit_f32((win1 >> K_TOTAL) & kMask) * sc;
    w[7] = t16_decode_unit_f32((win1 >> (K_TOTAL + kLo)) & kMask) * sc;
}

} // namespace laminar_t16_metal
",
    );
}

/// Emits an Apple Silicon Metal CSR multi-token (`T_TILE=8`) weight-reuse Gate+Up+SwiGLU kernel
/// for `T16` (`0 B` LUT, `S=10`, `MUL=0x9597`, `k_bits in {3, 4, 5, 6, 7}`).
///
/// Exact ABI match to `laminar_moe_qtip_v2_k*_gate_up_swiglu_csr` on Metal.
pub(crate) fn emit_t16_moe_gate_up_swiglu_csr_metal(
    out: &mut String,
    sym: &str,
    k_bits: u32,
    sig: &str,
    inter_dim: usize,
    top_k: usize,
) -> [u32; 3] {
    assert!(
        matches!(k_bits, 2..=8),
        "T16 only supports k_bits in 2..=8, got {k_bits}"
    );
    let ch_bytes = 16u32 * k_bits;
    let _ = writeln!(
        out,
        "\n// T16 (K={k_bits}, S=10, 0B LUT, {ch_bytes}B/256w) Metal CSR Multi-Token (T_TILE=8) Gate+Up+SwiGLU\n\
         kernel void {sym}(\n\
             {sig}\n\
         ) {{\n\
             (void)cb_u8;\n\
             uint u = tgid.y;\n\
             if (u >= num_unique_out[0] || p.num_tokens == 0u || p.topk == 0u) return;\n\
             uint start = csr_offsets[u];\n\
             uint end = csr_offsets[u + 1u];\n\
             if (start >= end) return;\n\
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
                     uint gw0, gw1;\n\
                     laminar_t16_metal::t16_s10_extract_pair<{k_bits}u>(g_ch, lane, gw0, gw1);\n\
                     float wg[8];\n\
                     laminar_t16_metal::t16_s10_decode8_f32<{k_bits}u>(gw0, gw1, float(gs_ptr[s_idx]), wg);\n\
                     device const uint* u_ch = (device const uint*)(uq_ptr + ulong(ch) * {ch_bytes}ul);\n\
                     uint uw0, uw1;\n\
                     laminar_t16_metal::t16_s10_extract_pair<{k_bits}u>(u_ch, lane, uw0, uw1);\n\
                     float wu[8];\n\
                     laminar_t16_metal::t16_s10_decode8_f32<{k_bits}u>(uw0, uw1, float(us_ptr[s_idx]), wu);\n\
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
/// kernel for `T16` (`0 B` LUT, `S=10`, `MUL=0x9597`, `k_bits in {3, 4, 5, 6, 7}`).
///
/// Exact ABI match to `laminar_moe_qtip_v2_k*_w2_combine_csr` on Metal.
pub(crate) fn emit_t16_moe_down_combine_csr_metal(
    out: &mut String,
    sym: &str,
    k_bits: u32,
    sig: &str,
    hidden_dim: usize,
) -> [u32; 3] {
    assert!(
        matches!(k_bits, 2..=8),
        "T16 only supports k_bits in 2..=8, got {k_bits}"
    );
    let ch_bytes = 16u32 * k_bits;
    let _ = writeln!(
        out,
        "\n// T16 (K={k_bits}, S=10, 0B LUT, {ch_bytes}B/256w) Metal CSR Multi-Token (T_TILE=8) 0-Atomic W2+Combine\n\
         kernel void {sym}(\n\
             {sig}\n\
         ) {{\n\
             (void)cb_u8;\n\
             uint t_base = tgid.y * 8u;\n\
             if (t_base >= p.num_tokens || p.topk == 0u) return;\n\
             threadgroup float s_tot[4][8];\n\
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
                         uint w0, w1;\n\
                         laminar_t16_metal::t16_s10_extract_pair<{k_bits}u>(ch_q, lane, w0, w1);\n\
                         uint s_idx = (c0 + lane * 8u) >> p.group_shift;\n\
                         float wv[8];\n\
                         laminar_t16_metal::t16_s10_decode8_f32<{k_bits}u>(w0, w1, float(s_ptr[s_idx]), wv);\n\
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
