//! Canonical `T16` Lookup-Free INT8 Trellis (`0 B` LUT, `S=10`, `MUL=0x9597`, `K in {3, 4, 5, 6, 7}`)
//! independent `f64` reference oracles and CPU reference encoder for parity verification.

use crate::dsl::lower_t16_cuda::{T16_INV_RMS_F64, T16_MUL, T16_STATE_BITS};

use super::{bf16_to_f64, f16_to_f64, f64_to_bf16, f64_to_f16, fwht256_in_place_f64};

/// Exact hardware-native signed `int8` decode for a 10-bit `T16` trellis state (`0..1024`).
/// Matches CUDA `__vavgu4 ^ 0x80808080u`, x86 `vpavgb`, ARM `vrhaddq_u8`, and Metal `char(u8 ^ 0x80u)`.
#[inline]
#[must_use]
pub const fn t16_decode_i8(state: u32) -> i8 {
    let p = (state & ((1u32 << T16_STATE_BITS) - 1)).wrapping_mul(T16_MUL) & 0xFFFF;
    let u8v = ((p & 0xFF) + (p >> 8) + 1) >> 1;
    (u8v as u8 ^ 0x80).cast_signed()
}

/// Exact unit-RMS `f64` weight for a 10-bit `T16` trellis state.
#[inline]
#[must_use]
pub fn t16_decode_unit_f64(state: u32) -> f64 {
    f64::from(t16_decode_i8(state)) * T16_INV_RMS_F64
}

#[inline]
fn apply_clamped_swiglu_f64(gate: f64, up: f64, limit: f64) -> f64 {
    let (g, u) = if limit > 0.0 {
        (gate.min(limit), up.clamp(-limit, limit))
    } else {
        (gate, up)
    };
    (g / (1.0 + (-g).exp())) * u
}

/// Independent bit-by-bit circular `T16` dot product in `f64` over a full rotated row.
fn t16_dot_rot_f64(
    x_rot: &[f64],
    q_row: &[u8],
    s_row: &[u16],
    hidden_dim: usize,
    k_bits: u32,
    group_shift: usize,
) -> f64 {
    let k = k_bits as usize;
    let k_lo = k / 2;
    let k_hi = k - k_lo;
    let s_bits = T16_STATE_BITS as usize;
    let ch_bytes = 16 * k;
    let total_bits = 128 * k;
    let n_chunks = hidden_dim / 256;
    let mut acc = 0.0_f64;
    for ch in 0..n_chunks {
        let bytes = &q_row[ch * ch_bytes..(ch + 1) * ch_bytes];
        let c0 = ch * 256;
        let mut pos = 0usize;
        for t in 0..256 {
            let k_t = if (t & 1) == 0 { k_lo } else { k_hi };
            let mut st = 0u32;
            for b in 0..s_bits {
                let p = (pos + b) % total_bits;
                let bit = u32::from((bytes[p >> 3] >> (p & 7)) & 1);
                st |= bit << b;
            }
            let w = t16_decode_unit_f64(st);
            let col = c0 + t;
            let sc = f16_to_f64(s_row[col >> group_shift]);
            acc += (w * sc) * x_rot[col];
            pos += k_t;
        }
    }
    acc
}

/// Pure-Rust CPU reference encoder for a single 256-weight `T16` (`S=10`, `MUL=0x9597`) chunk.
/// Uses exact radix-factored 1,024-state right-to-left Viterbi + 32-step Seam-Stitch circular
/// tail-biting closure + closed-form optimal `f16` scale. Returns `(packed_codes, scale_f16_bits, q_f32)`.
#[expect(
    clippy::too_many_lines,
    reason = "Self-contained 256-weight S=10 radix-factored Viterbi + 32-step Seam-Stitch CPU reference encoder."
)]
#[must_use]
pub fn t16_encode_chunk_cpu(
    chunk: &[f32; 256],
    l_diag_sq: Option<&[f32; 256]>,
    k_bits: u32,
) -> (Vec<u8>, u16, [f32; 256]) {
    assert!(
        matches!(k_bits, 2..=8),
        "T16 only supports k_bits in 2..=8, got {k_bits}"
    );
    let k = k_bits as usize;
    let k_lo = k / 2;
    let k_hi = k - k_lo;
    let s_bits = T16_STATE_BITS as usize;
    let n_s = 1usize << s_bits;
    let max_n_lo = 1usize << (s_bits - k_lo);
    let unit: [f32; 1024] = std::array::from_fn(|s| t16_decode_unit_f64(s as u32) as f32);

    let rms = (chunk.iter().map(|&v| v * v).sum::<f32>() / 256.0)
        .sqrt()
        .max(1e-8);
    let init_mult = match k_bits {
        2 => 0.90_f32,
        3..=5 => 1.10_f32,
        6..=7 => 1.14_f32,
        _ => 1.20_f32,
    };
    let s_cand = (f16_to_f64(f64_to_f16(f64::from(rms * init_mult))) as f32).max(1e-7);

    let mut dp = vec![0.0_f32; n_s];
    let mut dp_next = vec![0.0_f32; n_s];
    let mut bp = vec![0u8; 256 * max_n_lo];

    for t in (0..256).rev() {
        let k_t = if (t & 1) == 0 { k_lo } else { k_hi };
        let n_pred = 1usize << k_t;
        let s_rem = s_bits - k_t;
        let n_lo = 1usize << s_rem;
        let wt = chunk[t];
        let ldt = l_diag_sq.map_or(1.0_f32, |ld| ld[t]);
        let base_bp = t * max_n_lo;
        for lo in 0..n_lo {
            let mut best_c = f32::INFINITY;
            let mut best_hi = 0u8;
            for hi in 0..n_pred {
                let c = dp[(hi << s_rem) | lo];
                if c < best_c {
                    best_c = c;
                    best_hi = hi as u8;
                }
            }
            bp[base_bp + lo] = best_hi;
            let st_base = lo << k_t;
            for u in 0..n_pred {
                let st = st_base | u;
                let d = unit[st].mul_add(s_cand, -wt);
                dp_next[st] = (d * d).mul_add(ldt, best_c);
            }
        }
        std::mem::swap(&mut dp, &mut dp_next);
    }

    let mut start_s = 0usize;
    let mut min_c = f32::INFINITY;
    for (i, &c) in dp.iter().enumerate() {
        if c < min_c {
            min_c = c;
            start_s = i;
        }
    }
    let mut states = [0usize; 256];
    let mut cur = start_s;
    for t in 0..256 {
        states[t] = cur;
        let k_t = if (t & 1) == 0 { k_lo } else { k_hi };
        let s_rem = s_bits - k_t;
        let lo = cur >> k_t;
        cur = (usize::from(bp[t * max_n_lo + lo]) << s_rem) | lo;
    }

    if cur != start_s {
        let s16 = states[16];
        let s240 = states[240];
        dp.fill(f32::INFINITY);
        dp[s16] = 0.0;
        let mut bp_seam = vec![0u8; 32 * max_n_lo];
        for step in 0..32 {
            let t = (15 + 256 - step) & 255;
            let k_t = if (t & 1) == 0 { k_lo } else { k_hi };
            let n_pred = 1usize << k_t;
            let s_rem = s_bits - k_t;
            let n_lo = 1usize << s_rem;
            let wt = chunk[t];
            let ldt = l_diag_sq.map_or(1.0_f32, |ld| ld[t]);
            let base_bp = step * max_n_lo;
            for lo in 0..n_lo {
                let mut best_c = f32::INFINITY;
                let mut best_hi = 0u8;
                for hi in 0..n_pred {
                    let c = dp[(hi << s_rem) | lo];
                    if c < best_c {
                        best_c = c;
                        best_hi = hi as u8;
                    }
                }
                bp_seam[base_bp + lo] = best_hi;
                let st_base = lo << k_t;
                for u in 0..n_pred {
                    let st = st_base | u;
                    let d = unit[st].mul_add(s_cand, -wt);
                    dp_next[st] = (d * d).mul_add(ldt, best_c);
                }
            }
            std::mem::swap(&mut dp, &mut dp_next);
        }
        let mut st = s240;
        for step in (0..32).rev() {
            let t = (15 + 256 - step) & 255;
            states[t] = st;
            let k_t = if (t & 1) == 0 { k_lo } else { k_hi };
            let s_rem = s_bits - k_t;
            let lo = st >> k_t;
            st = (usize::from(bp_seam[step * max_n_lo + lo]) << s_rem) | lo;
        }
        debug_assert_eq!(st, s16, "T16 32-step Seam-Stitch must close exact cycle");
    }

    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for i in 0..256 {
        let ldt = f64::from(l_diag_sq.map_or(1.0_f32, |ld| ld[i]));
        let qv = f64::from(unit[states[i]]);
        num += ldt * f64::from(chunk[i]) * qv;
        den += ldt * qv * qv;
    }
    let scale_bits = f64_to_f16(if den > 1e-12 {
        num / den
    } else {
        f64::from(rms)
    });
    let sc = f16_to_f64(scale_bits) as f32;
    let q_out: [f32; 256] = std::array::from_fn(|i| unit[states[i]] * sc);

    let mut bytes = vec![0u8; 16 * k];
    let mut bit_pos = 0usize;
    for (t, &st) in states.iter().enumerate() {
        let k_t = if (t & 1) == 0 { k_lo } else { k_hi };
        let u = st & ((1usize << k_t) - 1);
        for b in 0..k_t {
            if ((u >> b) & 1) != 0 {
                bytes[bit_pos >> 3] |= 1u8 << (bit_pos & 7);
            }
            bit_pos += 1;
        }
    }
    (bytes, scale_bits, q_out)
}

/// FP64 reference oracle for `laminar_moe_t16_k{3,4,5,6,7}_gate_up_swiglu_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_t16_k*_gate_up_swiglu_csr."
)]
#[must_use]
pub fn ref_moe_t16_gate_up_swiglu_csr(
    x: &[u16],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w_gate_q: &[u8],
    w_gate_s: &[u16],
    w_up_q: &[u8],
    w_up_s: &[u16],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    k_bits: u32,
    group_shift: u32,
    swiglu_limit: f32,
    pre_rotated: bool,
) -> Vec<u16> {
    let n_chunks = hidden_dim / 256;
    let row_bytes = n_chunks * 16 * (k_bits as usize);
    let row_scales = hidden_dim >> group_shift;
    let mut x_rot = vec![0.0_f64; num_tokens * hidden_dim];
    for t in 0..num_tokens {
        for ch in 0..n_chunks {
            let mut buf = [0.0_f64; 256];
            for j in 0..256 {
                buf[j] = bf16_to_f64(x[t * hidden_dim + ch * 256 + j]);
            }
            if !pre_rotated {
                fwht256_in_place_f64(&mut buf);
            }
            x_rot[t * hidden_dim + ch * 256..t * hidden_dim + (ch + 1) * 256].copy_from_slice(&buf);
        }
    }
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for u in 0..num_unique {
        let e = unique_expert_ids[u] as usize;
        let start = csr_offsets[u] as usize;
        let end = csr_offsets[u + 1] as usize;
        for &ts_u32 in &sorted_tok_slot[start..end] {
            let ts = ts_u32 as usize;
            let tok_idx = ts / topk;
            let rx = &x_rot[tok_idx * hidden_dim..(tok_idx + 1) * hidden_dim];
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let ag = t16_dot_rot_f64(
                    rx,
                    &w_gate_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w_gate_s[erow * row_scales..(erow + 1) * row_scales],
                    hidden_dim,
                    k_bits,
                    group_shift as usize,
                );
                let au = t16_dot_rot_f64(
                    rx,
                    &w_up_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w_up_s[erow * row_scales..(erow + 1) * row_scales],
                    hidden_dim,
                    k_bits,
                    group_shift as usize,
                );
                out[ts * inter_dim + n] =
                    f64_to_bf16(apply_clamped_swiglu_f64(ag, au, f64::from(swiglu_limit)));
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_moe_t16_k{3,4,5,6,7}_w2_combine_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_t16_k*_w2_combine_csr."
)]
#[must_use]
pub fn ref_moe_t16_w2_combine_csr(
    expert_hidden: &[u16],
    topk_weights: &[f32],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w2_q: &[u8],
    w2_s: &[u16],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    k_bits: u32,
    group_shift: u32,
    pre_rotated: bool,
) -> Vec<u16> {
    let n_chunks = hidden_dim / 256;
    let row_bytes = n_chunks * 16 * (k_bits as usize);
    let row_scales = hidden_dim >> group_shift;
    let mut acc_out = vec![0.0_f64; num_tokens * latent_dim];
    for u in 0..num_unique {
        let e = unique_expert_ids[u] as usize;
        let start = csr_offsets[u] as usize;
        let end = csr_offsets[u + 1] as usize;
        for &ts_u32 in &sorted_tok_slot[start..end] {
            let ts = ts_u32 as usize;
            let tok_idx = ts / topk;
            let wt = f64::from(topk_weights[ts]);
            let mut h_rot = vec![0.0_f64; hidden_dim];
            for ch in 0..n_chunks {
                let mut buf = [0.0_f64; 256];
                for j in 0..256 {
                    buf[j] = bf16_to_f64(expert_hidden[ts * hidden_dim + ch * 256 + j]);
                }
                if !pre_rotated {
                    fwht256_in_place_f64(&mut buf);
                }
                h_rot[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
            }
            for d in 0..latent_dim {
                let erow = e * latent_dim + d;
                let acc = t16_dot_rot_f64(
                    &h_rot,
                    &w2_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w2_s[erow * row_scales..(erow + 1) * row_scales],
                    hidden_dim,
                    k_bits,
                    group_shift as usize,
                );
                acc_out[tok_idx * latent_dim + d] += wt * acc;
            }
        }
    }
    acc_out.into_iter().map(f64_to_bf16).collect()
}

/// CPU reference implementation of `laminar_ldlq_batched_chol256_f32`:
/// right-looking in-place lower-triangular Cholesky on `[n_blocks, 256, 256]` row-major `f32`
/// blocks with diagonal pivot clamp `>= max(diag_floor, 1e-30)` and strict upper-triangle zeroing.
pub fn ref_ldlq_batched_chol256_f32(blocks: &mut [f32], n_blocks: usize, diag_floor: f32) {
    assert!(
        blocks.len() >= n_blocks * 65536,
        "blocks buffer too small for {n_blocks} 256x256 blocks"
    );
    let floor_v = diag_floor.max(1e-30_f32);
    let mut col_k = [0.0_f32; 256];
    for b in 0..n_blocks {
        let m = &mut blocks[b * 65536..(b + 1) * 65536];
        for k in 0..256 {
            let d = m[k * 256 + k].max(floor_v).sqrt();
            m[k * 256 + k] = d;
            let inv_d = 1.0_f32 / d;
            for r in 0..k {
                m[r * 256 + k] = 0.0_f32;
            }
            for r in (k + 1)..256 {
                let v = m[r * 256 + k] * inv_d;
                m[r * 256 + k] = v;
                col_k[r] = v;
            }
            for r in (k + 1)..256 {
                let li = col_k[r];
                let row = &mut m[r * 256..(r + 1) * 256];
                for j in (k + 1)..=r {
                    row[j] = (-li).mul_add(col_k[j], row[j]);
                }
            }
        }
    }
}

/// Independent FP64 reference oracle for `laminar_ldlq_t16_gain_stats`:
/// computes per-expert `[sum_w2, sum_qw]` (`stats_out[e*2 + 0]`, `stats_out[e*2 + 1]`) across
/// `[n_experts, out_dim, in_dim]` rotated `f32` weights and packed `T16` (`K in 2..=8`) chunks.
#[must_use]
pub fn ref_ldlq_t16_gain_stats(
    w_rot: &[f32],
    codes: &[u8],
    scales: &[u16],
    n_experts: usize,
    out_dim: usize,
    in_dim: usize,
    k_bits: u32,
) -> Vec<f64> {
    assert!(
        matches!(k_bits, 2..=8),
        "T16 gain stats only supports k_bits in 2..=8, got {k_bits}"
    );
    let k = k_bits as usize;
    let k_lo = k / 2;
    let k_hi = k - k_lo;
    let s_bits = T16_STATE_BITS as usize;
    let ch_bytes = 16 * k;
    let total_bits = 128 * k;
    let n_chunks = in_dim / 256;
    let mut stats = vec![0.0_f64; n_experts * 2];
    for e in 0..n_experts {
        let mut sum_w2 = 0.0_f64;
        let mut sum_qw = 0.0_f64;
        for row in 0..out_dim {
            let g_row = e * out_dim + row;
            let row_vals = &w_rot[g_row * in_dim..(g_row + 1) * in_dim];
            let c_row = &codes[g_row * n_chunks * ch_bytes..(g_row + 1) * n_chunks * ch_bytes];
            let s_row = &scales[g_row * n_chunks..(g_row + 1) * n_chunks];
            for ch in 0..n_chunks {
                let bytes = &c_row[ch * ch_bytes..(ch + 1) * ch_bytes];
                let sc = f16_to_f64(s_row[ch]);
                let mut pos = 0usize;
                for t in 0..256 {
                    let k_t = if (t & 1) == 0 { k_lo } else { k_hi };
                    let mut st = 0u32;
                    for b in 0..s_bits {
                        let p = (pos + b) % total_bits;
                        st |= u32::from((bytes[p >> 3] >> (p & 7)) & 1) << b;
                    }
                    let q = t16_decode_unit_f64(st) * sc;
                    let w = f64::from(row_vals[ch * 256 + t]);
                    sum_w2 += w * w;
                    sum_qw += w * q;
                    pos += k_t;
                }
            }
        }
        stats[e * 2] = sum_w2;
        stats[e * 2 + 1] = sum_qw;
    }
    stats
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t16_inv_rms_constant_matches_exact_s10_distribution() {
        let mut ss = 0.0_f64;
        for s in 0..(1u32 << T16_STATE_BITS) {
            let v = f64::from(t16_decode_i8(s));
            ss += v * v;
        }
        let exact_inv_rms = (f64::from(1u32 << T16_STATE_BITS) / ss).sqrt();
        assert!(
            (exact_inv_rms - T16_INV_RMS_F64).abs() < 1e-15,
            "T16_INV_RMS_F64 mismatch: {exact_inv_rms} vs {T16_INV_RMS_F64}"
        );
    }

    #[test]
    fn t16_circular_bitstream_pack_and_extract_parity_k2_to_k8() {
        for k in 2u32..=8u32 {
            let ku = k as usize;
            let k_lo = ku / 2;
            let k_hi = ku - k_lo;
            let total_bits = 128 * ku;
            let ch_bytes = 16 * ku;
            let n_words = 4 * ku;

            let tokens: [u8; 256] = std::array::from_fn(|t| {
                let k_t = if (t & 1) == 0 { k_lo } else { k_hi };
                let mask = (1u32 << k_t) - 1;
                (((t as u32).wrapping_mul(73).wrapping_add(19 + k * 11)) & mask) as u8
            });

            // Reference bit-by-bit LSB-first packer.
            let mut ref_bytes = vec![0u8; ch_bytes];
            let mut bit_pos = 0usize;
            for (t, &tok) in tokens.iter().enumerate() {
                let k_t = if (t & 1) == 0 { k_lo } else { k_hi };
                for b in 0..k_t {
                    if ((tok >> b) & 1) != 0 {
                        ref_bytes[bit_pos >> 3] |= 1u8 << (bit_pos & 7);
                    }
                    bit_pos += 1;
                }
            }
            assert_eq!(bit_pos, total_bits);

            // Exact GPU 16-thread packer from `lower_t16_cuda.rs`.
            let mut gpu_bytes = vec![0u8; ch_bytes];
            for tid in 0..16usize {
                let mut acc = 0u64;
                let mut bp_off = 0usize;
                for i in 0..16usize {
                    let k_t = if (i & 1) == 0 { k_lo } else { k_hi };
                    let u = u64::from(tokens[tid * 16 + i]);
                    acc |= u << bp_off;
                    bp_off += k_t;
                }
                for b in 0..ku {
                    gpu_bytes[tid * ku + b] = ((acc >> (b * 8)) & 0xff) as u8;
                }
            }
            assert_eq!(gpu_bytes, ref_bytes, "GPU packer mismatch at K={k}");

            // Exact GPU O(1)-parallel lane window extraction (both static & dynamic paths) vs bit-by-bit reference.
            let w32: Vec<u32> = (0..n_words)
                .map(|i| u32::from_le_bytes(ref_bytes[i * 4..i * 4 + 4].try_into().unwrap()))
                .collect();
            for lane in 0..32usize {
                let bit_off = lane * 4 * ku;
                let w0 = bit_off >> 5;
                let w1 = if w0 + 1 == n_words { 0 } else { w0 + 1 };
                let sh = (bit_off & 31) as u32;
                let (win0, win1) = if k <= 6 {
                    let w = if sh == 0 {
                        w32[w0]
                    } else {
                        (w32[w0] >> sh) | (w32[w1] << (32 - sh))
                    };
                    (w, w >> (2 * k))
                } else if k == 7 {
                    let raw64 = ((u64::from(w32[w1]) << 32) | u64::from(w32[w0])) >> sh;
                    (raw64 as u32, (raw64 >> 14) as u32)
                } else {
                    let word0 = w32[lane];
                    let word1 = w32[(lane + 1) & 31];
                    (word0, (word0 >> 16) | (word1 << 16))
                };
                // Also verify dynamic `t16_s10_extract_pair_dyn` formula matches static formula bit-for-bit!
                let dyn64 = ((u64::from(w32[w1]) << 32) | u64::from(w32[w0])) >> sh;
                let (dwin0, dwin1) = (dyn64 as u32, (dyn64 >> (2 * k)) as u32);
                let shifts = [0u32, k_lo as u32, k, k + k_lo as u32];
                for local in 0..8usize {
                    let t = lane * 8 + local;
                    let win = if local < 4 { win0 } else { win1 };
                    let dwin = if local < 4 { dwin0 } else { dwin1 };
                    let gpu_st = (win >> shifts[local & 3]) & 0x3ff;
                    let dyn_st = (dwin >> shifts[local & 3]) & 0x3ff;

                    let pos = (t / 2) * ku + (t & 1) * k_lo;
                    let mut ref_st = 0u32;
                    for b in 0..10usize {
                        let p = (pos + b) % total_bits;
                        ref_st |= u32::from((ref_bytes[p >> 3] >> (p & 7)) & 1) << b;
                    }
                    assert_eq!(
                        gpu_st, ref_st,
                        "static window extract mismatch at K={k} lane={lane} local={local}"
                    );
                    assert_eq!(
                        dyn_st, ref_st,
                        "dynamic window extract mismatch at K={k} lane={lane} local={local}"
                    );
                }
            }
        }
    }

    #[test]
    fn t16_cpu_encoder_roundtrip_and_sqnr_k2_to_k8() {
        let mut rng = 0xD541_7160_1234_5678u64;
        let chunk: [f32; 256] = std::array::from_fn(|_| {
            // Simple Box-Muller-like sum of uniforms (~ N(0, 0.04^2))
            let mut s = 0.0_f64;
            for _ in 0..6 {
                rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                s += ((rng >> 33) as f64) / f64::from(1u32 << 31) - 0.5;
            }
            (s * 0.06) as f32
        });
        for k in 2u32..=8u32 {
            let (codes, scale_bits, q_enc) = t16_encode_chunk_cpu(&chunk, None, k);
            assert_eq!(codes.len(), 16 * (k as usize));
            // Verify circular decode matches `q_enc` bit-for-bit!
            let ku = k as usize;
            let k_lo = ku / 2;
            let k_hi = ku - k_lo;
            let total_bits = 128 * ku;
            let sc = f16_to_f64(scale_bits) as f32;
            let mut pos = 0usize;
            for (t, &qe) in q_enc.iter().enumerate() {
                let k_t = if (t & 1) == 0 { k_lo } else { k_hi };
                let mut st = 0u32;
                for b in 0..10usize {
                    let p = (pos + b) % total_bits;
                    st |= u32::from((codes[p >> 3] >> (p & 7)) & 1) << b;
                }
                let qd = (t16_decode_unit_f64(st) as f32) * sc;
                assert!(
                    (qd - qe).abs() < 1e-6,
                    "roundtrip mismatch at K={k} t={t}: {qd} vs {qe}"
                );
                pos += k_t;
            }
            // Verify gain_stats matches direct f64 sum over chunk & q_enc
            let stats = ref_ldlq_t16_gain_stats(&chunk, &codes, &[scale_bits], 1, 1, 256, k);
            let direct_w2: f64 = chunk.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let direct_qw: f64 = chunk
                .iter()
                .zip(q_enc.iter())
                .map(|(&w, &q)| f64::from(w) * f64::from(q))
                .sum();
            assert!((stats[0] - direct_w2).abs() < 1e-12);
            assert!((stats[1] - direct_qw).abs() < 1e-7);

            // Verify SQNR monotonicity & sane floor on synthetic Gaussian chunk
            let sig: f64 = chunk.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let err: f64 = chunk
                .iter()
                .zip(q_enc.iter())
                .map(|(&w, &q)| {
                    let d = f64::from(w - q);
                    d * d
                })
                .sum();
            let sqnr = 10.0 * (sig / err.max(1e-30)).log10();
            let min_expected = 4.5 + 2.5 * f64::from(k - 2);
            assert!(
                sqnr > min_expected,
                "T16 K={k} SQNR too low: {sqnr:.2} dB (expected > {min_expected:.2} dB)"
            );
        }
    }

    #[test]
    fn batched_chol256_f32_matches_fp64_spd_and_enforces_diag_floor() {
        let n_blocks = 2usize;
        let mut h_orig = vec![0.0_f32; n_blocks * 65536];
        let mut rng = 0xC01E_5120_ABCD_1234u64;
        // Block 0: random well-conditioned SPD matrix A^T A + 4 I
        let mut a = vec![0.0_f64; 256 * 256];
        for v in &mut a {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            *v = (((rng >> 33) as f64) / f64::from(1u32 << 31) - 0.5) * 0.2;
        }
        for i in 0..256 {
            for j in 0..256 {
                let mut s = if i == j { 4.0_f64 } else { 0.0_f64 };
                for k in 0..32 {
                    s += a[k * 256 + i] * a[k * 256 + j];
                }
                h_orig[i * 256 + j] = s as f32;
            }
        }
        // Block 1: degenerate matrix with negative diagonal to verify diag_floor prevents NaN
        for i in 0..256 {
            h_orig[65536 + i * 256 + i] = -0.5_f32;
        }
        let mut l_mat = h_orig.clone();
        ref_ldlq_batched_chol256_f32(&mut l_mat, n_blocks, 1e-6_f32);

        // Verify Block 0: strict upper triangle is 0.0 and L * L^T == H_0 to < 1e-4
        let mut max_err = 0.0_f64;
        for i in 0..256 {
            for j in (i + 1)..256 {
                assert_eq!(l_mat[i * 256 + j], 0.0_f32, "upper triangle not zeroed");
            }
            for j in 0..=i {
                let mut prod = 0.0_f64;
                for k in 0..=j {
                    prod += f64::from(l_mat[i * 256 + k]) * f64::from(l_mat[j * 256 + k]);
                }
                max_err = max_err.max((prod - f64::from(h_orig[i * 256 + j])).abs());
            }
        }
        assert!(max_err < 1e-4, "Cholesky L*L^T max_err={max_err}");

        // Verify Block 1: finite, no NaNs, diagonal == sqrt(1e-6)
        for i in 0..256 {
            let d = l_mat[65536 + i * 256 + i];
            assert!(d.is_finite() && (d - 1e-3_f32).abs() < 1e-6);
        }
    }
}
