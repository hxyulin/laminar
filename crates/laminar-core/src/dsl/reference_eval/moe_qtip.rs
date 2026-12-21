//! QTIP V=2 (`PAIR1`, `S=6`, `K in {3, 4, 5, 6, 7}`) CSR grouped MoE `f64` reference oracles.

use crate::dsl::lower_qtip_cuda::QTIP_GAUSS_LUT_256_F16_BITS;

use super::{bf16_to_f64, f16_to_f64, f64_to_bf16, fwht256_in_place_f64};

#[inline]
const fn qtip_mix(key: u32) -> u32 {
    let mut h = key.wrapping_mul(0x9E37_79B1).wrapping_add(0x85EB_CA77);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^ (h >> 12)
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

fn qtip_v2_dot_rot_f64(
    x_rot: &[f64],
    q_row: &[u8],
    s_row: &[u16],
    hidden_dim: usize,
    k_bits: u32,
    group_shift: usize,
) -> f64 {
    let k = k_bits as usize;
    let l = 6 + k;
    let ch_bytes = 16 * k;
    let total_bits = 128 * k;
    let n_chunks = hidden_dim / 256;
    let mut acc = 0.0_f64;
    for ch in 0..n_chunks {
        let bytes = &q_row[ch * ch_bytes..(ch + 1) * ch_bytes];
        let c0 = ch * 256;
        for t in 0..128 {
            let start = (t * k + total_bits - 6) % total_bits;
            let mut key = 0u32;
            for b in 0..l {
                let p = (start + b) % total_bits;
                let bit = u32::from((bytes[p >> 3] >> (p & 7)) & 1);
                key = (key << 1) | bit;
            }
            let h = qtip_mix(key);
            let w0 = f16_to_f64(QTIP_GAUSS_LUT_256_F16_BITS[(h & 0xFF) as usize]);
            let w1 = f16_to_f64(QTIP_GAUSS_LUT_256_F16_BITS[((h >> 8) & 0xFF) as usize]);
            let col0 = c0 + t * 2;
            let sc = f16_to_f64(s_row[col0 >> group_shift]);
            acc += (w0 * x_rot[col0] + w1 * x_rot[col0 + 1]) * sc;
        }
    }
    acc
}

/// FP64 reference oracle for `laminar_moe_qtip_v2_k{3,4,5,6,7}_gate_up_swiglu_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_qtip_v2_k*_gate_up_swiglu_csr."
)]
#[must_use]
pub fn ref_moe_qtip_v2_gate_up_swiglu_csr(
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
                let ag = qtip_v2_dot_rot_f64(
                    rx,
                    &w_gate_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w_gate_s[erow * row_scales..(erow + 1) * row_scales],
                    hidden_dim,
                    k_bits,
                    group_shift as usize,
                );
                let au = qtip_v2_dot_rot_f64(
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

/// FP64 reference oracle for `laminar_moe_qtip_v2_k{3,4,5,6,7}_w2_combine_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_qtip_v2_k*_w2_combine_csr."
)]
#[must_use]
pub fn ref_moe_qtip_v2_w2_combine_csr(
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
                let acc = qtip_v2_dot_rot_f64(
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

#[cfg(test)]
mod tests {
    /// Verifies exact bit-level agreement between:
    /// 1. GPU word-packed bitstream encoding (`K=3,4,5,6,7` from `lower_qtip_cuda.rs`),
    /// 2. O(1)-parallel lane window extraction (`K=3..=6` 32-bit + `K=7` 64-bit 34-bit window),
    /// 3. Bit-by-bit circular reference extraction in `qtip_v2_dot_rot_f64`.
    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "verifies GPU word-packing and 32/64-bit circular window extraction across K=3..=7"
    )]
    fn qtip_v2_circular_bitstream_pack_and_extract_parity_k3_to_k7() {
        for k in 3u32..=7u32 {
            let ku = k as usize;
            let total_bits = 128 * ku;
            let ch_bytes = 16 * ku;
            let n_words = 4 * ku;
            let mask_u = (1u32 << k) - 1;
            let tokens: [u8; 128] = std::array::from_fn(|t| {
                let raw = ((t as u32).wrapping_mul(73).wrapping_add(19 + k * 11)) & mask_u;
                raw as u8
            });

            // Reference bit-by-bit MSB-first packer.
            let mut ref_bytes = vec![0u8; ch_bytes];
            let mut bit_pos = 0usize;
            for &tok in &tokens {
                for b in 0..ku {
                    let bit = (tok >> (ku - 1 - b)) & 1;
                    if bit != 0 {
                        ref_bytes[bit_pos >> 3] |= 1u8 << (bit_pos & 7);
                    }
                    bit_pos += 1;
                }
            }

            // Exact GPU `pack_code` byte packer from `lower_qtip_cuda.rs`.
            let mut gpu_bytes = vec![0u8; ch_bytes];
            match k {
                3 => {
                    for s_id in 0..16usize {
                        let mut acc = 0u32;
                        for i in 0..8usize {
                            let u = u32::from(tokens[s_id * 8 + i]);
                            acc |= (((u & 1) << 2) | (u & 2) | ((u >> 2) & 1)) << (i * 3);
                        }
                        gpu_bytes[s_id * 3] = (acc & 0xff) as u8;
                        gpu_bytes[s_id * 3 + 1] = ((acc >> 8) & 0xff) as u8;
                        gpu_bytes[s_id * 3 + 2] = ((acc >> 16) & 0xff) as u8;
                    }
                }
                4 => {
                    for s_id in 0..64usize {
                        let u0 = u32::from(tokens[s_id * 2]).reverse_bits() >> 28;
                        let u1 = u32::from(tokens[s_id * 2 + 1]).reverse_bits() >> 28;
                        gpu_bytes[s_id] = (u0 | (u1 << 4)) as u8;
                    }
                }
                5 => {
                    for s_id in 0..16usize {
                        let mut acc = 0u64;
                        for i in 0..8usize {
                            acc |= u64::from(u32::from(tokens[s_id * 8 + i]).reverse_bits() >> 27)
                                << (i * 5);
                        }
                        for b in 0..5usize {
                            gpu_bytes[s_id * 5 + b] = ((acc >> (b * 8)) & 0xff) as u8;
                        }
                    }
                }
                6 => {
                    for s_id in 0..32usize {
                        let mut acc = 0u32;
                        for i in 0..4usize {
                            acc |=
                                (u32::from(tokens[s_id * 4 + i]).reverse_bits() >> 26) << (i * 6);
                        }
                        gpu_bytes[s_id * 3] = (acc & 0xff) as u8;
                        gpu_bytes[s_id * 3 + 1] = ((acc >> 8) & 0xff) as u8;
                        gpu_bytes[s_id * 3 + 2] = ((acc >> 16) & 0xff) as u8;
                    }
                }
                7 => {
                    for s_id in 0..16usize {
                        let mut acc = 0u64;
                        for i in 0..8usize {
                            acc |= u64::from(u32::from(tokens[s_id * 8 + i]).reverse_bits() >> 25)
                                << (i * 7);
                        }
                        for b in 0..7usize {
                            gpu_bytes[s_id * 7 + b] = ((acc >> (b * 8)) & 0xff) as u8;
                        }
                    }
                }
                _ => unreachable!(),
            }
            assert_eq!(gpu_bytes, ref_bytes, "K={k}: GPU pack_code mismatch");

            let w32: Vec<u32> = gpu_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| u32::from_le_bytes(c))
                .collect();
            assert_eq!(w32.len(), n_words);

            let key_mask = (1u32 << (6 + k)) - 1;
            for lane in 0..32u32 {
                let win: u64 = if k <= 6 {
                    let bit_off = if lane == 0 {
                        (total_bits as u32) - 6
                    } else {
                        lane * (4 * k) - 6
                    };
                    let w0 = (bit_off >> 5) as usize;
                    let w1 = if w0 + 1 == n_words { 0 } else { w0 + 1 };
                    let sh = bit_off & 31;
                    let raw_lsb = (w32[w0] >> sh) | (w32[w1] << (32 - sh));
                    u64::from(raw_lsb.reverse_bits() >> (32 - (6 + 4 * k)))
                } else {
                    let bit_off = if lane == 0 { 890u32 } else { lane * 28 - 6 };
                    let w0 = (bit_off >> 5) as usize;
                    let w1 = if w0 + 1 == 28 { 0 } else { w0 + 1 };
                    let sh = bit_off & 31;
                    let raw64 = ((u64::from(w32[w1]) << 32) | u64::from(w32[w0])) >> sh;
                    let cuda_win = raw64.reverse_bits() >> 30;
                    let rev_lo = (raw64 as u32).reverse_bits();
                    let rev_hi = ((raw64 >> 32) as u32).reverse_bits();
                    let metal_win = (u64::from(rev_lo) << 2) | u64::from(rev_hi >> 30);
                    assert_eq!(cuda_win, metal_win, "K=7 lane={lane} CUDA vs Metal win");
                    cuda_win
                };

                for sub in 0..4u32 {
                    let t = (lane * 4 + sub) as usize;
                    let start = (t * ku + total_bits - 6) % total_bits;
                    let mut ref_key = 0u32;
                    for b in 0..(6 + ku) {
                        let p = (start + b) % total_bits;
                        let bit = u32::from((ref_bytes[p >> 3] >> (p & 7)) & 1);
                        ref_key = (ref_key << 1) | bit;
                    }
                    let got_key = ((win >> ((3 - sub) * k)) as u32) & key_mask;
                    assert_eq!(
                        got_key, ref_key,
                        "K={k} lane={lane} step={t}: extracted key mismatch"
                    );
                }
            }
        }
    }
}
