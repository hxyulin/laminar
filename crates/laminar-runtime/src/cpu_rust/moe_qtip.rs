//! QTIP V=2 (`PAIR1`, `S=6`, `K in {3, 4, 5, 6, 7}`) CSR grouped MoE CPU kernels for `RustCpuRuntime`.

use anyhow::ensure;
use laminar_core::dsl::{QTIP_GAUSS_LUT_256_F16_BITS, f16_to_f64};

use super::{RustCpuRuntime, RustCpuScalar, read_bf16, read_f32, read_u32, write_bf16};

#[inline]
const fn qtip_mix(key: u32) -> u32 {
    let mut h = key.wrapping_mul(0x9E37_79B1).wrapping_add(0x85EB_CA77);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^ (h >> 12)
}

fn qtip_v2_dot_rot_f32(
    x_rot: &[f32],
    q_row: &[u8],
    s_row_bytes: &[u8],
    hidden_dim: usize,
    k_bits: u32,
    group_shift: usize,
) -> f32 {
    let k = k_bits as usize;
    let l = 6 + k;
    let ch_bytes = 16 * k;
    let total_bits = 128 * k;
    let n_chunks = hidden_dim / 256;
    let mut acc = 0.0_f32;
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
            let w0 = f16_to_f64(QTIP_GAUSS_LUT_256_F16_BITS[(h & 0xFF) as usize]) as f32;
            let w1 = f16_to_f64(QTIP_GAUSS_LUT_256_F16_BITS[((h >> 8) & 0xFF) as usize]) as f32;
            let col0 = c0 + t * 2;
            let sc = RustCpuRuntime::read_f16_as_f32(s_row_bytes, col0 >> group_shift);
            acc = (w0 * x_rot[col0] + w1 * x_rot[col0 + 1]).mul_add(sc, acc);
        }
    }
    acc
}

impl RustCpuRuntime {
    pub(super) fn k_moe_qtip_v2_gate_up_swiglu_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
        k_bits: u32,
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 11 && scalars.len() >= 7,
            "moe_qtip_v2_gate_up_swiglu_csr ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let hidden_dim = scalars[2].as_usize();
        let inter_dim = scalars[3].as_usize();
        let group_shift = scalars[4].as_usize();
        let swiglu_limit = scalars[5].as_f32();
        let pre_rotated = scalars[6].as_u32() != 0;
        if num_tokens == 0 || topk == 0 || hidden_dim == 0 || inter_dim == 0 {
            return Ok(());
        }
        let n_chunks = hidden_dim / 256;
        let row_bytes = n_chunks * 16 * (k_bits as usize);
        let row_scale_bytes = (hidden_dim >> group_shift) * 2;
        let (ins, outs) = bufs.split_at_mut(10);
        let x: &[u8] = ins[0];
        let unique_expert_ids: &[u8] = ins[1];
        let csr_offsets: &[u8] = ins[2];
        let sorted_tok_slot: &[u8] = ins[3];
        let num_unique = read_u32(ins[4], 0) as usize;
        let w_gate_q: &[u8] = ins[5];
        let w_gate_s: &[u8] = ins[6];
        let w_up_q: &[u8] = ins[7];
        let w_up_s: &[u8] = ins[8];
        let expert_hidden: &mut [u8] = outs[0];
        let mut rx_all = vec![0.0_f32; num_tokens * hidden_dim];
        for t in 0..num_tokens {
            for ch in 0..n_chunks {
                let mut buf = [0.0_f32; 256];
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = read_bf16(x, t * hidden_dim + ch * 256 + i);
                }
                if !pre_rotated {
                    Self::fwht256_in_place_f32(&mut buf);
                }
                rx_all[t * hidden_dim + ch * 256..t * hidden_dim + (ch + 1) * 256]
                    .copy_from_slice(&buf);
            }
        }
        for u in 0..num_unique {
            let e = read_u32(unique_expert_ids, u) as usize;
            let start = read_u32(csr_offsets, u) as usize;
            let end = read_u32(csr_offsets, u + 1) as usize;
            for p in start..end {
                let ts = read_u32(sorted_tok_slot, p) as usize;
                let rx = &rx_all[(ts / topk) * hidden_dim..(ts / topk + 1) * hidden_dim];
                for n in 0..inter_dim {
                    let erow = e * inter_dim + n;
                    let mut ag = qtip_v2_dot_rot_f32(
                        rx,
                        &w_gate_q[erow * row_bytes..(erow + 1) * row_bytes],
                        &w_gate_s[erow * row_scale_bytes..(erow + 1) * row_scale_bytes],
                        hidden_dim,
                        k_bits,
                        group_shift,
                    );
                    let mut au = qtip_v2_dot_rot_f32(
                        rx,
                        &w_up_q[erow * row_bytes..(erow + 1) * row_bytes],
                        &w_up_s[erow * row_scale_bytes..(erow + 1) * row_scale_bytes],
                        hidden_dim,
                        k_bits,
                        group_shift,
                    );
                    if swiglu_limit > 0.0 {
                        ag = ag.min(swiglu_limit);
                        au = au.clamp(-swiglu_limit, swiglu_limit);
                    }
                    write_bf16(
                        expert_hidden,
                        ts * inter_dim + n,
                        (ag / (1.0 + (-ag).exp())) * au,
                    );
                }
            }
        }
        Ok(())
    }

    pub(super) fn k_moe_qtip_v2_w2_combine_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
        k_bits: u32,
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 10 && scalars.len() >= 6,
            "moe_qtip_v2_w2_combine_csr ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        let group_shift = scalars[4].as_usize();
        let pre_rotated = scalars[5].as_u32() != 0;
        if num_tokens == 0 || topk == 0 || latent_dim == 0 || hidden_dim == 0 {
            return Ok(());
        }
        let n_chunks = hidden_dim / 256;
        let row_bytes = n_chunks * 16 * (k_bits as usize);
        let row_scale_bytes = (hidden_dim >> group_shift) * 2;
        let (ins, outs) = bufs.split_at_mut(9);
        let expert_hidden: &[u8] = ins[0];
        let topk_weights: &[u8] = ins[1];
        let unique_expert_ids: &[u8] = ins[2];
        let csr_offsets: &[u8] = ins[3];
        let sorted_tok_slot: &[u8] = ins[4];
        let num_unique = read_u32(ins[5], 0) as usize;
        let w2_q: &[u8] = ins[6];
        let w2_s: &[u8] = ins[7];
        let latent_out: &mut [u8] = outs[0];
        let mut totals = vec![0.0_f32; num_tokens * latent_dim];
        for u in 0..num_unique {
            let e = read_u32(unique_expert_ids, u) as usize;
            let start = read_u32(csr_offsets, u) as usize;
            let end = read_u32(csr_offsets, u + 1) as usize;
            for p in start..end {
                let ts = read_u32(sorted_tok_slot, p) as usize;
                let tok_idx = ts / topk;
                let wt = read_f32(topk_weights, ts);
                let mut h_rot = vec![0.0_f32; hidden_dim];
                for ch in 0..n_chunks {
                    let mut buf = [0.0_f32; 256];
                    for (i, slot) in buf.iter_mut().enumerate() {
                        *slot = read_bf16(expert_hidden, ts * hidden_dim + ch * 256 + i);
                    }
                    if !pre_rotated {
                        Self::fwht256_in_place_f32(&mut buf);
                    }
                    h_rot[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
                }
                for d in 0..latent_dim {
                    let erow = e * latent_dim + d;
                    let acc = qtip_v2_dot_rot_f32(
                        &h_rot,
                        &w2_q[erow * row_bytes..(erow + 1) * row_bytes],
                        &w2_s[erow * row_scale_bytes..(erow + 1) * row_scale_bytes],
                        hidden_dim,
                        k_bits,
                        group_shift,
                    );
                    totals[tok_idx * latent_dim + d] =
                        acc.mul_add(wt, totals[tok_idx * latent_dim + d]);
                }
            }
        }
        for (i, &v) in totals.iter().enumerate() {
            write_bf16(latent_out, i, v);
        }
        Ok(())
    }
}
