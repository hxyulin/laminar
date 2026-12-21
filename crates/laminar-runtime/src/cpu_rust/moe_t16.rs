//! Canonical `T16` Lookup-Free INT8 Trellis (`0 B` LUT, `S=10`, `MUL=0x9597`, `K in {2, 3, 4, 5, 6, 7, 8}`)
//! CSR grouped MoE pure-Rust CPU kernels for `RustCpuRuntime`.

use anyhow::ensure;
use laminar_core::dsl::{T16_INV_RMS_F32, T16_STATE_BITS, reference_eval::t16_decode_i8};

use super::{RustCpuRuntime, RustCpuScalar, read_bf16, read_f32, read_u32, write_bf16};

fn t16_dot_rot_f32(
    x_rot: &[f32],
    q_row: &[u8],
    s_row_bytes: &[u8],
    hidden_dim: usize,
    k_bits: u32,
    group_shift: usize,
) -> f32 {
    let k = k_bits as usize;
    let k_lo = k / 2;
    let k_hi = k - k_lo;
    let s_bits = T16_STATE_BITS as usize;
    let ch_bytes = 16 * k;
    let total_bits = 128 * k;
    let n_chunks = hidden_dim / 256;
    let mut acc = 0.0_f32;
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
            let w = f32::from(t16_decode_i8(st)) * T16_INV_RMS_F32;
            let col = c0 + t;
            let sc = RustCpuRuntime::read_f16_as_f32(s_row_bytes, col >> group_shift);
            acc = (w * sc).mul_add(x_rot[col], acc);
            pos += k_t;
        }
    }
    acc
}

impl RustCpuRuntime {
    pub(super) fn k_moe_t16_gate_up_swiglu_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
        k_bits: u32,
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 11 && scalars.len() >= 7,
            "moe_t16_gate_up_swiglu_csr ABI"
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
                    let mut ag = t16_dot_rot_f32(
                        rx,
                        &w_gate_q[erow * row_bytes..(erow + 1) * row_bytes],
                        &w_gate_s[erow * row_scale_bytes..(erow + 1) * row_scale_bytes],
                        hidden_dim,
                        k_bits,
                        group_shift,
                    );
                    let mut au = t16_dot_rot_f32(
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

    pub(super) fn k_moe_t16_w2_combine_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
        k_bits: u32,
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 10 && scalars.len() >= 6,
            "moe_t16_w2_combine_csr ABI"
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
                    let acc = t16_dot_rot_f32(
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
