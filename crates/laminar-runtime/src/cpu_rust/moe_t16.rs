//! Canonical `T16` Lookup-Free INT8 Trellis (`0 B` LUT, `S=10`, `MUL=0x9597`, `K in {2, 3, 4, 5, 6, 7, 8}`)
//! CSR grouped MoE pure-Rust CPU kernels for `RustCpuRuntime`.

use anyhow::ensure;
use laminar_core::dsl::{T16_INV_RMS_F32, T16_STATE_BITS, t16_decode_i8};

use super::{RustCpuRuntime, RustCpuScalar, read_u32};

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
        let row_bytes = (hidden_dim / 256) * 16 * (k_bits as usize);
        let row_scale_bytes = (hidden_dim >> group_shift) * 2;
        let (ins, outs) = bufs.split_at_mut(10);
        let num_unique = read_u32(ins[4], 0) as usize;
        let rx_all = Self::prepare_fwht256_rows_f32(ins[0], num_tokens, hidden_dim, pre_rotated);
        Self::run_moe_gate_up_csr_f32(
            ins[1],
            ins[2],
            ins[3],
            num_unique,
            topk,
            inter_dim,
            swiglu_limit,
            outs[0],
            |t, e, n| {
                let rx = &rx_all[t * hidden_dim..(t + 1) * hidden_dim];
                let erow = e * inter_dim + n;
                (
                    t16_dot_rot_f32(
                        rx,
                        &ins[5][erow * row_bytes..(erow + 1) * row_bytes],
                        &ins[6][erow * row_scale_bytes..(erow + 1) * row_scale_bytes],
                        hidden_dim,
                        k_bits,
                        group_shift,
                    ),
                    t16_dot_rot_f32(
                        rx,
                        &ins[7][erow * row_bytes..(erow + 1) * row_bytes],
                        &ins[8][erow * row_scale_bytes..(erow + 1) * row_scale_bytes],
                        hidden_dim,
                        k_bits,
                        group_shift,
                    ),
                )
            },
        );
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
        let row_bytes = (hidden_dim / 256) * 16 * (k_bits as usize);
        let row_scale_bytes = (hidden_dim >> group_shift) * 2;
        let (ins, outs) = bufs.split_at_mut(9);
        let num_unique = read_u32(ins[5], 0) as usize;
        let h_rot =
            Self::prepare_fwht256_rows_f32(ins[0], num_tokens * topk, hidden_dim, pre_rotated);
        Self::run_moe_w2_combine_csr_f32(
            ins[1],
            ins[2],
            ins[3],
            ins[4],
            num_unique,
            num_tokens,
            topk,
            latent_dim,
            outs[0],
            |ts, e, d| {
                let erow = e * latent_dim + d;
                t16_dot_rot_f32(
                    &h_rot[ts * hidden_dim..(ts + 1) * hidden_dim],
                    &ins[6][erow * row_bytes..(erow + 1) * row_bytes],
                    &ins[7][erow * row_scale_bytes..(erow + 1) * row_scale_bytes],
                    hidden_dim,
                    k_bits,
                    group_shift,
                )
            },
        );
        Ok(())
    }
}
