//! QTIP V=2 (`PAIR1`, `S=6`, `K in {3, 4, 5, 6, 7}`) CSR grouped MoE CPU kernels for `RustCpuRuntime`.

use anyhow::ensure;
use laminar_core::dsl::{QTIP_GAUSS_LUT_256_F16_BITS, f16_to_f64};

use super::{RustCpuRuntime, RustCpuScalar, read_u32};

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
                    qtip_v2_dot_rot_f32(
                        rx,
                        &ins[5][erow * row_bytes..(erow + 1) * row_bytes],
                        &ins[6][erow * row_scale_bytes..(erow + 1) * row_scale_bytes],
                        hidden_dim,
                        k_bits,
                        group_shift,
                    ),
                    qtip_v2_dot_rot_f32(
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
                qtip_v2_dot_rot_f32(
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
