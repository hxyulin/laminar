//! AbsVQ (4D-256 / 4096 / 8D-256 / 8D-16) and CSR grouped MoE CPU kernels.
//!
//! BlockIr-backed `fwht256_*`, `moe_csr_group_u32`, `moe_mxfp4_gate_up_swiglu`, and
//! `moe_nvfp4_pe_*` dense kernels execute via `eval_canonical_block_ir(..., EvalPrecision::F32)`.

use anyhow::ensure;

use super::{
    RustCpuRuntime, RustCpuScalar, decode_bf16_row_to_f32, dot_f32_mxfp4_row, dot_f32_nvfp4_row,
    read_bf16, read_f32, read_u32, write_bf16,
};

#[derive(Clone, Copy)]
pub(super) enum AbsVqCpuKind {
    V4d256,
    V4096,
    V8d256,
    V8d16,
}

impl AbsVqCpuKind {
    const fn chunk_bytes(self) -> usize {
        match self {
            Self::V4d256 => 96,
            Self::V4096 => 80,
            Self::V8d256 => 64,
            Self::V8d16 => 48,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Inner rotated AbsVQ dot-product helper taking explicit slice operands and row dims."
    )]
    fn dot_rot_f32(
        self,
        rx: &[f32],
        w_q: &[u8],
        w_s: &[u8],
        cb_u8: &[u8],
        erow: usize,
        dim: usize,
        group_shift: usize,
    ) -> f32 {
        let ch_bytes = self.chunk_bytes();
        let n_chunks = dim / 256;
        let row_bytes = n_chunks * ch_bytes;
        let row_scales = dim >> group_shift;
        let mut acc = 0.0_f32;
        for ch in 0..n_chunks {
            let c0 = ch * 256;
            let q = &w_q[erow * row_bytes + ch * ch_bytes..];
            for ln in 0..32 {
                let s_idx = erow * row_scales + ((c0 + ln * 8) >> group_shift);
                let sc = RustCpuRuntime::read_f16_as_f32(w_s, s_idx) * 0.015_625_f32;
                let mut sub = 0.0_f32;
                match self {
                    Self::V4d256 => {
                        let i0 = usize::from(q[ln * 2]);
                        let i1 = usize::from(q[ln * 2 + 1]);
                        let sgn = q[64 + ln];
                        for j in 0..4 {
                            let c0v = f32::from(cb_u8[i0 * 4 + j]);
                            let c1v = f32::from(cb_u8[i1 * 4 + j]);
                            let w0 = if ((sgn >> j) & 1) != 0 { -c0v } else { c0v };
                            let w1 = if ((sgn >> (j + 4)) & 1) != 0 {
                                -c1v
                            } else {
                                c1v
                            };
                            sub = w0.mul_add(rx[c0 + ln * 8 + j], sub);
                            sub = w1.mul_add(rx[c0 + ln * 8 + 4 + j], sub);
                        }
                    }
                    Self::V4096 | Self::V8d256 | Self::V8d16 => {
                        let (idx, sgn) = match self {
                            Self::V4096 => {
                                let po = (ln >> 1) * 3;
                                let i = if (ln & 1) == 0 {
                                    usize::from(q[po]) | (usize::from(q[po + 1] & 0x0F) << 8)
                                } else {
                                    usize::from(q[po + 1] >> 4) | (usize::from(q[po + 2]) << 4)
                                };
                                (i, q[48 + ln])
                            }
                            Self::V8d256 => (usize::from(q[ln * 2]), q[ln * 2 + 1]),
                            Self::V8d16 => {
                                let nb = q[ln >> 1];
                                let i =
                                    usize::from(if (ln & 1) == 0 { nb & 0x0F } else { nb >> 4 });
                                (i, q[16 + ln])
                            }
                            Self::V4d256 => unreachable!(),
                        };
                        for j in 0..8 {
                            let cv = f32::from(cb_u8[idx * 8 + j]);
                            let wv = if ((sgn >> j) & 1) != 0 { -cv } else { cv };
                            sub = wv.mul_add(rx[c0 + ln * 8 + j], sub);
                        }
                    }
                }
                acc = sub.mul_add(sc, acc);
            }
        }
        acc
    }
}

impl RustCpuRuntime {
    pub(super) fn fwht256_in_place_f32(v: &mut [f32; 256]) {
        let mut step = 1usize;
        while step < 256 {
            let mut i = 0usize;
            while i < 256 {
                for j in 0..step {
                    let a = v[i + j];
                    let b = v[i + j + step];
                    v[i + j] = a + b;
                    v[i + j + step] = a - b;
                }
                i += step * 2;
            }
            step <<= 1;
        }
        for x in v.iter_mut() {
            *x *= 0.0625_f32;
        }
    }

    pub(super) fn read_f16_as_f32(bytes: &[u8], idx: usize) -> f32 {
        let off = idx * 2;
        let bits = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
        laminar_core::dsl::f16_to_f64(bits) as f32
    }

    pub(super) fn apply_clamped_swiglu_f32(gate: f32, up: f32, limit: f32) -> f32 {
        let (g, u) = if limit > 0.0_f32 {
            (gate.min(limit), up.clamp(-limit, limit))
        } else {
            (gate, up)
        };
        (g / (1.0_f32 + (-g).exp())) * u
    }

    pub(super) fn prepare_fwht256_rows_f32(
        src: &[u8],
        rows: usize,
        dim: usize,
        pre_rotated: bool,
    ) -> Vec<f32> {
        let n_chunks = dim / 256;
        let mut out = vec![0.0_f32; rows * dim];
        for r in 0..rows {
            for ch in 0..n_chunks {
                let mut buf = [0.0_f32; 256];
                let base = r * dim + ch * 256;
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = read_bf16(src, base + i);
                }
                if !pre_rotated {
                    Self::fwht256_in_place_f32(&mut buf);
                }
                out[base..base + 256].copy_from_slice(&buf);
            }
        }
        out
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Shared CSR gate+up+SwiGLU CPU loop."
    )]
    pub(super) fn run_moe_gate_up_csr_f32(
        unique_expert_ids: &[u8],
        csr_offsets: &[u8],
        sorted_tok_slot: &[u8],
        num_unique: usize,
        topk: usize,
        inter_dim: usize,
        swiglu_limit: f32,
        expert_hidden: &mut [u8],
        mut dot_gate_up: impl FnMut(usize, usize, usize) -> (f32, f32),
    ) {
        for u_idx in 0..num_unique {
            let e = read_u32(unique_expert_ids, u_idx) as usize;
            let start = read_u32(csr_offsets, u_idx) as usize;
            let end = read_u32(csr_offsets, u_idx + 1) as usize;
            for p in start..end {
                let ts = read_u32(sorted_tok_slot, p) as usize;
                let t = ts / topk;
                for n in 0..inter_dim {
                    let (g, u) = dot_gate_up(t, e, n);
                    write_bf16(
                        expert_hidden,
                        ts * inter_dim + n,
                        Self::apply_clamped_swiglu_f32(g, u, swiglu_limit),
                    );
                }
            }
        }
    }

    #[expect(clippy::too_many_arguments, reason = "Shared CSR W2+combine CPU loop.")]
    pub(super) fn run_moe_w2_combine_csr_f32(
        topk_weights: &[u8],
        unique_expert_ids: &[u8],
        csr_offsets: &[u8],
        sorted_tok_slot: &[u8],
        num_unique: usize,
        num_tokens: usize,
        topk: usize,
        latent_dim: usize,
        latent_out: &mut [u8],
        mut dot_w2: impl FnMut(usize, usize, usize) -> f32,
    ) {
        let mut acc_out = vec![0.0_f32; num_tokens * latent_dim];
        for u_idx in 0..num_unique {
            let e = read_u32(unique_expert_ids, u_idx) as usize;
            let start = read_u32(csr_offsets, u_idx) as usize;
            let end = read_u32(csr_offsets, u_idx + 1) as usize;
            for p in start..end {
                let ts = read_u32(sorted_tok_slot, p) as usize;
                let t = ts / topk;
                let wt = read_f32(topk_weights, ts);
                for d in 0..latent_dim {
                    let dot = dot_w2(ts, e, d);
                    acc_out[t * latent_dim + d] = dot.mul_add(wt, acc_out[t * latent_dim + d]);
                }
            }
        }
        for (i, &val) in acc_out.iter().enumerate() {
            write_bf16(latent_out, i, val);
        }
    }

    pub(super) fn k_moe_absvq_gate_up_swiglu(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
        kind: AbsVqCpuKind,
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 8 && scalars.len() >= 6,
            "moe_absvq_gate_up_swiglu ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let hidden_dim = scalars[2].as_usize();
        let inter_dim = scalars[3].as_usize();
        let group_shift = scalars[4].as_usize();
        let swiglu_limit = scalars[5].as_f32();
        if num_tokens == 0 || topk == 0 || hidden_dim == 0 || inter_dim == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(7);
        let rx_all = Self::prepare_fwht256_rows_f32(ins[0], num_tokens, hidden_dim, false);
        for t in 0..num_tokens {
            let rx = &rx_all[t * hidden_dim..(t + 1) * hidden_dim];
            for s in 0..topk {
                let ts = t * topk + s;
                let e = read_u32(ins[1], ts) as usize;
                for n in 0..inter_dim {
                    let erow = e * inter_dim + n;
                    let g =
                        kind.dot_rot_f32(rx, ins[2], ins[3], ins[6], erow, hidden_dim, group_shift);
                    let u =
                        kind.dot_rot_f32(rx, ins[4], ins[5], ins[6], erow, hidden_dim, group_shift);
                    write_bf16(
                        outs[0],
                        ts * inter_dim + n,
                        Self::apply_clamped_swiglu_f32(g, u, swiglu_limit),
                    );
                }
            }
        }
        Ok(())
    }

    pub(super) fn k_moe_absvq_w2_combine(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
        kind: AbsVqCpuKind,
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 7 && scalars.len() >= 5,
            "moe_absvq_w2_combine ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        let group_shift = scalars[4].as_usize();
        if num_tokens == 0 || topk == 0 || latent_dim == 0 || hidden_dim == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(6);
        let h_rot = Self::prepare_fwht256_rows_f32(ins[0], num_tokens * topk, hidden_dim, false);
        for t in 0..num_tokens {
            for d in 0..latent_dim {
                let mut tot = 0.0_f32;
                for s in 0..topk {
                    let ts = t * topk + s;
                    let e = read_u32(ins[1], ts) as usize;
                    let wt = read_f32(ins[2], ts);
                    let dot = kind.dot_rot_f32(
                        &h_rot[ts * hidden_dim..(ts + 1) * hidden_dim],
                        ins[3],
                        ins[4],
                        ins[5],
                        e * latent_dim + d,
                        hidden_dim,
                        group_shift,
                    );
                    tot = dot.mul_add(wt, tot);
                }
                write_bf16(outs[0], t * latent_dim + d, tot);
            }
        }
        Ok(())
    }

    pub(super) fn k_moe_absvq_gate_up_swiglu_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
        kind: AbsVqCpuKind,
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 11 && scalars.len() >= 7,
            "moe_absvq_gate_up_swiglu_csr ABI"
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
                    kind.dot_rot_f32(rx, ins[5], ins[6], ins[9], erow, hidden_dim, group_shift),
                    kind.dot_rot_f32(rx, ins[7], ins[8], ins[9], erow, hidden_dim, group_shift),
                )
            },
        );
        Ok(())
    }

    pub(super) fn k_moe_absvq_w2_combine_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
        kind: AbsVqCpuKind,
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 10 && scalars.len() >= 6,
            "moe_absvq_w2_combine_csr ABI"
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
        let (ins, outs) = bufs.split_at_mut(9);
        let num_unique = read_u32(ins[5], 0) as usize;
        let rx_all =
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
                kind.dot_rot_f32(
                    &rx_all[ts * hidden_dim..(ts + 1) * hidden_dim],
                    ins[6],
                    ins[7],
                    ins[8],
                    e * latent_dim + d,
                    hidden_dim,
                    group_shift,
                )
            },
        );
        Ok(())
    }

    pub(super) fn k_moe_nvfp4_pe_gate_up_swiglu_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 12 && scalars.len() >= 5,
            "moe_nvfp4_pe_gate_up_swiglu_csr ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let hidden_dim = scalars[2].as_usize();
        let inter_dim = scalars[3].as_usize();
        let swiglu_limit = scalars[4].as_f32();
        if num_tokens == 0 || topk == 0 || hidden_dim == 0 || inter_dim == 0 {
            return Ok(());
        }
        let row_q = hidden_dim / 2;
        let row_s = hidden_dim / 16;
        let (ins, outs) = bufs.split_at_mut(11);
        let num_unique = read_u32(ins[4], 0) as usize;
        let mut x_f32 = vec![0.0_f32; hidden_dim];
        let mut last_tok = usize::MAX;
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
                if t != last_tok {
                    decode_bf16_row_to_f32(&ins[0][t * hidden_dim * 2..], &mut x_f32);
                    last_tok = t;
                }
                let erow = e * inter_dim + n;
                let g = dot_f32_nvfp4_row(&x_f32, &ins[5][erow * row_q..], &ins[6][erow * row_s..])
                    * read_f32(ins[7], e);
                let u = dot_f32_nvfp4_row(&x_f32, &ins[8][erow * row_q..], &ins[9][erow * row_s..])
                    * read_f32(ins[10], e);
                (g, u)
            },
        );
        Ok(())
    }

    pub(super) fn k_moe_nvfp4_pe_w2_combine_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 10 && scalars.len() >= 4,
            "moe_nvfp4_pe_w2_combine_csr ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        if num_tokens == 0 || topk == 0 || latent_dim == 0 || hidden_dim == 0 {
            return Ok(());
        }
        let row_q = hidden_dim / 2;
        let row_s = hidden_dim / 16;
        let (ins, outs) = bufs.split_at_mut(9);
        let num_unique = read_u32(ins[5], 0) as usize;
        let mut h_f32 = vec![0.0_f32; hidden_dim];
        let mut last_ts = usize::MAX;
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
                if ts != last_ts {
                    decode_bf16_row_to_f32(&ins[0][ts * hidden_dim * 2..], &mut h_f32);
                    last_ts = ts;
                }
                let erow = e * latent_dim + d;
                dot_f32_nvfp4_row(&h_f32, &ins[6][erow * row_q..], &ins[7][erow * row_s..])
                    * read_f32(ins[8], e)
            },
        );
        Ok(())
    }

    pub(super) fn k_moe_mxfp4_gate_up_swiglu_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 10 && scalars.len() >= 5,
            "moe_mxfp4_gate_up_swiglu_csr ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let hidden_dim = scalars[2].as_usize();
        let inter_dim = scalars[3].as_usize();
        let swiglu_limit = scalars[4].as_f32();
        if num_tokens == 0 || topk == 0 || hidden_dim == 0 || inter_dim == 0 {
            return Ok(());
        }
        let row_q = hidden_dim / 2;
        let row_s = hidden_dim / 32;
        let (ins, outs) = bufs.split_at_mut(9);
        let num_unique = read_u32(ins[4], 0) as usize;
        let mut x_f32 = vec![0.0_f32; hidden_dim];
        let mut last_tok = usize::MAX;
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
                if t != last_tok {
                    decode_bf16_row_to_f32(&ins[0][t * hidden_dim * 2..], &mut x_f32);
                    last_tok = t;
                }
                let erow = e * inter_dim + n;
                (
                    dot_f32_mxfp4_row(&x_f32, &ins[5][erow * row_q..], &ins[6][erow * row_s..]),
                    dot_f32_mxfp4_row(&x_f32, &ins[7][erow * row_q..], &ins[8][erow * row_s..]),
                )
            },
        );
        Ok(())
    }

    pub(super) fn k_moe_mxfp4_w2_combine_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 9 && scalars.len() >= 4,
            "moe_mxfp4_w2_combine_csr ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        if num_tokens == 0 || topk == 0 || latent_dim == 0 || hidden_dim == 0 {
            return Ok(());
        }
        let row_q = hidden_dim / 2;
        let row_s = hidden_dim / 32;
        let (ins, outs) = bufs.split_at_mut(8);
        let num_unique = read_u32(ins[5], 0) as usize;
        let mut h_f32 = vec![0.0_f32; hidden_dim];
        let mut last_ts = usize::MAX;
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
                if ts != last_ts {
                    decode_bf16_row_to_f32(&ins[0][ts * hidden_dim * 2..], &mut h_f32);
                    last_ts = ts;
                }
                let erow = e * latent_dim + d;
                dot_f32_mxfp4_row(&h_f32, &ins[6][erow * row_q..], &ins[7][erow * row_s..])
            },
        );
        Ok(())
    }
}
