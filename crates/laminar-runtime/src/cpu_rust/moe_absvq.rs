//! FWHT-256, AbsVQ (4D-256 / 4096 / 8D-256 / 8D-16), and CSR grouped MoE CPU kernels.

use anyhow::ensure;

use super::{
    RustCpuRuntime, RustCpuScalar, decode_bf16_row_to_f32, dot_f32_mxfp4_row, dot_f32_nvfp4_row,
    read_bf16, read_f32, read_u32, write_bf16, write_f32, write_u32,
};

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
        laminar_core::dsl::reference_eval::f16_to_f64(bits) as f32
    }

    pub(super) fn apply_clamped_swiglu_f32(gate: f32, up: f32, limit: f32) -> f32 {
        let (g, u) = if limit > 0.0_f32 {
            (gate.min(limit), up.clamp(-limit, limit))
        } else {
            (gate, up)
        };
        let silu = g / (1.0_f32 + (-g).exp());
        silu * u
    }

    pub(super) fn k_fwht256_bf16_to_f32(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 2 && scalars.len() >= 2,
            "fwht256_bf16_to_f32 ABI"
        );
        let rows = scalars[0].as_usize();
        let k = scalars[1].as_usize();
        if rows == 0 || k == 0 {
            return Ok(());
        }
        ensure!(k.is_multiple_of(256), "fwht256 k must be multiple of 256");
        let (ins, outs) = bufs.split_at_mut(1);
        let src: &[u8] = ins[0];
        let dst: &mut [u8] = outs[0];
        ensure!(
            src.len() >= rows * k * 2 && dst.len() >= rows * k * 4,
            "fwht256_bf16_to_f32 buffer too small"
        );
        let mut buf = [0.0_f32; 256];
        for r in 0..rows {
            for ch in 0..(k / 256) {
                let base = r * k + ch * 256;
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = read_bf16(src, base + i);
                }
                Self::fwht256_in_place_f32(&mut buf);
                for (i, &val) in buf.iter().enumerate() {
                    write_f32(dst, base + i, val);
                }
            }
        }
        Ok(())
    }

    pub(super) fn k_moe_absvq4d256_gate_up_swiglu(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 8 && scalars.len() >= 6,
            "moe_absvq4d256_gate_up_swiglu ABI"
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
        let n_chunks = hidden_dim / 256;
        let row_bytes = n_chunks * 96;
        let row_scales = hidden_dim >> group_shift;
        let (ins, outs) = bufs.split_at_mut(7);
        let x: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let w_gate_q: &[u8] = ins[2];
        let w_gate_s: &[u8] = ins[3];
        let w_up_q: &[u8] = ins[4];
        let w_up_s: &[u8] = ins[5];
        let cb_u8: &[u8] = ins[6];
        let expert_hidden: &mut [u8] = outs[0];
        let mut rx = vec![0.0_f32; hidden_dim];
        for t in 0..num_tokens {
            for ch in 0..n_chunks {
                let mut buf = [0.0_f32; 256];
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = read_bf16(x, t * hidden_dim + ch * 256 + i);
                }
                Self::fwht256_in_place_f32(&mut buf);
                rx[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
            }
            for s in 0..topk {
                let ts = t * topk + s;
                let e = read_u32(topk_ids, ts) as usize;
                for n in 0..inter_dim {
                    let erow = e * inter_dim + n;
                    let mut acc_g = 0.0_f32;
                    let mut acc_u = 0.0_f32;
                    for ch in 0..n_chunks {
                        let c0 = ch * 256;
                        let gq = &w_gate_q[erow * row_bytes + ch * 96..];
                        let uq = &w_up_q[erow * row_bytes + ch * 96..];
                        for ln in 0..32 {
                            let s_idx = erow * row_scales + ((c0 + ln * 8) >> group_shift);
                            let gsc = Self::read_f16_as_f32(w_gate_s, s_idx) * 0.015_625_f32;
                            let usc = Self::read_f16_as_f32(w_up_s, s_idx) * 0.015_625_f32;
                            let gi0 = usize::from(gq[ln * 2]);
                            let gi1 = usize::from(gq[ln * 2 + 1]);
                            let gsgn = gq[64 + ln];
                            let ui0 = usize::from(uq[ln * 2]);
                            let ui1 = usize::from(uq[ln * 2 + 1]);
                            let usgn = uq[64 + ln];
                            let mut sg = 0.0_f32;
                            let mut su = 0.0_f32;
                            for j in 0..4 {
                                let xv0 = rx[c0 + ln * 8 + j];
                                let xv1 = rx[c0 + ln * 8 + 4 + j];
                                let gc0 = f32::from(cb_u8[gi0 * 4 + j]);
                                let gc1 = f32::from(cb_u8[gi1 * 4 + j]);
                                let uc0 = f32::from(cb_u8[ui0 * 4 + j]);
                                let uc1 = f32::from(cb_u8[ui1 * 4 + j]);
                                sg = (if ((gsgn >> j) & 1) != 0 { -gc0 } else { gc0 })
                                    .mul_add(xv0, sg);
                                sg = (if ((gsgn >> (j + 4)) & 1) != 0 {
                                    -gc1
                                } else {
                                    gc1
                                })
                                .mul_add(xv1, sg);
                                su = (if ((usgn >> j) & 1) != 0 { -uc0 } else { uc0 })
                                    .mul_add(xv0, su);
                                su = (if ((usgn >> (j + 4)) & 1) != 0 {
                                    -uc1
                                } else {
                                    uc1
                                })
                                .mul_add(xv1, su);
                            }
                            acc_g = sg.mul_add(gsc, acc_g);
                            acc_u = su.mul_add(usc, acc_u);
                        }
                    }
                    write_bf16(
                        expert_hidden,
                        ts * inter_dim + n,
                        Self::apply_clamped_swiglu_f32(acc_g, acc_u, swiglu_limit),
                    );
                }
            }
        }
        Ok(())
    }

    pub(super) fn k_moe_absvq4d256_w2_combine(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 7 && scalars.len() >= 5,
            "moe_absvq4d256_w2_combine ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        let group_shift = scalars[4].as_usize();
        if num_tokens == 0 || topk == 0 || latent_dim == 0 || hidden_dim == 0 {
            return Ok(());
        }
        let n_chunks = hidden_dim / 256;
        let row_bytes = n_chunks * 96;
        let row_scales = hidden_dim >> group_shift;
        let (ins, outs) = bufs.split_at_mut(6);
        let expert_hidden: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let topk_weights: &[u8] = ins[2];
        let w2_q: &[u8] = ins[3];
        let w2_s: &[u8] = ins[4];
        let cb_u8: &[u8] = ins[5];
        let latent_out: &mut [u8] = outs[0];
        let mut rx = vec![0.0_f32; topk * hidden_dim];
        for t in 0..num_tokens {
            for s in 0..topk {
                let ts = t * topk + s;
                for ch in 0..n_chunks {
                    let mut buf = [0.0_f32; 256];
                    for (i, slot) in buf.iter_mut().enumerate() {
                        *slot = read_bf16(expert_hidden, ts * hidden_dim + ch * 256 + i);
                    }
                    Self::fwht256_in_place_f32(&mut buf);
                    rx[s * hidden_dim + ch * 256..s * hidden_dim + (ch + 1) * 256]
                        .copy_from_slice(&buf);
                }
            }
            for d in 0..latent_dim {
                let mut tot = 0.0_f32;
                for s in 0..topk {
                    let ts = t * topk + s;
                    let e = read_u32(topk_ids, ts) as usize;
                    let wt = read_f32(topk_weights, ts);
                    let erow = e * latent_dim + d;
                    let mut acc = 0.0_f32;
                    for ch in 0..n_chunks {
                        let c0 = ch * 256;
                        let q_ch = &w2_q[erow * row_bytes + ch * 96..];
                        for ln in 0..32 {
                            let s_idx = erow * row_scales + ((c0 + ln * 8) >> group_shift);
                            let sc = Self::read_f16_as_f32(w2_s, s_idx) * 0.015_625_f32;
                            let i0 = usize::from(q_ch[ln * 2]);
                            let i1 = usize::from(q_ch[ln * 2 + 1]);
                            let sgn = q_ch[64 + ln];
                            let mut sub = 0.0_f32;
                            for j in 0..4 {
                                let xv0 = rx[s * hidden_dim + c0 + ln * 8 + j];
                                let xv1 = rx[s * hidden_dim + c0 + ln * 8 + 4 + j];
                                let c0v = f32::from(cb_u8[i0 * 4 + j]);
                                let c1v = f32::from(cb_u8[i1 * 4 + j]);
                                sub = (if ((sgn >> j) & 1) != 0 { -c0v } else { c0v })
                                    .mul_add(xv0, sub);
                                sub = (if ((sgn >> (j + 4)) & 1) != 0 {
                                    -c1v
                                } else {
                                    c1v
                                })
                                .mul_add(xv1, sub);
                            }
                            acc = sub.mul_add(sc, acc);
                        }
                    }
                    tot = acc.mul_add(wt, tot);
                }
                write_bf16(latent_out, t * latent_dim + d, tot);
            }
        }
        Ok(())
    }

    pub(super) fn k_moe_absvq4096_w2_combine(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 7 && scalars.len() >= 5,
            "moe_absvq4096_w2_combine ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        let group_shift = scalars[4].as_usize();
        if num_tokens == 0 || topk == 0 || latent_dim == 0 || hidden_dim == 0 {
            return Ok(());
        }
        let n_chunks = hidden_dim / 256;
        let row_bytes = n_chunks * 80;
        let row_scales = hidden_dim >> group_shift;
        let (ins, outs) = bufs.split_at_mut(6);
        let expert_hidden: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let topk_weights: &[u8] = ins[2];
        let w2_q: &[u8] = ins[3];
        let w2_s: &[u8] = ins[4];
        let cb_u8: &[u8] = ins[5];
        let latent_out: &mut [u8] = outs[0];
        let mut rx = vec![0.0_f32; topk * hidden_dim];
        for t in 0..num_tokens {
            for s in 0..topk {
                let ts = t * topk + s;
                for ch in 0..n_chunks {
                    let mut buf = [0.0_f32; 256];
                    for (i, slot) in buf.iter_mut().enumerate() {
                        *slot = read_bf16(expert_hidden, ts * hidden_dim + ch * 256 + i);
                    }
                    Self::fwht256_in_place_f32(&mut buf);
                    rx[s * hidden_dim + ch * 256..s * hidden_dim + (ch + 1) * 256]
                        .copy_from_slice(&buf);
                }
            }
            for d in 0..latent_dim {
                let mut tot = 0.0_f32;
                for s in 0..topk {
                    let ts = t * topk + s;
                    let e = read_u32(topk_ids, ts) as usize;
                    let wt = read_f32(topk_weights, ts);
                    let erow = e * latent_dim + d;
                    let mut acc = 0.0_f32;
                    for ch in 0..n_chunks {
                        let c0 = ch * 256;
                        let q_ch = &w2_q[erow * row_bytes + ch * 80..];
                        for ln in 0..32 {
                            let pair_off = (ln >> 1) * 3;
                            let idx = if (ln & 1) != 0 {
                                (usize::from(q_ch[pair_off + 1]) >> 4)
                                    | (usize::from(q_ch[pair_off + 2]) << 4)
                            } else {
                                usize::from(q_ch[pair_off])
                                    | ((usize::from(q_ch[pair_off + 1]) & 0x0F) << 8)
                            };
                            let sgn = q_ch[48 + ln];
                            let s_idx = erow * row_scales + ((c0 + ln * 8) >> group_shift);
                            let sc = Self::read_f16_as_f32(w2_s, s_idx) * 0.015_625_f32;
                            let mut sub = 0.0_f32;
                            for j in 0..8 {
                                let xv = rx[s * hidden_dim + c0 + ln * 8 + j];
                                let cv = f32::from(cb_u8[idx * 8 + j]);
                                sub =
                                    (if ((sgn >> j) & 1) != 0 { -cv } else { cv }).mul_add(xv, sub);
                            }
                            acc = sub.mul_add(sc, acc);
                        }
                    }
                    tot = acc.mul_add(wt, tot);
                }
                write_bf16(latent_out, t * latent_dim + d, tot);
            }
        }
        Ok(())
    }

    pub(super) fn k_moe_mxfp4_gate_up_swiglu(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 7 && scalars.len() >= 5,
            "moe_mxfp4_gate_up_swiglu ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let hidden_dim = scalars[2].as_usize();
        let inter_dim = scalars[3].as_usize();
        let swiglu_limit = scalars[4].as_f32();
        if num_tokens == 0 || topk == 0 || hidden_dim == 0 || inter_dim == 0 {
            return Ok(());
        }
        let n_blk = hidden_dim / 32;
        let row_q = hidden_dim / 2;
        let (ins, outs) = bufs.split_at_mut(6);
        let x: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let w_gate_q: &[u8] = ins[2];
        let w_gate_s: &[u8] = ins[3];
        let w_up_q: &[u8] = ins[4];
        let w_up_s: &[u8] = ins[5];
        let expert_hidden: &mut [u8] = outs[0];
        let mut x_f32 = vec![0.0_f32; hidden_dim];
        for t in 0..num_tokens {
            for (d, slot) in x_f32.iter_mut().enumerate().take(hidden_dim) {
                *slot = read_bf16(x, t * hidden_dim + d);
            }
            for s in 0..topk {
                let ts = t * topk + s;
                let e = read_u32(topk_ids, ts) as usize;
                for n in 0..inter_dim {
                    let erow = e * inter_dim + n;
                    let g = dot_f32_mxfp4_row(
                        &x_f32,
                        &w_gate_q[erow * row_q..(erow + 1) * row_q],
                        &w_gate_s[erow * n_blk..(erow + 1) * n_blk],
                    );
                    let u = dot_f32_mxfp4_row(
                        &x_f32,
                        &w_up_q[erow * row_q..(erow + 1) * row_q],
                        &w_up_s[erow * n_blk..(erow + 1) * n_blk],
                    );
                    write_bf16(
                        expert_hidden,
                        ts * inter_dim + n,
                        Self::apply_clamped_swiglu_f32(g, u, swiglu_limit),
                    );
                }
            }
        }
        Ok(())
    }

    pub(super) fn k_moe_nvfp4_pe_gate_up_swiglu(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 9 && scalars.len() >= 5,
            "moe_nvfp4_pe_gate_up_swiglu ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let hidden_dim = scalars[2].as_usize();
        let inter_dim = scalars[3].as_usize();
        let swiglu_limit = scalars[4].as_f32();
        if num_tokens == 0 || topk == 0 || hidden_dim == 0 || inter_dim == 0 {
            return Ok(());
        }
        let n_blk = hidden_dim / 16;
        let row_q = hidden_dim / 2;
        let (ins, outs) = bufs.split_at_mut(8);
        let x: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let w_gate_q: &[u8] = ins[2];
        let w_gate_s: &[u8] = ins[3];
        let w_gate_gs2: &[u8] = ins[4];
        let w_up_q: &[u8] = ins[5];
        let w_up_s: &[u8] = ins[6];
        let w_up_gs2: &[u8] = ins[7];
        let expert_hidden: &mut [u8] = outs[0];
        let mut x_f32 = vec![0.0_f32; hidden_dim];
        for t in 0..num_tokens {
            for (d, slot) in x_f32.iter_mut().enumerate().take(hidden_dim) {
                *slot = read_bf16(x, t * hidden_dim + d);
            }
            for s in 0..topk {
                let ts = t * topk + s;
                let e = read_u32(topk_ids, ts) as usize;
                let gs2_g = read_f32(w_gate_gs2, e);
                let gs2_u = read_f32(w_up_gs2, e);
                for n in 0..inter_dim {
                    let erow = e * inter_dim + n;
                    let g = dot_f32_nvfp4_row(
                        &x_f32,
                        &w_gate_q[erow * row_q..(erow + 1) * row_q],
                        &w_gate_s[erow * n_blk..(erow + 1) * n_blk],
                    ) * gs2_g;
                    let u = dot_f32_nvfp4_row(
                        &x_f32,
                        &w_up_q[erow * row_q..(erow + 1) * row_q],
                        &w_up_s[erow * n_blk..(erow + 1) * n_blk],
                    ) * gs2_u;
                    write_bf16(
                        expert_hidden,
                        ts * inter_dim + n,
                        Self::apply_clamped_swiglu_f32(g, u, swiglu_limit),
                    );
                }
            }
        }
        Ok(())
    }

    pub(super) fn k_moe_nvfp4_pe_w2_combine(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 7 && scalars.len() >= 4,
            "moe_nvfp4_pe_w2_combine ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        if num_tokens == 0 || topk == 0 || latent_dim == 0 || hidden_dim == 0 {
            return Ok(());
        }
        let n_blk = hidden_dim / 16;
        let row_q = hidden_dim / 2;
        let (ins, outs) = bufs.split_at_mut(6);
        let expert_hidden: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let topk_weights: &[u8] = ins[2];
        let w2_q: &[u8] = ins[3];
        let w2_s: &[u8] = ins[4];
        let w_gs2: &[u8] = ins[5];
        let latent_out: &mut [u8] = outs[0];
        let mut h_f32 = vec![0.0_f32; topk * hidden_dim];
        for t in 0..num_tokens {
            for s in 0..topk {
                let ts = t * topk + s;
                for d in 0..hidden_dim {
                    h_f32[s * hidden_dim + d] = read_bf16(expert_hidden, ts * hidden_dim + d);
                }
            }
            for d in 0..latent_dim {
                let mut tot = 0.0_f32;
                for s in 0..topk {
                    let ts = t * topk + s;
                    let e = read_u32(topk_ids, ts) as usize;
                    let wt = read_f32(topk_weights, ts) * read_f32(w_gs2, e);
                    let erow = e * latent_dim + d;
                    let acc = dot_f32_nvfp4_row(
                        &h_f32[s * hidden_dim..(s + 1) * hidden_dim],
                        &w2_q[erow * row_q..(erow + 1) * row_q],
                        &w2_s[erow * n_blk..(erow + 1) * n_blk],
                    );
                    tot = acc.mul_add(wt, tot);
                }
                write_bf16(latent_out, t * latent_dim + d, tot);
            }
        }
        Ok(())
    }

    pub(super) fn k_fwht256_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 2 && scalars.len() >= 2, "fwht256_bf16 ABI");
        let rows = scalars[0].as_usize();
        let k = scalars[1].as_usize();
        if rows == 0 || k == 0 {
            return Ok(());
        }
        ensure!(
            k.is_multiple_of(256),
            "fwht256_bf16 k must be multiple of 256"
        );
        let (ins, outs) = bufs.split_at_mut(1);
        let src: &[u8] = ins[0];
        let dst: &mut [u8] = outs[0];
        ensure!(
            src.len() >= rows * k * 2 && dst.len() >= rows * k * 2,
            "fwht256_bf16 buffer too small"
        );
        let mut buf = [0.0_f32; 256];
        for r in 0..rows {
            for ch in 0..(k / 256) {
                let base = r * k + ch * 256;
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = read_bf16(src, base + i);
                }
                Self::fwht256_in_place_f32(&mut buf);
                for (i, &val) in buf.iter().enumerate() {
                    write_bf16(dst, base + i, val);
                }
            }
        }
        Ok(())
    }

    pub(super) fn dot_absvq4d256_row_f32(
        rx: &[f32],
        w_q: &[u8],
        w_s: &[u8],
        cb_u8: &[u8],
        erow: usize,
        k: usize,
        group_shift: usize,
    ) -> f32 {
        let n_chunks = k / 256;
        let row_bytes = n_chunks * 96;
        let row_scales = k >> group_shift;
        let mut acc = 0.0_f32;
        for ch in 0..n_chunks {
            let c0 = ch * 256;
            let q_ch = &w_q[erow * row_bytes + ch * 96..];
            for ln in 0..32 {
                let s_idx = erow * row_scales + ((c0 + ln * 8) >> group_shift);
                let sc = Self::read_f16_as_f32(w_s, s_idx) * 0.015_625_f32;
                let i0 = usize::from(q_ch[ln * 2]);
                let i1 = usize::from(q_ch[ln * 2 + 1]);
                let sgn = q_ch[64 + ln];
                let mut sub = 0.0_f32;
                for j in 0..4 {
                    let xv0 = rx[c0 + ln * 8 + j];
                    let xv1 = rx[c0 + ln * 8 + 4 + j];
                    let c0v = f32::from(cb_u8[i0 * 4 + j]);
                    let c1v = f32::from(cb_u8[i1 * 4 + j]);
                    sub = (if ((sgn >> j) & 1) != 0 { -c0v } else { c0v }).mul_add(xv0, sub);
                    sub = (if ((sgn >> (j + 4)) & 1) != 0 {
                        -c1v
                    } else {
                        c1v
                    })
                    .mul_add(xv1, sub);
                }
                acc = sub.mul_add(sc, acc);
            }
        }
        acc
    }

    pub(super) fn dot_absvq4096_row_f32(
        rx: &[f32],
        w_q: &[u8],
        w_s: &[u8],
        cb_u8: &[u8],
        erow: usize,
        k: usize,
        group_shift: usize,
    ) -> f32 {
        let n_chunks = k / 256;
        let row_bytes = n_chunks * 80;
        let row_scales = k >> group_shift;
        let mut acc = 0.0_f32;
        for ch in 0..n_chunks {
            let c0 = ch * 256;
            let q_ch = &w_q[erow * row_bytes + ch * 80..];
            for ln in 0..32 {
                let pair_off = (ln >> 1) * 3;
                let idx = if (ln & 1) != 0 {
                    (usize::from(q_ch[pair_off + 1]) >> 4) | (usize::from(q_ch[pair_off + 2]) << 4)
                } else {
                    usize::from(q_ch[pair_off]) | ((usize::from(q_ch[pair_off + 1]) & 0x0F) << 8)
                };
                let sgn = q_ch[48 + ln];
                let s_idx = erow * row_scales + ((c0 + ln * 8) >> group_shift);
                let sc = Self::read_f16_as_f32(w_s, s_idx) * 0.015_625_f32;
                let mut sub = 0.0_f32;
                for j in 0..8 {
                    let xv = rx[c0 + ln * 8 + j];
                    let cv = f32::from(cb_u8[idx * 8 + j]);
                    sub = (if ((sgn >> j) & 1) != 0 { -cv } else { cv }).mul_add(xv, sub);
                }
                acc = sub.mul_add(sc, acc);
            }
        }
        acc
    }

    pub(super) fn k_moe_absvq4096_gate_up_swiglu(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 8 && scalars.len() >= 6,
            "moe_absvq4096_gate_up_swiglu ABI"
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
        let n_chunks = hidden_dim / 256;
        let (ins, outs) = bufs.split_at_mut(7);
        let x: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let w_gate_q: &[u8] = ins[2];
        let w_gate_s: &[u8] = ins[3];
        let w_up_q: &[u8] = ins[4];
        let w_up_s: &[u8] = ins[5];
        let cb_u8: &[u8] = ins[6];
        let expert_hidden: &mut [u8] = outs[0];
        let mut rx = vec![0.0_f32; hidden_dim];
        for t in 0..num_tokens {
            for ch in 0..n_chunks {
                let mut buf = [0.0_f32; 256];
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = read_bf16(x, t * hidden_dim + ch * 256 + i);
                }
                Self::fwht256_in_place_f32(&mut buf);
                rx[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
            }
            for s in 0..topk {
                let ts = t * topk + s;
                let e = read_u32(topk_ids, ts) as usize;
                for n in 0..inter_dim {
                    let erow = e * inter_dim + n;
                    let g = Self::dot_absvq4096_row_f32(
                        &rx,
                        w_gate_q,
                        w_gate_s,
                        cb_u8,
                        erow,
                        hidden_dim,
                        group_shift,
                    );
                    let u = Self::dot_absvq4096_row_f32(
                        &rx,
                        w_up_q,
                        w_up_s,
                        cb_u8,
                        erow,
                        hidden_dim,
                        group_shift,
                    );
                    write_bf16(
                        expert_hidden,
                        ts * inter_dim + n,
                        Self::apply_clamped_swiglu_f32(g, u, swiglu_limit),
                    );
                }
            }
        }
        Ok(())
    }

    pub(super) fn k_moe_csr_group_u32(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 2,
            "moe_csr_group_u32 ABI"
        );
        let total_slots = scalars[0].as_usize();
        let num_experts = scalars[1].as_usize();
        let (ins, outs) = bufs.split_at_mut(1);
        let (ue_s, r1) = outs.split_at_mut(1);
        let (off_s, r2) = r1.split_at_mut(1);
        let (sts_s, nu_s) = r2.split_at_mut(1);
        let topk_ids: &[u8] = ins[0];
        let unique_expert_ids: &mut [u8] = ue_s[0];
        let csr_offsets: &mut [u8] = off_s[0];
        let sorted_tok_slot: &mut [u8] = sts_s[0];
        let num_unique_out: &mut [u8] = nu_s[0];

        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); num_experts];
        for ts in 0..total_slots {
            let e = read_u32(topk_ids, ts) as usize;
            if e < num_experts {
                buckets[e].push(ts as u32);
            }
        }
        let mut uniq_idx = 0usize;
        let mut acc = 0u32;
        for (e, slots) in buckets.iter().enumerate() {
            if !slots.is_empty() {
                write_u32(unique_expert_ids, uniq_idx, e as u32);
                write_u32(csr_offsets, uniq_idx, acc);
                for &ts in slots {
                    write_u32(sorted_tok_slot, acc as usize, ts);
                    acc += 1;
                }
                uniq_idx += 1;
            }
        }
        write_u32(csr_offsets, uniq_idx, acc);
        write_u32(num_unique_out, 0, uniq_idx as u32);
        Ok(())
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "Matches standard MoE Gate+Up tensor notation (x, e, t, g, u)."
    )]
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
        let n_blk = hidden_dim / 16;
        let row_q = hidden_dim / 2;
        let (ins, outs) = bufs.split_at_mut(11);
        let x: &[u8] = ins[0];
        let unique_expert_ids: &[u8] = ins[1];
        let csr_offsets: &[u8] = ins[2];
        let sorted_tok_slot: &[u8] = ins[3];
        let num_unique_out: &[u8] = ins[4];
        let w_gate_q: &[u8] = ins[5];
        let w_gate_s: &[u8] = ins[6];
        let w_gate_gs2: &[u8] = ins[7];
        let w_up_q: &[u8] = ins[8];
        let w_up_s: &[u8] = ins[9];
        let w_up_gs2: &[u8] = ins[10];
        let expert_hidden: &mut [u8] = outs[0];
        let num_unique = read_u32(num_unique_out, 0) as usize;
        let mut x_all = vec![0.0_f32; num_tokens * hidden_dim];
        for t in 0..num_tokens {
            decode_bf16_row_to_f32(
                &x[t * hidden_dim * 2..(t + 1) * hidden_dim * 2],
                &mut x_all[t * hidden_dim..(t + 1) * hidden_dim],
            );
        }
        for u_idx in 0..num_unique {
            let e = read_u32(unique_expert_ids, u_idx) as usize;
            let start = read_u32(csr_offsets, u_idx) as usize;
            let end = read_u32(csr_offsets, u_idx + 1) as usize;
            let gs2_g = read_f32(w_gate_gs2, e);
            let gs2_u = read_f32(w_up_gs2, e);
            for p in start..end {
                let ts = read_u32(sorted_tok_slot, p) as usize;
                let t = ts / topk;
                let x_row = &x_all[t * hidden_dim..(t + 1) * hidden_dim];
                for n in 0..inter_dim {
                    let erow = e * inter_dim + n;
                    let g = dot_f32_nvfp4_row(
                        x_row,
                        &w_gate_q[erow * row_q..(erow + 1) * row_q],
                        &w_gate_s[erow * n_blk..(erow + 1) * n_blk],
                    ) * gs2_g;
                    let u = dot_f32_nvfp4_row(
                        x_row,
                        &w_up_q[erow * row_q..(erow + 1) * row_q],
                        &w_up_s[erow * n_blk..(erow + 1) * n_blk],
                    ) * gs2_u;
                    write_bf16(
                        expert_hidden,
                        ts * inter_dim + n,
                        Self::apply_clamped_swiglu_f32(g, u, swiglu_limit),
                    );
                }
            }
        }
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
        let n_blk = hidden_dim / 16;
        let row_q = hidden_dim / 2;
        let (ins, outs) = bufs.split_at_mut(9);
        let expert_hidden: &[u8] = ins[0];
        let topk_weights: &[u8] = ins[1];
        let unique_expert_ids: &[u8] = ins[2];
        let csr_offsets: &[u8] = ins[3];
        let sorted_tok_slot: &[u8] = ins[4];
        let num_unique_out: &[u8] = ins[5];
        let w2_q: &[u8] = ins[6];
        let w2_s: &[u8] = ins[7];
        let w_gs2: &[u8] = ins[8];
        let latent_out: &mut [u8] = outs[0];
        let num_unique = read_u32(num_unique_out, 0) as usize;
        let mut h_all = vec![0.0_f32; num_tokens * topk * hidden_dim];
        for ts in 0..(num_tokens * topk) {
            decode_bf16_row_to_f32(
                &expert_hidden[ts * hidden_dim * 2..(ts + 1) * hidden_dim * 2],
                &mut h_all[ts * hidden_dim..(ts + 1) * hidden_dim],
            );
        }
        let mut acc_out = vec![0.0_f32; num_tokens * latent_dim];
        for u_idx in 0..num_unique {
            let e = read_u32(unique_expert_ids, u_idx) as usize;
            let gs2 = read_f32(w_gs2, e);
            let start = read_u32(csr_offsets, u_idx) as usize;
            let end = read_u32(csr_offsets, u_idx + 1) as usize;
            for p in start..end {
                let ts = read_u32(sorted_tok_slot, p) as usize;
                let t = ts / topk;
                let wt = read_f32(topk_weights, ts) * gs2;
                let h_row = &h_all[ts * hidden_dim..(ts + 1) * hidden_dim];
                for d in 0..latent_dim {
                    let erow = e * latent_dim + d;
                    let dot = dot_f32_nvfp4_row(
                        h_row,
                        &w2_q[erow * row_q..(erow + 1) * row_q],
                        &w2_s[erow * n_blk..(erow + 1) * n_blk],
                    );
                    acc_out[t * latent_dim + d] = dot.mul_add(wt, acc_out[t * latent_dim + d]);
                }
            }
        }
        for (i, &val) in acc_out.iter().enumerate() {
            write_bf16(latent_out, i, val);
        }
        Ok(())
    }

    #[expect(
        clippy::many_single_char_names,
        reason = "Matches standard MoE Gate+Up tensor notation (x, e, t, g, u)."
    )]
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
        let n_blk = hidden_dim / 32;
        let row_q = hidden_dim / 2;
        let (ins, outs) = bufs.split_at_mut(9);
        let x: &[u8] = ins[0];
        let unique_expert_ids: &[u8] = ins[1];
        let csr_offsets: &[u8] = ins[2];
        let sorted_tok_slot: &[u8] = ins[3];
        let num_unique_out: &[u8] = ins[4];
        let w_gate_q: &[u8] = ins[5];
        let w_gate_s: &[u8] = ins[6];
        let w_up_q: &[u8] = ins[7];
        let w_up_s: &[u8] = ins[8];
        let expert_hidden: &mut [u8] = outs[0];
        let num_unique = read_u32(num_unique_out, 0) as usize;
        let mut x_all = vec![0.0_f32; num_tokens * hidden_dim];
        for t in 0..num_tokens {
            decode_bf16_row_to_f32(
                &x[t * hidden_dim * 2..(t + 1) * hidden_dim * 2],
                &mut x_all[t * hidden_dim..(t + 1) * hidden_dim],
            );
        }
        for u_idx in 0..num_unique {
            let e = read_u32(unique_expert_ids, u_idx) as usize;
            let start = read_u32(csr_offsets, u_idx) as usize;
            let end = read_u32(csr_offsets, u_idx + 1) as usize;
            for p in start..end {
                let ts = read_u32(sorted_tok_slot, p) as usize;
                let t = ts / topk;
                let x_row = &x_all[t * hidden_dim..(t + 1) * hidden_dim];
                for n in 0..inter_dim {
                    let erow = e * inter_dim + n;
                    let g = dot_f32_mxfp4_row(
                        x_row,
                        &w_gate_q[erow * row_q..(erow + 1) * row_q],
                        &w_gate_s[erow * n_blk..(erow + 1) * n_blk],
                    );
                    let u = dot_f32_mxfp4_row(
                        x_row,
                        &w_up_q[erow * row_q..(erow + 1) * row_q],
                        &w_up_s[erow * n_blk..(erow + 1) * n_blk],
                    );
                    write_bf16(
                        expert_hidden,
                        ts * inter_dim + n,
                        Self::apply_clamped_swiglu_f32(g, u, swiglu_limit),
                    );
                }
            }
        }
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
        let n_blk = hidden_dim / 32;
        let row_q = hidden_dim / 2;
        let (ins, outs) = bufs.split_at_mut(8);
        let expert_hidden: &[u8] = ins[0];
        let topk_weights: &[u8] = ins[1];
        let unique_expert_ids: &[u8] = ins[2];
        let csr_offsets: &[u8] = ins[3];
        let sorted_tok_slot: &[u8] = ins[4];
        let num_unique_out: &[u8] = ins[5];
        let w2_q: &[u8] = ins[6];
        let w2_s: &[u8] = ins[7];
        let latent_out: &mut [u8] = outs[0];
        let num_unique = read_u32(num_unique_out, 0) as usize;
        let mut h_all = vec![0.0_f32; num_tokens * topk * hidden_dim];
        for ts in 0..(num_tokens * topk) {
            decode_bf16_row_to_f32(
                &expert_hidden[ts * hidden_dim * 2..(ts + 1) * hidden_dim * 2],
                &mut h_all[ts * hidden_dim..(ts + 1) * hidden_dim],
            );
        }
        let mut acc_out = vec![0.0_f32; num_tokens * latent_dim];
        for u_idx in 0..num_unique {
            let e = read_u32(unique_expert_ids, u_idx) as usize;
            let start = read_u32(csr_offsets, u_idx) as usize;
            let end = read_u32(csr_offsets, u_idx + 1) as usize;
            for p in start..end {
                let ts = read_u32(sorted_tok_slot, p) as usize;
                let t = ts / topk;
                let wt = read_f32(topk_weights, ts);
                let h_row = &h_all[ts * hidden_dim..(ts + 1) * hidden_dim];
                for d in 0..latent_dim {
                    let erow = e * latent_dim + d;
                    let dot = dot_f32_mxfp4_row(
                        h_row,
                        &w2_q[erow * row_q..(erow + 1) * row_q],
                        &w2_s[erow * n_blk..(erow + 1) * n_blk],
                    );
                    acc_out[t * latent_dim + d] = dot.mul_add(wt, acc_out[t * latent_dim + d]);
                }
            }
        }
        for (i, &val) in acc_out.iter().enumerate() {
            write_bf16(latent_out, i, val);
        }
        Ok(())
    }

    #[expect(
        clippy::many_single_char_names,
        clippy::too_many_lines,
        reason = "Shared CSR AbsVQ-4D256/8D4096 Gate+Up SwiGLU dispatcher."
    )]
    pub(super) fn k_moe_absvq_gate_up_swiglu_csr_impl(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
        is_4096: bool,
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
        let n_chunks = hidden_dim / 256;
        let (ins, outs) = bufs.split_at_mut(10);
        let x: &[u8] = ins[0];
        let unique_expert_ids: &[u8] = ins[1];
        let csr_offsets: &[u8] = ins[2];
        let sorted_tok_slot: &[u8] = ins[3];
        let num_unique_out: &[u8] = ins[4];
        let w_gate_q: &[u8] = ins[5];
        let w_gate_s: &[u8] = ins[6];
        let w_up_q: &[u8] = ins[7];
        let w_up_s: &[u8] = ins[8];
        let cb_u8: &[u8] = ins[9];
        let expert_hidden: &mut [u8] = outs[0];
        let num_unique = read_u32(num_unique_out, 0) as usize;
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
        for u_idx in 0..num_unique {
            let e = read_u32(unique_expert_ids, u_idx) as usize;
            let start = read_u32(csr_offsets, u_idx) as usize;
            let end = read_u32(csr_offsets, u_idx + 1) as usize;
            for p in start..end {
                let ts = read_u32(sorted_tok_slot, p) as usize;
                let t = ts / topk;
                let rx_row = &rx_all[t * hidden_dim..(t + 1) * hidden_dim];
                for n in 0..inter_dim {
                    let erow = e * inter_dim + n;
                    let (g, u) = if is_4096 {
                        (
                            Self::dot_absvq4096_row_f32(
                                rx_row,
                                w_gate_q,
                                w_gate_s,
                                cb_u8,
                                erow,
                                hidden_dim,
                                group_shift,
                            ),
                            Self::dot_absvq4096_row_f32(
                                rx_row,
                                w_up_q,
                                w_up_s,
                                cb_u8,
                                erow,
                                hidden_dim,
                                group_shift,
                            ),
                        )
                    } else {
                        (
                            Self::dot_absvq4d256_row_f32(
                                rx_row,
                                w_gate_q,
                                w_gate_s,
                                cb_u8,
                                erow,
                                hidden_dim,
                                group_shift,
                            ),
                            Self::dot_absvq4d256_row_f32(
                                rx_row,
                                w_up_q,
                                w_up_s,
                                cb_u8,
                                erow,
                                hidden_dim,
                                group_shift,
                            ),
                        )
                    };
                    write_bf16(
                        expert_hidden,
                        ts * inter_dim + n,
                        Self::apply_clamped_swiglu_f32(g, u, swiglu_limit),
                    );
                }
            }
        }
        Ok(())
    }

    pub(super) fn k_moe_absvq_w2_combine_csr_impl(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
        is_4096: bool,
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
        let n_chunks = hidden_dim / 256;
        let (ins, outs) = bufs.split_at_mut(9);
        let expert_hidden: &[u8] = ins[0];
        let topk_weights: &[u8] = ins[1];
        let unique_expert_ids: &[u8] = ins[2];
        let csr_offsets: &[u8] = ins[3];
        let sorted_tok_slot: &[u8] = ins[4];
        let num_unique_out: &[u8] = ins[5];
        let w2_q: &[u8] = ins[6];
        let w2_s: &[u8] = ins[7];
        let cb_u8: &[u8] = ins[8];
        let latent_out: &mut [u8] = outs[0];
        let num_unique = read_u32(num_unique_out, 0) as usize;
        let mut rx_all = vec![0.0_f32; num_tokens * topk * hidden_dim];
        for ts in 0..(num_tokens * topk) {
            for ch in 0..n_chunks {
                let mut buf = [0.0_f32; 256];
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = read_bf16(expert_hidden, ts * hidden_dim + ch * 256 + i);
                }
                if !pre_rotated {
                    Self::fwht256_in_place_f32(&mut buf);
                }
                rx_all[ts * hidden_dim + ch * 256..ts * hidden_dim + (ch + 1) * 256]
                    .copy_from_slice(&buf);
            }
        }
        let mut acc_out = vec![0.0_f32; num_tokens * latent_dim];
        for u_idx in 0..num_unique {
            let e = read_u32(unique_expert_ids, u_idx) as usize;
            let start = read_u32(csr_offsets, u_idx) as usize;
            let end = read_u32(csr_offsets, u_idx + 1) as usize;
            for p in start..end {
                let ts = read_u32(sorted_tok_slot, p) as usize;
                let t = ts / topk;
                let wt = read_f32(topk_weights, ts);
                let rx_row = &rx_all[ts * hidden_dim..(ts + 1) * hidden_dim];
                for d in 0..latent_dim {
                    let erow = e * latent_dim + d;
                    let dot = if is_4096 {
                        Self::dot_absvq4096_row_f32(
                            rx_row,
                            w2_q,
                            w2_s,
                            cb_u8,
                            erow,
                            hidden_dim,
                            group_shift,
                        )
                    } else {
                        Self::dot_absvq4d256_row_f32(
                            rx_row,
                            w2_q,
                            w2_s,
                            cb_u8,
                            erow,
                            hidden_dim,
                            group_shift,
                        )
                    };
                    acc_out[t * latent_dim + d] = dot.mul_add(wt, acc_out[t * latent_dim + d]);
                }
            }
        }
        for (i, &val) in acc_out.iter().enumerate() {
            write_bf16(latent_out, i, val);
        }
        Ok(())
    }

    pub(super) fn k_moe_absvq4d256_gate_up_swiglu_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        Self::k_moe_absvq_gate_up_swiglu_csr_impl(bufs, scalars, false)
    }

    pub(super) fn k_moe_absvq4d256_w2_combine_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        Self::k_moe_absvq_w2_combine_csr_impl(bufs, scalars, false)
    }

    pub(super) fn k_moe_absvq4096_gate_up_swiglu_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        Self::k_moe_absvq_gate_up_swiglu_csr_impl(bufs, scalars, true)
    }

    pub(super) fn k_moe_absvq4096_w2_combine_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        Self::k_moe_absvq_w2_combine_csr_impl(bufs, scalars, true)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Shared AbsVQ-8D-256 / AbsVQ-8D-16 inner row dot product matching kernel buffers and geometry."
    )]
    pub(super) fn dot_absvq8d_small_row_f32(
        rx: &[f32],
        w_q: &[u8],
        w_s: &[u8],
        cb_u8: &[u8],
        erow: usize,
        k: usize,
        group_shift: usize,
        is_8d16: bool,
    ) -> f32 {
        let ch_bytes = if is_8d16 { 48 } else { 64 };
        let n_chunks = k / 256;
        let row_bytes = n_chunks * ch_bytes;
        let row_scales = k >> group_shift;
        let mut acc = 0.0_f32;
        for ch in 0..n_chunks {
            let c0 = ch * 256;
            let q_ch = &w_q[erow * row_bytes + ch * ch_bytes..];
            for ln in 0..32 {
                let (idx, sgn) = if is_8d16 {
                    let nb = q_ch[ln >> 1];
                    let i = usize::from(if (ln & 1) == 0 { nb & 0x0F } else { nb >> 4 });
                    (i, q_ch[16 + ln])
                } else {
                    (usize::from(q_ch[ln * 2]), q_ch[ln * 2 + 1])
                };
                let s_idx = erow * row_scales + ((c0 + ln * 8) >> group_shift);
                let sc = Self::read_f16_as_f32(w_s, s_idx) * 0.015_625_f32;
                let mut sub = 0.0_f32;
                for j in 0..8 {
                    let xv = rx[c0 + ln * 8 + j];
                    let cv = f32::from(cb_u8[idx * 8 + j]);
                    sub = (if ((sgn >> j) & 1) != 0 { -cv } else { cv }).mul_add(xv, sub);
                }
                acc = sub.mul_add(sc, acc);
            }
        }
        acc
    }

    pub(super) fn k_moe_absvq8d_small_gate_up_swiglu(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
        is_8d16: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 8 && scalars.len() >= 6,
            "moe_absvq8d_gate_up_swiglu ABI"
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
        let n_chunks = hidden_dim / 256;
        let (ins, outs) = bufs.split_at_mut(7);
        let x: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let w_gate_q: &[u8] = ins[2];
        let w_gate_s: &[u8] = ins[3];
        let w_up_q: &[u8] = ins[4];
        let w_up_s: &[u8] = ins[5];
        let cb_u8: &[u8] = ins[6];
        let expert_hidden: &mut [u8] = outs[0];
        let mut rx = vec![0.0_f32; hidden_dim];
        for t in 0..num_tokens {
            for ch in 0..n_chunks {
                let mut buf = [0.0_f32; 256];
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = read_bf16(x, t * hidden_dim + ch * 256 + i);
                }
                Self::fwht256_in_place_f32(&mut buf);
                rx[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
            }
            for s in 0..topk {
                let ts = t * topk + s;
                let e = read_u32(topk_ids, ts) as usize;
                for n in 0..inter_dim {
                    let erow = e * inter_dim + n;
                    let g = Self::dot_absvq8d_small_row_f32(
                        &rx,
                        w_gate_q,
                        w_gate_s,
                        cb_u8,
                        erow,
                        hidden_dim,
                        group_shift,
                        is_8d16,
                    );
                    let u = Self::dot_absvq8d_small_row_f32(
                        &rx,
                        w_up_q,
                        w_up_s,
                        cb_u8,
                        erow,
                        hidden_dim,
                        group_shift,
                        is_8d16,
                    );
                    write_bf16(
                        expert_hidden,
                        ts * inter_dim + n,
                        Self::apply_clamped_swiglu_f32(g, u, swiglu_limit),
                    );
                }
            }
        }
        Ok(())
    }

    pub(super) fn k_moe_absvq8d_small_w2_combine(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
        is_8d16: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 7 && scalars.len() >= 5,
            "moe_absvq8d_w2_combine ABI"
        );
        let num_tokens = scalars[0].as_usize();
        let topk = scalars[1].as_usize();
        let latent_dim = scalars[2].as_usize();
        let hidden_dim = scalars[3].as_usize();
        let group_shift = scalars[4].as_usize();
        if num_tokens == 0 || topk == 0 || latent_dim == 0 || hidden_dim == 0 {
            return Ok(());
        }
        let n_chunks = hidden_dim / 256;
        let (ins, outs) = bufs.split_at_mut(6);
        let expert_hidden: &[u8] = ins[0];
        let topk_ids: &[u8] = ins[1];
        let topk_weights: &[u8] = ins[2];
        let w2_q: &[u8] = ins[3];
        let w2_s: &[u8] = ins[4];
        let cb_u8: &[u8] = ins[5];
        let latent_out: &mut [u8] = outs[0];
        let mut rx = vec![0.0_f32; topk * hidden_dim];
        for t in 0..num_tokens {
            for s in 0..topk {
                let ts = t * topk + s;
                for ch in 0..n_chunks {
                    let mut buf = [0.0_f32; 256];
                    for (i, slot) in buf.iter_mut().enumerate() {
                        *slot = read_bf16(expert_hidden, ts * hidden_dim + ch * 256 + i);
                    }
                    Self::fwht256_in_place_f32(&mut buf);
                    rx[s * hidden_dim + ch * 256..s * hidden_dim + (ch + 1) * 256]
                        .copy_from_slice(&buf);
                }
            }
            for d in 0..latent_dim {
                let mut tot = 0.0_f32;
                for s in 0..topk {
                    let ts = t * topk + s;
                    let e = read_u32(topk_ids, ts) as usize;
                    let wt = read_f32(topk_weights, ts);
                    let erow = e * latent_dim + d;
                    let acc = Self::dot_absvq8d_small_row_f32(
                        &rx[s * hidden_dim..(s + 1) * hidden_dim],
                        w2_q,
                        w2_s,
                        cb_u8,
                        erow,
                        hidden_dim,
                        group_shift,
                        is_8d16,
                    );
                    tot = acc.mul_add(wt, tot);
                }
                write_bf16(latent_out, t * latent_dim + d, tot);
            }
        }
        Ok(())
    }

    #[expect(
        clippy::similar_names,
        reason = "Standard MoE CSR index variables (tok, topk)."
    )]
    pub(super) fn k_moe_absvq8d_small_gate_up_swiglu_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
        is_8d16: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 11 && scalars.len() >= 7,
            "moe_absvq8d_gate_up_swiglu_csr ABI"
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
        let (ins, outs) = bufs.split_at_mut(10);
        let x: &[u8] = ins[0];
        let unique_expert_ids: &[u8] = ins[1];
        let csr_offsets: &[u8] = ins[2];
        let sorted_tok_slot: &[u8] = ins[3];
        let num_unique_out: &[u8] = ins[4];
        let w_gate_q: &[u8] = ins[5];
        let w_gate_s: &[u8] = ins[6];
        let w_up_q: &[u8] = ins[7];
        let w_up_s: &[u8] = ins[8];
        let cb_u8: &[u8] = ins[9];
        let expert_hidden: &mut [u8] = outs[0];
        let num_unique = read_u32(num_unique_out, 0) as usize;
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
        for u_idx in 0..num_unique {
            let exp_id = read_u32(unique_expert_ids, u_idx) as usize;
            let start = read_u32(csr_offsets, u_idx) as usize;
            let end = read_u32(csr_offsets, u_idx + 1) as usize;
            for p in start..end {
                let ts = read_u32(sorted_tok_slot, p) as usize;
                let tok = ts / topk;
                let rx_row = &rx_all[tok * hidden_dim..(tok + 1) * hidden_dim];
                for n in 0..inter_dim {
                    let erow = exp_id * inter_dim + n;
                    let gate = Self::dot_absvq8d_small_row_f32(
                        rx_row,
                        w_gate_q,
                        w_gate_s,
                        cb_u8,
                        erow,
                        hidden_dim,
                        group_shift,
                        is_8d16,
                    );
                    let up = Self::dot_absvq8d_small_row_f32(
                        rx_row,
                        w_up_q,
                        w_up_s,
                        cb_u8,
                        erow,
                        hidden_dim,
                        group_shift,
                        is_8d16,
                    );
                    write_bf16(
                        expert_hidden,
                        ts * inter_dim + n,
                        Self::apply_clamped_swiglu_f32(gate, up, swiglu_limit),
                    );
                }
            }
        }
        Ok(())
    }

    pub(super) fn k_moe_absvq8d_small_w2_combine_csr(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
        is_8d16: bool,
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 10 && scalars.len() >= 6,
            "moe_absvq8d_w2_combine_csr ABI"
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
        let (ins, outs) = bufs.split_at_mut(9);
        let expert_hidden: &[u8] = ins[0];
        let topk_weights: &[u8] = ins[1];
        let unique_expert_ids: &[u8] = ins[2];
        let csr_offsets: &[u8] = ins[3];
        let sorted_tok_slot: &[u8] = ins[4];
        let num_unique_out: &[u8] = ins[5];
        let w2_q: &[u8] = ins[6];
        let w2_s: &[u8] = ins[7];
        let cb_u8: &[u8] = ins[8];
        let latent_out: &mut [u8] = outs[0];
        let num_unique = read_u32(num_unique_out, 0) as usize;
        let mut rx_all = vec![0.0_f32; num_tokens * topk * hidden_dim];
        for ts in 0..(num_tokens * topk) {
            for ch in 0..n_chunks {
                let mut buf = [0.0_f32; 256];
                for (i, slot) in buf.iter_mut().enumerate() {
                    *slot = read_bf16(expert_hidden, ts * hidden_dim + ch * 256 + i);
                }
                if !pre_rotated {
                    Self::fwht256_in_place_f32(&mut buf);
                }
                rx_all[ts * hidden_dim + ch * 256..ts * hidden_dim + (ch + 1) * 256]
                    .copy_from_slice(&buf);
            }
        }
        let mut acc_out = vec![0.0_f32; num_tokens * latent_dim];
        for u_idx in 0..num_unique {
            let e = read_u32(unique_expert_ids, u_idx) as usize;
            let start = read_u32(csr_offsets, u_idx) as usize;
            let end = read_u32(csr_offsets, u_idx + 1) as usize;
            for p in start..end {
                let ts = read_u32(sorted_tok_slot, p) as usize;
                let t = ts / topk;
                let wt = read_f32(topk_weights, ts);
                let rx_row = &rx_all[ts * hidden_dim..(ts + 1) * hidden_dim];
                for d in 0..latent_dim {
                    let erow = e * latent_dim + d;
                    let dot = Self::dot_absvq8d_small_row_f32(
                        rx_row,
                        w2_q,
                        w2_s,
                        cb_u8,
                        erow,
                        hidden_dim,
                        group_shift,
                        is_8d16,
                    );
                    acc_out[t * latent_dim + d] = dot.mul_add(wt, acc_out[t * latent_dim + d]);
                }
            }
        }
        for (i, &val) in acc_out.iter().enumerate() {
            write_bf16(latent_out, i, val);
        }
        Ok(())
    }
}
