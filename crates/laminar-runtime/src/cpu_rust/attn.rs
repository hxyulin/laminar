//! Attention, QK-norm/RoPE/KV-append, sparse KV sink, and indexer CPU kernels.

use anyhow::ensure;

use super::{
    E2M1_LUT, FP8_E4M3_LUT, RustCpuRuntime, RustCpuScalar, axpy_f32_bf16, axpy_f32_nvfp4,
    decode_bf16_row_to_f32, dot_bf16_f32, dot_f32, dot_f32_nvfp4_row, f32_to_e2m1, f32_to_fp8_e4m3,
    read_bf16, read_f32, read_i32, read_u32, sigmoid_f32, sum_sq_bf16, swa_ring_slot, write_bf16,
    write_f32,
};

pub(super) fn norm_and_rope_head_bf16(
    head: &mut [u8],
    head_dim: usize,
    pos: usize,
    eps: f32,
    rope_theta: f32,
    use_rope: bool,
    norm_w: Option<&[u8]>,
) {
    let half_d = head_dim / 2;
    let ss = sum_sq_bf16(head, head_dim);
    let inv = 1.0_f32 / (ss / (head_dim as f32) + eps).sqrt();
    for d in 0..half_d {
        let mut x0 = read_bf16(head, d) * inv;
        let mut x1 = read_bf16(head, d + half_d) * inv;
        if let Some(nw) = norm_w {
            x0 *= read_bf16(nw, d);
            x1 *= read_bf16(nw, d + half_d);
        }
        if use_rope {
            let freq =
                (pos as f64) / f64::from(rope_theta).powf((2 * d) as f64 / (head_dim as f64));
            let (sn, cs) = freq.sin_cos();
            let (sn, cs) = (sn as f32, cs as f32);
            let r0 = x0 * cs - x1 * sn;
            let r1 = x1 * cs + x0 * sn;
            x0 = r0;
            x1 = r1;
        }
        write_bf16(head, d, x0);
        write_bf16(head, d + half_d, x1);
    }
}

fn quant_head_nvfp4_unit(src: &[f32], dst_u8: &mut [u8], dst_sc: &mut [u8]) {
    let head_dim = src.len();
    let n_blk = head_dim / 16;
    for b in 0..n_blk {
        let slice = &src[b * 16..(b + 1) * 16];
        let mut amax = 0.0_f32;
        for &v in slice {
            amax = amax.max(v.abs());
        }
        let sc_b = f32_to_fp8_e4m3((amax / 6.0_f32).max(1.0_f32 / 512.0_f32));
        let inv_sc = 1.0_f32 / FP8_E4M3_LUT[usize::from(sc_b)];
        dst_sc[b] = sc_b;
        for j in 0..8 {
            let n0 = f32_to_e2m1(slice[2 * j] * inv_sc);
            let n1 = f32_to_e2m1(slice[2 * j + 1] * inv_sc);
            dst_u8[b * 8 + j] = n0 | (n1 << 4);
        }
    }
}

impl RustCpuRuntime {
    pub(super) fn k_qk_norm_rope_kv_append_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 10,
            "qk_norm_rope_kv_append_bf16 ABI"
        );
        let pos0 = scalars[0].as_usize();
        let n_toks = scalars[1].as_usize();
        let n_q = scalars[2].as_usize();
        let n_kv = scalars[3].as_usize();
        let head_dim = scalars[4].as_usize();
        let eps = scalars[5].as_f32();
        let rope_theta = scalars[6].as_f32();
        let use_rope = scalars[7].as_u32() != 0;
        let kv_cap = scalars[8].as_usize();
        let is_ring = scalars[9].as_u32() != 0;
        let hb = head_dim * 2;

        let (b0, r1) = bufs.split_at_mut(1);
        let (b1, r2) = r1.split_at_mut(1);
        let (b2, r3) = r2.split_at_mut(1);
        let (b3, b4) = r3.split_at_mut(1);
        let q: &mut [u8] = b0[0];
        let k: &mut [u8] = b1[0];
        let v: &[u8] = b2[0];
        let kv_k: &mut [u8] = b3[0];
        let kv_v: &mut [u8] = b4[0];

        for t in 0..n_toks {
            let pos = pos0 + t;
            for h in 0..n_q {
                let off = (t * n_q + h) * hb;
                norm_and_rope_head_bf16(
                    &mut q[off..off + hb],
                    head_dim,
                    pos,
                    eps,
                    rope_theta,
                    use_rope,
                    None,
                );
            }
            let slot = if is_ring {
                swa_ring_slot(pos, kv_cap)
            } else {
                pos
            };
            for h in 0..n_kv {
                let off = (t * n_kv + h) * hb;
                norm_and_rope_head_bf16(
                    &mut k[off..off + hb],
                    head_dim,
                    pos,
                    eps,
                    rope_theta,
                    use_rope,
                    None,
                );
                let dst = (slot * n_kv + h) * hb;
                kv_k[dst..dst + hb].copy_from_slice(&k[off..off + hb]);
                kv_v[dst..dst + hb].copy_from_slice(&v[off..off + hb]);
            }
        }
        Ok(())
    }

    pub(super) fn k_qk_norm_rope_kv_append_bf16_batched(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 10,
            "qk_norm_rope_kv_append_bf16_batched ABI"
        );
        let batch = scalars[0].as_usize();
        let n_q = scalars[1].as_usize();
        let n_kv = scalars[2].as_usize();
        let head_dim = scalars[3].as_usize();
        let eps = scalars[4].as_f32();
        let rope_theta = scalars[5].as_f32();
        let use_rope = scalars[6].as_u32() != 0;
        let kv_cap = scalars[7].as_usize();
        let is_ring = scalars[8].as_u32() != 0;
        let slot_kv_stride = scalars[9].as_usize();
        let hb = head_dim * 2;
        let stride_bytes = slot_kv_stride * 2;

        let (b0, r1) = bufs.split_at_mut(1);
        let (b1, r2) = r1.split_at_mut(1);
        let (b2, r3) = r2.split_at_mut(1);
        let (b3, r4) = r3.split_at_mut(1);
        let (b4, b5) = r4.split_at_mut(1);
        let q: &mut [u8] = b0[0];
        let k: &mut [u8] = b1[0];
        let v: &[u8] = b2[0];
        let kv_k: &mut [u8] = b3[0];
        let kv_v: &mut [u8] = b4[0];
        let pos_ids: &[u8] = b5[0];

        for b in 0..batch {
            let pos = read_u32(pos_ids, b) as usize;
            for h in 0..n_q {
                let off = (b * n_q + h) * hb;
                norm_and_rope_head_bf16(
                    &mut q[off..off + hb],
                    head_dim,
                    pos,
                    eps,
                    rope_theta,
                    use_rope,
                    None,
                );
            }
            let slot = if is_ring {
                swa_ring_slot(pos, kv_cap)
            } else {
                pos
            };
            let base = b * stride_bytes;
            for h in 0..n_kv {
                let off = (b * n_kv + h) * hb;
                norm_and_rope_head_bf16(
                    &mut k[off..off + hb],
                    head_dim,
                    pos,
                    eps,
                    rope_theta,
                    use_rope,
                    None,
                );
                let dst = base + (slot * n_kv + h) * hb;
                kv_k[dst..dst + hb].copy_from_slice(&k[off..off + hb]);
                kv_v[dst..dst + hb].copy_from_slice(&v[off..off + hb]);
            }
        }
        Ok(())
    }

    #[expect(
        clippy::similar_names,
        reason = "Matches kv_k_u8/kv_k_sc/kv_v_u8/kv_v_sc kernel ABI names."
    )]
    pub(super) fn k_qk_norm_kv_append_nvfp4(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 7 && scalars.len() >= 6,
            "qk_norm_kv_append_nvfp4 ABI"
        );
        let pos0 = scalars[0].as_usize();
        let n_toks = scalars[1].as_usize();
        let n_q = scalars[2].as_usize();
        let n_kv = scalars[3].as_usize();
        let head_dim = scalars[4].as_usize();
        let eps = scalars[5].as_f32();
        ensure!(head_dim.is_multiple_of(16), "head_dim % 16 != 0");
        let hb = head_dim * 2;
        let half_d = head_dim / 2;
        let n_blk = head_dim / 16;

        let (b0, r1) = bufs.split_at_mut(1);
        let (b1, r2) = r1.split_at_mut(1);
        let (b2, r3) = r2.split_at_mut(1);
        let (b3, r4) = r3.split_at_mut(1);
        let (b4, r5) = r4.split_at_mut(1);
        let (b5, b6) = r5.split_at_mut(1);
        let q: &mut [u8] = b0[0];
        let k: &mut [u8] = b1[0];
        let v: &[u8] = b2[0];
        let kv_k_u8: &mut [u8] = b3[0];
        let kv_k_sc: &mut [u8] = b4[0];
        let kv_v_u8: &mut [u8] = b5[0];
        let kv_v_sc: &mut [u8] = b6[0];

        let mut tmp_k = vec![0.0_f32; head_dim];
        let mut tmp_v = vec![0.0_f32; head_dim];
        for t in 0..n_toks {
            let pos = pos0 + t;
            for h in 0..n_q {
                let off = (t * n_q + h) * hb;
                let head = &mut q[off..off + hb];
                let inv = 1.0_f32 / (sum_sq_bf16(head, head_dim) / (head_dim as f32) + eps).sqrt();
                for d in 0..head_dim {
                    write_bf16(head, d, read_bf16(head, d) * inv);
                }
            }
            for h in 0..n_kv {
                let off = (t * n_kv + h) * hb;
                let k_head = &mut k[off..off + hb];
                let inv =
                    1.0_f32 / (sum_sq_bf16(k_head, head_dim) / (head_dim as f32) + eps).sqrt();
                for (d, slot) in tmp_k.iter_mut().enumerate().take(head_dim) {
                    let nv = read_bf16(k_head, d) * inv;
                    *slot = nv;
                    write_bf16(k_head, d, nv);
                }
                decode_bf16_row_to_f32(&v[off..off + hb], &mut tmp_v);
                let slot_h = pos * n_kv + h;
                quant_head_nvfp4_unit(
                    &tmp_k,
                    &mut kv_k_u8[slot_h * half_d..(slot_h + 1) * half_d],
                    &mut kv_k_sc[slot_h * n_blk..(slot_h + 1) * n_blk],
                );
                quant_head_nvfp4_unit(
                    &tmp_v,
                    &mut kv_v_u8[slot_h * half_d..(slot_h + 1) * half_d],
                    &mut kv_v_sc[slot_h * n_blk..(slot_h + 1) * n_blk],
                );
            }
        }
        Ok(())
    }

    #[expect(
        clippy::similar_names,
        reason = "Matches kv_k_u8/kv_k_sc/kv_v_u8/kv_v_sc kernel ABI names."
    )]
    pub(super) fn k_qk_norm_kv_append_nvfp4_batched(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 9 && scalars.len() >= 5,
            "qk_norm_kv_append_nvfp4_batched ABI"
        );
        let batch = scalars[0].as_usize();
        let n_q = scalars[1].as_usize();
        let n_kv = scalars[2].as_usize();
        let head_dim = scalars[3].as_usize();
        let eps = scalars[4].as_f32();
        ensure!(head_dim.is_multiple_of(16), "head_dim % 16 != 0");
        let hb = head_dim * 2;
        let half_d = head_dim / 2;
        let n_blk = head_dim / 16;

        let (b0, r1) = bufs.split_at_mut(1);
        let (b1, r2) = r1.split_at_mut(1);
        let (b2, r3) = r2.split_at_mut(1);
        let (b3, r4) = r3.split_at_mut(1);
        let (b4, r5) = r4.split_at_mut(1);
        let (b5, r6) = r5.split_at_mut(1);
        let (b6, r7) = r6.split_at_mut(1);
        let (b7, b8) = r7.split_at_mut(1);
        let q: &mut [u8] = b0[0];
        let k: &mut [u8] = b1[0];
        let v: &[u8] = b2[0];
        let kv_k_u8: &mut [u8] = b3[0];
        let kv_k_sc: &mut [u8] = b4[0];
        let kv_v_u8: &mut [u8] = b5[0];
        let kv_v_sc: &mut [u8] = b6[0];
        let pos_ids: &[u8] = b7[0];
        let slot_tok_offsets: &[u8] = b8[0];

        let mut tmp_k = vec![0.0_f32; head_dim];
        let mut tmp_v = vec![0.0_f32; head_dim];
        for b in 0..batch {
            let tok_slot = (read_u32(slot_tok_offsets, b) + read_u32(pos_ids, b)) as usize;
            for h in 0..n_q {
                let off = (b * n_q + h) * hb;
                let head = &mut q[off..off + hb];
                let inv = 1.0_f32 / (sum_sq_bf16(head, head_dim) / (head_dim as f32) + eps).sqrt();
                for d in 0..head_dim {
                    write_bf16(head, d, read_bf16(head, d) * inv);
                }
            }
            for h in 0..n_kv {
                let off = (b * n_kv + h) * hb;
                let k_head = &mut k[off..off + hb];
                let inv =
                    1.0_f32 / (sum_sq_bf16(k_head, head_dim) / (head_dim as f32) + eps).sqrt();
                for (d, slot) in tmp_k.iter_mut().enumerate().take(head_dim) {
                    let nv = read_bf16(k_head, d) * inv;
                    *slot = nv;
                    write_bf16(k_head, d, nv);
                }
                decode_bf16_row_to_f32(&v[off..off + hb], &mut tmp_v);
                let slot_h = tok_slot * n_kv + h;
                quant_head_nvfp4_unit(
                    &tmp_k,
                    &mut kv_k_u8[slot_h * half_d..(slot_h + 1) * half_d],
                    &mut kv_k_sc[slot_h * n_blk..(slot_h + 1) * n_blk],
                );
                quant_head_nvfp4_unit(
                    &tmp_v,
                    &mut kv_v_u8[slot_h * half_d..(slot_h + 1) * half_d],
                    &mut kv_v_sc[slot_h * n_blk..(slot_h + 1) * n_blk],
                );
            }
        }
        Ok(())
    }

    pub(super) fn k_gqa_attn_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(bufs.len() >= 5 && scalars.len() >= 10, "gqa_attn_bf16 ABI");
        let pos0 = scalars[0].as_usize();
        let n_toks = scalars[1].as_usize();
        let n_q = scalars[2].as_usize();
        let n_kv = scalars[3].as_usize();
        let head_dim = scalars[4].as_usize();
        let scale = scalars[5].as_f32();
        let window = scalars[6].as_usize();
        let kv_cap = scalars[7].as_usize();
        let is_ring = scalars[8].as_u32() != 0;
        let use_gate = scalars[9].as_u32() != 0;
        ensure!(n_q.is_multiple_of(n_kv), "gqa_attn n_q % n_kv != 0");
        let gqa = n_q / n_kv;
        let hb = head_dim * 2;

        let (ins, outs) = bufs.split_at_mut(4);
        let q: &[u8] = ins[0];
        let kv_k: &[u8] = ins[1];
        let kv_v: &[u8] = ins[2];
        let gate: &[u8] = ins[3];
        let out: &mut [u8] = outs[0];
        let total_heads = n_toks * n_q;

        self.pool.parallel_chunks_mut(
            &mut out[..total_heads * hb],
            hb,
            2,
            |lo_h, out_sub, scratch| {
                let (q_f32, acc) = scratch.f32_pair(head_dim, head_dim);
                let count = out_sub.len() / hb;
                for hl in 0..count {
                    let gidx = lo_h + hl;
                    let t = gidx / n_q;
                    let qh = gidx % n_q;
                    let kvh = qh / gqa;
                    let q_pos = pos0 + t;
                    let start_pos = if window > 0 && q_pos + 1 > window {
                        q_pos + 1 - window
                    } else {
                        0
                    };
                    let end_pos = q_pos + 1;
                    let q_off = gidx * hb;
                    decode_bf16_row_to_f32(&q[q_off..q_off + hb], q_f32);

                    // Online softmax pass (single pass over K/V, zero extra allocation).
                    acc.fill(0.0);
                    let mut m_max = f32::NEG_INFINITY;
                    let mut l_sum = 0.0_f32;
                    for p_idx in start_pos..end_pos {
                        let slot = if is_ring {
                            swa_ring_slot(p_idx, kv_cap)
                        } else {
                            p_idx
                        };
                        let kv_off = (slot * n_kv + kvh) * hb;
                        let s = dot_bf16_f32(&kv_k[kv_off..kv_off + hb], q_f32) * scale;
                        let new_m = m_max.max(s);
                        let rescale = if l_sum > 0.0 {
                            (m_max - new_m).exp()
                        } else {
                            0.0
                        };
                        let pw = (s - new_m).exp();
                        if l_sum > 0.0 && new_m > m_max {
                            for v in acc.iter_mut() {
                                *v *= rescale;
                            }
                        }
                        l_sum = l_sum * rescale + pw;
                        m_max = new_m;
                        axpy_f32_bf16(acc, pw, &kv_v[kv_off..kv_off + hb]);
                    }
                    let inv_l = if l_sum > 0.0 { 1.0_f32 / l_sum } else { 0.0 };
                    let dst = &mut out_sub[hl * hb..(hl + 1) * hb];
                    for (d, &av) in acc.iter().enumerate() {
                        let mut val = av * inv_l;
                        if use_gate {
                            val *= sigmoid_f32(read_bf16(gate, gidx * head_dim + d));
                        }
                        write_bf16(dst, d, val);
                    }
                }
            },
        );
        Ok(())
    }

    pub(super) fn k_gqa_attn_bf16_batched(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 10,
            "gqa_attn_bf16_batched ABI"
        );
        let batch = scalars[0].as_usize();
        let n_q = scalars[1].as_usize();
        let n_kv = scalars[2].as_usize();
        let head_dim = scalars[3].as_usize();
        let scale = scalars[4].as_f32();
        let window = scalars[5].as_usize();
        let kv_cap = scalars[6].as_usize();
        let is_ring = scalars[7].as_u32() != 0;
        let use_gate = scalars[8].as_u32() != 0;
        let slot_kv_stride = scalars[9].as_usize();
        let gqa = n_q / n_kv;
        let hb = head_dim * 2;
        let stride_bytes = slot_kv_stride * 2;

        let (ins, tail) = bufs.split_at_mut(4);
        let (out_s, pos_s) = tail.split_at_mut(1);
        let q: &[u8] = ins[0];
        let kv_k: &[u8] = ins[1];
        let kv_v: &[u8] = ins[2];
        let gate: &[u8] = ins[3];
        let out: &mut [u8] = out_s[0];
        let pos_ids: &[u8] = pos_s[0];
        let total_heads = batch * n_q;

        self.pool.parallel_chunks_mut(
            &mut out[..total_heads * hb],
            hb,
            2,
            |lo_h, out_sub, scratch| {
                let (q_f32, acc) = scratch.f32_pair(head_dim, head_dim);
                let count = out_sub.len() / hb;
                for hl in 0..count {
                    let gidx = lo_h + hl;
                    let b = gidx / n_q;
                    let qh = gidx % n_q;
                    let kvh = qh / gqa;
                    let q_pos = read_u32(pos_ids, b) as usize;
                    let start_pos = if window > 0 && q_pos + 1 > window {
                        q_pos + 1 - window
                    } else {
                        0
                    };
                    let end_pos = q_pos + 1;
                    let q_off = gidx * hb;
                    let kv_base = b * stride_bytes;
                    decode_bf16_row_to_f32(&q[q_off..q_off + hb], q_f32);

                    acc.fill(0.0);
                    let mut m_max = f32::NEG_INFINITY;
                    let mut l_sum = 0.0_f32;
                    for p_idx in start_pos..end_pos {
                        let slot = if is_ring {
                            swa_ring_slot(p_idx, kv_cap)
                        } else {
                            p_idx
                        };
                        let kv_off = kv_base + (slot * n_kv + kvh) * hb;
                        let s = dot_bf16_f32(&kv_k[kv_off..kv_off + hb], q_f32) * scale;
                        let new_m = m_max.max(s);
                        let rescale = if l_sum > 0.0 {
                            (m_max - new_m).exp()
                        } else {
                            0.0
                        };
                        let pw = (s - new_m).exp();
                        if l_sum > 0.0 && new_m > m_max {
                            for v in acc.iter_mut() {
                                *v *= rescale;
                            }
                        }
                        l_sum = l_sum * rescale + pw;
                        m_max = new_m;
                        axpy_f32_bf16(acc, pw, &kv_v[kv_off..kv_off + hb]);
                    }
                    let inv_l = if l_sum > 0.0 { 1.0_f32 / l_sum } else { 0.0 };
                    let dst = &mut out_sub[hl * hb..(hl + 1) * hb];
                    for (d, &av) in acc.iter().enumerate() {
                        let mut val = av * inv_l;
                        if use_gate {
                            val *= sigmoid_f32(read_bf16(gate, gidx * head_dim + d));
                        }
                        write_bf16(dst, d, val);
                    }
                }
            },
        );
        Ok(())
    }

    pub(super) fn k_gqa_attn_bf16_splitk(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 10,
            "gqa_attn_bf16_splitk ABI"
        );
        let pos0 = scalars[0].as_usize();
        let n_toks = scalars[1].as_usize();
        let n_q = scalars[2].as_usize();
        let n_kv = scalars[3].as_usize();
        let head_dim = scalars[4].as_usize();
        let scale = scalars[5].as_f32();
        let window = scalars[6].as_usize();
        let kv_cap = scalars[7].as_usize();
        let is_ring = scalars[8].as_u32() != 0;
        let n_splits = scalars[9].as_usize();
        let gqa = n_q / n_kv;
        let hb = head_dim * 2;
        let o_bytes = head_dim * 4;
        let total_slots = n_toks * n_q * n_splits;

        let (ins, outs) = bufs.split_at_mut(3);
        let (po_s, pml_s) = outs.split_at_mut(1);
        let q: &[u8] = ins[0];
        let kv_k: &[u8] = ins[1];
        let kv_v: &[u8] = ins[2];
        let part_o: &mut [u8] = po_s[0];
        let part_ml: &mut [u8] = pml_s[0];

        self.pool.parallel_chunks_mut_2(
            &mut part_o[..total_slots * o_bytes],
            o_bytes,
            &mut part_ml[..total_slots * 8],
            8,
            4,
            |lo_slot, po_sub, pml_sub, scratch| {
                let (q_f32, acc) = scratch.f32_pair(head_dim, head_dim);
                let count = pml_sub.len() / 8;
                for sl in 0..count {
                    let gslot = lo_slot + sl;
                    let sp = gslot % n_splits;
                    let hidx = gslot / n_splits;
                    let t = hidx / n_q;
                    let qh = hidx % n_q;
                    let kvh = qh / gqa;

                    let q_pos = pos0 + t;
                    let start_pos = if window > 0 && q_pos + 1 > window {
                        q_pos + 1 - window
                    } else {
                        0
                    };
                    let end_pos = q_pos + 1;
                    let kv_len = end_pos - start_pos;
                    let chunk = kv_len.div_ceil(n_splits);
                    let s_start = start_pos + sp * chunk;
                    let s_end = end_pos.min(s_start + chunk);

                    let dst_o = &mut po_sub[sl * o_bytes..(sl + 1) * o_bytes];
                    if s_start >= s_end {
                        dst_o.fill(0);
                        write_f32(pml_sub, sl * 2, -1e30);
                        write_f32(pml_sub, sl * 2 + 1, 0.0);
                        continue;
                    }
                    let q_off = hidx * hb;
                    decode_bf16_row_to_f32(&q[q_off..q_off + hb], q_f32);
                    acc.fill(0.0);
                    let mut m_sp = f32::NEG_INFINITY;
                    let mut l_sp = 0.0_f32;
                    for p_idx in s_start..s_end {
                        let slot = if is_ring {
                            swa_ring_slot(p_idx, kv_cap)
                        } else {
                            p_idx
                        };
                        let kv_off = (slot * n_kv + kvh) * hb;
                        let s = dot_bf16_f32(&kv_k[kv_off..kv_off + hb], q_f32) * scale;
                        let new_m = m_sp.max(s);
                        let rescale = if l_sp > 0.0 {
                            (m_sp - new_m).exp()
                        } else {
                            0.0
                        };
                        let pw = (s - new_m).exp();
                        if l_sp > 0.0 && new_m > m_sp {
                            for v in acc.iter_mut() {
                                *v *= rescale;
                            }
                        }
                        l_sp = l_sp * rescale + pw;
                        m_sp = new_m;
                        axpy_f32_bf16(acc, pw, &kv_v[kv_off..kv_off + hb]);
                    }
                    for (d, &av) in acc.iter().enumerate() {
                        write_f32(dst_o, d, av);
                    }
                    write_f32(pml_sub, sl * 2, m_sp);
                    write_f32(pml_sub, sl * 2 + 1, l_sp);
                }
            },
        );
        Ok(())
    }

    #[expect(
        clippy::similar_names,
        clippy::too_many_lines,
        reason = "Batched BF16 Split-K attention kernel (po_s/pml_s/pos_s)."
    )]
    pub(super) fn k_gqa_attn_bf16_batched_splitk(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 10,
            "gqa_attn_bf16_batched_splitk ABI"
        );
        let batch = scalars[0].as_usize();
        let n_q = scalars[1].as_usize();
        let n_kv = scalars[2].as_usize();
        let head_dim = scalars[3].as_usize();
        let scale = scalars[4].as_f32();
        let window = scalars[5].as_usize();
        let kv_cap = scalars[6].as_usize();
        let is_ring = scalars[7].as_u32() != 0;
        let n_splits = scalars[8].as_usize();
        let slot_kv_stride = scalars[9].as_usize();
        let gqa = n_q / n_kv;
        let hb = head_dim * 2;
        let o_bytes = head_dim * 4;
        let stride_bytes = slot_kv_stride * 2;
        let total_slots = batch * n_q * n_splits;

        let (ins, tail) = bufs.split_at_mut(3);
        let (po_s, rest) = tail.split_at_mut(1);
        let (pml_s, pos_s) = rest.split_at_mut(1);
        let q: &[u8] = ins[0];
        let kv_k: &[u8] = ins[1];
        let kv_v: &[u8] = ins[2];
        let part_o: &mut [u8] = po_s[0];
        let part_ml: &mut [u8] = pml_s[0];
        let pos_ids: &[u8] = pos_s[0];

        self.pool.parallel_chunks_mut_2(
            &mut part_o[..total_slots * o_bytes],
            o_bytes,
            &mut part_ml[..total_slots * 8],
            8,
            4,
            |lo_slot, po_sub, pml_sub, scratch| {
                let (q_f32, acc) = scratch.f32_pair(head_dim, head_dim);
                let count = pml_sub.len() / 8;
                for sl in 0..count {
                    let gslot = lo_slot + sl;
                    let sp = gslot % n_splits;
                    let hidx = gslot / n_splits;
                    let b = hidx / n_q;
                    let qh = hidx % n_q;
                    let kvh = qh / gqa;

                    let q_pos = read_u32(pos_ids, b) as usize;
                    let start_pos = if window > 0 && q_pos + 1 > window {
                        q_pos + 1 - window
                    } else {
                        0
                    };
                    let end_pos = q_pos + 1;
                    let kv_len = end_pos - start_pos;
                    let chunk = kv_len.div_ceil(n_splits);
                    let s_start = start_pos + sp * chunk;
                    let s_end = end_pos.min(s_start + chunk);

                    let dst_o = &mut po_sub[sl * o_bytes..(sl + 1) * o_bytes];
                    if s_start >= s_end {
                        dst_o.fill(0);
                        write_f32(pml_sub, sl * 2, -1e30);
                        write_f32(pml_sub, sl * 2 + 1, 0.0);
                        continue;
                    }
                    let q_off = hidx * hb;
                    let kv_base = b * stride_bytes;
                    decode_bf16_row_to_f32(&q[q_off..q_off + hb], q_f32);
                    acc.fill(0.0);
                    let mut m_sp = f32::NEG_INFINITY;
                    let mut l_sp = 0.0_f32;
                    for p_idx in s_start..s_end {
                        let slot = if is_ring {
                            swa_ring_slot(p_idx, kv_cap)
                        } else {
                            p_idx
                        };
                        let kv_off = kv_base + (slot * n_kv + kvh) * hb;
                        let s = dot_bf16_f32(&kv_k[kv_off..kv_off + hb], q_f32) * scale;
                        let new_m = m_sp.max(s);
                        let rescale = if l_sp > 0.0 {
                            (m_sp - new_m).exp()
                        } else {
                            0.0
                        };
                        let pw = (s - new_m).exp();
                        if l_sp > 0.0 && new_m > m_sp {
                            for v in acc.iter_mut() {
                                *v *= rescale;
                            }
                        }
                        l_sp = l_sp * rescale + pw;
                        m_sp = new_m;
                        axpy_f32_bf16(acc, pw, &kv_v[kv_off..kv_off + hb]);
                    }
                    for (d, &av) in acc.iter().enumerate() {
                        write_f32(dst_o, d, av);
                    }
                    write_f32(pml_sub, sl * 2, m_sp);
                    write_f32(pml_sub, sl * 2 + 1, l_sp);
                }
            },
        );
        Ok(())
    }

    #[expect(
        clippy::similar_names,
        reason = "Matches kv_k_u8/kv_k_sc/kv_v_u8/kv_v_sc kernel ABI names."
    )]
    pub(super) fn k_gqa_attn_nvfp4_splitk(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 7 && scalars.len() >= 7,
            "gqa_attn_nvfp4_splitk ABI"
        );
        let pos0 = scalars[0].as_usize();
        let n_toks = scalars[1].as_usize();
        let n_q = scalars[2].as_usize();
        let n_kv = scalars[3].as_usize();
        let head_dim = scalars[4].as_usize();
        let scale = scalars[5].as_f32();
        let n_splits = scalars[6].as_usize();
        ensure!(head_dim.is_multiple_of(16), "head_dim % 16 != 0");
        let gqa = n_q / n_kv;
        let hb = head_dim * 2;
        let half_d = head_dim / 2;
        let n_blk = head_dim / 16;
        let o_bytes = head_dim * 4;
        let total_slots = n_toks * n_q * n_splits;

        let (ins, outs) = bufs.split_at_mut(5);
        let (po_s, pml_s) = outs.split_at_mut(1);
        let q: &[u8] = ins[0];
        let kv_k_u8: &[u8] = ins[1];
        let kv_k_sc: &[u8] = ins[2];
        let kv_v_u8: &[u8] = ins[3];
        let kv_v_sc: &[u8] = ins[4];
        let part_o: &mut [u8] = po_s[0];
        let part_ml: &mut [u8] = pml_s[0];

        self.pool.parallel_chunks_mut_2(
            &mut part_o[..total_slots * o_bytes],
            o_bytes,
            &mut part_ml[..total_slots * 8],
            8,
            4,
            |lo_slot, po_sub, pml_sub, scratch| {
                let (q_f32, acc) = scratch.f32_pair(head_dim, head_dim);
                let count = pml_sub.len() / 8;
                for sl in 0..count {
                    let gslot = lo_slot + sl;
                    let sp = gslot % n_splits;
                    let hidx = gslot / n_splits;
                    let t = hidx / n_q;
                    let qh = hidx % n_q;
                    let kvh = qh / gqa;
                    let end_pos = pos0 + t + 1;
                    let chunk = end_pos.div_ceil(n_splits);
                    let s_start = sp * chunk;
                    let s_end = end_pos.min(s_start + chunk);

                    let dst_o = &mut po_sub[sl * o_bytes..(sl + 1) * o_bytes];
                    if s_start >= s_end {
                        dst_o.fill(0);
                        write_f32(pml_sub, sl * 2, -1e30);
                        write_f32(pml_sub, sl * 2 + 1, 0.0);
                        continue;
                    }
                    let q_off = hidx * hb;
                    decode_bf16_row_to_f32(&q[q_off..q_off + hb], q_f32);
                    acc.fill(0.0);
                    let mut m_sp = f32::NEG_INFINITY;
                    let mut l_sp = 0.0_f32;
                    for p_idx in s_start..s_end {
                        let slot_h = p_idx * n_kv + kvh;
                        let dot = dot_f32_nvfp4_row(
                            q_f32,
                            &kv_k_u8[slot_h * half_d..(slot_h + 1) * half_d],
                            &kv_k_sc[slot_h * n_blk..(slot_h + 1) * n_blk],
                        );
                        let s = dot * scale;
                        let new_m = m_sp.max(s);
                        let rescale = if l_sp > 0.0 {
                            (m_sp - new_m).exp()
                        } else {
                            0.0
                        };
                        let pw = (s - new_m).exp();
                        if l_sp > 0.0 && new_m > m_sp {
                            for v in acc.iter_mut() {
                                *v *= rescale;
                            }
                        }
                        l_sp = l_sp * rescale + pw;
                        m_sp = new_m;
                        axpy_f32_nvfp4(
                            acc,
                            pw,
                            &kv_v_u8[slot_h * half_d..(slot_h + 1) * half_d],
                            &kv_v_sc[slot_h * n_blk..(slot_h + 1) * n_blk],
                        );
                    }
                    for (d, &av) in acc.iter().enumerate() {
                        write_f32(dst_o, d, av);
                    }
                    write_f32(pml_sub, sl * 2, m_sp);
                    write_f32(pml_sub, sl * 2 + 1, l_sp);
                }
            },
        );
        Ok(())
    }

    #[expect(
        clippy::similar_names,
        clippy::too_many_lines,
        reason = "Batched NVFP4 Split-K attention kernel (kv_k_*/kv_v_*/po_s/pml_s/pos_s)."
    )]
    pub(super) fn k_gqa_attn_nvfp4_splitk_batched(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 9 && scalars.len() >= 6,
            "gqa_attn_nvfp4_splitk_batched ABI"
        );
        let batch = scalars[0].as_usize();
        let n_q = scalars[1].as_usize();
        let n_kv = scalars[2].as_usize();
        let head_dim = scalars[3].as_usize();
        let scale = scalars[4].as_f32();
        let n_splits = scalars[5].as_usize();
        ensure!(head_dim.is_multiple_of(16), "head_dim % 16 != 0");
        let gqa = n_q / n_kv;
        let hb = head_dim * 2;
        let half_d = head_dim / 2;
        let n_blk = head_dim / 16;
        let o_bytes = head_dim * 4;
        let total_slots = batch * n_q * n_splits;

        let (ins, tail) = bufs.split_at_mut(5);
        let (po_s, r1) = tail.split_at_mut(1);
        let (pml_s, r2) = r1.split_at_mut(1);
        let (pos_s, off_s) = r2.split_at_mut(1);
        let q: &[u8] = ins[0];
        let kv_k_u8: &[u8] = ins[1];
        let kv_k_sc: &[u8] = ins[2];
        let kv_v_u8: &[u8] = ins[3];
        let kv_v_sc: &[u8] = ins[4];
        let part_o: &mut [u8] = po_s[0];
        let part_ml: &mut [u8] = pml_s[0];
        let pos_ids: &[u8] = pos_s[0];
        let slot_tok_offsets: &[u8] = off_s[0];

        self.pool.parallel_chunks_mut_2(
            &mut part_o[..total_slots * o_bytes],
            o_bytes,
            &mut part_ml[..total_slots * 8],
            8,
            4,
            |lo_slot, po_sub, pml_sub, scratch| {
                let (q_f32, acc) = scratch.f32_pair(head_dim, head_dim);
                let count = pml_sub.len() / 8;
                for sl in 0..count {
                    let gslot = lo_slot + sl;
                    let sp = gslot % n_splits;
                    let hidx = gslot / n_splits;
                    let b = hidx / n_q;
                    let qh = hidx % n_q;
                    let kvh = qh / gqa;
                    let tok_base = read_u32(slot_tok_offsets, b) as usize;
                    let end_pos = read_u32(pos_ids, b) as usize + 1;
                    let chunk = end_pos.div_ceil(n_splits);
                    let s_start = sp * chunk;
                    let s_end = end_pos.min(s_start + chunk);

                    let dst_o = &mut po_sub[sl * o_bytes..(sl + 1) * o_bytes];
                    if s_start >= s_end {
                        dst_o.fill(0);
                        write_f32(pml_sub, sl * 2, -1e30);
                        write_f32(pml_sub, sl * 2 + 1, 0.0);
                        continue;
                    }
                    let q_off = hidx * hb;
                    decode_bf16_row_to_f32(&q[q_off..q_off + hb], q_f32);
                    acc.fill(0.0);
                    let mut m_sp = f32::NEG_INFINITY;
                    let mut l_sp = 0.0_f32;
                    for p_idx in s_start..s_end {
                        let slot_h = (tok_base + p_idx) * n_kv + kvh;
                        let dot = dot_f32_nvfp4_row(
                            q_f32,
                            &kv_k_u8[slot_h * half_d..(slot_h + 1) * half_d],
                            &kv_k_sc[slot_h * n_blk..(slot_h + 1) * n_blk],
                        );
                        let s = dot * scale;
                        let new_m = m_sp.max(s);
                        let rescale = if l_sp > 0.0 {
                            (m_sp - new_m).exp()
                        } else {
                            0.0
                        };
                        let pw = (s - new_m).exp();
                        if l_sp > 0.0 && new_m > m_sp {
                            for v in acc.iter_mut() {
                                *v *= rescale;
                            }
                        }
                        l_sp = l_sp * rescale + pw;
                        m_sp = new_m;
                        axpy_f32_nvfp4(
                            acc,
                            pw,
                            &kv_v_u8[slot_h * half_d..(slot_h + 1) * half_d],
                            &kv_v_sc[slot_h * n_blk..(slot_h + 1) * n_blk],
                        );
                    }
                    for (d, &av) in acc.iter().enumerate() {
                        write_f32(dst_o, d, av);
                    }
                    write_f32(pml_sub, sl * 2, m_sp);
                    write_f32(pml_sub, sl * 2 + 1, l_sp);
                }
            },
        );
        Ok(())
    }

    pub(super) fn k_gqa_attn_splitk_reduce(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 5,
            "gqa_attn_splitk_reduce ABI"
        );
        let n_toks = scalars[0].as_usize();
        let n_q = scalars[1].as_usize();
        let head_dim = scalars[2].as_usize();
        let n_splits = scalars[3].as_usize();
        let use_gate = scalars[4].as_u32() != 0;
        let hb = head_dim * 2;
        let total_heads = n_toks * n_q;

        let (ins, outs) = bufs.split_at_mut(3);
        let part_o: &[u8] = ins[0];
        let part_ml: &[u8] = ins[1];
        let gate: &[u8] = ins[2];
        let out: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut out[..total_heads * hb],
            hb,
            4,
            |lo_h, out_sub, scratch| {
                let acc = scratch.f32_slice(head_dim);
                let count = out_sub.len() / hb;
                for hl in 0..count {
                    let hidx = lo_h + hl;
                    let base = hidx * n_splits;
                    let mut m_max = f32::NEG_INFINITY;
                    for sp in 0..n_splits {
                        let l_sp = read_f32(part_ml, (base + sp) * 2 + 1);
                        if l_sp > 0.0 {
                            m_max = m_max.max(read_f32(part_ml, (base + sp) * 2));
                        }
                    }
                    acc.fill(0.0);
                    let mut l_tot = 0.0_f32;
                    for sp in 0..n_splits {
                        let l_sp = read_f32(part_ml, (base + sp) * 2 + 1);
                        if l_sp > 0.0 {
                            let w = (read_f32(part_ml, (base + sp) * 2) - m_max).exp();
                            l_tot += l_sp * w;
                            let po_off = (base + sp) * head_dim;
                            for (d, slot) in acc.iter_mut().enumerate() {
                                *slot += read_f32(part_o, po_off + d) * w;
                            }
                        }
                    }
                    let inv_l = if l_tot > 0.0 { 1.0_f32 / l_tot } else { 0.0 };
                    let dst = &mut out_sub[hl * hb..(hl + 1) * hb];
                    for (d, &av) in acc.iter().enumerate() {
                        let mut val = av * inv_l;
                        if use_gate {
                            val *= sigmoid_f32(read_bf16(gate, hidx * head_dim + d));
                        }
                        write_bf16(dst, d, val);
                    }
                }
            },
        );
        Ok(())
    }

    pub(super) fn k_gqa_attn_sink_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 10,
            "gqa_attn_sink_bf16 ABI"
        );
        let pos0 = scalars[0].as_usize();
        let n_toks = scalars[1].as_usize();
        let n_q_heads = scalars[2].as_usize();
        let n_kv_heads = scalars[3].as_usize();
        let head_dim = scalars[4].as_usize();
        let kv_cap = scalars[5].as_usize();
        let window = scalars[6].as_usize();
        let is_ring = scalars[7].as_u32() != 0;
        let scale = scalars[8].as_f32();
        let softcap = scalars[9].as_f32();
        if n_toks == 0 || n_q_heads == 0 || n_kv_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let gqa = n_q_heads / n_kv_heads;
        let (ins, outs) = bufs.split_at_mut(4);
        let q: &[u8] = ins[0];
        let k_cache: &[u8] = ins[1];
        let v_cache: &[u8] = ins[2];
        let sinks: &[u8] = ins[3];
        let out: &mut [u8] = outs[0];
        ensure!(
            q.len() >= n_toks * n_q_heads * head_dim * 2
                && k_cache.len() >= kv_cap * n_kv_heads * head_dim * 2
                && v_cache.len() >= kv_cap * n_kv_heads * head_dim * 2
                && sinks.len() >= n_q_heads * 4
                && out.len() >= n_toks * n_q_heads * head_dim * 2,
            "gqa_attn_sink_bf16 buffer too small"
        );
        let mut acc = vec![0.0_f32; head_dim];
        for t in 0..n_toks {
            let q_pos = pos0 + t;
            let end_pos = q_pos + 1;
            let start_pos = if window > 0 && end_pos > window {
                end_pos - window
            } else {
                0
            };
            for qh in 0..n_q_heads {
                let kvh = qh / gqa;
                let q_base = (t * n_q_heads + qh) * head_dim;
                let mut m_run = read_f32(sinks, qh);
                let mut l_run = 1.0_f32;
                acc.fill(0.0_f32);
                for p in start_pos..end_pos {
                    let slot = if is_ring { p % kv_cap } else { p };
                    let kv_base = (slot * n_kv_heads + kvh) * head_dim;
                    let mut dot = 0.0_f32;
                    for d in 0..head_dim {
                        dot =
                            read_bf16(q, q_base + d).mul_add(read_bf16(k_cache, kv_base + d), dot);
                    }
                    let raw = dot * scale;
                    let logit = if softcap > 0.0_f32 {
                        softcap * (raw / softcap).tanh()
                    } else {
                        raw
                    };
                    let m_new = m_run.max(logit);
                    let alpha = (m_run - m_new).exp();
                    let prob = (logit - m_new).exp();
                    l_run = l_run.mul_add(alpha, prob);
                    for (d, a_slot) in acc.iter_mut().enumerate().take(head_dim) {
                        *a_slot = prob.mul_add(read_bf16(v_cache, kv_base + d), *a_slot * alpha);
                    }
                    m_run = m_new;
                }
                let inv_l = 1.0_f32 / l_run;
                for (d, &a_val) in acc.iter().enumerate().take(head_dim) {
                    write_bf16(out, q_base + d, a_val * inv_l);
                }
            }
        }
        Ok(())
    }

    pub(super) fn k_sparse_kv_attn_sink_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 5 && scalars.len() >= 6,
            "sparse_kv_attn_sink_bf16 ABI"
        );
        let n_tokens = scalars[0].as_usize();
        let n_heads = scalars[1].as_usize();
        let head_dim = scalars[2].as_usize();
        let kv_len = scalars[3].as_usize();
        let max_k = scalars[4].as_usize();
        let softmax_scale = scalars[5].as_f32();
        if n_tokens == 0 || n_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(4);
        let q: &[u8] = ins[0];
        let kv: &[u8] = ins[1];
        let topk_idxs: &[u8] = ins[2];
        let attn_sink: &[u8] = ins[3];
        let out: &mut [u8] = outs[0];
        ensure!(
            q.len() >= n_tokens * n_heads * head_dim * 2
                && kv.len() >= kv_len * head_dim * 2
                && topk_idxs.len() >= n_tokens * max_k * 4
                && attn_sink.len() >= n_heads * 4
                && out.len() >= n_tokens * n_heads * head_dim * 2,
            "sparse_kv_attn_sink_bf16 buffer too small"
        );
        let mut acc = vec![0.0_f32; head_dim];
        for t in 0..n_tokens {
            for h in 0..n_heads {
                let q_base = (t * n_heads + h) * head_dim;
                let mut max_score = -1e30_f32;
                let mut sum_exp = 0.0_f32;
                let mut valid_cnt = 0usize;
                acc.fill(0.0_f32);
                for j in 0..max_k {
                    let raw = read_u32(topk_idxs, t * max_k + j).cast_signed();
                    if let Ok(idx) = usize::try_from(raw)
                        && idx < kv_len
                    {
                        valid_cnt += 1;
                        let kv_base = idx * head_dim;
                        let mut dot = 0.0_f32;
                        for d in 0..head_dim {
                            dot = read_bf16(q, q_base + d).mul_add(read_bf16(kv, kv_base + d), dot);
                        }
                        let score = dot * softmax_scale;
                        let new_max = max_score.max(score);
                        let alpha = (max_score - new_max).exp();
                        let prob = (score - new_max).exp();
                        sum_exp = sum_exp.mul_add(alpha, prob);
                        max_score = new_max;
                        for (d, a_slot) in acc.iter_mut().enumerate().take(head_dim) {
                            *a_slot = prob.mul_add(read_bf16(kv, kv_base + d), *a_slot * alpha);
                        }
                    }
                }
                let inv_denom = if valid_cnt > 0 {
                    let sink = read_f32(attn_sink, h);
                    let m_final = max_score.max(sink);
                    let scale_prev = (max_score - m_final).exp();
                    let sink_exp = (sink - m_final).exp();
                    scale_prev / sum_exp.mul_add(scale_prev, sink_exp)
                } else {
                    0.0_f32
                };
                for (d, &a_val) in acc.iter().enumerate().take(head_dim) {
                    write_bf16(out, q_base + d, a_val * inv_denom);
                }
            }
        }
        Ok(())
    }

    pub(super) fn k_indexer_score_bf16(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 4,
            "indexer_score_bf16 ABI"
        );
        let n_tokens = scalars[0].as_usize();
        let n_heads = scalars[1].as_usize();
        let head_dim = scalars[2].as_usize();
        let kv_len = scalars[3].as_usize();
        if n_tokens == 0 || kv_len == 0 {
            return Ok(());
        }
        let (ins, outs) = bufs.split_at_mut(3);
        let q: &[u8] = ins[0];
        let k: &[u8] = ins[1];
        let weights: &[u8] = ins[2];
        let scores_out: &mut [u8] = outs[0];
        ensure!(
            q.len() >= n_tokens * n_heads * head_dim * 2
                && k.len() >= kv_len * head_dim * 2
                && weights.len() >= n_tokens * n_heads * 4
                && scores_out.len() >= n_tokens * kv_len * 4,
            "indexer_score_bf16 buffer too small"
        );
        for t in 0..n_tokens {
            for s in 0..kv_len {
                let mut total = 0.0_f32;
                for h in 0..n_heads {
                    let q_base = (t * n_heads + h) * head_dim;
                    let mut dot = 0.0_f32;
                    for d in 0..head_dim {
                        dot = read_bf16(q, q_base + d).mul_add(read_bf16(k, s * head_dim + d), dot);
                    }
                    total = dot
                        .max(0.0_f32)
                        .mul_add(read_f32(weights, t * n_heads + h), total);
                }
                write_f32(scores_out, t * kv_len + s, total);
            }
        }
        Ok(())
    }

    pub(super) fn k_sparse_kv_attn_sink_nvfp4(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 6,
            "sparse_kv_attn_sink_nvfp4 ABI"
        );
        let n_tokens = scalars[0].as_usize();
        let n_heads = scalars[1].as_usize();
        let head_dim = scalars[2].as_usize();
        let kv_len = scalars[3].as_usize();
        let max_k = scalars[4].as_usize();
        let softmax_scale = scalars[5].as_f32();
        if n_tokens == 0 || n_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let row_q = head_dim / 2;
        let row_s = head_dim / 16;
        let (ins, outs) = bufs.split_at_mut(5);
        let q: &[u8] = ins[0];
        let kv_q: &[u8] = ins[1];
        let kv_s: &[u8] = ins[2];
        let topk_idxs: &[u8] = ins[3];
        let attn_sink: &[u8] = ins[4];
        let out: &mut [u8] = outs[0];
        let mut q_row = vec![0.0_f32; head_dim];
        let mut kv_row = vec![0.0_f32; head_dim];
        let mut acc = vec![0.0_f32; head_dim];
        for t in 0..n_tokens {
            for h in 0..n_heads {
                let q_base = (t * n_heads + h) * head_dim;
                for (d, slot) in q_row.iter_mut().enumerate().take(head_dim) {
                    *slot = read_bf16(q, q_base + d);
                }
                let mut m = read_f32(attn_sink, h);
                let mut l = 1.0_f32;
                acc.fill(0.0_f32);
                for k_slot in 0..max_k {
                    let ki = read_i32(topk_idxs, t * max_k + k_slot);
                    let Ok(kv_idx) = usize::try_from(ki) else {
                        continue;
                    };
                    if kv_idx >= kv_len {
                        continue;
                    }
                    let q_slice = &kv_q[kv_idx * row_q..(kv_idx + 1) * row_q];
                    let s_slice = &kv_s[kv_idx * row_s..(kv_idx + 1) * row_s];
                    for b in 0..row_s {
                        let sc = FP8_E4M3_LUT[usize::from(s_slice[b])];
                        for j in 0..8 {
                            let byte = q_slice[b * 8 + j];
                            kv_row[b * 16 + 2 * j] = E2M1_LUT[usize::from(byte & 0x0F)] * sc;
                            kv_row[b * 16 + 2 * j + 1] = E2M1_LUT[usize::from(byte >> 4)] * sc;
                        }
                    }
                    let score = dot_f32(&q_row, &kv_row) * softmax_scale;
                    let m_new = m.max(score);
                    let alpha = (m - m_new).exp();
                    let p = (score - m_new).exp();
                    for d in 0..head_dim {
                        acc[d] = acc[d] * alpha + p * kv_row[d];
                    }
                    l = l * alpha + p;
                    m = m_new;
                }
                let inv_l = 1.0_f32 / l;
                for (d, &val) in acc.iter().enumerate().take(head_dim) {
                    write_bf16(out, q_base + d, val * inv_l);
                }
            }
        }
        Ok(())
    }
}
