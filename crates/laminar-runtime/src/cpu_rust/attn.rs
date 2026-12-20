//! GQA attention CPU kernels (all BlockIr-backed QK-norm/RoPE/splitk-reduce/sink/sparse/indexer ops run via `eval_block_ir`).

use anyhow::ensure;

use super::{
    RustCpuRuntime, RustCpuScalar, axpy_f32_bf16, axpy_f32_nvfp4, decode_bf16_row_to_f32,
    dot_bf16_f32, dot_f32_nvfp4_row, read_bf16, read_u32, sigmoid_f32, swa_ring_slot, write_bf16,
    write_f32,
};

impl RustCpuRuntime {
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
}
