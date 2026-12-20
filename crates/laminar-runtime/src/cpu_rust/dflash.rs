//! DFlash-2 draft, attention, top-k, selector, tap-packing, and sampler CPU kernels.

use anyhow::ensure;

use super::{
    RustCpuRuntime, RustCpuScalar, attn::norm_and_rope_head_bf16, axpy_f32_bf16,
    decode_bf16_row_to_f32, dot_bf16_f32, dot_f32, read_bf16, read_f32, read_u32, swa_ring_slot,
    write_bf16, write_f32, write_u32,
};

impl RustCpuRuntime {
    pub(super) fn k_dflash_qk_norm_rope_kv_append(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 7 && scalars.len() >= 10,
            "dflash_qk_norm_rope_kv_append ABI"
        );
        let pos0 = scalars[0].as_usize();
        let n_toks = scalars[1].as_usize();
        let n_q = scalars[2].as_usize();
        let n_kv = scalars[3].as_usize();
        let head_dim = scalars[4].as_usize();
        let eps = scalars[5].as_f32();
        let rope_theta = scalars[6].as_f32();
        let kv_cap = scalars[7].as_usize();
        let do_q = scalars[8].as_u32() != 0;
        let write_kv = scalars[9].as_u32() != 0;
        let hb = head_dim * 2;

        let (b0, r1) = bufs.split_at_mut(1);
        let (b1, r2) = r1.split_at_mut(1);
        let (b24, r5) = r2.split_at_mut(3);
        let (b5, b6) = r5.split_at_mut(1);
        let q: &mut [u8] = b0[0];
        let k: &mut [u8] = b1[0];
        let v: &[u8] = b24[0];
        let q_norm_w: &[u8] = b24[1];
        let k_norm_w: &[u8] = b24[2];
        let kv_k: &mut [u8] = b5[0];
        let kv_v: &mut [u8] = b6[0];

        for t in 0..n_toks {
            let pos = pos0 + t;
            if do_q {
                for h in 0..n_q {
                    let off = (t * n_q + h) * hb;
                    norm_and_rope_head_bf16(
                        &mut q[off..off + hb],
                        head_dim,
                        pos,
                        eps,
                        rope_theta,
                        true,
                        Some(q_norm_w),
                    );
                }
            }
            let slot = swa_ring_slot(pos, kv_cap);
            for h in 0..n_kv {
                let off = (t * n_kv + h) * hb;
                norm_and_rope_head_bf16(
                    &mut k[off..off + hb],
                    head_dim,
                    pos,
                    eps,
                    rope_theta,
                    true,
                    Some(k_norm_w),
                );
                if write_kv {
                    let dst = (slot * n_kv + h) * hb;
                    kv_k[dst..dst + hb].copy_from_slice(&k[off..off + hb]);
                    kv_v[dst..dst + hb].copy_from_slice(&v[off..off + hb]);
                }
            }
        }
        Ok(())
    }

    pub(super) fn k_dflash_conv_apply(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 4 && scalars.len() >= 4,
            "dflash_conv_apply ABI"
        );
        let block_len = scalars[0].as_usize();
        let hidden = scalars[1].as_usize();
        let group_size = scalars[2].as_usize();
        let side = scalars[3].as_usize();
        ensure!(
            group_size > 0 && hidden.is_multiple_of(group_size),
            "dflash_conv_apply invalid group_size"
        );
        let num_groups = hidden / group_size;
        let b_base = (side * 2) * hidden;
        let row_bytes = hidden * 2;

        let (ins, outs) = bufs.split_at_mut(3);
        let x: &[u8] = ins[0];
        let base_k: &[u8] = ins[1];
        let delta: &[u8] = ins[2];
        let y: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut y[..block_len * row_bytes],
            row_bytes,
            2,
            |lo_r, y_sub, _| {
                let n_r = y_sub.len() / row_bytes;
                for rl in 0..n_r {
                    let r = lo_r + rl;
                    let d_base = (r * 4 + side * 2) * num_groups;
                    let y_row = &mut y_sub[rl * row_bytes..(rl + 1) * row_bytes];
                    for c in 0..hidden {
                        let g = c / group_size;
                        let c0 = read_bf16(base_k, b_base + c) + read_bf16(delta, d_base + g);
                        let c1 = read_bf16(base_k, b_base + hidden + c)
                            + read_bf16(delta, d_base + num_groups + g);
                        let mut acc = c0 * read_bf16(x, r * hidden + c);
                        if r > 0 {
                            acc += c1 * read_bf16(x, (r - 1) * hidden + c);
                        }
                        write_bf16(y_row, c, acc);
                    }
                }
            },
        );
        Ok(())
    }

    pub(super) fn k_dflash_attn_bf16(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 8,
            "dflash_attn_bf16 ABI"
        );
        let ctx_len = scalars[0].as_usize();
        let blk_len = scalars[1].as_usize();
        let n_q = scalars[2].as_usize();
        let n_kv = scalars[3].as_usize();
        let head_dim = scalars[4].as_usize();
        let scale = scalars[5].as_f32();
        let window = scalars[6].as_usize();
        let kv_cap = scalars[7].as_usize();
        let gqa = n_q / n_kv;
        let hb = head_dim * 2;
        let total_heads = blk_len * n_q;

        let (ins, outs) = bufs.split_at_mut(5);
        let q: &[u8] = ins[0];
        let k_blk: &[u8] = ins[1];
        let v_blk: &[u8] = ins[2];
        let kv_k: &[u8] = ins[3];
        let kv_v: &[u8] = ins[4];
        let out: &mut [u8] = outs[0];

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
                    let q_pos = ctx_len + t;
                    let ctx_start = (q_pos + 1).saturating_sub(window);
                    let q_off = gidx * hb;
                    decode_bf16_row_to_f32(&q[q_off..q_off + hb], q_f32);

                    acc.fill(0.0);
                    let mut m_max = f32::NEG_INFINITY;
                    let mut l_sum = 0.0_f32;
                    for p_idx in ctx_start..ctx_len {
                        let slot = swa_ring_slot(p_idx, kv_cap);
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
                    for b_idx in 0..blk_len {
                        let kv_off = (b_idx * n_kv + kvh) * hb;
                        let s = dot_bf16_f32(&k_blk[kv_off..kv_off + hb], q_f32) * scale;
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
                        axpy_f32_bf16(acc, pw, &v_blk[kv_off..kv_off + hb]);
                    }
                    let inv_l = if l_sum > 0.0 { 1.0_f32 / l_sum } else { 0.0 };
                    let dst = &mut out_sub[hl * hb..(hl + 1) * hb];
                    for (d, &av) in acc.iter().enumerate() {
                        write_bf16(dst, d, av * inv_l);
                    }
                }
            },
        );
        Ok(())
    }

    pub(super) fn k_dflash_topk_vocab(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 3 && scalars.len() >= 3,
            "dflash_topk_vocab ABI"
        );
        let n_rows = scalars[0].as_usize();
        let vocab = scalars[1].as_usize();
        let k_top = scalars[2].as_usize();
        let row_out_bytes = k_top * 4;

        let (ins, outs) = bufs.split_at_mut(1);
        let (ids_s, vals_s) = outs.split_at_mut(1);
        let logits: &[u8] = ins[0];
        let top_ids: &mut [u8] = ids_s[0];
        let top_vals: &mut [u8] = vals_s[0];

        self.pool.parallel_chunks_mut_2(
            &mut top_ids[..n_rows * row_out_bytes],
            row_out_bytes,
            &mut top_vals[..n_rows * row_out_bytes],
            row_out_bytes,
            1,
            |lo_r, ids_sub, vals_sub, _| {
                let count = ids_sub.len() / row_out_bytes;
                let mut best: Vec<(f32, u32)> = Vec::with_capacity(k_top + 1);
                for rl in 0..count {
                    let r = lo_r + rl;
                    best.clear();
                    for v in 0..vocab {
                        let val = read_f32(logits, r * vocab + v);
                        let id = v as u32;
                        let better_than_last = best.len() < k_top
                            || best.last().is_some_and(|&(lv, lid)| {
                                val.total_cmp(&lv).is_gt()
                                    || (val.to_bits() == lv.to_bits() && id < lid)
                            });
                        if better_than_last {
                            let pos = best.partition_point(|&(bv, bid)| {
                                bv.total_cmp(&val).is_gt()
                                    || (bv.to_bits() == val.to_bits() && bid < id)
                            });
                            best.insert(pos, (val, id));
                            if best.len() > k_top {
                                best.pop();
                            }
                        }
                    }
                    let id_row = &mut ids_sub[rl * row_out_bytes..(rl + 1) * row_out_bytes];
                    let val_row = &mut vals_sub[rl * row_out_bytes..(rl + 1) * row_out_bytes];
                    for (j, &(val, id)) in best.iter().enumerate() {
                        write_u32(id_row, j, id);
                        write_f32(val_row, j, val);
                    }
                }
            },
        );
        Ok(())
    }

    pub(super) fn k_dflash_selector_score(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 4,
            "dflash_selector_score ABI"
        );
        let anchor_tok = scalars[0].as_u32();
        let n_slots = scalars[1].as_usize();
        let top_k = scalars[2].as_usize();
        let rank = scalars[3].as_usize();
        let slot_bytes = top_k * top_k * 4;

        let (ins, outs) = bufs.split_at_mut(5);
        let cand_ids: &[u8] = ins[0];
        let unary_logits: &[u8] = ins[1];
        let h_proj: &[u8] = ins[2];
        let pred_cb: &[u8] = ins[3];
        let succ_cb: &[u8] = ins[4];
        let scores_out: &mut [u8] = outs[0];

        self.pool.parallel_chunks_mut(
            &mut scores_out[..n_slots * slot_bytes],
            slot_bytes,
            1,
            |lo_e, out_sub, scratch| {
                let (ph_buf, sv_buf) = scratch.f32_pair(rank, rank);
                let count = out_sub.len() / slot_bytes;
                for el in 0..count {
                    let e = lo_e + el;
                    let dst = &mut out_sub[el * slot_bytes..(el + 1) * slot_bytes];
                    dst.fill(0);
                    let p_limit = if e == 0 { 1 } else { top_k };
                    for p_idx in 0..p_limit {
                        let pred_tok = if e == 0 {
                            anchor_tok as usize
                        } else {
                            read_u32(cand_ids, (e - 1) * top_k + p_idx) as usize
                        };
                        for (d, slot) in ph_buf.iter_mut().enumerate() {
                            *slot = read_bf16(pred_cb, pred_tok * rank + d)
                                * read_bf16(h_proj, e * rank + d);
                        }
                        for c in 0..top_k {
                            let succ_tok = read_u32(cand_ids, e * top_k + c) as usize;
                            decode_bf16_row_to_f32(
                                &succ_cb[succ_tok * rank * 2..(succ_tok + 1) * rank * 2],
                                sv_buf,
                            );
                            let dot = dot_f32(ph_buf, sv_buf);
                            let val = read_f32(unary_logits, e * top_k + c) + dot;
                            write_f32(dst, p_idx * top_k + c, val);
                        }
                    }
                }
            },
        );
        Ok(())
    }

    pub(super) fn k_dflash_pack_taps(
        &self,
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 6 && scalars.len() >= 2,
            "dflash_pack_taps ABI"
        );
        let n_toks = scalars[0].as_usize();
        let hidden = scalars[1].as_usize();
        let hb = hidden * 2;
        let row_packed_bytes = 5 * hb;

        let (ins, outs) = bufs.split_at_mut(5);
        let packed: &mut [u8] = outs[0];
        let taps: [&[u8]; 5] = [ins[0], ins[1], ins[2], ins[3], ins[4]];

        self.pool.parallel_chunks_mut(
            &mut packed[..n_toks * row_packed_bytes],
            row_packed_bytes,
            2,
            |lo_t, out_sub, _| {
                let count = out_sub.len() / row_packed_bytes;
                for tl in 0..count {
                    let t = lo_t + tl;
                    for (tap_i, tap) in taps.iter().enumerate() {
                        let dst_off = tl * row_packed_bytes + tap_i * hb;
                        let src_off = t * hb;
                        out_sub[dst_off..dst_off + hb].copy_from_slice(&tap[src_off..src_off + hb]);
                    }
                }
            },
        );
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "Implements exact greedy, top-k, top-p, min-p, and coupled rejection verification/sampling."
    )]
    pub(super) fn k_sample_topkp_dflash_f32(
        bufs: &mut [&mut [u8]],
        scalars: &[RustCpuScalar],
    ) -> anyhow::Result<()> {
        ensure!(
            bufs.len() >= 8 && scalars.len() >= 8,
            "sample_topkp_dflash_f32 ABI"
        );
        let blk_size = scalars[0].as_usize();
        let n_slots = scalars[1].as_usize();
        let vocab = scalars[2].as_usize();
        let k_cand = scalars[3].as_usize();
        let temperature = f64::from(scalars[4].as_f32());
        let top_k = scalars[5].as_usize();
        let top_p = f64::from(scalars[6].as_f32());
        let min_p = f64::from(scalars[7].as_f32());

        let (ins, outs) = bufs.split_at_mut(5);
        let (acc_s, r1) = outs.split_at_mut(1);
        let (corr_s, bonus_s) = r1.split_at_mut(1);
        let logits: &[u8] = ins[0];
        let cand_ids: &[u8] = ins[1];
        let draft_toks: &[u8] = ins[2];
        let q_rows: &[u8] = ins[3];
        let rng_u: &[u8] = ins[4];
        let out_accept: &mut [u8] = acc_s[0];
        let out_corr: &mut [u8] = corr_s[0];
        let out_bonus: &mut [u8] = bonus_s[0];

        let greedy = temperature <= 0.0;
        let inv_t = if greedy {
            1.0
        } else {
            1.0 / temperature.max(1e-6)
        };
        let use_topk = !greedy && top_k > 0 && top_k <= 256;
        let use_topp = !greedy && top_p > 0.0 && top_p < 1.0;

        for e in 0..blk_size {
            let mut scaled: Vec<(f64, u32)> = Vec::with_capacity(vocab);
            let mut g_max_v = -1e38_f64;
            let mut g_argmax = 0u32;
            for v in 0..vocab {
                let raw = read_f32(logits, e * vocab + v);
                let sv = if raw.is_nan() {
                    -1e38_f64
                } else {
                    f64::from(raw) * inv_t
                };
                let id = v as u32;
                if sv > g_max_v || (sv.to_bits() == g_max_v.to_bits() && id < g_argmax) {
                    g_max_v = sv;
                    g_argmax = id;
                }
                scaled.push((sv, id));
            }

            let is_verify = e < n_slots;
            if greedy {
                if is_verify {
                    let d_tok = read_u32(draft_toks, e);
                    write_u32(out_accept, e, u32::from(g_argmax == d_tok));
                    write_u32(out_corr, e, g_argmax);
                } else if e == n_slots {
                    write_u32(out_bonus, 0, g_argmax);
                }
                continue;
            }

            let u_acc = f64::from(read_f32(rng_u, 2 * e));
            let u_samp = f64::from(read_f32(rng_u, 2 * e + 1));
            let kc = k_cand.min(32);

            if use_topk || use_topp {
                scaled.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            }
            let cap = if use_topk { top_k.min(vocab) } else { vocab };
            let min_p_thresh = if min_p > 0.0 {
                g_max_v + min_p.ln()
            } else {
                -1e37_f64
            };
            let mut cands: Vec<(u32, f64)> = Vec::with_capacity(cap);
            let mut sum_w = 0.0_f64;
            for (j, &(v, id)) in scaled.iter().take(cap).enumerate() {
                let ex = (v - g_max_v).exp();
                let w = if use_topk || use_topp {
                    if min_p > 0.0 && j > 0 && ex < min_p {
                        0.0
                    } else {
                        ex
                    }
                } else if v >= min_p_thresh {
                    ex
                } else {
                    0.0
                };
                if w > 0.0 || ((use_topk || use_topp) && j == 0) {
                    cands.push((id, w));
                    sum_w += w;
                }
            }
            let inv_w = if sum_w > 0.0 { 1.0 / sum_w } else { 0.0 };
            for item in &mut cands {
                item.1 *= inv_w;
            }

            if use_topp {
                let mut cdf = 0.0_f64;
                let mut cut = cands.len();
                for (j, &(_, p)) in cands.iter().enumerate() {
                    cdf += p;
                    if cdf >= top_p {
                        cut = j + 1;
                        break;
                    }
                }
                cands.truncate(cut.max(1));
                let renorm: f64 = cands.iter().map(|&(_, p)| p).sum();
                let inv_r = if renorm > 0.0 { 1.0 / renorm } else { 0.0 };
                for item in &mut cands {
                    item.1 *= inv_r;
                }
            }

            if is_verify {
                let d_tok = read_u32(draft_toks, e);
                let p_draft = cands
                    .iter()
                    .find(|&&(id, _)| id == d_tok)
                    .map_or(0.0, |&(_, p)| p);
                let mut q_draft = 0.0_f64;
                for c in 0..kc {
                    if read_u32(cand_ids, e * k_cand + c) == d_tok {
                        q_draft = f64::from(read_f32(q_rows, e * k_cand + c));
                        break;
                    }
                }
                write_u32(
                    out_accept,
                    e,
                    u32::from(q_draft > 0.0 && u_acc * q_draft <= p_draft),
                );

                let mut res_probs: Vec<(u32, f64)> = Vec::with_capacity(cands.len());
                let mut res_sum = 0.0_f64;
                for &(id, p) in &cands {
                    let mut qj = 0.0_f64;
                    for c in 0..kc {
                        if read_u32(cand_ids, e * k_cand + c) == id {
                            qj += f64::from(read_f32(q_rows, e * k_cand + c));
                        }
                    }
                    let rv = (p - qj).max(0.0);
                    res_probs.push((id, rv));
                    res_sum += rv;
                }
                let mut corr = cands[0].0;
                if res_sum > 1e-12 {
                    let target = u_samp * res_sum;
                    let mut acc = 0.0_f64;
                    corr = res_probs.last().map_or(g_argmax, |&(id, _)| id);
                    for &(id, rv) in &res_probs {
                        acc += rv;
                        if target < acc {
                            corr = id;
                            break;
                        }
                    }
                }
                write_u32(out_corr, e, corr);
            } else if e == n_slots {
                let mut acc = 0.0_f64;
                let mut bonus = cands.last().map_or(g_argmax, |&(id, _)| id);
                for &(id, p) in &cands {
                    acc += p;
                    if u_samp < acc {
                        bonus = id;
                        break;
                    }
                }
                write_u32(out_bonus, 0, bonus);
            }
        }
        Ok(())
    }
}
