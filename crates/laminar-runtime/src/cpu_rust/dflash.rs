//! DFlash-2 attention and rejection sampling CPU kernels (all BlockIr-backed DFlash ops run via `eval_block_ir`).

use anyhow::ensure;

use super::{
    RustCpuRuntime, RustCpuScalar, axpy_f32_bf16, decode_bf16_row_to_f32, dot_bf16_f32, read_f32,
    read_u32, swa_ring_slot, write_bf16, write_u32,
};

impl RustCpuRuntime {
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
