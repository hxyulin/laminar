//! DFlash-2 draft, selector, tap-packing, and top-k/top-p sampler `f64` reference oracles.

use crate::dsl::eval_block_ir::EvalScalar;

use super::{
    bf16_to_f64, bytes_to_u16, bytes_to_u32, copy_bytes_to_u16, f32_to_bytes, f64_to_bf16,
    run_f64_block_ir, u16_to_bytes, u32_to_bytes,
};

/// Pure `f64` reference for `laminar_dflash_qk_norm_rope_kv_append`:
/// weighted standard QK-RMSNorm (`x * inv * nw`) + half-split RoPE at `pos = pos0 + t` +
/// optional `do_q` and optional `write_kv` into SWA ring `slot = pos % kv_cap`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_dflash_qk_norm_rope_kv_append."
)]
pub fn ref_dflash_qk_norm_rope_kv_append(
    q: &mut [u16],
    k: &mut [u16],
    v: &[u16],
    q_norm_w: &[u16],
    k_norm_w: &[u16],
    kv_k: &mut [u16],
    kv_v: &mut [u16],
    pos0: usize,
    n_toks: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    eps: f64,
    rope_theta: f64,
    kv_cap: usize,
    do_q: bool,
    write_kv: bool,
) {
    assert!(head_dim.is_multiple_of(2));
    assert_eq!(q_norm_w.len(), head_dim);
    assert_eq!(k_norm_w.len(), head_dim);
    let mut qb = u16_to_bytes(q);
    let mut kb = u16_to_bytes(k);
    let mut vb = u16_to_bytes(v);
    let mut qnb = u16_to_bytes(q_norm_w);
    let mut knb = u16_to_bytes(k_norm_w);
    let mut cache_k = u16_to_bytes(kv_k);
    let mut cache_v = u16_to_bytes(kv_v);
    run_f64_block_ir(
        "laminar_dflash_qk_norm_rope_kv_append",
        &mut [
            &mut qb,
            &mut kb,
            &mut vb,
            &mut qnb,
            &mut knb,
            &mut cache_k,
            &mut cache_v,
        ],
        &[
            EvalScalar::U32(pos0 as u32),
            EvalScalar::U32(n_toks as u32),
            EvalScalar::U32(n_q as u32),
            EvalScalar::U32(n_kv as u32),
            EvalScalar::U32(head_dim as u32),
            EvalScalar::F64(eps),
            EvalScalar::F64(rope_theta),
            EvalScalar::U32(kv_cap as u32),
            EvalScalar::U32(u32::from(do_q)),
            EvalScalar::U32(u32::from(write_kv)),
        ],
    );
    copy_bytes_to_u16(&qb, q);
    copy_bytes_to_u16(&kb, k);
    copy_bytes_to_u16(&cache_k, kv_k);
    copy_bytes_to_u16(&cache_v, kv_v);
}

/// Pure `f64` reference for `laminar_dflash_conv_apply` (grouped 2-tap dynamic convolution).
#[must_use]
pub fn ref_dflash_conv_apply(
    x: &[u16],
    base_k: &[u16],
    delta: &[u16],
    block_len: usize,
    hidden: usize,
    group_size: usize,
    side: usize,
) -> Vec<u16> {
    assert!(hidden.is_multiple_of(group_size));
    assert_eq!(x.len(), block_len * hidden);
    let mut xb = u16_to_bytes(x);
    let mut bkb = u16_to_bytes(base_k);
    let mut db = u16_to_bytes(delta);
    let mut yb = vec![0u8; block_len * hidden * 2];
    run_f64_block_ir(
        "laminar_dflash_conv_apply",
        &mut [&mut xb, &mut bkb, &mut db, &mut yb],
        &[
            EvalScalar::U32(block_len as u32),
            EvalScalar::U32(hidden as u32),
            EvalScalar::U32(group_size as u32),
            EvalScalar::U32(side as u32),
        ],
    );
    bytes_to_u16(&yb)
}

/// Pure `f64` reference for `laminar_dflash_attn_bf16` (hybrid context SWA ring + bidirectional block GQA).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_dflash_attn_bf16."
)]
pub fn ref_dflash_attn_bf16(
    q: &[u16],
    k_blk: &[u16],
    v_blk: &[u16],
    kv_k: &[u16],
    kv_v: &[u16],
    ctx_len: usize,
    blk_len: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f64,
    window: usize,
    kv_cap: usize,
) -> Vec<u16> {
    assert!(n_q.is_multiple_of(n_kv));
    let gqa = n_q / n_kv;
    let mut out = vec![0u16; blk_len * n_q * head_dim];
    for t in 0..blk_len {
        let q_pos = ctx_len + t;
        let ctx_start = (q_pos + 1).saturating_sub(window);
        for qh in 0..n_q {
            let kvh = qh / gqa;
            let q_off = (t * n_q + qh) * head_dim;
            let q_vec: Vec<f64> = q[q_off..q_off + head_dim]
                .iter()
                .map(|&b| bf16_to_f64(b))
                .collect();

            let mut scores_ctx = Vec::new();
            let mut scores_blk = Vec::with_capacity(blk_len);
            let mut max_s = f64::NEG_INFINITY;

            for p_idx in ctx_start..ctx_len {
                let slot = p_idx % kv_cap;
                let kv_off = (slot * n_kv + kvh) * head_dim;
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += q_vec[d] * bf16_to_f64(kv_k[kv_off + d]);
                }
                let s = dot * scale;
                max_s = max_s.max(s);
                scores_ctx.push((kv_off, s));
            }
            for b_idx in 0..blk_len {
                let kv_off = (b_idx * n_kv + kvh) * head_dim;
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += q_vec[d] * bf16_to_f64(k_blk[kv_off + d]);
                }
                let s = dot * scale;
                max_s = max_s.max(s);
                scores_blk.push((kv_off, s));
            }

            let mut acc = vec![0.0_f64; head_dim];
            let mut l_sum = 0.0_f64;
            for &(kv_off, s) in &scores_ctx {
                let pw = (s - max_s).exp();
                l_sum += pw;
                for d in 0..head_dim {
                    acc[d] += pw * bf16_to_f64(kv_v[kv_off + d]);
                }
            }
            for &(kv_off, s) in &scores_blk {
                let pw = (s - max_s).exp();
                l_sum += pw;
                for d in 0..head_dim {
                    acc[d] += pw * bf16_to_f64(v_blk[kv_off + d]);
                }
            }
            for d in 0..head_dim {
                let res = if l_sum > 0.0 { acc[d] / l_sum } else { 0.0 };
                out[q_off + d] = f64_to_bf16(res);
            }
        }
    }
    out
}

/// Output bundle of [`ref_dflash_topk_vocab`].
#[derive(Clone, Debug, PartialEq)]
pub struct DflashTopkRef {
    /// Selected top-K token IDs `[n_rows, k_top]`.
    pub top_ids: Vec<u32>,
    /// Selected top-K logit values `[n_rows, k_top]`.
    pub top_vals: Vec<f32>,
}

/// Pure `f64` reference for `laminar_dflash_topk_vocab` (exact top-K descending with lowest-index tie breaking).
#[must_use]
pub fn ref_dflash_topk_vocab(
    logits: &[f32],
    n_rows: usize,
    vocab: usize,
    k_top: usize,
) -> DflashTopkRef {
    assert_eq!(logits.len(), n_rows * vocab);
    assert!(k_top <= vocab);
    let mut lb = f32_to_bytes(logits);
    let mut ids_b = vec![0u8; n_rows * k_top * 4];
    let mut vals_b = vec![0u8; n_rows * k_top * 4];
    run_f64_block_ir(
        "laminar_dflash_topk_vocab",
        &mut [&mut lb, &mut ids_b, &mut vals_b],
        &[
            EvalScalar::U32(n_rows as u32),
            EvalScalar::U32(vocab as u32),
            EvalScalar::U32(k_top as u32),
        ],
    );
    DflashTopkRef {
        top_ids: bytes_to_u32(&ids_b),
        top_vals: super::bytes_to_f32(&vals_b),
    }
}

/// Pure `f64` reference for `laminar_dflash_selector_score` (bilinear candidate selector lattice scoring).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_dflash_selector_score."
)]
pub fn ref_dflash_selector_score(
    cand_ids: &[u32],
    unary_logits: &[f32],
    h_proj: &[u16],
    pred_cb: &[u16],
    succ_cb: &[u16],
    anchor_tok: u32,
    n_slots: usize,
    top_k: usize,
    rank: usize,
) -> Vec<f32> {
    assert_eq!(cand_ids.len(), n_slots * top_k);
    assert_eq!(unary_logits.len(), n_slots * top_k);
    assert_eq!(h_proj.len(), n_slots * rank);
    let mut cb = u32_to_bytes(cand_ids);
    let mut ub = f32_to_bytes(unary_logits);
    let mut hb = u16_to_bytes(h_proj);
    let mut pb = u16_to_bytes(pred_cb);
    let mut sb = u16_to_bytes(succ_cb);
    let mut out_b = vec![0u8; n_slots * top_k * top_k * 4];
    run_f64_block_ir(
        "laminar_dflash_selector_score",
        &mut [&mut cb, &mut ub, &mut hb, &mut pb, &mut sb, &mut out_b],
        &[
            EvalScalar::U32(anchor_tok),
            EvalScalar::U32(n_slots as u32),
            EvalScalar::U32(top_k as u32),
            EvalScalar::U32(rank as u32),
        ],
    );
    super::bytes_to_f32(&out_b)
}

/// Pure `f64` reference for `laminar_dflash_pack_taps` (concatenates `taps` along hidden axis).
#[must_use]
pub fn ref_dflash_pack_taps(taps: &[&[u16]], n_toks: usize, hidden: usize) -> Vec<u16> {
    let n_taps = taps.len();
    for tap in taps {
        assert_eq!(tap.len(), n_toks * hidden);
    }
    if n_taps == 5 {
        let mut t0 = u16_to_bytes(taps[0]);
        let mut t1 = u16_to_bytes(taps[1]);
        let mut t2 = u16_to_bytes(taps[2]);
        let mut t3 = u16_to_bytes(taps[3]);
        let mut t4 = u16_to_bytes(taps[4]);
        let mut packed_b = vec![0u8; n_toks * 5 * hidden * 2];
        run_f64_block_ir(
            "laminar_dflash_pack_taps",
            &mut [&mut t0, &mut t1, &mut t2, &mut t3, &mut t4, &mut packed_b],
            &[
                EvalScalar::U32(n_toks as u32),
                EvalScalar::U32(hidden as u32),
            ],
        );
        return bytes_to_u16(&packed_b);
    }
    let mut packed = vec![0u16; n_toks * n_taps * hidden];
    for t in 0..n_toks {
        for (idx, tap) in taps.iter().enumerate() {
            let dst = (t * n_taps + idx) * hidden;
            packed[dst..dst + hidden].copy_from_slice(&tap[t * hidden..(t + 1) * hidden]);
        }
    }
    packed
}

/// Output bundle of [`ref_sample_topkp_dflash_f32`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SampleTopkpRef {
    /// Per-slot draft acceptance flags `[n_slots]` (`0` or `1`).
    pub out_accept: Vec<u32>,
    /// Per-slot residual-sampled correction tokens `[n_slots]`.
    pub out_corr: Vec<u32>,
    /// Bonus token sampled at row `n_slots`.
    pub out_bonus: u32,
}

/// Pure `f64` reference for `laminar_sample_topkp_dflash_f32` (exact temperature / top-k / top-p /
/// min-p coupled rejection verify + residual / bonus token sampling).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Implements full exact greedy, top-k, top-p, min-p, and coupled rejection sampling semantics."
)]
pub fn ref_sample_topkp_dflash_f32(
    logits: &[f32],
    cand_ids: &[u32],
    draft_toks: &[u32],
    q_rows: &[f32],
    rng_u: &[f32],
    blk_size: usize,
    n_slots: usize,
    vocab: usize,
    k_cand: usize,
    temperature: f64,
    top_k: usize,
    top_p: f64,
    min_p: f64,
) -> SampleTopkpRef {
    assert_eq!(logits.len(), blk_size * vocab);
    assert_eq!(cand_ids.len(), n_slots * k_cand);
    assert_eq!(draft_toks.len(), n_slots);
    assert_eq!(q_rows.len(), n_slots * k_cand);
    assert!(rng_u.len() >= 2 * blk_size);

    let mut out_accept = vec![0u32; n_slots];
    let mut out_corr = vec![0u32; n_slots];
    let mut out_bonus = 0u32;

    let greedy = temperature <= 0.0;
    let inv_t = if greedy {
        1.0
    } else {
        1.0 / temperature.max(1e-6)
    };
    let use_topk = !greedy && top_k > 0 && top_k <= 256;
    let use_topp = !greedy && top_p > 0.0 && top_p < 1.0;

    for e in 0..blk_size {
        let row = &logits[e * vocab..(e + 1) * vocab];
        let mut scaled: Vec<(f64, u32)> = row
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let sv = if v.is_nan() {
                    -1e38_f64
                } else {
                    f64::from(v) * inv_t
                };
                (sv, i as u32)
            })
            .collect();

        // Argmax with lowest-index tie-breaking.
        let mut g_max_v = -1e38_f64;
        let mut g_argmax = 0u32;
        for &(v, id) in &scaled {
            if v > g_max_v || (v.to_bits() == g_max_v.to_bits() && id < g_argmax) {
                g_max_v = v;
                g_argmax = id;
            }
        }

        let is_verify = e < n_slots;
        if greedy {
            if is_verify {
                out_accept[e] = u32::from(g_argmax == draft_toks[e]);
                out_corr[e] = g_argmax;
            } else if e == n_slots {
                out_bonus = g_argmax;
            }
            continue;
        }

        let u_acc = f64::from(rng_u[2 * e]);
        let u_samp = f64::from(rng_u[2 * e + 1]);
        let kc = k_cand.min(32);

        // Build filtered & renormalized target probability distribution matching kernel semantics:
        // - With top-k or top-p active: descending logit order (matching GPU `finish_from_smem_sorted`).
        // - Without top-k or top-p (pure temperature / min-p): token-ID order `0..vocab`
        //   (matching the GPU chunked CDF scan).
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
            let d_tok = draft_toks[e];
            let p_draft = cands
                .iter()
                .find(|&&(id, _)| id == d_tok)
                .map_or(0.0, |&(_, p)| p);
            let mut q_draft = 0.0_f64;
            for c in 0..kc {
                if cand_ids[e * k_cand + c] == d_tok {
                    q_draft = f64::from(q_rows[e * k_cand + c]);
                    break;
                }
            }
            out_accept[e] = u32::from(q_draft > 0.0 && u_acc * q_draft <= p_draft);

            // Residual distribution max(0, p(x) - q(x)).
            let mut res_probs: Vec<(u32, f64)> = Vec::with_capacity(cands.len());
            let mut res_sum = 0.0_f64;
            for &(id, p) in &cands {
                let mut qj = 0.0_f64;
                for c in 0..kc {
                    if cand_ids[e * k_cand + c] == id {
                        qj += f64::from(q_rows[e * k_cand + c]);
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
            out_corr[e] = corr;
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
            out_bonus = bonus;
        }
    }

    SampleTopkpRef {
        out_accept,
        out_corr,
        out_bonus,
    }
}
