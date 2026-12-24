//! DFlash-2 draft, selector, tap-packing, and top-k/top-p sampler `f64` reference oracles.
//!
//! All canonical DFlash-2 ops delegate directly to `eval_block_ir(EvalPrecision::F64)`.

use crate::dsl::eval_block_ir::EvalScalar;

use super::{
    bytes_to_f32, bytes_to_u16, bytes_to_u32, copy_bytes_to_u16, f32_to_bytes, run_f64_block_ir,
    u16_to_bytes, u32_to_bytes,
};

/// Pure `f64` reference for `laminar_dflash_qk_norm_rope_kv_append`.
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
    let mut qb = u16_to_bytes(q);
    let mut kb = u16_to_bytes(k_blk);
    let mut vb = u16_to_bytes(v_blk);
    let mut ckb = u16_to_bytes(kv_k);
    let mut cvb = u16_to_bytes(kv_v);
    let mut ob = vec![0u8; blk_len * n_q * head_dim * 2];
    run_f64_block_ir(
        "laminar_dflash_attn_bf16",
        &mut [&mut qb, &mut kb, &mut vb, &mut ckb, &mut cvb, &mut ob],
        &[
            EvalScalar::U32(ctx_len as u32),
            EvalScalar::U32(blk_len as u32),
            EvalScalar::U32(n_q as u32),
            EvalScalar::U32(n_kv as u32),
            EvalScalar::U32(head_dim as u32),
            EvalScalar::F64(scale),
            EvalScalar::U32(window as u32),
            EvalScalar::U32(kv_cap as u32),
        ],
    );
    bytes_to_u16(&ob)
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
        top_vals: bytes_to_f32(&vals_b),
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
    bytes_to_f32(&out_b)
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
    reason = "Matches the exact ABI of laminar_sample_topkp_dflash_f32."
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

    let mut lb = f32_to_bytes(logits);
    let mut cb = u32_to_bytes(cand_ids);
    let mut db = u32_to_bytes(draft_toks);
    let mut qb = f32_to_bytes(q_rows);
    let mut rb = f32_to_bytes(rng_u);
    let mut acc_b = vec![0u8; n_slots.max(1) * 4];
    let mut corr_b = vec![0u8; n_slots.max(1) * 4];
    let mut bonus_b = vec![0u8; 4];
    run_f64_block_ir(
        "laminar_sample_topkp_dflash_f32",
        &mut [
            &mut lb,
            &mut cb,
            &mut db,
            &mut qb,
            &mut rb,
            &mut acc_b,
            &mut corr_b,
            &mut bonus_b,
        ],
        &[
            EvalScalar::U32(blk_size as u32),
            EvalScalar::U32(n_slots as u32),
            EvalScalar::U32(vocab as u32),
            EvalScalar::U32(k_cand as u32),
            EvalScalar::F64(temperature),
            EvalScalar::U32(top_k as u32),
            EvalScalar::F64(top_p),
            EvalScalar::F64(min_p),
        ],
    );
    let mut out_accept = bytes_to_u32(&acc_b);
    out_accept.truncate(n_slots);
    let mut out_corr = bytes_to_u32(&corr_b);
    out_corr.truncate(n_slots);
    SampleTopkpRef {
        out_accept,
        out_corr,
        out_bonus: bytes_to_u32(&bonus_b)[0],
    }
}
