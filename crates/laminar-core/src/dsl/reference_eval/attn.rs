//! Attention, QK-norm, RoPE, KV-append, and indexer `f64` reference oracles.

use crate::dsl::eval_block_ir::EvalScalar;

use super::{
    bf16_to_f64, bytes_to_f32, bytes_to_u16, copy_bytes_to_u16, dequant_nvfp4_block16,
    f32_to_bytes, f64_to_bf16, i32_to_bytes, run_f64_block_ir, sigmoid_f64, u16_to_bytes,
    u32_to_bytes,
};

/// Pure `f64` reference for `laminar_qk_norm_rope_kv_append_bf16`:
/// - Applies weightless per-head RMSNorm to `q` and `k` in place
/// - Applies optional half-split RoPE at `pos = pos0 + t`
/// - Appends normalized/rotated `k` and raw `v` into `kv_k` / `kv_v` at
///   `slot = if is_ring { pos % kv_cap } else { pos }`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_qk_norm_rope_kv_append_bf16."
)]
pub fn ref_qk_norm_rope_kv_append_bf16(
    q: &mut [u16],
    k: &mut [u16],
    v: &[u16],
    kv_k: &mut [u16],
    kv_v: &mut [u16],
    pos0: usize,
    n_toks: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    eps: f64,
    rope_theta: f64,
    use_rope: bool,
    kv_cap: usize,
    is_ring: bool,
) {
    assert!(head_dim.is_multiple_of(2));
    assert_eq!(q.len(), n_toks * n_q * head_dim);
    assert_eq!(k.len(), n_toks * n_kv * head_dim);
    assert_eq!(v.len(), n_toks * n_kv * head_dim);
    let mut qb = u16_to_bytes(q);
    let mut kb = u16_to_bytes(k);
    let mut vb = u16_to_bytes(v);
    let mut cache_k = u16_to_bytes(kv_k);
    let mut cache_v = u16_to_bytes(kv_v);
    run_f64_block_ir(
        "laminar_qk_norm_rope_kv_append_bf16",
        &mut [&mut qb, &mut kb, &mut vb, &mut cache_k, &mut cache_v],
        &[
            EvalScalar::U32(pos0 as u32),
            EvalScalar::U32(n_toks as u32),
            EvalScalar::U32(n_q as u32),
            EvalScalar::U32(n_kv as u32),
            EvalScalar::U32(head_dim as u32),
            EvalScalar::F64(eps),
            EvalScalar::F64(rope_theta),
            EvalScalar::U32(u32::from(use_rope)),
            EvalScalar::U32(kv_cap as u32),
            EvalScalar::U32(u32::from(is_ring)),
        ],
    );
    copy_bytes_to_u16(&qb, q);
    copy_bytes_to_u16(&kb, k);
    copy_bytes_to_u16(&cache_k, kv_k);
    copy_bytes_to_u16(&cache_v, kv_v);
}

/// Pure `f64` reference for `laminar_qk_norm_kv_append_nvfp4`:
/// - Applies weightless RMSNorm to `q` and `k` in place
/// - Quantizes normalized `k` (pre-BF16 float values, matching kernel) and `v` per 16-element block
///   into unit-scale NVFP4 (`sc = fp8_e4m3(max(amax / 6.0, 1/512))`, E2M1 nibbles).
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "Matches the exact ABI of laminar_qk_norm_kv_append_nvfp4 (kv_k_* / kv_v_*)."
)]
pub fn ref_qk_norm_kv_append_nvfp4(
    q: &mut [u16],
    k: &mut [u16],
    v: &[u16],
    kv_k_u8: &mut [u8],
    kv_k_sc: &mut [u8],
    kv_v_u8: &mut [u8],
    kv_v_sc: &mut [u8],
    pos0: usize,
    n_toks: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    eps: f64,
) {
    assert!(head_dim.is_multiple_of(16));
    assert_eq!(q.len(), n_toks * n_q * head_dim);
    assert_eq!(k.len(), n_toks * n_kv * head_dim);
    assert_eq!(v.len(), n_toks * n_kv * head_dim);
    let mut qb = u16_to_bytes(q);
    let mut kb = u16_to_bytes(k);
    let mut vb = u16_to_bytes(v);
    run_f64_block_ir(
        "laminar_qk_norm_kv_append_nvfp4",
        &mut [
            &mut qb, &mut kb, &mut vb, kv_k_u8, kv_k_sc, kv_v_u8, kv_v_sc,
        ],
        &[
            EvalScalar::U32(pos0 as u32),
            EvalScalar::U32(n_toks as u32),
            EvalScalar::U32(n_q as u32),
            EvalScalar::U32(n_kv as u32),
            EvalScalar::U32(head_dim as u32),
            EvalScalar::F64(eps),
        ],
    );
    copy_bytes_to_u16(&qb, q);
    copy_bytes_to_u16(&kb, k);
}

/// Pure `f64` reference for causal / sliding-window ring-buffer GQA attention over BF16 KV cache
/// with optional sigmoid output gate (`laminar_gqa_attn_bf16` and exact Split-K equivalence).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_gqa_attn_bf16."
)]
pub fn ref_gqa_attn_bf16(
    q: &[u16],
    kv_k: &[u16],
    kv_v: &[u16],
    gate: Option<&[u16]>,
    pos0: usize,
    n_toks: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f64,
    window: usize,
    kv_cap: usize,
    is_ring: bool,
) -> Vec<u16> {
    assert!(n_q.is_multiple_of(n_kv));
    assert_eq!(q.len(), n_toks * n_q * head_dim);
    let gqa = n_q / n_kv;
    let mut out = vec![0u16; n_toks * n_q * head_dim];

    for t in 0..n_toks {
        let q_pos = pos0 + t;
        let start_pos = if window > 0 && q_pos + 1 > window {
            q_pos + 1 - window
        } else {
            0
        };
        let end_pos = q_pos + 1;

        for qh in 0..n_q {
            let kvh = qh / gqa;
            let q_off = (t * n_q + qh) * head_dim;
            let q_vec: Vec<f64> = q[q_off..q_off + head_dim]
                .iter()
                .map(|&b| bf16_to_f64(b))
                .collect();

            let mut scores = Vec::with_capacity(end_pos - start_pos);
            let mut max_s = f64::NEG_INFINITY;
            for p_idx in start_pos..end_pos {
                let slot = if is_ring { p_idx % kv_cap } else { p_idx };
                let kv_off = (slot * n_kv + kvh) * head_dim;
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += q_vec[d] * bf16_to_f64(kv_k[kv_off + d]);
                }
                let s = dot * scale;
                max_s = max_s.max(s);
                scores.push((slot, s));
            }

            let mut acc = vec![0.0_f64; head_dim];
            let mut l_sum = 0.0_f64;
            for &(slot, s) in &scores {
                let pw = (s - max_s).exp();
                l_sum += pw;
                let kv_off = (slot * n_kv + kvh) * head_dim;
                for d in 0..head_dim {
                    acc[d] += pw * bf16_to_f64(kv_v[kv_off + d]);
                }
            }
            for d in 0..head_dim {
                let mut res = if l_sum > 0.0 { acc[d] / l_sum } else { 0.0 };
                if let Some(g) = gate {
                    res *= sigmoid_f64(bf16_to_f64(g[q_off + d]));
                }
                out[q_off + d] = f64_to_bf16(res);
            }
        }
    }
    out
}

/// Pure `f64` reference for Split-K stage-1 + stage-2 (`laminar_gqa_attn_bf16_splitk` +
/// `laminar_gqa_attn_splitk_reduce`), proving mathematically exact Split-K equivalence to
/// [`ref_gqa_attn_bf16`].
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches Split-K GQA attention parameters plus n_splits."
)]
pub fn ref_gqa_attn_bf16_splitk(
    q: &[u16],
    kv_k: &[u16],
    kv_v: &[u16],
    gate: Option<&[u16]>,
    pos0: usize,
    n_toks: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f64,
    window: usize,
    kv_cap: usize,
    is_ring: bool,
    n_splits: usize,
) -> Vec<u16> {
    assert!(n_splits >= 1);
    assert!(n_q.is_multiple_of(n_kv));
    let gqa = n_q / n_kv;
    let total_slots = n_toks * n_q * n_splits;
    let mut part_o = vec![0.0_f64; total_slots * head_dim];
    let mut part_m = vec![f64::NEG_INFINITY; total_slots];
    let mut part_l = vec![0.0_f64; total_slots];

    for t in 0..n_toks {
        let q_pos = pos0 + t;
        let start_pos = if window > 0 && q_pos + 1 > window {
            q_pos + 1 - window
        } else {
            0
        };
        let end_pos = q_pos + 1;
        let kv_len = end_pos - start_pos;
        let chunk = kv_len.div_ceil(n_splits);

        for qh in 0..n_q {
            let kvh = qh / gqa;
            let q_off = (t * n_q + qh) * head_dim;
            for sp in 0..n_splits {
                let s_start = start_pos + sp * chunk;
                let s_end = end_pos.min(s_start + chunk);
                if s_start >= s_end {
                    continue;
                }
                let mut scores = Vec::with_capacity(s_end - s_start);
                let mut m_sp = f64::NEG_INFINITY;
                for p_idx in s_start..s_end {
                    let slot = if is_ring { p_idx % kv_cap } else { p_idx };
                    let kv_off = (slot * n_kv + kvh) * head_dim;
                    let mut dot = 0.0_f64;
                    for d in 0..head_dim {
                        dot += bf16_to_f64(q[q_off + d]) * bf16_to_f64(kv_k[kv_off + d]);
                    }
                    let s = dot * scale;
                    m_sp = m_sp.max(s);
                    scores.push((slot, s));
                }
                let slot_out = (t * n_q + qh) * n_splits + sp;
                let mut l_sp = 0.0_f64;
                for &(slot, s) in &scores {
                    let pw = (s - m_sp).exp();
                    l_sp += pw;
                    let kv_off = (slot * n_kv + kvh) * head_dim;
                    for d in 0..head_dim {
                        part_o[slot_out * head_dim + d] += pw * bf16_to_f64(kv_v[kv_off + d]);
                    }
                }
                part_m[slot_out] = m_sp;
                part_l[slot_out] = l_sp;
            }
        }
    }

    // Log-sum-exp reduction across splits.
    let mut out = vec![0u16; n_toks * n_q * head_dim];
    for t in 0..n_toks {
        for qh in 0..n_q {
            let base = (t * n_q + qh) * n_splits;
            let mut m_max = f64::NEG_INFINITY;
            for sp in 0..n_splits {
                if part_l[base + sp] > 0.0 {
                    m_max = m_max.max(part_m[base + sp]);
                }
            }
            let mut acc = vec![0.0_f64; head_dim];
            let mut l_tot = 0.0_f64;
            for sp in 0..n_splits {
                let l_sp = part_l[base + sp];
                if l_sp > 0.0 {
                    let w = (part_m[base + sp] - m_max).exp();
                    l_tot += l_sp * w;
                    for d in 0..head_dim {
                        acc[d] += part_o[(base + sp) * head_dim + d] * w;
                    }
                }
            }
            let q_off = (t * n_q + qh) * head_dim;
            for d in 0..head_dim {
                let mut res = if l_tot > 0.0 { acc[d] / l_tot } else { 0.0 };
                if let Some(g) = gate {
                    res *= sigmoid_f64(bf16_to_f64(g[q_off + d]));
                }
                out[q_off + d] = f64_to_bf16(res);
            }
        }
    }
    out
}

/// Pure `f64` reference for causal GQA attention over unit-scale NVFP4 KV cache with optional
/// sigmoid output gate (`laminar_gqa_attn_nvfp4_splitk` + `laminar_gqa_attn_splitk_reduce`).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "Matches the exact ABI of NVFP4 GQA attention (kv_k_* / kv_v_*)."
)]
pub fn ref_gqa_attn_nvfp4(
    q: &[u16],
    kv_k_u8: &[u8],
    kv_k_sc: &[u8],
    kv_v_u8: &[u8],
    kv_v_sc: &[u8],
    gate: Option<&[u16]>,
    pos0: usize,
    n_toks: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f64,
) -> Vec<u16> {
    assert!(head_dim.is_multiple_of(16));
    assert!(n_q.is_multiple_of(n_kv));
    assert_eq!(q.len(), n_toks * n_q * head_dim);
    let gqa = n_q / n_kv;
    let n_blk = head_dim / 16;
    let half_d = head_dim / 2;

    let decode_nvfp4_head = |u8_buf: &[u8], sc_buf: &[u8], slot_h: usize| -> Vec<f64> {
        let mut out = vec![0.0_f64; head_dim];
        for b in 0..n_blk {
            let blk = dequant_nvfp4_block16(
                &u8_buf[slot_h * half_d + b * 8..slot_h * half_d + (b + 1) * 8],
                sc_buf[slot_h * n_blk + b],
                1.0,
            );
            out[b * 16..(b + 1) * 16].copy_from_slice(&blk);
        }
        out
    };

    let mut out = vec![0u16; n_toks * n_q * head_dim];
    for t in 0..n_toks {
        let end_pos = pos0 + t + 1;
        for qh in 0..n_q {
            let kvh = qh / gqa;
            let q_off = (t * n_q + qh) * head_dim;
            let q_vec: Vec<f64> = q[q_off..q_off + head_dim]
                .iter()
                .map(|&b| bf16_to_f64(b))
                .collect();

            let mut scores = Vec::with_capacity(end_pos);
            let mut max_s = f64::NEG_INFINITY;
            for p_idx in 0..end_pos {
                let k_vec = decode_nvfp4_head(kv_k_u8, kv_k_sc, p_idx * n_kv + kvh);
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += q_vec[d] * k_vec[d];
                }
                let s = dot * scale;
                max_s = max_s.max(s);
                scores.push(s);
            }

            let mut acc = vec![0.0_f64; head_dim];
            let mut l_sum = 0.0_f64;
            for (p_idx, &s) in scores.iter().enumerate() {
                let pw = (s - max_s).exp();
                l_sum += pw;
                let v_vec = decode_nvfp4_head(kv_v_u8, kv_v_sc, p_idx * n_kv + kvh);
                for d in 0..head_dim {
                    acc[d] += pw * v_vec[d];
                }
            }
            for d in 0..head_dim {
                let mut res = if l_sum > 0.0 { acc[d] / l_sum } else { 0.0 };
                if let Some(g) = gate {
                    res *= sigmoid_f64(bf16_to_f64(g[q_off + d]));
                }
                out[q_off + d] = f64_to_bf16(res);
            }
        }
    }
    out
}

/// Pure `f64` reference for `laminar_qk_norm_rope_kv_append_bf16_batched`:
/// per-stream weightless QK-RMSNorm + optional half-split RoPE + BF16 KV append at
/// `slot_base = b * slot_kv_stride` and `pos = pos_ids[b]`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_qk_norm_rope_kv_append_bf16_batched."
)]
pub fn ref_qk_norm_rope_kv_append_bf16_batched(
    q: &mut [u16],
    k: &mut [u16],
    v: &[u16],
    kv_k: &mut [u16],
    kv_v: &mut [u16],
    pos_ids: &[u32],
    batch: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    eps: f64,
    rope_theta: f64,
    use_rope: bool,
    kv_cap: usize,
    is_ring: bool,
    slot_kv_stride: usize,
) {
    assert_eq!(pos_ids.len(), batch);
    assert_eq!(q.len(), batch * n_q * head_dim);
    assert_eq!(k.len(), batch * n_kv * head_dim);
    assert_eq!(v.len(), batch * n_kv * head_dim);
    let mut qb = u16_to_bytes(q);
    let mut kb = u16_to_bytes(k);
    let mut vb = u16_to_bytes(v);
    let mut cache_k = u16_to_bytes(kv_k);
    let mut cache_v = u16_to_bytes(kv_v);
    let mut pos_b = u32_to_bytes(pos_ids);
    run_f64_block_ir(
        "laminar_qk_norm_rope_kv_append_bf16_batched",
        &mut [
            &mut qb,
            &mut kb,
            &mut vb,
            &mut cache_k,
            &mut cache_v,
            &mut pos_b,
        ],
        &[
            EvalScalar::U32(batch as u32),
            EvalScalar::U32(n_q as u32),
            EvalScalar::U32(n_kv as u32),
            EvalScalar::U32(head_dim as u32),
            EvalScalar::F64(eps),
            EvalScalar::F64(rope_theta),
            EvalScalar::U32(u32::from(use_rope)),
            EvalScalar::U32(kv_cap as u32),
            EvalScalar::U32(u32::from(is_ring)),
            EvalScalar::U32(slot_kv_stride as u32),
        ],
    );
    copy_bytes_to_u16(&qb, q);
    copy_bytes_to_u16(&kb, k);
    copy_bytes_to_u16(&cache_k, kv_k);
    copy_bytes_to_u16(&cache_v, kv_v);
}

/// Pure `f64` reference for `laminar_qk_norm_kv_append_nvfp4_batched`:
/// per-stream weightless QK-RMSNorm + unit-scale NVFP4 KV append at
/// `tok_slot = slot_tok_offsets[b] + pos_ids[b]`.
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "Matches the exact ABI of laminar_qk_norm_kv_append_nvfp4_batched."
)]
pub fn ref_qk_norm_kv_append_nvfp4_batched(
    q: &mut [u16],
    k: &mut [u16],
    v: &[u16],
    kv_k_u8: &mut [u8],
    kv_k_sc: &mut [u8],
    kv_v_u8: &mut [u8],
    kv_v_sc: &mut [u8],
    pos_ids: &[u32],
    slot_tok_offsets: &[u32],
    batch: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    eps: f64,
) {
    assert_eq!(pos_ids.len(), batch);
    assert_eq!(slot_tok_offsets.len(), batch);
    let mut qb = u16_to_bytes(q);
    let mut kb = u16_to_bytes(k);
    let mut vb = u16_to_bytes(v);
    let mut pos_b = u32_to_bytes(pos_ids);
    let mut off_b = u32_to_bytes(slot_tok_offsets);
    run_f64_block_ir(
        "laminar_qk_norm_kv_append_nvfp4_batched",
        &mut [
            &mut qb, &mut kb, &mut vb, kv_k_u8, kv_k_sc, kv_v_u8, kv_v_sc, &mut pos_b, &mut off_b,
        ],
        &[
            EvalScalar::U32(batch as u32),
            EvalScalar::U32(n_q as u32),
            EvalScalar::U32(n_kv as u32),
            EvalScalar::U32(head_dim as u32),
            EvalScalar::F64(eps),
        ],
    );
    copy_bytes_to_u16(&qb, q);
    copy_bytes_to_u16(&kb, k);
}

/// Pure `f64` reference for batched multi-stream causal / SWA ring GQA attention over BF16 KV
/// (`laminar_gqa_attn_bf16_batched` and `laminar_gqa_attn_bf16_batched_splitk` + reduce).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_gqa_attn_bf16_batched."
)]
pub fn ref_gqa_attn_bf16_batched(
    q: &[u16],
    kv_k: &[u16],
    kv_v: &[u16],
    gate: Option<&[u16]>,
    pos_ids: &[u32],
    batch: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f64,
    window: usize,
    kv_cap: usize,
    is_ring: bool,
    slot_kv_stride: usize,
) -> Vec<u16> {
    assert_eq!(pos_ids.len(), batch);
    let mut out = vec![0u16; batch * n_q * head_dim];
    for (b, &pos_u32) in pos_ids.iter().enumerate() {
        let q_slice = &q[b * n_q * head_dim..(b + 1) * n_q * head_dim];
        let slot_k = &kv_k[b * slot_kv_stride..(b + 1) * slot_kv_stride];
        let slot_v = &kv_v[b * slot_kv_stride..(b + 1) * slot_kv_stride];
        let gate_slice = gate.map(|g| &g[b * n_q * head_dim..(b + 1) * n_q * head_dim]);
        let y_b = ref_gqa_attn_bf16(
            q_slice,
            slot_k,
            slot_v,
            gate_slice,
            pos_u32 as usize,
            1,
            n_q,
            n_kv,
            head_dim,
            scale,
            window,
            kv_cap,
            is_ring,
        );
        out[b * n_q * head_dim..(b + 1) * n_q * head_dim].copy_from_slice(&y_b);
    }
    out
}

/// Pure `f64` reference for batched multi-stream causal GQA attention over unit-scale NVFP4 KV
/// (`laminar_gqa_attn_nvfp4_splitk_batched` + `laminar_gqa_attn_splitk_reduce`).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "Matches the exact ABI of laminar_gqa_attn_nvfp4_splitk_batched."
)]
pub fn ref_gqa_attn_nvfp4_batched(
    q: &[u16],
    kv_k_u8: &[u8],
    kv_k_sc: &[u8],
    kv_v_u8: &[u8],
    kv_v_sc: &[u8],
    gate: Option<&[u16]>,
    pos_ids: &[u32],
    slot_tok_offsets: &[u32],
    batch: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    scale: f64,
) -> Vec<u16> {
    assert_eq!(pos_ids.len(), batch);
    assert_eq!(slot_tok_offsets.len(), batch);
    let half_d = head_dim / 2;
    let n_blk = head_dim / 16;
    let mut out = vec![0u16; batch * n_q * head_dim];
    for b in 0..batch {
        let tok_base = slot_tok_offsets[b] as usize;
        let q_pos = pos_ids[b] as usize;
        let end_tok = tok_base + q_pos + 1;
        let q_slice = &q[b * n_q * head_dim..(b + 1) * n_q * head_dim];
        let gate_slice = gate.map(|g| &g[b * n_q * head_dim..(b + 1) * n_q * head_dim]);
        let u8_start = tok_base * n_kv * half_d;
        let u8_end = end_tok * n_kv * half_d;
        let sc_start = tok_base * n_kv * n_blk;
        let sc_end = end_tok * n_kv * n_blk;
        let y_b = ref_gqa_attn_nvfp4(
            q_slice,
            &kv_k_u8[u8_start..u8_end],
            &kv_k_sc[sc_start..sc_end],
            &kv_v_u8[u8_start..u8_end],
            &kv_v_sc[sc_start..sc_end],
            gate_slice,
            q_pos,
            1,
            n_q,
            n_kv,
            head_dim,
            scale,
        );
        out[b * n_q * head_dim..(b + 1) * n_q * head_dim].copy_from_slice(&y_b);
    }
    out
}

/// Pure-Rust `f64` oracle for `laminar_gqa_attn_sink_bf16`:
/// Causal / sliding-window GQA attention over BF16 KV cache with learned per-head attention
/// sink logit initialized into online softmax (`m = sinks[q_head], l = 1.0`) and optional
/// logit softcap (`softcap > 0.0`).
#[expect(
    clippy::too_many_arguments,
    reason = "Matches laminar_gqa_attn_sink_bf16 exact ABI parameters."
)]
#[must_use]
pub fn ref_gqa_attn_sink_bf16(
    q: &[u16],
    k_cache: &[u16],
    v_cache: &[u16],
    sinks: &[f32],
    pos0: usize,
    n_toks: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_cap: usize,
    window: usize,
    is_ring: bool,
    scale: f64,
    softcap: f64,
) -> Vec<u16> {
    assert_eq!(q.len(), n_toks * n_q_heads * head_dim);
    assert_eq!(k_cache.len(), kv_cap * n_kv_heads * head_dim);
    assert_eq!(v_cache.len(), kv_cap * n_kv_heads * head_dim);
    assert_eq!(sinks.len(), n_q_heads);
    let mut qb = u16_to_bytes(q);
    let mut kb = u16_to_bytes(k_cache);
    let mut vb = u16_to_bytes(v_cache);
    let mut sb = f32_to_bytes(sinks);
    let mut ob = vec![0u8; n_toks * n_q_heads * head_dim * 2];
    run_f64_block_ir(
        "laminar_gqa_attn_sink_bf16",
        &mut [&mut qb, &mut kb, &mut vb, &mut sb, &mut ob],
        &[
            EvalScalar::U32(pos0 as u32),
            EvalScalar::U32(n_toks as u32),
            EvalScalar::U32(n_q_heads as u32),
            EvalScalar::U32(n_kv_heads as u32),
            EvalScalar::U32(head_dim as u32),
            EvalScalar::U32(kv_cap as u32),
            EvalScalar::U32(window as u32),
            EvalScalar::U32(u32::from(is_ring)),
            EvalScalar::F64(scale),
            EvalScalar::F64(softcap),
        ],
    );
    bytes_to_u16(&ob)
}

/// FP64 reference oracle for `laminar_sparse_kv_attn_sink_bf16`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_sparse_kv_attn_sink_bf16."
)]
#[must_use]
pub fn ref_sparse_kv_attn_sink_bf16(
    q: &[u16],
    kv: &[u16],
    topk_idxs: &[i32],
    attn_sink: &[f32],
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
    kv_len: usize,
    max_k: usize,
    softmax_scale: f64,
) -> Vec<u16> {
    let mut qb = u16_to_bytes(q);
    let mut kvb = u16_to_bytes(kv);
    let mut tb = i32_to_bytes(topk_idxs);
    let mut sb = f32_to_bytes(attn_sink);
    let mut ob = vec![0u8; n_tokens * n_heads * head_dim * 2];
    run_f64_block_ir(
        "laminar_sparse_kv_attn_sink_bf16",
        &mut [&mut qb, &mut kvb, &mut tb, &mut sb, &mut ob],
        &[
            EvalScalar::U32(n_tokens as u32),
            EvalScalar::U32(n_heads as u32),
            EvalScalar::U32(head_dim as u32),
            EvalScalar::U32(kv_len as u32),
            EvalScalar::U32(max_k as u32),
            EvalScalar::F64(softmax_scale),
        ],
    );
    bytes_to_u16(&ob)
}

/// FP64 reference oracle for `laminar_indexer_score_bf16`.
#[must_use]
pub fn ref_indexer_score_bf16(
    q: &[u16],
    k: &[u16],
    weights: &[f32],
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
    kv_len: usize,
) -> Vec<f32> {
    let mut qb = u16_to_bytes(q);
    let mut kb = u16_to_bytes(k);
    let mut wb = f32_to_bytes(weights);
    let mut ob = vec![0u8; n_tokens * kv_len * 4];
    run_f64_block_ir(
        "laminar_indexer_score_bf16",
        &mut [&mut qb, &mut kb, &mut wb, &mut ob],
        &[
            EvalScalar::U32(n_tokens as u32),
            EvalScalar::U32(n_heads as u32),
            EvalScalar::U32(head_dim as u32),
            EvalScalar::U32(kv_len as u32),
        ],
    );
    bytes_to_f32(&ob)
}

/// FP64 reference oracle for `laminar_sparse_kv_attn_sink_nvfp4`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_sparse_kv_attn_sink_nvfp4."
)]
#[must_use]
pub fn ref_sparse_kv_attn_sink_nvfp4(
    q: &[u16],
    kv_q: &[u8],
    kv_s: &[u8],
    topk_idxs: &[i32],
    attn_sink: &[f32],
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
    kv_len: usize,
    max_k: usize,
    softmax_scale: f64,
) -> Vec<u16> {
    let mut qb = u16_to_bytes(q);
    let mut quant_bytes = kv_q.to_vec();
    let mut scale_bytes = kv_s.to_vec();
    let mut tb = i32_to_bytes(topk_idxs);
    let mut sb = f32_to_bytes(attn_sink);
    let mut ob = vec![0u8; n_tokens * n_heads * head_dim * 2];
    run_f64_block_ir(
        "laminar_sparse_kv_attn_sink_nvfp4",
        &mut [
            &mut qb,
            &mut quant_bytes,
            &mut scale_bytes,
            &mut tb,
            &mut sb,
            &mut ob,
        ],
        &[
            EvalScalar::U32(n_tokens as u32),
            EvalScalar::U32(n_heads as u32),
            EvalScalar::U32(head_dim as u32),
            EvalScalar::U32(kv_len as u32),
            EvalScalar::U32(max_k as u32),
            EvalScalar::F64(softmax_scale),
        ],
    );
    bytes_to_u16(&ob)
}
