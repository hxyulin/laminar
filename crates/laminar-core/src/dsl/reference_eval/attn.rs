//! Attention, QK-norm, RoPE, KV-append, and indexer `f64` reference oracles.

use super::{
    bf16_to_f64, dequant_nvfp4_block16, f64_to_bf16, f64_to_fp4_e2m1, f64_to_fp8_e4m3,
    fp8_e4m3_to_f64, sigmoid_f64,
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
    let half_d = head_dim / 2;

    let norm_and_rope = |vec: &mut [u16], pos: usize| {
        let ss: f64 = vec
            .iter()
            .map(|&b| {
                let x = bf16_to_f64(b);
                x * x
            })
            .sum();
        let inv = 1.0 / (ss / (head_dim as f64) + eps).sqrt();
        for d in 0..half_d {
            let mut x0 = bf16_to_f64(vec[d]) * inv;
            let mut x1 = bf16_to_f64(vec[d + half_d]) * inv;
            if use_rope {
                let freq = (pos as f64) / rope_theta.powf((2 * d) as f64 / (head_dim as f64));
                let (sn, cs) = freq.sin_cos();
                let r0 = x0 * cs - x1 * sn;
                let r1 = x1 * cs + x0 * sn;
                x0 = r0;
                x1 = r1;
            }
            vec[d] = f64_to_bf16(x0);
            vec[d + half_d] = f64_to_bf16(x1);
        }
    };

    for t in 0..n_toks {
        let pos = pos0 + t;
        for h in 0..n_q {
            let off = (t * n_q + h) * head_dim;
            norm_and_rope(&mut q[off..off + head_dim], pos);
        }
        let slot = if is_ring { pos % kv_cap } else { pos };
        for h in 0..n_kv {
            let off = (t * n_kv + h) * head_dim;
            norm_and_rope(&mut k[off..off + head_dim], pos);
            let dst = (slot * n_kv + h) * head_dim;
            kv_k[dst..dst + head_dim].copy_from_slice(&k[off..off + head_dim]);
            kv_v[dst..dst + head_dim].copy_from_slice(&v[off..off + head_dim]);
        }
    }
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
    let n_blk = head_dim / 16;
    let half_d = head_dim / 2;

    let quant_vec = |src: &[f64], dst_u8: &mut [u8], dst_sc: &mut [u8]| {
        for b in 0..n_blk {
            let slice = &src[b * 16..(b + 1) * 16];
            let amax = slice.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            let sc_b = f64_to_fp8_e4m3((amax / 6.0).max(1.0 / 512.0));
            let inv_sc = 1.0 / fp8_e4m3_to_f64(sc_b);
            dst_sc[b] = sc_b;
            for j in 0..8 {
                let n0 = f64_to_fp4_e2m1(slice[2 * j] * inv_sc);
                let n1 = f64_to_fp4_e2m1(slice[2 * j + 1] * inv_sc);
                dst_u8[b * 8 + j] = n0 | (n1 << 4);
            }
        }
    };

    for t in 0..n_toks {
        let pos = pos0 + t;
        for h in 0..n_q {
            let off = (t * n_q + h) * head_dim;
            let vec = &mut q[off..off + head_dim];
            let ss: f64 = vec
                .iter()
                .map(|&b| {
                    let x = bf16_to_f64(b);
                    x * x
                })
                .sum();
            let inv = 1.0 / (ss / (head_dim as f64) + eps).sqrt();
            for item in vec.iter_mut() {
                *item = f64_to_bf16(bf16_to_f64(*item) * inv);
            }
        }
        for h in 0..n_kv {
            let off = (t * n_kv + h) * head_dim;
            let vec = &mut k[off..off + head_dim];
            let ss: f64 = vec
                .iter()
                .map(|&b| {
                    let x = bf16_to_f64(b);
                    x * x
                })
                .sum();
            let inv = 1.0 / (ss / (head_dim as f64) + eps).sqrt();
            let mut k_normed = vec![0.0_f64; head_dim];
            for d in 0..head_dim {
                let normed = bf16_to_f64(vec[d]) * inv;
                k_normed[d] = normed;
                vec[d] = f64_to_bf16(normed);
            }
            let v_f64: Vec<f64> = v[off..off + head_dim]
                .iter()
                .map(|&b| bf16_to_f64(b))
                .collect();
            let slot_h = pos * n_kv + h;
            quant_vec(
                &k_normed,
                &mut kv_k_u8[slot_h * half_d..(slot_h + 1) * half_d],
                &mut kv_k_sc[slot_h * n_blk..(slot_h + 1) * n_blk],
            );
            quant_vec(
                &v_f64,
                &mut kv_v_u8[slot_h * half_d..(slot_h + 1) * half_d],
                &mut kv_v_sc[slot_h * n_blk..(slot_h + 1) * n_blk],
            );
        }
    }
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
    for (b, &pos_u32) in pos_ids.iter().enumerate() {
        let q_slice = &mut q[b * n_q * head_dim..(b + 1) * n_q * head_dim];
        let k_slice = &mut k[b * n_kv * head_dim..(b + 1) * n_kv * head_dim];
        let v_slice = &v[b * n_kv * head_dim..(b + 1) * n_kv * head_dim];
        let slot_k = &mut kv_k[b * slot_kv_stride..(b + 1) * slot_kv_stride];
        let slot_v = &mut kv_v[b * slot_kv_stride..(b + 1) * slot_kv_stride];
        ref_qk_norm_rope_kv_append_bf16(
            q_slice,
            k_slice,
            v_slice,
            slot_k,
            slot_v,
            pos_u32 as usize,
            1,
            n_q,
            n_kv,
            head_dim,
            eps,
            rope_theta,
            use_rope,
            kv_cap,
            is_ring,
        );
    }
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
    for b in 0..batch {
        let tok_slot = (slot_tok_offsets[b] + pos_ids[b]) as usize;
        let q_slice = &mut q[b * n_q * head_dim..(b + 1) * n_q * head_dim];
        let k_slice = &mut k[b * n_kv * head_dim..(b + 1) * n_kv * head_dim];
        let v_slice = &v[b * n_kv * head_dim..(b + 1) * n_kv * head_dim];
        ref_qk_norm_kv_append_nvfp4(
            q_slice, k_slice, v_slice, kv_k_u8, kv_k_sc, kv_v_u8, kv_v_sc, tok_slot, 1, n_q, n_kv,
            head_dim, eps,
        );
    }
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
    let gqa = n_q_heads / n_kv_heads;
    let mut out = vec![0u16; n_toks * n_q_heads * head_dim];

    for t in 0..n_toks {
        let q_pos = pos0 + t;
        let end_pos = q_pos + 1;
        let start_pos = if window > 0 && end_pos > window {
            end_pos - window
        } else {
            0
        };
        for (qh, &sink_val) in sinks.iter().enumerate().take(n_q_heads) {
            let kvh = qh / gqa;
            let q_base = (t * n_q_heads + qh) * head_dim;
            let mut m = f64::from(sink_val);
            let mut l = 1.0_f64;
            let mut acc = vec![0.0_f64; head_dim];

            for p in start_pos..end_pos {
                let slot = if is_ring { p % kv_cap } else { p };
                let kv_base = (slot * n_kv_heads + kvh) * head_dim;
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += bf16_to_f64(q[q_base + d]) * bf16_to_f64(k_cache[kv_base + d]);
                }
                let raw = dot * scale;
                let logit = if softcap > 0.0 {
                    softcap * (raw / softcap).tanh()
                } else {
                    raw
                };
                let m_new = m.max(logit);
                let alpha = (m - m_new).exp();
                let prob = (logit - m_new).exp();
                l = l * alpha + prob;
                for d in 0..head_dim {
                    acc[d] = acc[d] * alpha + prob * bf16_to_f64(v_cache[kv_base + d]);
                }
                m = m_new;
            }
            for d in 0..head_dim {
                out[q_base + d] = f64_to_bf16(acc[d] / l);
            }
        }
    }
    out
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
    let mut out = vec![0u16; n_tokens * n_heads * head_dim];
    for t in 0..n_tokens {
        for (h, &sink_f32) in attn_sink.iter().enumerate().take(n_heads) {
            let q_base = (t * n_heads + h) * head_dim;
            let mut valid = Vec::new();
            let mut max_score = -1e30_f64;
            for j in 0..max_k {
                let raw = topk_idxs[t * max_k + j];
                if let Ok(idx) = usize::try_from(raw)
                    && idx < kv_len
                {
                    let mut dot = 0.0_f64;
                    for d in 0..head_dim {
                        dot += bf16_to_f64(q[q_base + d]) * bf16_to_f64(kv[idx * head_dim + d]);
                    }
                    let sc = dot * softmax_scale;
                    if sc > max_score {
                        max_score = sc;
                    }
                    valid.push((idx, sc));
                }
            }
            if valid.is_empty() {
                continue;
            }
            let sink = f64::from(sink_f32);
            let m_final = max_score.max(sink);
            let mut sum_exp = (sink - m_final).exp();
            let mut acc = vec![0.0_f64; head_dim];
            for &(idx, sc) in &valid {
                let w = (sc - m_final).exp();
                sum_exp += w;
                for d in 0..head_dim {
                    acc[d] += w * bf16_to_f64(kv[idx * head_dim + d]);
                }
            }
            for d in 0..head_dim {
                out[q_base + d] = f64_to_bf16(acc[d] / sum_exp);
            }
        }
    }
    out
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
    let mut out = vec![0.0_f32; n_tokens * kv_len];
    for t in 0..n_tokens {
        for s in 0..kv_len {
            let mut total = 0.0_f64;
            for h in 0..n_heads {
                let q_base = (t * n_heads + h) * head_dim;
                let mut dot = 0.0_f64;
                for d in 0..head_dim {
                    dot += bf16_to_f64(q[q_base + d]) * bf16_to_f64(k[s * head_dim + d]);
                }
                total += dot.max(0.0) * f64::from(weights[t * n_heads + h]);
            }
            out[t * kv_len + s] = total as f32;
        }
    }
    out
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
    let half_d = head_dim / 2;
    let n_blk16 = head_dim / 16;
    let mut kv_f64 = vec![0.0_f64; kv_len * head_dim];
    for r in 0..kv_len {
        for b in 0..n_blk16 {
            let vals = dequant_nvfp4_block16(
                &kv_q[r * half_d + b * 8..r * half_d + (b + 1) * 8],
                kv_s[r * n_blk16 + b],
                1.0,
            );
            kv_f64[r * head_dim + b * 16..r * head_dim + (b + 1) * 16].copy_from_slice(&vals);
        }
    }
    let mut out = vec![0u16; n_tokens * n_heads * head_dim];
    for t in 0..n_tokens {
        for (h, &sink_f32) in attn_sink.iter().enumerate().take(n_heads) {
            let q_base = (t * n_heads + h) * head_dim;
            let mut valid = Vec::new();
            let mut scores = Vec::new();
            for j in 0..max_k {
                let raw = topk_idxs[t * max_k + j];
                if let Ok(row) = usize::try_from(raw)
                    && row < kv_len
                {
                    let mut dot = 0.0_f64;
                    for d in 0..head_dim {
                        dot += bf16_to_f64(q[q_base + d]) * kv_f64[row * head_dim + d];
                    }
                    valid.push(row);
                    scores.push(dot * softmax_scale);
                }
            }
            if valid.is_empty() {
                continue;
            }
            let sink = f64::from(sink_f32);
            let m = scores.iter().copied().fold(sink, f64::max);
            let mut denom = (sink - m).exp();
            let mut acc = vec![0.0_f64; head_dim];
            for (&row, &sc) in valid.iter().zip(&scores) {
                let w = (sc - m).exp();
                denom += w;
                for d in 0..head_dim {
                    acc[d] += w * kv_f64[row * head_dim + d];
                }
            }
            let inv = 1.0 / denom;
            for d in 0..head_dim {
                out[q_base + d] = f64_to_bf16(acc[d] * inv);
            }
        }
    }
    out
}
