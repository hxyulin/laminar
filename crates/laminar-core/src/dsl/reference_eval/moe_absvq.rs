//! FWHT-256, AbsVQ (4D-256 / 4096 / 8D-256 / 8D-16), and CSR grouped MoE `f64` reference oracles.

use super::{
    bf16_to_f64, dequant_mxfp4_block32, dequant_nvfp4_block16, f16_to_f64, f64_to_bf16,
    fp4_e2m1_to_f64, fwht256_in_place_f64, ue8m0_to_f64,
};

/// FP64 reference oracle for `laminar_fwht256_bf16_to_f32`.
#[must_use]
pub fn ref_fwht256_bf16_to_f32(src: &[u16], rows: usize, k: usize) -> Vec<f32> {
    let mut dst = vec![0.0_f32; rows * k];
    for r in 0..rows {
        for ch in 0..(k / 256) {
            let mut buf = [0.0_f64; 256];
            for i in 0..256 {
                buf[i] = bf16_to_f64(src[r * k + ch * 256 + i]);
            }
            fwht256_in_place_f64(&mut buf);
            for i in 0..256 {
                dst[r * k + ch * 256 + i] = buf[i] as f32;
            }
        }
    }
    dst
}

fn apply_clamped_swiglu_f64(gate: f64, up: f64, limit: f64) -> f64 {
    let (g, u) = if limit > 0.0 {
        (gate.min(limit), up.clamp(-limit, limit))
    } else {
        (gate, up)
    };
    let silu = g / (1.0 + (-g).exp());
    silu * u
}

fn absvq4d256_dot_row_f64(
    x_bf16: &[u16],
    q_row: &[u8],
    s_row: &[u16],
    cb_u8: &[u8],
    dim: usize,
    group_shift: usize,
) -> f64 {
    let n_chunks = dim / 256;
    let mut acc = 0.0_f64;
    for ch in 0..n_chunks {
        let c0 = ch * 256;
        let mut rx = [0.0_f64; 256];
        for i in 0..256 {
            rx[i] = bf16_to_f64(x_bf16[c0 + i]);
        }
        fwht256_in_place_f64(&mut rx);
        let ch_q = &q_row[ch * 96..(ch + 1) * 96];
        for ln in 0..32 {
            let idx0 = usize::from(ch_q[ln * 2]);
            let idx1 = usize::from(ch_q[ln * 2 + 1]);
            let sgn = ch_q[64 + ln];
            let s_idx = (c0 + ln * 8) >> group_shift;
            let sc64 = f16_to_f64(s_row[s_idx]) * 0.015_625;
            let mut sub = 0.0_f64;
            for j in 0..4 {
                let c0v = f64::from(cb_u8[idx0 * 4 + j]);
                let c1v = f64::from(cb_u8[idx1 * 4 + j]);
                let w0 = if ((sgn >> j) & 1) != 0 { -c0v } else { c0v };
                let w1 = if ((sgn >> (j + 4)) & 1) != 0 {
                    -c1v
                } else {
                    c1v
                };
                sub += w0 * rx[ln * 8 + j] + w1 * rx[ln * 8 + 4 + j];
            }
            acc += sub * sc64;
        }
    }
    acc
}

fn absvq4096_dot_row_f64(
    x_bf16: &[u16],
    q_row: &[u8],
    s_row: &[u16],
    cb_u8: &[u8],
    dim: usize,
    group_shift: usize,
) -> f64 {
    let n_chunks = dim / 256;
    let mut acc = 0.0_f64;
    for ch in 0..n_chunks {
        let c0 = ch * 256;
        let mut rx = [0.0_f64; 256];
        for i in 0..256 {
            rx[i] = bf16_to_f64(x_bf16[c0 + i]);
        }
        fwht256_in_place_f64(&mut rx);
        let ch_q = &q_row[ch * 80..(ch + 1) * 80];
        for ln in 0..32 {
            let pair_off = (ln >> 1) * 3;
            let idx = if (ln & 1) != 0 {
                (usize::from(ch_q[pair_off + 1]) >> 4) | (usize::from(ch_q[pair_off + 2]) << 4)
            } else {
                usize::from(ch_q[pair_off]) | ((usize::from(ch_q[pair_off + 1]) & 0x0F) << 8)
            };
            let sgn = ch_q[48 + ln];
            let s_idx = (c0 + ln * 8) >> group_shift;
            let sc64 = f16_to_f64(s_row[s_idx]) * 0.015_625;
            let mut sub = 0.0_f64;
            for j in 0..8 {
                let cv = f64::from(cb_u8[idx * 8 + j]);
                let wv = if ((sgn >> j) & 1) != 0 { -cv } else { cv };
                sub += wv * rx[ln * 8 + j];
            }
            acc += sub * sc64;
        }
    }
    acc
}

/// FP64 reference oracle for `laminar_moe_absvq4d256_gate_up_swiglu`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq4d256_gate_up_swiglu."
)]
#[must_use]
pub fn ref_moe_absvq4d256_gate_up_swiglu(
    x: &[u16],
    topk_ids: &[u32],
    w_gate_q: &[u8],
    w_gate_s: &[u16],
    w_up_q: &[u8],
    w_up_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    group_shift: usize,
    swiglu_limit: f64,
) -> Vec<u16> {
    let row_bytes = (hidden_dim / 256) * 96;
    let row_scales = hidden_dim >> group_shift;
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for t in 0..num_tokens {
        let x_row = &x[t * hidden_dim..(t + 1) * hidden_dim];
        for s in 0..topk {
            let e = topk_ids[t * topk + s] as usize;
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let g = absvq4d256_dot_row_f64(
                    x_row,
                    &w_gate_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w_gate_s[erow * row_scales..(erow + 1) * row_scales],
                    cb_u8,
                    hidden_dim,
                    group_shift,
                );
                let u = absvq4d256_dot_row_f64(
                    x_row,
                    &w_up_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w_up_s[erow * row_scales..(erow + 1) * row_scales],
                    cb_u8,
                    hidden_dim,
                    group_shift,
                );
                out[(t * topk + s) * inter_dim + n] =
                    f64_to_bf16(apply_clamped_swiglu_f64(g, u, swiglu_limit));
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_moe_absvq4d256_w2_combine`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq4d256_w2_combine."
)]
#[must_use]
pub fn ref_moe_absvq4d256_w2_combine(
    expert_hidden: &[u16],
    topk_ids: &[u32],
    topk_weights: &[f32],
    w2_q: &[u8],
    w2_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    group_shift: usize,
) -> Vec<u16> {
    let row_bytes = (hidden_dim / 256) * 96;
    let row_scales = hidden_dim >> group_shift;
    let mut out = vec![0u16; num_tokens * latent_dim];
    for t in 0..num_tokens {
        for d in 0..latent_dim {
            let mut tot = 0.0_f64;
            for s in 0..topk {
                let ts = t * topk + s;
                let e = topk_ids[ts] as usize;
                let wt = f64::from(topk_weights[ts]);
                let erow = e * latent_dim + d;
                let acc = absvq4d256_dot_row_f64(
                    &expert_hidden[ts * hidden_dim..(ts + 1) * hidden_dim],
                    &w2_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w2_s[erow * row_scales..(erow + 1) * row_scales],
                    cb_u8,
                    hidden_dim,
                    group_shift,
                );
                tot += wt * acc;
            }
            out[t * latent_dim + d] = f64_to_bf16(tot);
        }
    }
    out
}

/// FP64 reference oracle for `laminar_moe_absvq4096_w2_combine`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq4096_w2_combine."
)]
#[must_use]
pub fn ref_moe_absvq4096_w2_combine(
    expert_hidden: &[u16],
    topk_ids: &[u32],
    topk_weights: &[f32],
    w2_q: &[u8],
    w2_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    group_shift: usize,
) -> Vec<u16> {
    let row_bytes = (hidden_dim / 256) * 80;
    let row_scales = hidden_dim >> group_shift;
    let mut out = vec![0u16; num_tokens * latent_dim];
    for t in 0..num_tokens {
        for d in 0..latent_dim {
            let mut tot = 0.0_f64;
            for s in 0..topk {
                let ts = t * topk + s;
                let e = topk_ids[ts] as usize;
                let wt = f64::from(topk_weights[ts]);
                let erow = e * latent_dim + d;
                let acc = absvq4096_dot_row_f64(
                    &expert_hidden[ts * hidden_dim..(ts + 1) * hidden_dim],
                    &w2_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w2_s[erow * row_scales..(erow + 1) * row_scales],
                    cb_u8,
                    hidden_dim,
                    group_shift,
                );
                tot += wt * acc;
            }
            out[t * latent_dim + d] = f64_to_bf16(tot);
        }
    }
    out
}

fn absvq8d_small_dot_rot_f64(
    rx: &[f64],
    q_row: &[u8],
    s_row: &[u16],
    cb_u8: &[u8],
    dim: usize,
    group_shift: usize,
    is_8d16: bool,
) -> f64 {
    let n_chunks = dim / 256;
    let ch_bytes = if is_8d16 { 48 } else { 64 };
    let mut acc = 0.0_f64;
    for ch in 0..n_chunks {
        let c0 = ch * 256;
        let ch_q = &q_row[ch * ch_bytes..(ch + 1) * ch_bytes];
        for ln in 0..32 {
            let (idx, sgn) = if is_8d16 {
                let nb = ch_q[ln >> 1];
                let i = usize::from(if (ln & 1) == 0 { nb & 0x0F } else { nb >> 4 });
                (i, ch_q[16 + ln])
            } else {
                (usize::from(ch_q[ln * 2]), ch_q[ln * 2 + 1])
            };
            let s_idx = (c0 + ln * 8) >> group_shift;
            let sc64 = f16_to_f64(s_row[s_idx]) * 0.015_625;
            let mut sub = 0.0_f64;
            for j in 0..8 {
                let cv = f64::from(cb_u8[idx * 8 + j]);
                let wv = if ((sgn >> j) & 1) != 0 { -cv } else { cv };
                sub += wv * rx[c0 + ln * 8 + j];
            }
            acc += sub * sc64;
        }
    }
    acc
}

fn absvq8d_small_dot_bf16_f64(
    x_bf16: &[u16],
    q_row: &[u8],
    s_row: &[u16],
    cb_u8: &[u8],
    dim: usize,
    group_shift: usize,
    is_8d16: bool,
) -> f64 {
    let n_chunks = dim / 256;
    let mut rx = vec![0.0_f64; dim];
    for ch in 0..n_chunks {
        let mut buf = [0.0_f64; 256];
        for i in 0..256 {
            buf[i] = bf16_to_f64(x_bf16[ch * 256 + i]);
        }
        fwht256_in_place_f64(&mut buf);
        rx[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
    }
    absvq8d_small_dot_rot_f64(&rx, q_row, s_row, cb_u8, dim, group_shift, is_8d16)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shared FP64 oracle for AbsVQ-8D-256 and AbsVQ-8D-16 Gate+Up+SwiGLU."
)]
fn ref_moe_absvq8d_small_gate_up_swiglu(
    x: &[u16],
    topk_ids: &[u32],
    w_gate_q: &[u8],
    w_gate_s: &[u16],
    w_up_q: &[u8],
    w_up_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    group_shift: usize,
    swiglu_limit: f64,
    is_8d16: bool,
) -> Vec<u16> {
    let ch_bytes = if is_8d16 { 48 } else { 64 };
    let row_bytes = (hidden_dim / 256) * ch_bytes;
    let row_scales = hidden_dim >> group_shift;
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for t in 0..num_tokens {
        let x_row = &x[t * hidden_dim..(t + 1) * hidden_dim];
        for s in 0..topk {
            let e = topk_ids[t * topk + s] as usize;
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let g = absvq8d_small_dot_bf16_f64(
                    x_row,
                    &w_gate_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w_gate_s[erow * row_scales..(erow + 1) * row_scales],
                    cb_u8,
                    hidden_dim,
                    group_shift,
                    is_8d16,
                );
                let u = absvq8d_small_dot_bf16_f64(
                    x_row,
                    &w_up_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w_up_s[erow * row_scales..(erow + 1) * row_scales],
                    cb_u8,
                    hidden_dim,
                    group_shift,
                    is_8d16,
                );
                out[(t * topk + s) * inter_dim + n] =
                    f64_to_bf16(apply_clamped_swiglu_f64(g, u, swiglu_limit));
            }
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shared FP64 oracle for AbsVQ-8D-256 and AbsVQ-8D-16 W2+Combine."
)]
fn ref_moe_absvq8d_small_w2_combine(
    expert_hidden: &[u16],
    topk_ids: &[u32],
    topk_weights: &[f32],
    w2_q: &[u8],
    w2_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    group_shift: usize,
    is_8d16: bool,
) -> Vec<u16> {
    let ch_bytes = if is_8d16 { 48 } else { 64 };
    let row_bytes = (hidden_dim / 256) * ch_bytes;
    let row_scales = hidden_dim >> group_shift;
    let mut out = vec![0u16; num_tokens * latent_dim];
    for t in 0..num_tokens {
        for d in 0..latent_dim {
            let mut tot = 0.0_f64;
            for s in 0..topk {
                let ts = t * topk + s;
                let e = topk_ids[ts] as usize;
                let wt = f64::from(topk_weights[ts]);
                let erow = e * latent_dim + d;
                let acc = absvq8d_small_dot_bf16_f64(
                    &expert_hidden[ts * hidden_dim..(ts + 1) * hidden_dim],
                    &w2_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w2_s[erow * row_scales..(erow + 1) * row_scales],
                    cb_u8,
                    hidden_dim,
                    group_shift,
                    is_8d16,
                );
                tot += wt * acc;
            }
            out[t * latent_dim + d] = f64_to_bf16(tot);
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shared FP64 oracle for AbsVQ-8D-256 and AbsVQ-8D-16 CSR Gate+Up+SwiGLU."
)]
fn ref_moe_absvq8d_small_gate_up_swiglu_csr(
    x: &[u16],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w_gate_q: &[u8],
    w_gate_s: &[u16],
    w_up_q: &[u8],
    w_up_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    group_shift: u32,
    swiglu_limit: f32,
    pre_rotated: bool,
    is_8d16: bool,
) -> Vec<u16> {
    let ch_bytes = if is_8d16 { 48 } else { 64 };
    let n_chunks = hidden_dim / 256;
    let row_bytes = n_chunks * ch_bytes;
    let row_scales = hidden_dim >> group_shift;
    let mut x_rot = vec![0.0_f64; num_tokens * hidden_dim];
    for t in 0..num_tokens {
        for ch in 0..n_chunks {
            let mut buf = [0.0_f64; 256];
            for j in 0..256 {
                buf[j] = bf16_to_f64(x[t * hidden_dim + ch * 256 + j]);
            }
            if !pre_rotated {
                fwht256_in_place_f64(&mut buf);
            }
            x_rot[t * hidden_dim + ch * 256..t * hidden_dim + (ch + 1) * 256].copy_from_slice(&buf);
        }
    }
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for u in 0..num_unique {
        let e = unique_expert_ids[u] as usize;
        let start = csr_offsets[u] as usize;
        let end = csr_offsets[u + 1] as usize;
        for &ts_u32 in &sorted_tok_slot[start..end] {
            let ts = ts_u32 as usize;
            let tok_idx = ts / topk;
            let rx = &x_rot[tok_idx * hidden_dim..(tok_idx + 1) * hidden_dim];
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let ag = absvq8d_small_dot_rot_f64(
                    rx,
                    &w_gate_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w_gate_s[erow * row_scales..(erow + 1) * row_scales],
                    cb_u8,
                    hidden_dim,
                    group_shift as usize,
                    is_8d16,
                );
                let au = absvq8d_small_dot_rot_f64(
                    rx,
                    &w_up_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w_up_s[erow * row_scales..(erow + 1) * row_scales],
                    cb_u8,
                    hidden_dim,
                    group_shift as usize,
                    is_8d16,
                );
                out[ts * inter_dim + n] =
                    f64_to_bf16(apply_clamped_swiglu_f64(ag, au, f64::from(swiglu_limit)));
            }
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shared FP64 oracle for AbsVQ-8D-256 and AbsVQ-8D-16 CSR W2+Combine."
)]
fn ref_moe_absvq8d_small_w2_combine_csr(
    expert_hidden: &[u16],
    topk_weights: &[f32],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w2_q: &[u8],
    w2_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    group_shift: u32,
    pre_rotated: bool,
    is_8d16: bool,
) -> Vec<u16> {
    let ch_bytes = if is_8d16 { 48 } else { 64 };
    let n_chunks = hidden_dim / 256;
    let row_bytes = n_chunks * ch_bytes;
    let row_scales = hidden_dim >> group_shift;
    let mut acc_out = vec![0.0_f64; num_tokens * latent_dim];
    for u in 0..num_unique {
        let e = unique_expert_ids[u] as usize;
        let start = csr_offsets[u] as usize;
        let end = csr_offsets[u + 1] as usize;
        for &ts_u32 in &sorted_tok_slot[start..end] {
            let ts = ts_u32 as usize;
            let tok_idx = ts / topk;
            let wt = f64::from(topk_weights[ts]);
            let mut h_rot = vec![0.0_f64; hidden_dim];
            for ch in 0..n_chunks {
                let mut buf = [0.0_f64; 256];
                for j in 0..256 {
                    buf[j] = bf16_to_f64(expert_hidden[ts * hidden_dim + ch * 256 + j]);
                }
                if !pre_rotated {
                    fwht256_in_place_f64(&mut buf);
                }
                h_rot[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
            }
            for d in 0..latent_dim {
                let erow = e * latent_dim + d;
                let acc = absvq8d_small_dot_rot_f64(
                    &h_rot,
                    &w2_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w2_s[erow * row_scales..(erow + 1) * row_scales],
                    cb_u8,
                    hidden_dim,
                    group_shift as usize,
                    is_8d16,
                );
                acc_out[tok_idx * latent_dim + d] += wt * acc;
            }
        }
    }
    acc_out.into_iter().map(f64_to_bf16).collect()
}

/// FP64 reference oracle for `laminar_moe_absvq8d256_gate_up_swiglu`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq8d256_gate_up_swiglu."
)]
#[must_use]
pub fn ref_moe_absvq8d256_gate_up_swiglu(
    x: &[u16],
    topk_ids: &[u32],
    w_gate_q: &[u8],
    w_gate_s: &[u16],
    w_up_q: &[u8],
    w_up_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    group_shift: usize,
    swiglu_limit: f64,
) -> Vec<u16> {
    ref_moe_absvq8d_small_gate_up_swiglu(
        x,
        topk_ids,
        w_gate_q,
        w_gate_s,
        w_up_q,
        w_up_s,
        cb_u8,
        num_tokens,
        topk,
        hidden_dim,
        inter_dim,
        group_shift,
        swiglu_limit,
        false,
    )
}

/// FP64 reference oracle for `laminar_moe_absvq8d256_w2_combine`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq8d256_w2_combine."
)]
#[must_use]
pub fn ref_moe_absvq8d256_w2_combine(
    expert_hidden: &[u16],
    topk_ids: &[u32],
    topk_weights: &[f32],
    w2_q: &[u8],
    w2_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    group_shift: usize,
) -> Vec<u16> {
    ref_moe_absvq8d_small_w2_combine(
        expert_hidden,
        topk_ids,
        topk_weights,
        w2_q,
        w2_s,
        cb_u8,
        num_tokens,
        topk,
        latent_dim,
        hidden_dim,
        group_shift,
        false,
    )
}

/// FP64 reference oracle for `laminar_moe_absvq8d256_gate_up_swiglu_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq8d256_gate_up_swiglu_csr."
)]
#[must_use]
pub fn ref_moe_absvq8d256_gate_up_swiglu_csr(
    x: &[u16],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w_gate_q: &[u8],
    w_gate_s: &[u16],
    w_up_q: &[u8],
    w_up_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    group_shift: u32,
    swiglu_limit: f32,
    pre_rotated: bool,
) -> Vec<u16> {
    ref_moe_absvq8d_small_gate_up_swiglu_csr(
        x,
        unique_expert_ids,
        csr_offsets,
        sorted_tok_slot,
        num_unique,
        w_gate_q,
        w_gate_s,
        w_up_q,
        w_up_s,
        cb_u8,
        num_tokens,
        topk,
        hidden_dim,
        inter_dim,
        group_shift,
        swiglu_limit,
        pre_rotated,
        false,
    )
}

/// FP64 reference oracle for `laminar_moe_absvq8d256_w2_combine_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq8d256_w2_combine_csr."
)]
#[must_use]
pub fn ref_moe_absvq8d256_w2_combine_csr(
    expert_hidden: &[u16],
    topk_weights: &[f32],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w2_q: &[u8],
    w2_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    group_shift: u32,
    pre_rotated: bool,
) -> Vec<u16> {
    ref_moe_absvq8d_small_w2_combine_csr(
        expert_hidden,
        topk_weights,
        unique_expert_ids,
        csr_offsets,
        sorted_tok_slot,
        num_unique,
        w2_q,
        w2_s,
        cb_u8,
        num_tokens,
        topk,
        latent_dim,
        hidden_dim,
        group_shift,
        pre_rotated,
        false,
    )
}

/// FP64 reference oracle for `laminar_moe_absvq8d16_gate_up_swiglu`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq8d16_gate_up_swiglu."
)]
#[must_use]
pub fn ref_moe_absvq8d16_gate_up_swiglu(
    x: &[u16],
    topk_ids: &[u32],
    w_gate_q: &[u8],
    w_gate_s: &[u16],
    w_up_q: &[u8],
    w_up_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    group_shift: usize,
    swiglu_limit: f64,
) -> Vec<u16> {
    ref_moe_absvq8d_small_gate_up_swiglu(
        x,
        topk_ids,
        w_gate_q,
        w_gate_s,
        w_up_q,
        w_up_s,
        cb_u8,
        num_tokens,
        topk,
        hidden_dim,
        inter_dim,
        group_shift,
        swiglu_limit,
        true,
    )
}

/// FP64 reference oracle for `laminar_moe_absvq8d16_w2_combine`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq8d16_w2_combine."
)]
#[must_use]
pub fn ref_moe_absvq8d16_w2_combine(
    expert_hidden: &[u16],
    topk_ids: &[u32],
    topk_weights: &[f32],
    w2_q: &[u8],
    w2_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    group_shift: usize,
) -> Vec<u16> {
    ref_moe_absvq8d_small_w2_combine(
        expert_hidden,
        topk_ids,
        topk_weights,
        w2_q,
        w2_s,
        cb_u8,
        num_tokens,
        topk,
        latent_dim,
        hidden_dim,
        group_shift,
        true,
    )
}

/// FP64 reference oracle for `laminar_moe_absvq8d16_gate_up_swiglu_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq8d16_gate_up_swiglu_csr."
)]
#[must_use]
pub fn ref_moe_absvq8d16_gate_up_swiglu_csr(
    x: &[u16],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w_gate_q: &[u8],
    w_gate_s: &[u16],
    w_up_q: &[u8],
    w_up_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    group_shift: u32,
    swiglu_limit: f32,
    pre_rotated: bool,
) -> Vec<u16> {
    ref_moe_absvq8d_small_gate_up_swiglu_csr(
        x,
        unique_expert_ids,
        csr_offsets,
        sorted_tok_slot,
        num_unique,
        w_gate_q,
        w_gate_s,
        w_up_q,
        w_up_s,
        cb_u8,
        num_tokens,
        topk,
        hidden_dim,
        inter_dim,
        group_shift,
        swiglu_limit,
        pre_rotated,
        true,
    )
}

/// FP64 reference oracle for `laminar_moe_absvq8d16_w2_combine_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq8d16_w2_combine_csr."
)]
#[must_use]
pub fn ref_moe_absvq8d16_w2_combine_csr(
    expert_hidden: &[u16],
    topk_weights: &[f32],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w2_q: &[u8],
    w2_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    group_shift: u32,
    pre_rotated: bool,
) -> Vec<u16> {
    ref_moe_absvq8d_small_w2_combine_csr(
        expert_hidden,
        topk_weights,
        unique_expert_ids,
        csr_offsets,
        sorted_tok_slot,
        num_unique,
        w2_q,
        w2_s,
        cb_u8,
        num_tokens,
        topk,
        latent_dim,
        hidden_dim,
        group_shift,
        pre_rotated,
        true,
    )
}

/// FP64 reference oracle for `laminar_moe_mxfp4_gate_up_swiglu`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_mxfp4_gate_up_swiglu."
)]
#[must_use]
pub fn ref_moe_mxfp4_gate_up_swiglu(
    x: &[u16],
    topk_ids: &[u32],
    w_gate_q: &[u8],
    w_gate_s: &[u8],
    w_up_q: &[u8],
    w_up_s: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    swiglu_limit: f64,
) -> Vec<u16> {
    let n_blk = hidden_dim / 32;
    let row_q = hidden_dim / 2;
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for t in 0..num_tokens {
        for s in 0..topk {
            let e = topk_ids[t * topk + s] as usize;
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let mut g = 0.0_f64;
                let mut u = 0.0_f64;
                for b in 0..n_blk {
                    let wg = dequant_mxfp4_block32(
                        &w_gate_q[erow * row_q + b * 16..erow * row_q + (b + 1) * 16],
                        w_gate_s[erow * n_blk + b],
                    );
                    let wu = dequant_mxfp4_block32(
                        &w_up_q[erow * row_q + b * 16..erow * row_q + (b + 1) * 16],
                        w_up_s[erow * n_blk + b],
                    );
                    for j in 0..32 {
                        let xv = bf16_to_f64(x[t * hidden_dim + b * 32 + j]);
                        g += wg[j] * xv;
                        u += wu[j] * xv;
                    }
                }
                out[(t * topk + s) * inter_dim + n] =
                    f64_to_bf16(apply_clamped_swiglu_f64(g, u, swiglu_limit));
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_moe_nvfp4_pe_gate_up_swiglu`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_nvfp4_pe_gate_up_swiglu."
)]
#[must_use]
pub fn ref_moe_nvfp4_pe_gate_up_swiglu(
    x: &[u16],
    topk_ids: &[u32],
    w_gate_q: &[u8],
    w_gate_s: &[u8],
    w_gate_gs2: &[f32],
    w_up_q: &[u8],
    w_up_s: &[u8],
    w_up_gs2: &[f32],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    swiglu_limit: f64,
) -> Vec<u16> {
    let n_blk = hidden_dim / 16;
    let row_q = hidden_dim / 2;
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for t in 0..num_tokens {
        for s in 0..topk {
            let e = topk_ids[t * topk + s] as usize;
            let gs2_g = f64::from(w_gate_gs2[e]);
            let gs2_u = f64::from(w_up_gs2[e]);
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let mut g = 0.0_f64;
                let mut u = 0.0_f64;
                for b in 0..n_blk {
                    let wg = dequant_nvfp4_block16(
                        &w_gate_q[erow * row_q + b * 8..erow * row_q + (b + 1) * 8],
                        w_gate_s[erow * n_blk + b],
                        gs2_g,
                    );
                    let wu = dequant_nvfp4_block16(
                        &w_up_q[erow * row_q + b * 8..erow * row_q + (b + 1) * 8],
                        w_up_s[erow * n_blk + b],
                        gs2_u,
                    );
                    for j in 0..16 {
                        let xv = bf16_to_f64(x[t * hidden_dim + b * 16 + j]);
                        g += wg[j] * xv;
                        u += wu[j] * xv;
                    }
                }
                out[(t * topk + s) * inter_dim + n] =
                    f64_to_bf16(apply_clamped_swiglu_f64(g, u, swiglu_limit));
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_moe_nvfp4_pe_w2_combine`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_nvfp4_pe_w2_combine."
)]
#[must_use]
pub fn ref_moe_nvfp4_pe_w2_combine(
    expert_hidden: &[u16],
    topk_ids: &[u32],
    topk_weights: &[f32],
    w2_q: &[u8],
    w2_s: &[u8],
    w_gs2: &[f32],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
) -> Vec<u16> {
    let n_blk = hidden_dim / 16;
    let row_q = hidden_dim / 2;
    let mut out = vec![0u16; num_tokens * latent_dim];
    for t in 0..num_tokens {
        for d in 0..latent_dim {
            let mut tot = 0.0_f64;
            for s in 0..topk {
                let ts = t * topk + s;
                let e = topk_ids[ts] as usize;
                let wt = f64::from(topk_weights[ts]);
                let gs2 = f64::from(w_gs2[e]);
                let erow = e * latent_dim + d;
                let mut acc = 0.0_f64;
                for b in 0..n_blk {
                    let wv = dequant_nvfp4_block16(
                        &w2_q[erow * row_q + b * 8..erow * row_q + (b + 1) * 8],
                        w2_s[erow * n_blk + b],
                        gs2,
                    );
                    for j in 0..16 {
                        acc += wv[j] * bf16_to_f64(expert_hidden[ts * hidden_dim + b * 16 + j]);
                    }
                }
                tot += wt * acc;
            }
            out[t * latent_dim + d] = f64_to_bf16(tot);
        }
    }
    out
}

/// FP64 reference oracle for `laminar_fwht256_bf16`.
#[must_use]
pub fn ref_fwht256_bf16(src: &[u16], rows: usize, k: usize) -> Vec<u16> {
    assert_eq!(k % 256, 0);
    let mut out = vec![0u16; rows * k];
    for r in 0..rows {
        for ch in 0..(k / 256) {
            let base = r * k + ch * 256;
            let mut buf = [0.0_f64; 256];
            for j in 0..256 {
                buf[j] = bf16_to_f64(src[base + j]);
            }
            fwht256_in_place_f64(&mut buf);
            for j in 0..256 {
                out[base + j] = f64_to_bf16(buf[j]);
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_moe_absvq4096_gate_up_swiglu`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq4096_gate_up_swiglu."
)]
#[must_use]
pub fn ref_moe_absvq4096_gate_up_swiglu(
    x: &[u16],
    topk_ids: &[u32],
    w_gate_q: &[u8],
    w_gate_s: &[u16],
    w_up_q: &[u8],
    w_up_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    group_shift: u32,
    swiglu_limit: f32,
) -> Vec<u16> {
    let n_chunks = hidden_dim / 256;
    let row_bytes = n_chunks * 80;
    let row_scales = hidden_dim >> group_shift;
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for t in 0..num_tokens {
        let mut x_rot = vec![0.0_f64; hidden_dim];
        for ch in 0..n_chunks {
            let mut buf = [0.0_f64; 256];
            for j in 0..256 {
                buf[j] = bf16_to_f64(x[t * hidden_dim + ch * 256 + j]);
            }
            fwht256_in_place_f64(&mut buf);
            x_rot[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
        }
        for s in 0..topk {
            let ts = t * topk + s;
            let e = topk_ids[ts] as usize;
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let mut ag = 0.0_f64;
                let mut au = 0.0_f64;
                for ch in 0..n_chunks {
                    let gq =
                        &w_gate_q[erow * row_bytes + ch * 80..erow * row_bytes + (ch + 1) * 80];
                    let uq = &w_up_q[erow * row_bytes + ch * 80..erow * row_bytes + (ch + 1) * 80];
                    for ln in 0..32 {
                        let po = (ln >> 1) * 3;
                        let gidx = if (ln & 1) == 0 {
                            usize::from(gq[po]) | (usize::from(gq[po + 1] & 0x0F) << 8)
                        } else {
                            usize::from(gq[po + 1] >> 4) | (usize::from(gq[po + 2]) << 4)
                        };
                        let gsgn = gq[48 + ln];
                        let uidx = if (ln & 1) == 0 {
                            usize::from(uq[po]) | (usize::from(uq[po + 1] & 0x0F) << 8)
                        } else {
                            usize::from(uq[po + 1] >> 4) | (usize::from(uq[po + 2]) << 4)
                        };
                        let usgn = uq[48 + ln];
                        let s_idx = erow * row_scales + ((ch * 256 + ln * 8) >> group_shift);
                        let gsc = f16_to_f64(w_gate_s[s_idx]) * (1.0 / 64.0);
                        let usc = f16_to_f64(w_up_s[s_idx]) * (1.0 / 64.0);
                        let mut sg = 0.0_f64;
                        let mut su = 0.0_f64;
                        for j in 0..8 {
                            let xv = x_rot[ch * 256 + ln * 8 + j];
                            let gc = f64::from(cb_u8[gidx * 8 + j]);
                            let uc = f64::from(cb_u8[uidx * 8 + j]);
                            sg += if ((gsgn >> j) & 1) != 0 { -gc } else { gc } * xv;
                            su += if ((usgn >> j) & 1) != 0 { -uc } else { uc } * xv;
                        }
                        ag += sg * gsc;
                        au += su * usc;
                    }
                }
                out[ts * inter_dim + n] =
                    f64_to_bf16(apply_clamped_swiglu_f64(ag, au, f64::from(swiglu_limit)));
            }
        }
    }
    out
}

/// Output tuple from [`ref_moe_csr_group_u32`]:
/// `(unique_expert_ids, csr_offsets, sorted_tok_slot, num_unique)`.
pub type MoeCsrGroupOutput = (Vec<u32>, Vec<u32>, Vec<u32>, u32);

/// Exact reference oracle for `laminar_moe_csr_group_u32`.
#[must_use]
pub fn ref_moe_csr_group_u32(topk_ids: &[u32], num_experts: usize) -> MoeCsrGroupOutput {
    let n_exp = num_experts.min(512);
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); n_exp];
    for (i, &e) in topk_ids.iter().enumerate() {
        let eu = e as usize;
        if eu < n_exp {
            buckets[eu].push(i as u32);
        }
    }
    let mut unique_expert_ids = Vec::new();
    let mut csr_offsets = Vec::new();
    let mut sorted_tok_slot = Vec::new();
    let mut off = 0u32;
    for (e, slots) in buckets.iter().enumerate() {
        if !slots.is_empty() {
            unique_expert_ids.push(e as u32);
            csr_offsets.push(off);
            sorted_tok_slot.extend_from_slice(slots);
            off += slots.len() as u32;
        }
    }
    csr_offsets.push(off);
    let num_unique = unique_expert_ids.len() as u32;
    (unique_expert_ids, csr_offsets, sorted_tok_slot, num_unique)
}

/// FP64 reference oracle for `laminar_moe_nvfp4_pe_gate_up_swiglu_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_nvfp4_pe_gate_up_swiglu_csr."
)]
#[must_use]
pub fn ref_moe_nvfp4_pe_gate_up_swiglu_csr(
    x: &[u16],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w_gate_q: &[u8],
    w_gate_s: &[u8],
    w_gate_gs2: &[f32],
    w_up_q: &[u8],
    w_up_s: &[u8],
    w_up_gs2: &[f32],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    swiglu_limit: f32,
) -> Vec<u16> {
    let n_blk = hidden_dim / 16;
    let row_q = hidden_dim / 2;
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for u in 0..num_unique {
        let e = unique_expert_ids[u] as usize;
        let start = csr_offsets[u] as usize;
        let end = csr_offsets[u + 1] as usize;
        let g_gs2 = f64::from(w_gate_gs2[e]);
        let u_gs2 = f64::from(w_up_gs2[e]);
        for &ts_u32 in &sorted_tok_slot[start..end] {
            let ts = ts_u32 as usize;
            let tok_idx = ts / topk;
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let mut ag = 0.0_f64;
                let mut au = 0.0_f64;
                for b in 0..n_blk {
                    let wg = dequant_nvfp4_block16(
                        &w_gate_q[erow * row_q + b * 8..erow * row_q + (b + 1) * 8],
                        w_gate_s[erow * n_blk + b],
                        g_gs2,
                    );
                    let wu = dequant_nvfp4_block16(
                        &w_up_q[erow * row_q + b * 8..erow * row_q + (b + 1) * 8],
                        w_up_s[erow * n_blk + b],
                        u_gs2,
                    );
                    for j in 0..16 {
                        let xv = bf16_to_f64(x[tok_idx * hidden_dim + b * 16 + j]);
                        ag += wg[j] * xv;
                        au += wu[j] * xv;
                    }
                }
                out[ts * inter_dim + n] =
                    f64_to_bf16(apply_clamped_swiglu_f64(ag, au, f64::from(swiglu_limit)));
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_moe_nvfp4_pe_w2_combine_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_nvfp4_pe_w2_combine_csr."
)]
#[must_use]
pub fn ref_moe_nvfp4_pe_w2_combine_csr(
    expert_hidden: &[u16],
    topk_weights: &[f32],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w2_q: &[u8],
    w2_s: &[u8],
    w_gs2: &[f32],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
) -> Vec<u16> {
    let n_blk = hidden_dim / 16;
    let row_q = hidden_dim / 2;
    let mut acc_out = vec![0.0_f64; num_tokens * latent_dim];
    for u in 0..num_unique {
        let e = unique_expert_ids[u] as usize;
        let start = csr_offsets[u] as usize;
        let end = csr_offsets[u + 1] as usize;
        let gs2 = f64::from(w_gs2[e]);
        for &ts_u32 in &sorted_tok_slot[start..end] {
            let ts = ts_u32 as usize;
            let tok_idx = ts / topk;
            let wt = f64::from(topk_weights[ts]);
            for d in 0..latent_dim {
                let erow = e * latent_dim + d;
                let mut acc = 0.0_f64;
                for b in 0..n_blk {
                    let wv = dequant_nvfp4_block16(
                        &w2_q[erow * row_q + b * 8..erow * row_q + (b + 1) * 8],
                        w2_s[erow * n_blk + b],
                        gs2,
                    );
                    for j in 0..16 {
                        acc += wv[j] * bf16_to_f64(expert_hidden[ts * hidden_dim + b * 16 + j]);
                    }
                }
                acc_out[tok_idx * latent_dim + d] += wt * acc;
            }
        }
    }
    acc_out.into_iter().map(f64_to_bf16).collect()
}

/// FP64 reference oracle for `laminar_moe_mxfp4_gate_up_swiglu_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_mxfp4_gate_up_swiglu_csr."
)]
#[must_use]
pub fn ref_moe_mxfp4_gate_up_swiglu_csr(
    x: &[u16],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w_gate_q: &[u8],
    w_gate_s: &[u8],
    w_up_q: &[u8],
    w_up_s: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    swiglu_limit: f32,
) -> Vec<u16> {
    let n_blk = hidden_dim / 32;
    let row_q = hidden_dim / 2;
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for u in 0..num_unique {
        let e = unique_expert_ids[u] as usize;
        let start = csr_offsets[u] as usize;
        let end = csr_offsets[u + 1] as usize;
        for &ts_u32 in &sorted_tok_slot[start..end] {
            let ts = ts_u32 as usize;
            let tok_idx = ts / topk;
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let mut ag = 0.0_f64;
                let mut au = 0.0_f64;
                for b in 0..n_blk {
                    let scg = ue8m0_to_f64(w_gate_s[erow * n_blk + b]);
                    let scu = ue8m0_to_f64(w_up_s[erow * n_blk + b]);
                    for j in 0..16 {
                        let xv0 = bf16_to_f64(x[tok_idx * hidden_dim + b * 32 + 2 * j]);
                        let xv1 = bf16_to_f64(x[tok_idx * hidden_dim + b * 32 + 2 * j + 1]);
                        let bg = w_gate_q[erow * row_q + b * 16 + j];
                        let bu = w_up_q[erow * row_q + b * 16 + j];
                        ag += (fp4_e2m1_to_f64(bg & 0xF) * xv0 + fp4_e2m1_to_f64(bg >> 4) * xv1)
                            * scg;
                        au += (fp4_e2m1_to_f64(bu & 0xF) * xv0 + fp4_e2m1_to_f64(bu >> 4) * xv1)
                            * scu;
                    }
                }
                out[ts * inter_dim + n] =
                    f64_to_bf16(apply_clamped_swiglu_f64(ag, au, f64::from(swiglu_limit)));
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_moe_mxfp4_w2_combine_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_mxfp4_w2_combine_csr."
)]
#[must_use]
pub fn ref_moe_mxfp4_w2_combine_csr(
    expert_hidden: &[u16],
    topk_weights: &[f32],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w2_q: &[u8],
    w2_s: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
) -> Vec<u16> {
    let n_blk = hidden_dim / 32;
    let row_q = hidden_dim / 2;
    let mut acc_out = vec![0.0_f64; num_tokens * latent_dim];
    for u in 0..num_unique {
        let e = unique_expert_ids[u] as usize;
        let start = csr_offsets[u] as usize;
        let end = csr_offsets[u + 1] as usize;
        for &ts_u32 in &sorted_tok_slot[start..end] {
            let ts = ts_u32 as usize;
            let tok_idx = ts / topk;
            let wt = f64::from(topk_weights[ts]);
            for d in 0..latent_dim {
                let erow = e * latent_dim + d;
                let mut acc = 0.0_f64;
                for b in 0..n_blk {
                    let sc = ue8m0_to_f64(w2_s[erow * n_blk + b]);
                    for j in 0..16 {
                        let hv0 = bf16_to_f64(expert_hidden[ts * hidden_dim + b * 32 + 2 * j]);
                        let hv1 = bf16_to_f64(expert_hidden[ts * hidden_dim + b * 32 + 2 * j + 1]);
                        let bq = w2_q[erow * row_q + b * 16 + j];
                        acc +=
                            (fp4_e2m1_to_f64(bq & 0xF) * hv0 + fp4_e2m1_to_f64(bq >> 4) * hv1) * sc;
                    }
                }
                acc_out[tok_idx * latent_dim + d] += wt * acc;
            }
        }
    }
    acc_out.into_iter().map(f64_to_bf16).collect()
}

/// FP64 reference oracle for `laminar_moe_absvq4d256_gate_up_swiglu_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq4d256_gate_up_swiglu_csr."
)]
#[must_use]
pub fn ref_moe_absvq4d256_gate_up_swiglu_csr(
    x: &[u16],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w_gate_q: &[u8],
    w_gate_s: &[u16],
    w_up_q: &[u8],
    w_up_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    group_shift: u32,
    swiglu_limit: f32,
    pre_rotated: bool,
) -> Vec<u16> {
    let n_chunks = hidden_dim / 256;
    let row_bytes = n_chunks * 96;
    let row_scales = hidden_dim >> group_shift;
    let mut x_rot = vec![0.0_f64; num_tokens * hidden_dim];
    for t in 0..num_tokens {
        for ch in 0..n_chunks {
            let mut buf = [0.0_f64; 256];
            for j in 0..256 {
                buf[j] = bf16_to_f64(x[t * hidden_dim + ch * 256 + j]);
            }
            if !pre_rotated {
                fwht256_in_place_f64(&mut buf);
            }
            x_rot[t * hidden_dim + ch * 256..t * hidden_dim + (ch + 1) * 256].copy_from_slice(&buf);
        }
    }
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for u in 0..num_unique {
        let e = unique_expert_ids[u] as usize;
        let start = csr_offsets[u] as usize;
        let end = csr_offsets[u + 1] as usize;
        for &ts_u32 in &sorted_tok_slot[start..end] {
            let ts = ts_u32 as usize;
            let tok_idx = ts / topk;
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let mut ag = 0.0_f64;
                let mut au = 0.0_f64;
                for ch in 0..n_chunks {
                    let gq =
                        &w_gate_q[erow * row_bytes + ch * 96..erow * row_bytes + (ch + 1) * 96];
                    let uq = &w_up_q[erow * row_bytes + ch * 96..erow * row_bytes + (ch + 1) * 96];
                    for ln in 0..32 {
                        let gi0 = usize::from(gq[ln * 2]);
                        let gi1 = usize::from(gq[ln * 2 + 1]);
                        let gsgn = gq[64 + ln];
                        let ui0 = usize::from(uq[ln * 2]);
                        let ui1 = usize::from(uq[ln * 2 + 1]);
                        let usgn = uq[64 + ln];
                        let s_idx = erow * row_scales + ((ch * 256 + ln * 8) >> group_shift);
                        let gsc = f16_to_f64(w_gate_s[s_idx]) * (1.0 / 64.0);
                        let usc = f16_to_f64(w_up_s[s_idx]) * (1.0 / 64.0);
                        let mut sg = 0.0_f64;
                        let mut su = 0.0_f64;
                        for j in 0..4 {
                            let xv0 = x_rot[tok_idx * hidden_dim + ch * 256 + ln * 8 + j];
                            let xv1 = x_rot[tok_idx * hidden_dim + ch * 256 + ln * 8 + 4 + j];
                            let gc0 = f64::from(cb_u8[gi0 * 4 + j]);
                            let gc1 = f64::from(cb_u8[gi1 * 4 + j]);
                            let uc0 = f64::from(cb_u8[ui0 * 4 + j]);
                            let uc1 = f64::from(cb_u8[ui1 * 4 + j]);
                            sg += if ((gsgn >> j) & 1) != 0 { -gc0 } else { gc0 } * xv0;
                            sg += if ((gsgn >> (j + 4)) & 1) != 0 {
                                -gc1
                            } else {
                                gc1
                            } * xv1;
                            su += if ((usgn >> j) & 1) != 0 { -uc0 } else { uc0 } * xv0;
                            su += if ((usgn >> (j + 4)) & 1) != 0 {
                                -uc1
                            } else {
                                uc1
                            } * xv1;
                        }
                        ag += sg * gsc;
                        au += su * usc;
                    }
                }
                out[ts * inter_dim + n] =
                    f64_to_bf16(apply_clamped_swiglu_f64(ag, au, f64::from(swiglu_limit)));
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_moe_absvq4d256_w2_combine_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq4d256_w2_combine_csr."
)]
#[must_use]
pub fn ref_moe_absvq4d256_w2_combine_csr(
    expert_hidden: &[u16],
    topk_weights: &[f32],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w2_q: &[u8],
    w2_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    group_shift: u32,
    pre_rotated: bool,
) -> Vec<u16> {
    let n_chunks = hidden_dim / 256;
    let row_bytes = n_chunks * 96;
    let row_scales = hidden_dim >> group_shift;
    let mut acc_out = vec![0.0_f64; num_tokens * latent_dim];
    for u in 0..num_unique {
        let e = unique_expert_ids[u] as usize;
        let start = csr_offsets[u] as usize;
        let end = csr_offsets[u + 1] as usize;
        for &ts_u32 in &sorted_tok_slot[start..end] {
            let ts = ts_u32 as usize;
            let tok_idx = ts / topk;
            let wt = f64::from(topk_weights[ts]);
            let mut h_rot = vec![0.0_f64; hidden_dim];
            for ch in 0..n_chunks {
                let mut buf = [0.0_f64; 256];
                for j in 0..256 {
                    buf[j] = bf16_to_f64(expert_hidden[ts * hidden_dim + ch * 256 + j]);
                }
                if !pre_rotated {
                    fwht256_in_place_f64(&mut buf);
                }
                h_rot[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
            }
            for d in 0..latent_dim {
                let erow = e * latent_dim + d;
                let mut acc = 0.0_f64;
                for ch in 0..n_chunks {
                    let q = &w2_q[erow * row_bytes + ch * 96..erow * row_bytes + (ch + 1) * 96];
                    for ln in 0..32 {
                        let i0 = usize::from(q[ln * 2]);
                        let i1 = usize::from(q[ln * 2 + 1]);
                        let sgn = q[64 + ln];
                        let s_idx = erow * row_scales + ((ch * 256 + ln * 8) >> group_shift);
                        let sc = f16_to_f64(w2_s[s_idx]) * (1.0 / 64.0);
                        let mut sub = 0.0_f64;
                        for j in 0..4 {
                            let hv0 = h_rot[ch * 256 + ln * 8 + j];
                            let hv1 = h_rot[ch * 256 + ln * 8 + 4 + j];
                            let c0 = f64::from(cb_u8[i0 * 4 + j]);
                            let c1 = f64::from(cb_u8[i1 * 4 + j]);
                            sub += if ((sgn >> j) & 1) != 0 { -c0 } else { c0 } * hv0;
                            sub += if ((sgn >> (j + 4)) & 1) != 0 { -c1 } else { c1 } * hv1;
                        }
                        acc += sub * sc;
                    }
                }
                acc_out[tok_idx * latent_dim + d] += wt * acc;
            }
        }
    }
    acc_out.into_iter().map(f64_to_bf16).collect()
}

/// FP64 reference oracle for `laminar_moe_absvq4096_gate_up_swiglu_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq4096_gate_up_swiglu_csr."
)]
#[must_use]
pub fn ref_moe_absvq4096_gate_up_swiglu_csr(
    x: &[u16],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w_gate_q: &[u8],
    w_gate_s: &[u16],
    w_up_q: &[u8],
    w_up_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    group_shift: u32,
    swiglu_limit: f32,
    pre_rotated: bool,
) -> Vec<u16> {
    let n_chunks = hidden_dim / 256;
    let row_bytes = n_chunks * 80;
    let row_scales = hidden_dim >> group_shift;
    let mut x_rot = vec![0.0_f64; num_tokens * hidden_dim];
    for t in 0..num_tokens {
        for ch in 0..n_chunks {
            let mut buf = [0.0_f64; 256];
            for j in 0..256 {
                buf[j] = bf16_to_f64(x[t * hidden_dim + ch * 256 + j]);
            }
            if !pre_rotated {
                fwht256_in_place_f64(&mut buf);
            }
            x_rot[t * hidden_dim + ch * 256..t * hidden_dim + (ch + 1) * 256].copy_from_slice(&buf);
        }
    }
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for u in 0..num_unique {
        let e = unique_expert_ids[u] as usize;
        let start = csr_offsets[u] as usize;
        let end = csr_offsets[u + 1] as usize;
        for &ts_u32 in &sorted_tok_slot[start..end] {
            let ts = ts_u32 as usize;
            let tok_idx = ts / topk;
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let mut ag = 0.0_f64;
                let mut au = 0.0_f64;
                for ch in 0..n_chunks {
                    let gq =
                        &w_gate_q[erow * row_bytes + ch * 80..erow * row_bytes + (ch + 1) * 80];
                    let uq = &w_up_q[erow * row_bytes + ch * 80..erow * row_bytes + (ch + 1) * 80];
                    for ln in 0..32 {
                        let po = (ln >> 1) * 3;
                        let gidx = if (ln & 1) == 0 {
                            usize::from(gq[po]) | (usize::from(gq[po + 1] & 0x0F) << 8)
                        } else {
                            usize::from(gq[po + 1] >> 4) | (usize::from(gq[po + 2]) << 4)
                        };
                        let gsgn = gq[48 + ln];
                        let uidx = if (ln & 1) == 0 {
                            usize::from(uq[po]) | (usize::from(uq[po + 1] & 0x0F) << 8)
                        } else {
                            usize::from(uq[po + 1] >> 4) | (usize::from(uq[po + 2]) << 4)
                        };
                        let usgn = uq[48 + ln];
                        let s_idx = erow * row_scales + ((ch * 256 + ln * 8) >> group_shift);
                        let gsc = f16_to_f64(w_gate_s[s_idx]) * (1.0 / 64.0);
                        let usc = f16_to_f64(w_up_s[s_idx]) * (1.0 / 64.0);
                        let mut sg = 0.0_f64;
                        let mut su = 0.0_f64;
                        for j in 0..8 {
                            let xv = x_rot[tok_idx * hidden_dim + ch * 256 + ln * 8 + j];
                            let gc = f64::from(cb_u8[gidx * 8 + j]);
                            let uc = f64::from(cb_u8[uidx * 8 + j]);
                            sg += if ((gsgn >> j) & 1) != 0 { -gc } else { gc } * xv;
                            su += if ((usgn >> j) & 1) != 0 { -uc } else { uc } * xv;
                        }
                        ag += sg * gsc;
                        au += su * usc;
                    }
                }
                out[ts * inter_dim + n] =
                    f64_to_bf16(apply_clamped_swiglu_f64(ag, au, f64::from(swiglu_limit)));
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_moe_absvq4096_w2_combine_csr`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_absvq4096_w2_combine_csr."
)]
#[must_use]
pub fn ref_moe_absvq4096_w2_combine_csr(
    expert_hidden: &[u16],
    topk_weights: &[f32],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    w2_q: &[u8],
    w2_s: &[u16],
    cb_u8: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    group_shift: u32,
    pre_rotated: bool,
) -> Vec<u16> {
    let n_chunks = hidden_dim / 256;
    let row_bytes = n_chunks * 80;
    let row_scales = hidden_dim >> group_shift;
    let mut acc_out = vec![0.0_f64; num_tokens * latent_dim];
    for u in 0..num_unique {
        let e = unique_expert_ids[u] as usize;
        let start = csr_offsets[u] as usize;
        let end = csr_offsets[u + 1] as usize;
        for &ts_u32 in &sorted_tok_slot[start..end] {
            let ts = ts_u32 as usize;
            let tok_idx = ts / topk;
            let wt = f64::from(topk_weights[ts]);
            let mut h_rot = vec![0.0_f64; hidden_dim];
            for ch in 0..n_chunks {
                let mut buf = [0.0_f64; 256];
                for j in 0..256 {
                    buf[j] = bf16_to_f64(expert_hidden[ts * hidden_dim + ch * 256 + j]);
                }
                if !pre_rotated {
                    fwht256_in_place_f64(&mut buf);
                }
                h_rot[ch * 256..(ch + 1) * 256].copy_from_slice(&buf);
            }
            for d in 0..latent_dim {
                let erow = e * latent_dim + d;
                let mut acc = 0.0_f64;
                for ch in 0..n_chunks {
                    let q = &w2_q[erow * row_bytes + ch * 80..erow * row_bytes + (ch + 1) * 80];
                    for ln in 0..32 {
                        let po = (ln >> 1) * 3;
                        let idx = if (ln & 1) == 0 {
                            usize::from(q[po]) | (usize::from(q[po + 1] & 0x0F) << 8)
                        } else {
                            usize::from(q[po + 1] >> 4) | (usize::from(q[po + 2]) << 4)
                        };
                        let sgn = q[48 + ln];
                        let s_idx = erow * row_scales + ((ch * 256 + ln * 8) >> group_shift);
                        let sc = f16_to_f64(w2_s[s_idx]) * (1.0 / 64.0);
                        let mut sub = 0.0_f64;
                        for j in 0..8 {
                            let hv = h_rot[ch * 256 + ln * 8 + j];
                            let cv = f64::from(cb_u8[idx * 8 + j]);
                            sub += if ((sgn >> j) & 1) != 0 { -cv } else { cv } * hv;
                        }
                        acc += sub * sc;
                    }
                }
                acc_out[tok_idx * latent_dim + d] += wt * acc;
            }
        }
    }
    acc_out.into_iter().map(f64_to_bf16).collect()
}
