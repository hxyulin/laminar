//! MoE routers and standard MXFP4/NVFP4/BF16 routed expert `f64` reference oracles.

use crate::dsl::{moe_ir::MoeActivation, moe_ir::MoeRouterMode};

use super::{
    MoeExpertNvfp4Input, MoeRouterInput, MoeRouterOutput, bf16_to_f64, dequant_mxfp4_block32,
    dequant_nvfp4_block16, f64_to_bf16, sigmoid_f64, silu_f64,
};

/// Pure `f64` reference for MoE top-K routers (`SigmoidBias` and `Softmax`).
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Covers both SigmoidBias and Softmax MoE top-K routers in one unified reference."
)]
pub fn ref_moe_router_topk(input: &MoeRouterInput<'_>) -> MoeRouterOutput {
    match input {
        MoeRouterInput::SigmoidBias {
            logits,
            biases,
            num_tokens,
            num_experts,
            topk,
            bias_on_logits,
            routed_scale,
        } => {
            assert_eq!(logits.len(), num_tokens * num_experts);
            assert_eq!(biases.len(), *num_experts);
            let mut topk_ids = vec![0u32; num_tokens * topk];
            let mut topk_weights = vec![0.0_f32; num_tokens * topk];

            for r in 0..*num_tokens {
                let rl = &logits[r * num_experts..(r + 1) * num_experts];
                let mut scores = vec![0.0_f64; *num_experts];
                let mut keys = vec![0.0_f64; *num_experts];
                for e in 0..*num_experts {
                    let l = f64::from(rl[e]);
                    let sc = sigmoid_f64(l);
                    let b = f64::from(biases[e]);
                    scores[e] = sc;
                    keys[e] = if *bias_on_logits { l + b } else { sc + b };
                }
                let mut used = vec![false; *num_experts];
                let mut chosen = Vec::with_capacity(*topk);
                let mut w_sum = 0.0_f64;
                for _ in 0..*topk {
                    let mut best_k = f64::NEG_INFINITY;
                    let mut best_e = 0usize;
                    for e in 0..*num_experts {
                        if !used[e] && keys[e] > best_k {
                            best_k = keys[e];
                            best_e = e;
                        }
                    }
                    used[best_e] = true;
                    chosen.push(best_e);
                    w_sum += scores[best_e];
                }
                let inv_sum = routed_scale / (w_sum + 1e-20_f64);
                for (k, &e) in chosen.iter().enumerate() {
                    topk_ids[r * topk + k] = e as u32;
                    topk_weights[r * topk + k] = (scores[e] * inv_sum) as f32;
                }
            }
            MoeRouterOutput {
                topk_ids,
                topk_weights,
            }
        }
        MoeRouterInput::Softmax {
            logits_bf16,
            rows,
            num_experts,
            top_k,
            norm_topk,
        } => {
            assert_eq!(logits_bf16.len(), rows * num_experts);
            let mut topk_ids = vec![0u32; rows * top_k];
            let mut topk_weights = vec![0.0_f32; rows * top_k];

            for r in 0..*rows {
                let rl = &logits_bf16[r * num_experts..(r + 1) * num_experts];
                let vals: Vec<f64> = rl.iter().map(|&b| bf16_to_f64(b)).collect();
                let max_v = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut probs: Vec<f64> = vals.iter().map(|&v| (v - max_v).exp()).collect();
                let total: f64 = probs.iter().sum();
                let inv_tot = if total > 0.0 { 1.0 / total } else { 0.0 };
                for p in &mut probs {
                    *p *= inv_tot;
                }
                let mut used = vec![false; *num_experts];
                let mut chosen = Vec::with_capacity(*top_k);
                let mut w_sum = 0.0_f64;
                for _ in 0..*top_k {
                    let mut best_v = -2.0_f64;
                    let mut best_e = 0usize;
                    for e in 0..*num_experts {
                        if !used[e] && probs[e] > best_v {
                            best_v = probs[e];
                            best_e = e;
                        }
                    }
                    used[best_e] = true;
                    chosen.push((best_e, best_v));
                    w_sum += best_v;
                }
                let inv = if *norm_topk && w_sum > 0.0 {
                    1.0 / w_sum
                } else {
                    1.0
                };
                for (k, &(e, w)) in chosen.iter().enumerate() {
                    topk_ids[r * top_k + k] = e as u32;
                    topk_weights[r * top_k + k] = bf16_to_f64(f64_to_bf16(w * inv)) as f32;
                }
            }
            MoeRouterOutput {
                topk_ids,
                topk_weights,
            }
        }
    }
}

/// Returns the [`MoeRouterMode`] tag corresponding to a [`MoeRouterInput`].
#[must_use]
pub const fn moe_router_mode(input: &MoeRouterInput<'_>) -> MoeRouterMode {
    match input {
        MoeRouterInput::SigmoidBias { .. } => MoeRouterMode::SigmoidBias,
        MoeRouterInput::Softmax { .. } => MoeRouterMode::Softmax,
    }
}

/// Returns the [`MoeActivation`] tag corresponding to a [`MoeExpertNvfp4Input`].
#[must_use]
pub const fn moe_expert_activation(input: &MoeExpertNvfp4Input<'_>) -> MoeActivation {
    match input {
        MoeExpertNvfp4Input::SwiGlu { .. } => MoeActivation::SwiGlu,
        MoeExpertNvfp4Input::ClampedRelu2 { .. } => MoeActivation::ClampedRelu2,
        MoeExpertNvfp4Input::Relu2 { .. } => MoeActivation::Relu2,
    }
}

fn nvfp4_dot_row(x_bf16: &[u16], w_row_u8: &[u8], s_row_u8: &[u8], gs2: f64) -> f64 {
    let k = x_bf16.len();
    let n_blk = k / 16;
    let mut acc = 0.0_f64;
    for b in 0..n_blk {
        let blk = dequant_nvfp4_block16(&w_row_u8[b * 8..(b + 1) * 8], s_row_u8[b], 1.0);
        for j in 0..16 {
            acc += bf16_to_f64(x_bf16[b * 16 + j]) * blk[j];
        }
    }
    acc * gs2
}

/// Pure `f64` reference for NVFP4 routed expert projections (`SwiGlu`, `ClampedRelu2`, & `Relu2`).
#[expect(
    clippy::too_many_lines,
    reason = "Covers SwiGlu, ClampedRelu2, and Relu2 routed expert NVFP4 paths."
)]
#[must_use]
pub fn ref_moe_expert_nvfp4(input: &MoeExpertNvfp4Input<'_>) -> Vec<u16> {
    match input {
        MoeExpertNvfp4Input::SwiGlu {
            x,
            topk_ids,
            w_gate_q,
            w_gate_s,
            w_up_q,
            w_up_s,
            num_tokens,
            topk,
            hidden_dim,
            inter_dim,
            gs2_gate,
            gs2_up,
        } => {
            assert!(hidden_dim.is_multiple_of(16));
            let row_q = hidden_dim / 2;
            let row_s = hidden_dim / 16;
            let mut out = vec![0u16; num_tokens * topk * inter_dim];
            for t in 0..*num_tokens {
                let x_row = &x[t * hidden_dim..(t + 1) * hidden_dim];
                for s in 0..*topk {
                    let e = topk_ids[t * topk + s] as usize;
                    for n in 0..*inter_dim {
                        let erow = e * inter_dim + n;
                        let g = nvfp4_dot_row(
                            x_row,
                            &w_gate_q[erow * row_q..(erow + 1) * row_q],
                            &w_gate_s[erow * row_s..(erow + 1) * row_s],
                            *gs2_gate,
                        );
                        let u = nvfp4_dot_row(
                            x_row,
                            &w_up_q[erow * row_q..(erow + 1) * row_q],
                            &w_up_s[erow * row_s..(erow + 1) * row_s],
                            *gs2_up,
                        );
                        out[(t * topk + s) * inter_dim + n] = f64_to_bf16(silu_f64(g) * u);
                    }
                }
            }
            out
        }
        MoeExpertNvfp4Input::ClampedRelu2 {
            latent_in,
            topk_ids,
            w1_q,
            w1_s,
            num_tokens,
            topk,
            latent_dim,
            hidden_dim,
            global_scale,
            clamp_scale,
            inv_clamp_scale,
        } => {
            assert!(latent_dim.is_multiple_of(16));
            let row_q = latent_dim / 2;
            let row_s = latent_dim / 16;
            let mut out = vec![0u16; num_tokens * topk * hidden_dim];
            for t in 0..*num_tokens {
                let x_row = &latent_in[t * latent_dim..(t + 1) * latent_dim];
                for s in 0..*topk {
                    let e = topk_ids[t * topk + s] as usize;
                    for n in 0..*hidden_dim {
                        let erow = e * hidden_dim + n;
                        let acc = nvfp4_dot_row(
                            x_row,
                            &w1_q[erow * row_q..(erow + 1) * row_q],
                            &w1_s[erow * row_s..(erow + 1) * row_s],
                            *global_scale,
                        );
                        let scaled = (acc * inv_clamp_scale).clamp(-10.0, 10.0);
                        let c = bf16_to_f64(f64_to_bf16(clamp_scale * scaled.tanh()));
                        let r = c.max(0.0);
                        out[(t * topk + s) * hidden_dim + n] = f64_to_bf16(r * r);
                    }
                }
            }
            out
        }
        MoeExpertNvfp4Input::Relu2 {
            latent_in,
            topk_ids,
            w1_q,
            w1_s,
            num_tokens,
            topk,
            latent_dim,
            hidden_dim,
            global_scale,
        } => {
            assert!(latent_dim.is_multiple_of(16));
            let row_q = latent_dim / 2;
            let row_s = latent_dim / 16;
            let mut out = vec![0u16; num_tokens * topk * hidden_dim];
            for t in 0..*num_tokens {
                let x_row = &latent_in[t * latent_dim..(t + 1) * latent_dim];
                for s in 0..*topk {
                    let e = topk_ids[t * topk + s] as usize;
                    for n in 0..*hidden_dim {
                        let erow = e * hidden_dim + n;
                        let acc = nvfp4_dot_row(
                            x_row,
                            &w1_q[erow * row_q..(erow + 1) * row_q],
                            &w1_s[erow * row_s..(erow + 1) * row_s],
                            *global_scale,
                        );
                        let r = acc.max(0.0);
                        out[(t * topk + s) * hidden_dim + n] = f64_to_bf16(r * r);
                    }
                }
            }
            out
        }
    }
}

fn mxfp4_dot_row(x_bf16: &[u16], w_row_u8: &[u8], s_row_u8: &[u8]) -> f64 {
    let k = x_bf16.len();
    assert!(k.is_multiple_of(32), "MXFP4 k must be multiple of 32");
    let n_blk = k / 32;
    let mut acc = 0.0_f64;
    for b in 0..n_blk {
        let blk = dequant_mxfp4_block32(&w_row_u8[b * 16..(b + 1) * 16], s_row_u8[b]);
        for j in 0..32 {
            acc += bf16_to_f64(x_bf16[b * 32 + j]) * blk[j];
        }
    }
    acc
}

fn bf16_dot_row(a: &[u16], b: &[u16]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| bf16_to_f64(x) * bf16_to_f64(y))
        .sum()
}

/// Pure `f64` reference for `laminar_moe_mxfp4_w1_act` (OCP MXFP4 routed expert W1 + clamped ReLU²).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_mxfp4_w1_act."
)]
pub fn ref_moe_mxfp4_w1_act(
    latent_in: &[u16],
    topk_ids: &[u32],
    w1_q: &[u8],
    w1_s: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    clamp_scale: f64,
    inv_clamp_scale: f64,
) -> Vec<u16> {
    assert!(latent_dim.is_multiple_of(32));
    let row_q = latent_dim / 2;
    let row_s = latent_dim / 32;
    let mut out = vec![0u16; num_tokens * topk * hidden_dim];
    for t in 0..num_tokens {
        let x_row = &latent_in[t * latent_dim..(t + 1) * latent_dim];
        for s in 0..topk {
            let e = topk_ids[t * topk + s] as usize;
            for n in 0..hidden_dim {
                let erow = e * hidden_dim + n;
                let acc = mxfp4_dot_row(
                    x_row,
                    &w1_q[erow * row_q..(erow + 1) * row_q],
                    &w1_s[erow * row_s..(erow + 1) * row_s],
                );
                let scaled = (acc * inv_clamp_scale).clamp(-10.0, 10.0);
                let c = bf16_to_f64(f64_to_bf16(clamp_scale * scaled.tanh()));
                let r = c.max(0.0);
                out[(t * topk + s) * hidden_dim + n] = f64_to_bf16(r * r);
            }
        }
    }
    out
}

/// Pure `f64` reference for `laminar_moe_mxfp4_w2_combine` (OCP MXFP4 routed expert W2 + weighted combine).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_mxfp4_w2_combine."
)]
pub fn ref_moe_mxfp4_w2_combine(
    expert_hidden: &[u16],
    topk_ids: &[u32],
    topk_weights: &[f32],
    w2_q: &[u8],
    w2_s: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
) -> Vec<u16> {
    assert!(hidden_dim.is_multiple_of(32));
    let row_q = hidden_dim / 2;
    let row_s = hidden_dim / 32;
    let mut out = vec![0u16; num_tokens * latent_dim];
    for t in 0..num_tokens {
        for d in 0..latent_dim {
            let mut total = 0.0_f64;
            for s in 0..topk {
                let slot = t * topk + s;
                let e = topk_ids[slot] as usize;
                let wt = f64::from(topk_weights[slot]);
                let h_row = &expert_hidden[slot * hidden_dim..(slot + 1) * hidden_dim];
                let erow = e * latent_dim + d;
                let acc = mxfp4_dot_row(
                    h_row,
                    &w2_q[erow * row_q..(erow + 1) * row_q],
                    &w2_s[erow * row_s..(erow + 1) * row_s],
                );
                total += acc * wt;
            }
            out[t * latent_dim + d] = f64_to_bf16(total);
        }
    }
    out
}

/// Pure `f64` reference for `laminar_moe_nvfp4_w2_combine` (NVFP4 routed expert W2 + weighted combine).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_nvfp4_w2_combine."
)]
pub fn ref_moe_nvfp4_w2_combine(
    expert_hidden: &[u16],
    topk_ids: &[u32],
    topk_weights: &[f32],
    w2_q: &[u8],
    w2_s: &[u8],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
    global_scale: f64,
) -> Vec<u16> {
    assert!(hidden_dim.is_multiple_of(16));
    let row_q = hidden_dim / 2;
    let row_s = hidden_dim / 16;
    let mut out = vec![0u16; num_tokens * latent_dim];
    for t in 0..num_tokens {
        for d in 0..latent_dim {
            let mut total = 0.0_f64;
            for s in 0..topk {
                let slot = t * topk + s;
                let e = topk_ids[slot] as usize;
                let wt = f64::from(topk_weights[slot]);
                let h_row = &expert_hidden[slot * hidden_dim..(slot + 1) * hidden_dim];
                let erow = e * latent_dim + d;
                let acc = nvfp4_dot_row(
                    h_row,
                    &w2_q[erow * row_q..(erow + 1) * row_q],
                    &w2_s[erow * row_s..(erow + 1) * row_s],
                    global_scale,
                );
                total += acc * wt;
            }
            out[t * latent_dim + d] = f64_to_bf16(total);
        }
    }
    out
}

/// Pure `f64` reference for `laminar_moe_bf16_gate_up_swiglu` (dense BF16 routed expert Gate + Up + SwiGLU).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_bf16_gate_up_swiglu."
)]
pub fn ref_moe_bf16_gate_up_swiglu(
    x: &[u16],
    topk_ids: &[u32],
    w_gate: &[u16],
    w_up: &[u16],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
) -> Vec<u16> {
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for t in 0..num_tokens {
        let x_row = &x[t * hidden_dim..(t + 1) * hidden_dim];
        for s in 0..topk {
            let e = topk_ids[t * topk + s] as usize;
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let g = bf16_dot_row(x_row, &w_gate[erow * hidden_dim..(erow + 1) * hidden_dim]);
                let u = bf16_dot_row(x_row, &w_up[erow * hidden_dim..(erow + 1) * hidden_dim]);
                out[(t * topk + s) * inter_dim + n] = f64_to_bf16(silu_f64(g) * u);
            }
        }
    }
    out
}

/// Pure `f64` reference for `laminar_moe_bf16_down_combine` (dense BF16 routed expert W2 + weighted combine).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_moe_bf16_down_combine."
)]
pub fn ref_moe_bf16_down_combine(
    expert_hidden: &[u16],
    topk_ids: &[u32],
    topk_weights: &[f32],
    w2: &[u16],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
) -> Vec<u16> {
    let mut out = vec![0u16; num_tokens * latent_dim];
    for t in 0..num_tokens {
        for d in 0..latent_dim {
            let mut total = 0.0_f64;
            for s in 0..topk {
                let slot = t * topk + s;
                let e = topk_ids[slot] as usize;
                let wt = f64::from(topk_weights[slot]);
                let h_row = &expert_hidden[slot * hidden_dim..(slot + 1) * hidden_dim];
                let erow = e * latent_dim + d;
                let acc = bf16_dot_row(h_row, &w2[erow * hidden_dim..(erow + 1) * hidden_dim]);
                total += acc * wt;
            }
            out[t * latent_dim + d] = f64_to_bf16(total);
        }
    }
    out
}

/// Pure `f64` reference for `laminar_moe_bf16_w1_relu2`: dense BF16 routed expert W1 + unclamped ReLU².
#[must_use]
pub fn ref_moe_bf16_w1_relu2(
    latent_in: &[u16],
    topk_ids: &[u32],
    w1: &[u16],
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    hidden_dim: usize,
) -> Vec<u16> {
    assert_eq!(latent_in.len(), num_tokens * latent_dim);
    assert_eq!(topk_ids.len(), num_tokens * topk);
    let mut out = vec![0u16; num_tokens * topk * hidden_dim];
    for t in 0..num_tokens {
        let x_row = &latent_in[t * latent_dim..(t + 1) * latent_dim];
        for s in 0..topk {
            let e = topk_ids[t * topk + s] as usize;
            for n in 0..hidden_dim {
                let erow = e * hidden_dim + n;
                let w_row = &w1[erow * latent_dim..(erow + 1) * latent_dim];
                let mut acc = 0.0_f64;
                for c in 0..latent_dim {
                    acc += bf16_to_f64(w_row[c]) * bf16_to_f64(x_row[c]);
                }
                let r = acc.max(0.0);
                out[(t * topk + s) * hidden_dim + n] = f64_to_bf16(r * r);
            }
        }
    }
    out
}

/// Pure-Rust `f64` oracle for `laminar_moe_router_group_topk`:
/// - `scoring_mode`: `0 = softmax`, `1 = sigmoid`, `2 = sqrtsoftplus` (`sqrt(log(1 + exp(x)))`)
/// - Optional `bias` added to selection scores only
/// - Grouped selection (`n_group > 1 && topk_group < n_group`: top-2 sum per group)
/// - Deterministic top-K (lower index breaks ties), optional renorm (`w / (w_sum + 1e-20)`),
///   and `routed_scaling_factor`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Matches laminar_moe_router_group_topk exact ABI parameters and implements all 3 scoring modes plus grouped top-K."
)]
#[must_use]
pub fn ref_moe_router_group_topk(
    logits: &[f32],
    bias: Option<&[f32]>,
    n_tokens: usize,
    num_experts: usize,
    top_k: usize,
    n_group: usize,
    topk_group: usize,
    scoring_mode: u32,
    renorm: bool,
    routed_scaling_factor: f64,
) -> (Vec<u32>, Vec<f32>) {
    assert_eq!(logits.len(), n_tokens * num_experts);
    if let Some(b) = bias {
        assert_eq!(b.len(), num_experts);
    }
    let mut out_ids = vec![0u32; n_tokens * top_k];
    let mut out_w = vec![0.0_f32; n_tokens * top_k];

    for tok in 0..n_tokens {
        let row = &logits[tok * num_experts..(tok + 1) * num_experts];
        let mut scores = vec![0.0_f64; num_experts];
        match scoring_mode {
            0 => {
                let max_v = row
                    .iter()
                    .copied()
                    .map(f64::from)
                    .fold(f64::NEG_INFINITY, f64::max);
                let mut sum = 0.0_f64;
                for (e, &lv) in row.iter().enumerate() {
                    let ex = (f64::from(lv) - max_v).exp();
                    scores[e] = ex;
                    sum += ex;
                }
                let inv = 1.0 / (sum + 1e-20);
                for s in &mut scores {
                    *s *= inv;
                }
            }
            1 => {
                for (e, &lv) in row.iter().enumerate() {
                    scores[e] = 1.0 / (1.0 + (-f64::from(lv)).exp());
                }
            }
            _ => {
                for (e, &lv) in row.iter().enumerate() {
                    let x = f64::from(lv);
                    let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
                    scores[e] = sp.max(0.0).sqrt();
                }
            }
        }

        let mut sel: Vec<f64> = scores
            .iter()
            .enumerate()
            .map(|(e, &s)| s + bias.map_or(0.0, |b| f64::from(b[e])))
            .collect();

        if n_group > 1 && topk_group < n_group {
            let gs = num_experts / n_group;
            let mut grp_scores = vec![0.0_f64; n_group];
            for g in 0..n_group {
                let mut b1 = -1e30_f64;
                let mut b2 = -1e30_f64;
                for j in 0..gs {
                    let v = sel[g * gs + j];
                    if v > b1 {
                        b2 = b1;
                        b1 = v;
                    } else if v > b2 {
                        b2 = v;
                    }
                }
                grp_scores[g] = if gs >= 2 { b1 + b2 } else { b1 };
            }
            let mut grp_ok = vec![false; n_group];
            for _ in 0..topk_group {
                let mut best_v = f64::NEG_INFINITY;
                let mut best_g = 0usize;
                for g in 0..n_group {
                    if !grp_ok[g] && grp_scores[g] > best_v {
                        best_v = grp_scores[g];
                        best_g = g;
                    }
                }
                grp_ok[best_g] = true;
            }
            for (e, sv) in sel.iter_mut().enumerate() {
                if !grp_ok[e / gs] {
                    *sv = -1e30_f64;
                }
            }
        }

        let mut w_sum = 0.0_f64;
        let mut chosen_w = vec![0.0_f64; top_k];
        for k in 0..top_k {
            let mut best_v = f64::NEG_INFINITY;
            let mut best_e = 0usize;
            for (e, &sv) in sel.iter().enumerate() {
                if sv > best_v {
                    best_v = sv;
                    best_e = e;
                }
            }
            out_ids[tok * top_k + k] = best_e as u32;
            chosen_w[k] = scores[best_e];
            w_sum += scores[best_e];
            sel[best_e] = -1e30_f64;
        }
        let scale = if renorm {
            routed_scaling_factor / (w_sum + 1e-20)
        } else {
            routed_scaling_factor
        };
        for k in 0..top_k {
            out_w[tok * top_k + k] = (chosen_w[k] * scale) as f32;
        }
    }
    (out_ids, out_w)
}
