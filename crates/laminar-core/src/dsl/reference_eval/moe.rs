//! MoE routers and standard MXFP4/NVFP4/BF16 routed expert `f64` reference oracles.
//!
//! All canonical MoE routers and dense/NVFP4/MXFP4 routed expert projections delegate directly
//! to the unified `BlockIr` FP64 evaluator (`eval_block_ir(EvalPrecision::F64)`).

use crate::dsl::{
    eval_block_ir::EvalScalar,
    moe_ir::{MoeActivation, MoeRouterMode},
};

use super::{
    MoeExpertNvfp4Input, MoeRouterInput, MoeRouterOutput, bytes_to_f32, bytes_to_u16, bytes_to_u32,
    f32_to_bytes, run_f64_block_ir, u16_to_bytes, u32_to_bytes,
};

/// Pure `f64` reference for MoE top-K routers (`SigmoidBias` and `Softmax`).
#[must_use]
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
            let mut lb = f32_to_bytes(logits);
            let mut bb = f32_to_bytes(biases);
            let mut ids_b = vec![0u8; num_tokens * topk * 4];
            let mut w_b = vec![0u8; num_tokens * topk * 4];
            run_f64_block_ir(
                "laminar_moe_router_sigmoid_bias_topk",
                &mut [&mut lb, &mut bb, &mut ids_b, &mut w_b],
                &[
                    EvalScalar::U32(*num_tokens as u32),
                    EvalScalar::U32(*num_experts as u32),
                    EvalScalar::U32(*topk as u32),
                    EvalScalar::U32(u32::from(*bias_on_logits)),
                    EvalScalar::F64(*routed_scale),
                ],
            );
            MoeRouterOutput {
                topk_ids: bytes_to_u32(&ids_b),
                topk_weights: bytes_to_f32(&w_b),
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
            let mut lb = u16_to_bytes(logits_bf16);
            let mut ids_b = vec![0u8; rows * top_k * 4];
            let mut w_b = vec![0u8; rows * top_k * 4];
            run_f64_block_ir(
                "laminar_moe_router_softmax_topk",
                &mut [&mut lb, &mut ids_b, &mut w_b],
                &[
                    EvalScalar::U32(*rows as u32),
                    EvalScalar::U32(*num_experts as u32),
                    EvalScalar::U32(*top_k as u32),
                    EvalScalar::U32(u32::from(*norm_topk)),
                ],
            );
            MoeRouterOutput {
                topk_ids: bytes_to_u32(&ids_b),
                topk_weights: bytes_to_f32(&w_b),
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

/// Pure `f64` reference for NVFP4 routed expert projections (`SwiGlu`, `ClampedRelu2`, & `Relu2`).
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Dispatches all MoE NVFP4 expert stages (GateUp, DownCombine, W1Relu2, W1Act) onto BlockIr FP64."
)]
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
            let mut xb = u16_to_bytes(x);
            let mut idb = u32_to_bytes(topk_ids);
            let mut wgq = w_gate_q.to_vec();
            let mut wgs = w_gate_s.to_vec();
            let mut wuq = w_up_q.to_vec();
            let mut wus = w_up_s.to_vec();
            let mut ob = vec![0u8; num_tokens * topk * inter_dim * 2];
            run_f64_block_ir(
                "laminar_moe_nvfp4_gate_up_swiglu",
                &mut [
                    &mut xb, &mut idb, &mut wgq, &mut wgs, &mut wuq, &mut wus, &mut ob,
                ],
                &[
                    EvalScalar::U32(*num_tokens as u32),
                    EvalScalar::U32(*topk as u32),
                    EvalScalar::U32(*hidden_dim as u32),
                    EvalScalar::U32(*inter_dim as u32),
                    EvalScalar::F64(*gs2_gate),
                    EvalScalar::F64(*gs2_up),
                ],
            );
            bytes_to_u16(&ob)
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
            let mut xb = u16_to_bytes(latent_in);
            let mut idb = u32_to_bytes(topk_ids);
            let mut wq = w1_q.to_vec();
            let mut ws = w1_s.to_vec();
            let mut ob = vec![0u8; num_tokens * topk * hidden_dim * 2];
            run_f64_block_ir(
                "laminar_moe_nvfp4_w1_act",
                &mut [&mut xb, &mut idb, &mut wq, &mut ws, &mut ob],
                &[
                    EvalScalar::U32(*num_tokens as u32),
                    EvalScalar::U32(*topk as u32),
                    EvalScalar::U32(*latent_dim as u32),
                    EvalScalar::U32(*hidden_dim as u32),
                    EvalScalar::F64(*global_scale),
                    EvalScalar::F64(*clamp_scale),
                    EvalScalar::F64(*inv_clamp_scale),
                ],
            );
            bytes_to_u16(&ob)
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
            let mut xb = u16_to_bytes(latent_in);
            let mut idb = u32_to_bytes(topk_ids);
            let mut wq = w1_q.to_vec();
            let mut ws = w1_s.to_vec();
            let mut ob = vec![0u8; num_tokens * topk * hidden_dim * 2];
            run_f64_block_ir(
                "laminar_moe_nvfp4_w1_relu2",
                &mut [&mut xb, &mut idb, &mut wq, &mut ws, &mut ob],
                &[
                    EvalScalar::U32(*num_tokens as u32),
                    EvalScalar::U32(*topk as u32),
                    EvalScalar::U32(*latent_dim as u32),
                    EvalScalar::U32(*hidden_dim as u32),
                    EvalScalar::F64(*global_scale),
                ],
            );
            bytes_to_u16(&ob)
        }
    }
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
    let mut xb = u16_to_bytes(latent_in);
    let mut idb = u32_to_bytes(topk_ids);
    let mut wq = w1_q.to_vec();
    let mut ws = w1_s.to_vec();
    let mut ob = vec![0u8; num_tokens * topk * hidden_dim * 2];
    run_f64_block_ir(
        "laminar_moe_mxfp4_w1_act",
        &mut [&mut xb, &mut idb, &mut wq, &mut ws, &mut ob],
        &[
            EvalScalar::U32(num_tokens as u32),
            EvalScalar::U32(topk as u32),
            EvalScalar::U32(latent_dim as u32),
            EvalScalar::U32(hidden_dim as u32),
            EvalScalar::F64(clamp_scale),
            EvalScalar::F64(inv_clamp_scale),
        ],
    );
    bytes_to_u16(&ob)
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
    let mut hb = u16_to_bytes(expert_hidden);
    let mut idb = u32_to_bytes(topk_ids);
    let mut wb = f32_to_bytes(topk_weights);
    let mut wq = w2_q.to_vec();
    let mut ws = w2_s.to_vec();
    let mut ob = vec![0u8; num_tokens * latent_dim * 2];
    run_f64_block_ir(
        "laminar_moe_mxfp4_w2_combine",
        &mut [&mut hb, &mut idb, &mut wb, &mut wq, &mut ws, &mut ob],
        &[
            EvalScalar::U32(num_tokens as u32),
            EvalScalar::U32(topk as u32),
            EvalScalar::U32(latent_dim as u32),
            EvalScalar::U32(hidden_dim as u32),
        ],
    );
    bytes_to_u16(&ob)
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
    let mut hb = u16_to_bytes(expert_hidden);
    let mut idb = u32_to_bytes(topk_ids);
    let mut wb = f32_to_bytes(topk_weights);
    let mut wq = w2_q.to_vec();
    let mut ws = w2_s.to_vec();
    let mut ob = vec![0u8; num_tokens * latent_dim * 2];
    run_f64_block_ir(
        "laminar_moe_nvfp4_w2_combine",
        &mut [&mut hb, &mut idb, &mut wb, &mut wq, &mut ws, &mut ob],
        &[
            EvalScalar::U32(num_tokens as u32),
            EvalScalar::U32(topk as u32),
            EvalScalar::U32(latent_dim as u32),
            EvalScalar::U32(hidden_dim as u32),
            EvalScalar::F64(global_scale),
        ],
    );
    bytes_to_u16(&ob)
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
    let mut xb = u16_to_bytes(x);
    let mut idb = u32_to_bytes(topk_ids);
    let mut wgb = u16_to_bytes(w_gate);
    let mut wub = u16_to_bytes(w_up);
    let mut ob = vec![0u8; num_tokens * topk * inter_dim * 2];
    run_f64_block_ir(
        "laminar_moe_bf16_gate_up_swiglu",
        &mut [&mut xb, &mut idb, &mut wgb, &mut wub, &mut ob],
        &[
            EvalScalar::U32(num_tokens as u32),
            EvalScalar::U32(topk as u32),
            EvalScalar::U32(hidden_dim as u32),
            EvalScalar::U32(inter_dim as u32),
        ],
    );
    bytes_to_u16(&ob)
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
    let mut hb = u16_to_bytes(expert_hidden);
    let mut idb = u32_to_bytes(topk_ids);
    let mut wb = f32_to_bytes(topk_weights);
    let mut w2b = u16_to_bytes(w2);
    let mut ob = vec![0u8; num_tokens * latent_dim * 2];
    run_f64_block_ir(
        "laminar_moe_bf16_down_combine",
        &mut [&mut hb, &mut idb, &mut wb, &mut w2b, &mut ob],
        &[
            EvalScalar::U32(num_tokens as u32),
            EvalScalar::U32(topk as u32),
            EvalScalar::U32(latent_dim as u32),
            EvalScalar::U32(hidden_dim as u32),
        ],
    );
    bytes_to_u16(&ob)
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
    let mut xb = u16_to_bytes(latent_in);
    let mut idb = u32_to_bytes(topk_ids);
    let mut w1b = u16_to_bytes(w1);
    let mut ob = vec![0u8; num_tokens * topk * hidden_dim * 2];
    run_f64_block_ir(
        "laminar_moe_bf16_w1_relu2",
        &mut [&mut xb, &mut idb, &mut w1b, &mut ob],
        &[
            EvalScalar::U32(num_tokens as u32),
            EvalScalar::U32(topk as u32),
            EvalScalar::U32(latent_dim as u32),
            EvalScalar::U32(hidden_dim as u32),
        ],
    );
    bytes_to_u16(&ob)
}

/// Pure-Rust `f64` oracle for `laminar_moe_router_group_topk`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches laminar_moe_router_group_topk exact ABI parameters."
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
    let mut lb = f32_to_bytes(logits);
    let mut bb = bias.map_or_else(|| vec![0u8; num_experts.max(1) * 4], f32_to_bytes);
    let mut ids_b = vec![0u8; n_tokens * top_k * 4];
    let mut w_b = vec![0u8; n_tokens * top_k * 4];
    run_f64_block_ir(
        "laminar_moe_router_group_topk",
        &mut [&mut lb, &mut bb, &mut ids_b, &mut w_b],
        &[
            EvalScalar::U32(n_tokens as u32),
            EvalScalar::U32(num_experts as u32),
            EvalScalar::U32(top_k as u32),
            EvalScalar::U32(n_group as u32),
            EvalScalar::U32(topk_group as u32),
            EvalScalar::U32(scoring_mode),
            EvalScalar::U32(u32::from(bias.is_some())),
            EvalScalar::U32(u32::from(renorm)),
            EvalScalar::F64(routed_scaling_factor),
        ],
    );
    (bytes_to_u32(&ids_b), bytes_to_f32(&w_b))
}
