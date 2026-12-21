//! Normalization, elementwise, residual/mHC, Conv1D, GDN/Mamba-2 scan, and top-k `f64` reference oracles.

use crate::dsl::{epilogue_expr::NormWeightMode, eval_block_ir::EvalScalar, spec::QuantEncoding};

use super::{
    bf16_to_f64, bytes_to_f32, bytes_to_u16, bytes_to_u32, copy_bytes_to_f32, copy_bytes_to_u16,
    f16_to_f64, f32_to_bytes, f64_to_bf16, f64_to_f16, f64_to_fp8_e4m3, fp8_e4m3_to_f64,
    run_f64_block_ir, silu_f64, softplus_f64, u16_to_bytes, u32_to_bytes,
};

/// Pure `f64` reference for `laminar_rmsnorm_bf16` across all [`NormWeightMode`] variants:
/// - `Standard`: `x * rsqrt(mean(x^2) + eps) * w`
/// - `OnePlusW`: `x * rsqrt(mean(x^2) + eps) * (1 + w)`
/// - `Centered`: `(x - mean(x)) * rsqrt(mean((x - mean(x))^2) + eps) * w`
/// - `Weightless`: `x * rsqrt(mean(x^2) + eps)`
#[must_use]
pub fn ref_rmsnorm_bf16(
    x: &[u16],
    w: Option<&[u16]>,
    rows: usize,
    dim: usize,
    eps: f64,
    mode: NormWeightMode,
) -> Vec<u16> {
    assert_eq!(x.len(), rows * dim);
    if !matches!(mode, NormWeightMode::Weightless) {
        assert_eq!(w.map(<[u16]>::len), Some(dim));
    }
    if matches!(mode, NormWeightMode::Standard | NormWeightMode::OnePlusW) {
        let mut xb = u16_to_bytes(x);
        let mut wb = u16_to_bytes(w.expect("weight required"));
        let mut yb = vec![0u8; rows * dim * 2];
        run_f64_block_ir(
            "laminar_rmsnorm_bf16",
            &mut [&mut xb, &mut wb, &mut yb],
            &[
                EvalScalar::F64(eps),
                EvalScalar::U32(dim as u32),
                EvalScalar::U32(rows as u32),
                EvalScalar::U32(u32::from(mode == NormWeightMode::OnePlusW)),
            ],
        );
        return bytes_to_u16(&yb);
    }
    let mut y = vec![0u16; rows * dim];
    for r in 0..rows {
        let row_x = &x[r * dim..(r + 1) * dim];
        let row_y = &mut y[r * dim..(r + 1) * dim];
        let mean = if mode == NormWeightMode::Centered {
            row_x.iter().map(|&b| bf16_to_f64(b)).sum::<f64>() / (dim as f64)
        } else {
            0.0
        };
        let ss: f64 = row_x
            .iter()
            .map(|&b| {
                let d = bf16_to_f64(b) - mean;
                d * d
            })
            .sum();
        let inv = 1.0 / (ss / (dim as f64) + eps).sqrt();
        for c in 0..dim {
            let v = (bf16_to_f64(row_x[c]) - mean) * inv;
            let scaled = if mode == NormWeightMode::Centered {
                v * bf16_to_f64(w.expect("weight required")[c])
            } else {
                v
            };
            row_y[c] = f64_to_bf16(scaled);
        }
    }
    y
}

/// Pure `f64` reference for `laminar_post_norm_add_rmsnorm_bf16`:
/// 1. `post = bf16(rmsnorm_1p(sub_out, w_post, post_eps))`
/// 2. `residual = bf16(residual + post)` (mutated in place)
/// 3. If `do_next`: `out_normed = bf16(rmsnorm_1p(residual, w_next, next_eps))`
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact parameter list of laminar_post_norm_add_rmsnorm_bf16."
)]
pub fn ref_post_norm_add_rmsnorm_bf16(
    residual: &mut [u16],
    sub_out: &[u16],
    w_post: &[u16],
    w_next: &[u16],
    rows: usize,
    dim: usize,
    post_eps: f64,
    next_eps: f64,
    do_next: bool,
) -> Vec<u16> {
    assert_eq!(residual.len(), rows * dim);
    assert_eq!(sub_out.len(), rows * dim);
    assert_eq!(w_post.len(), dim);
    assert_eq!(w_next.len(), dim);
    let mut rb = u16_to_bytes(residual);
    let mut sb = u16_to_bytes(sub_out);
    let mut wpb = u16_to_bytes(w_post);
    let mut wnb = u16_to_bytes(w_next);
    let mut ob = vec![0u8; rows * dim * 2];
    run_f64_block_ir(
        "laminar_post_norm_add_rmsnorm_bf16",
        &mut [&mut rb, &mut sb, &mut wpb, &mut wnb, &mut ob],
        &[
            EvalScalar::F64(post_eps),
            EvalScalar::F64(next_eps),
            EvalScalar::U32(dim as u32),
            EvalScalar::U32(rows as u32),
            EvalScalar::U32(u32::from(do_next)),
        ],
    );
    copy_bytes_to_u16(&rb, residual);
    bytes_to_u16(&ob)
}

/// Pure `f64` reference for `laminar_swiglu_bf16`: `y[i] = bf16(silu(gate[i]) * up[i])`.
#[must_use]
pub fn ref_swiglu_bf16(gate: &[u16], up: &[u16]) -> Vec<u16> {
    assert_eq!(gate.len(), up.len());
    let mut gb = u16_to_bytes(gate);
    let mut ub = u16_to_bytes(up);
    let mut ob = vec![0u8; gate.len() * 2];
    run_f64_block_ir(
        "laminar_swiglu_bf16",
        &mut [&mut gb, &mut ub, &mut ob],
        &[EvalScalar::U32(gate.len() as u32)],
    );
    bytes_to_u16(&ob)
}

/// Pure `f64` reference for `laminar_add_inplace_bf16`: `a[i] = bf16(a[i] + b[i])`.
pub fn ref_add_inplace_bf16(a: &mut [u16], b: &[u16]) {
    assert_eq!(a.len(), b.len());
    let mut ab = u16_to_bytes(a);
    let mut bb = u16_to_bytes(b);
    run_f64_block_ir(
        "laminar_add_inplace_bf16",
        &mut [&mut ab, &mut bb],
        &[EvalScalar::U32(a.len() as u32)],
    );
    copy_bytes_to_u16(&ab, a);
}

/// Pure `f64` reference for `laminar_argmax_f32` with deterministic lowest-index tie breaking.
#[must_use]
pub fn ref_argmax_f32(logits: &[f32], n_rows: usize, vocab: usize) -> Vec<u32> {
    assert_eq!(logits.len(), n_rows * vocab);
    let mut lb = f32_to_bytes(logits);
    let mut ob = vec![0u8; n_rows * 4];
    run_f64_block_ir(
        "laminar_argmax_f32",
        &mut [&mut lb, &mut ob],
        &[
            EvalScalar::U32(n_rows as u32),
            EvalScalar::U32(vocab as u32),
        ],
    );
    bytes_to_u32(&ob)
}

/// Pure `f64` reference for `laminar_embed_nvfp4_bf16` (NVFP4 embedding table lookup with
/// optional weightless RMSNorm).
#[must_use]
pub fn ref_embed_nvfp4_bf16(
    token_ids: &[u32],
    w_u8: &[u8],
    sc_u8: &[u8],
    hidden: usize,
    gs2: f64,
    eps: f64,
    apply_norm: bool,
) -> Vec<u16> {
    assert!(hidden.is_multiple_of(16), "NVFP4 hidden must be mult of 16");
    let mut tb = u32_to_bytes(token_ids);
    let mut wb = w_u8.to_vec();
    let mut sb = sc_u8.to_vec();
    let mut yb = vec![0u8; token_ids.len() * hidden * 2];
    run_f64_block_ir(
        "laminar_embed_nvfp4_bf16",
        &mut [&mut tb, &mut wb, &mut sb, &mut yb],
        &[
            EvalScalar::F64(gs2),
            EvalScalar::F64(eps),
            EvalScalar::U32(hidden as u32),
            EvalScalar::U32(token_ids.len() as u32),
            EvalScalar::U32(u32::from(apply_norm)),
        ],
    );
    bytes_to_u16(&yb)
}

/// Input specification for [`super::ref_moe_router_topk`].
pub enum MoeRouterInput<'a> {
    /// Sigmoid + load-balancing bias top-K router (`laminar_moe_router_sigmoid_bias_topk`).
    SigmoidBias {
        logits: &'a [f32],
        biases: &'a [f32],
        num_tokens: usize,
        num_experts: usize,
        topk: usize,
        bias_on_logits: bool,
        routed_scale: f64,
    },
    /// Softmax over BF16 logits top-K router (`laminar_moe_router_softmax_topk`).
    Softmax {
        logits_bf16: &'a [u16],
        rows: usize,
        num_experts: usize,
        top_k: usize,
        norm_topk: bool,
    },
}

/// Output of [`super::ref_moe_router_topk`].
#[derive(Clone, Debug, PartialEq)]
pub struct MoeRouterOutput {
    /// Selected expert IDs `[num_tokens, topk]`.
    pub topk_ids: Vec<u32>,
    /// Selected expert routing weights `[num_tokens, topk]`.
    pub topk_weights: Vec<f32>,
}

/// Input specification for [`super::ref_moe_expert_nvfp4`] supporting both `SwiGlu` and `ClampedRelu2`.
pub enum MoeExpertNvfp4Input<'a> {
    /// Routed expert Gate + Up + SwiGLU (`laminar_moe_nvfp4_gate_up_swiglu`).
    SwiGlu {
        x: &'a [u16],
        topk_ids: &'a [u32],
        w_gate_q: &'a [u8],
        w_gate_s: &'a [u8],
        w_up_q: &'a [u8],
        w_up_s: &'a [u8],
        num_tokens: usize,
        topk: usize,
        hidden_dim: usize,
        inter_dim: usize,
        gs2_gate: f64,
        gs2_up: f64,
    },
    /// Routed expert W1 + clamped ReLU² (`laminar_moe_nvfp4_w1_act`).
    ClampedRelu2 {
        latent_in: &'a [u16],
        topk_ids: &'a [u32],
        w1_q: &'a [u8],
        w1_s: &'a [u8],
        num_tokens: usize,
        topk: usize,
        latent_dim: usize,
        hidden_dim: usize,
        global_scale: f64,
        clamp_scale: f64,
        inv_clamp_scale: f64,
    },
    /// Routed expert W1 + unclamped ReLU² (`laminar_moe_nvfp4_w1_relu2`).
    Relu2 {
        latent_in: &'a [u16],
        topk_ids: &'a [u32],
        w1_q: &'a [u8],
        w1_s: &'a [u8],
        num_tokens: usize,
        topk: usize,
        latent_dim: usize,
        hidden_dim: usize,
        global_scale: f64,
    },
}

/// Configuration for [`ref_scan_delta_rule`] covering rank-1 GDN and rank-`r` Householder GDP
/// across `{F32, F16, Bf16, Fp8E4m3}` state encodings.
#[derive(Clone, Copy, Debug)]
pub struct DeltaRuleConfig {
    /// Sequence rows processed sequentially.
    pub rows: usize,
    /// Number of value/output heads.
    pub num_v_heads: usize,
    /// Number of key/query heads (must divide `num_v_heads`).
    pub num_k_heads: usize,
    /// Head dimension (`D`, typically `128`).
    pub head_dim: usize,
    /// Householder update rank (`1` for GDN, `3` for GDP; `1..=4`).
    pub householder_rank: usize,
    /// Persistent recurrent state storage encoding (`F32`, `F16`, `Bf16`, or `Fp8E4m3`).
    pub state_enc: QuantEncoding,
    /// Whether to apply L2 normalization + `1/sqrt(head_dim)` query scaling to `q` and L2 norm to `k`.
    pub l2_norm_qk: bool,
}

fn quantize_state_matrix_in_place(state: &mut [f64], head_dim: usize, enc: QuantEncoding) {
    match enc {
        QuantEncoding::F32 => {
            for v in state.iter_mut() {
                *v = f64::from(*v as f32);
            }
        }
        QuantEncoding::F16 => {
            for v in state.iter_mut() {
                *v = f16_to_f64(f64_to_f16(*v));
            }
        }
        QuantEncoding::Bf16 => {
            for v in state.iter_mut() {
                *v = bf16_to_f64(f64_to_bf16(*v));
            }
        }
        QuantEncoding::Fp8E4m3 => {
            // Per-column (V-dimension) FP8 E4M3 quantization matching GDN FP8 state storage.
            for vc in 0..head_dim {
                let mut amax = 0.0_f64;
                for kr in 0..head_dim {
                    amax = amax.max(state[kr * head_dim + vc].abs());
                }
                let sc = if amax > 1e-30 { amax / 448.0 } else { 0.0 };
                let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                for kr in 0..head_dim {
                    let q = f64_to_fp8_e4m3(state[kr * head_dim + vc] * inv);
                    state[kr * head_dim + vc] = fp8_e4m3_to_f64(q) * sc;
                }
            }
        }
        other => panic!("unsupported DeltaRule state_enc: {other}"),
    }
}

/// Pure `f64` reference for rank-1 GDN & rank-`r` Householder GDP delta-rule recurrence:
///
/// For each token `t`, head `h` (with key head `kh = h / (num_v_heads / num_k_heads)`):
/// 1. `S_h <- decay[t, h] * S_h`
/// 2. For `j` in `0..rank`:
///    - `kv_mem = S_h^T k_{t, j}` (shape `[head_dim]`)
///    - `delta = beta_{t, h, j} * (v_{t, h, j} - kv_mem)`
///    - `S_h <- S_h + k_{t, j} * delta^T`
/// 3. `y_{t, h} = S_h^T q_{t, kh}`
///
/// Quantizes `state` (`[num_v_heads, head_dim, head_dim]`) to `cfg.state_enc` on entry and exit
/// (per-column FP8 E4M3, F16, BF16, or F32).
///
/// Shapes:
/// - `q`: `[rows, num_k_heads, head_dim]`
/// - `k`: `[rows, rank, num_k_heads, head_dim]`
/// - `v`: `[rows, rank, num_v_heads, head_dim]`
/// - `decay`: `[rows, num_v_heads]` (already `exp(-exp(a_log) * softplus(a + dt_bias))`)
/// - `beta`: `[rows, rank, num_v_heads]` (already `sigmoid(b)` or Householder step size in `[0, 2]`)
/// - `state`: `[num_v_heads, head_dim, head_dim]` (row-major `[h][k_idx][v_idx]`, mutated in place)
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "Standard linear-attention notation (q, k, v, d, r)."
)]
pub fn ref_scan_delta_rule(
    q: &[f64],
    k: &[f64],
    v: &[f64],
    decay: &[f64],
    beta: &[f64],
    state: &mut [f64],
    cfg: DeltaRuleConfig,
) -> Vec<f64> {
    assert!((1..=4).contains(&cfg.householder_rank));
    assert!(cfg.num_v_heads.is_multiple_of(cfg.num_k_heads));
    let d = cfg.head_dim;
    let r = cfg.householder_rank;
    let gqa = cfg.num_v_heads / cfg.num_k_heads;
    assert_eq!(q.len(), cfg.rows * cfg.num_k_heads * d);
    assert_eq!(k.len(), cfg.rows * r * cfg.num_k_heads * d);
    assert_eq!(v.len(), cfg.rows * r * cfg.num_v_heads * d);
    assert_eq!(decay.len(), cfg.rows * cfg.num_v_heads);
    assert_eq!(beta.len(), cfg.rows * r * cfg.num_v_heads);
    assert_eq!(state.len(), cfg.num_v_heads * d * d);

    let q_scale = 1.0 / (d as f64).sqrt();
    let mut out = vec![0.0_f64; cfg.rows * cfg.num_v_heads * d];

    for h in 0..cfg.num_v_heads {
        let kh = h / gqa;
        let s_head = &mut state[h * d * d..(h + 1) * d * d];
        quantize_state_matrix_in_place(s_head, d, cfg.state_enc);

        for t in 0..cfg.rows {
            // Prepare query vector (optionally L2-normalized and scaled by 1/sqrt(D)).
            let q_off = (t * cfg.num_k_heads + kh) * d;
            let mut q_vec = q[q_off..q_off + d].to_vec();
            if cfg.l2_norm_qk {
                let ss: f64 = q_vec.iter().map(|x| x * x).sum();
                let inv = q_scale / (ss + 1e-6).sqrt();
                for x in &mut q_vec {
                    *x *= inv;
                }
            }

            // Decay state matrix: S <- g_t * S.
            let g_t = decay[t * cfg.num_v_heads + h];
            for sv in s_head.iter_mut() {
                *sv *= g_t;
            }

            // Apply `householder_rank` sequential rank-1 delta-rule updates.
            for j in 0..r {
                let k_off = ((t * r + j) * cfg.num_k_heads + kh) * d;
                let mut k_vec = k[k_off..k_off + d].to_vec();
                if cfg.l2_norm_qk {
                    let ss: f64 = k_vec.iter().map(|x| x * x).sum();
                    let inv = 1.0 / (ss + 1e-6).sqrt();
                    for x in &mut k_vec {
                        *x *= inv;
                    }
                }
                let v_off = ((t * r + j) * cfg.num_v_heads + h) * d;
                let b_val = beta[(t * r + j) * cfg.num_v_heads + h];

                // kv_mem[vc] = sum_kr S[kr, vc] * k[kr]
                let mut kv_mem = vec![0.0_f64; d];
                for kr in 0..d {
                    let kk = k_vec[kr];
                    for vc in 0..d {
                        kv_mem[vc] += s_head[kr * d + vc] * kk;
                    }
                }
                for kr in 0..d {
                    let kk = k_vec[kr];
                    for vc in 0..d {
                        let delta = (v[v_off + vc] - kv_mem[vc]) * b_val;
                        s_head[kr * d + vc] += kk * delta;
                    }
                }
            }

            // Readout: y[vc] = sum_kr S[kr, vc] * q[kr]
            let y_off = (t * cfg.num_v_heads + h) * d;
            for vc in 0..d {
                let mut acc = 0.0_f64;
                for kr in 0..d {
                    acc += s_head[kr * d + vc] * q_vec[kr];
                }
                out[y_off + vc] = acc;
            }
        }

        quantize_state_matrix_in_place(s_head, d, cfg.state_enc);
    }

    out
}

/// Computes decay `exp(-exp(a_log) * softplus(a + dt_bias))` matching Qwen 4 GDN recurrence.
#[must_use]
pub fn gdn_decay_f64(a_log: f64, a_val: f64, dt_bias: f64) -> f64 {
    (-a_log.exp() * softplus_f64(a_val + dt_bias)).exp()
}

/// Pure `f64` reference for `laminar_relu2_bf16`: `y[i] = bf16(max(0, x[i])^2)`.
#[must_use]
pub fn ref_relu2_bf16(x_bf16: &[u16]) -> Vec<u16> {
    let mut xb = u16_to_bytes(x_bf16);
    let mut ob = vec![0u8; x_bf16.len() * 2];
    run_f64_block_ir(
        "laminar_relu2_bf16",
        &mut [&mut xb, &mut ob],
        &[EvalScalar::U32(x_bf16.len() as u32)],
    );
    bytes_to_u16(&ob)
}

/// Output of [`ref_mamba2_conv1d_silu`].
#[derive(Clone, Debug)]
pub struct Mamba2Conv1dOutput {
    /// BF16 output `[n_toks, channels]`.
    pub out_y: Vec<u16>,
    /// Updated F32 conv state `[channels, kernel_size - 1]`.
    pub conv_state: Vec<f32>,
}

/// Pure `f64` reference for `laminar_mamba2_conv1d_silu`.
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches laminar_mamba2_conv1d_silu exact ABI parameters."
)]
pub fn ref_mamba2_conv1d_silu(
    x_in: &[u16],
    conv_w: &[f32],
    conv_b: &[f32],
    conv_state_init: &[f32],
    n_toks: usize,
    channels: usize,
    kernel_size: usize,
    in_stride: usize,
    in_offset: usize,
    has_bias: bool,
) -> Mamba2Conv1dOutput {
    assert!(kernel_size >= 1);
    let state_len = kernel_size - 1;
    assert_eq!(conv_w.len(), channels * kernel_size);
    assert_eq!(conv_state_init.len(), channels * state_len);
    let mut state_f64: Vec<f64> = conv_state_init.iter().map(|&v| f64::from(v)).collect();
    let mut out_y = vec![0u16; n_toks * channels];

    for c in 0..channels {
        let bias = if has_bias { f64::from(conv_b[c]) } else { 0.0 };
        let st_base = c * state_len;
        let w_base = c * kernel_size;
        for t in 0..n_toks {
            let x_t = bf16_to_f64(x_in[t * in_stride + in_offset + c]);
            let mut acc = bias;
            for k in 0..state_len {
                acc += state_f64[st_base + k] * f64::from(conv_w[w_base + k]);
            }
            acc += x_t * f64::from(conv_w[w_base + state_len]);
            if state_len > 0 {
                for k in 0..(state_len - 1) {
                    state_f64[st_base + k] = state_f64[st_base + k + 1];
                }
                state_f64[st_base + state_len - 1] = x_t;
            }
            out_y[t * channels + c] = f64_to_bf16(silu_f64(acc));
        }
    }

    Mamba2Conv1dOutput {
        out_y,
        conv_state: state_f64.into_iter().map(|v| v as f32).collect(),
    }
}

/// Output of [`ref_mamba2_ssd_scan`].
#[derive(Clone, Debug)]
pub struct Mamba2SsdScanOutput {
    /// BF16 output `[n_toks, n_heads * head_dim]`.
    pub y_out: Vec<u16>,
    /// Updated F32 SSM state `[n_heads, head_dim, d_state]`.
    pub ssm_state: Vec<f32>,
}

/// Pure `f64` reference for `laminar_mamba2_ssd_scan` (`g = h / (n_heads / n_groups)`).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "Matches laminar_mamba2_ssd_scan exact ABI parameters (dt_in, dt_min, dt_max)."
)]
pub fn ref_mamba2_ssd_scan(
    x_bc: &[u16],
    dt_in: &[u16],
    dt_bias: &[f32],
    a_neg: &[f32],
    d_skip: &[f32],
    ssm_state_init: &[f32],
    n_toks: usize,
    n_heads: usize,
    head_dim: usize,
    d_state: usize,
    n_groups: usize,
    dt_stride: usize,
    dt_offset: usize,
    dt_min: f64,
    dt_max: f64,
) -> Mamba2SsdScanOutput {
    assert!(n_groups > 0 && n_heads.is_multiple_of(n_groups));
    let heads_per_group = n_heads / n_groups;
    let d_inner = n_heads * head_dim;
    let ng_ds = n_groups * d_state;
    let x_bc_stride = d_inner + 2 * ng_ds;
    assert_eq!(x_bc.len(), n_toks * x_bc_stride);
    assert_eq!(ssm_state_init.len(), n_heads * head_dim * d_state);

    let mut state_f64: Vec<f64> = ssm_state_init.iter().map(|&v| f64::from(v)).collect();
    let mut y_out = vec![0u16; n_toks * d_inner];

    for h in 0..n_heads {
        let g = h / heads_per_group;
        let bias_h = f64::from(dt_bias[h]);
        let aneg_h = f64::from(a_neg[h]);
        let dskip_h = f64::from(d_skip[h]);
        for t in 0..n_toks {
            let dt_raw = bf16_to_f64(dt_in[t * dt_stride + dt_offset + h]) + bias_h;
            let dt = softplus_f64(dt_raw).clamp(dt_min, dt_max);
            let da = (dt * aneg_h).exp();
            let xbc_row = t * x_bc_stride;
            let b_base = xbc_row + d_inner + g * d_state;
            let c_base = b_base + ng_ds;
            for p in 0..head_dim {
                let x_val = bf16_to_f64(x_bc[xbc_row + h * head_dim + p]);
                let dtx = dt * x_val;
                let st_base = (h * head_dim + p) * d_state;
                let mut acc = 0.0_f64;
                for s in 0..d_state {
                    let b_val = bf16_to_f64(x_bc[b_base + s]);
                    let c_val = bf16_to_f64(x_bc[c_base + s]);
                    let ns = state_f64[st_base + s] * da + dtx * b_val;
                    state_f64[st_base + s] = ns;
                    acc += ns * c_val;
                }
                y_out[t * d_inner + h * head_dim + p] = f64_to_bf16(acc + dskip_h * x_val);
            }
        }
    }

    Mamba2SsdScanOutput {
        y_out,
        ssm_state: state_f64.into_iter().map(|v| v as f32).collect(),
    }
}

/// Pure `f64` reference for `laminar_mamba_rmsnorm_gated_bf16` (`norm_before_gate = false`).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "Matches laminar_mamba_rmsnorm_gated_bf16 exact ABI parameters."
)]
pub fn ref_mamba_rmsnorm_gated_bf16(
    y: &[u16],
    z_in: &[u16],
    w: &[f32],
    n_toks: usize,
    n_groups: usize,
    group_size: usize,
    gate_stride: usize,
    gate_offset: usize,
    eps: f64,
) -> Vec<u16> {
    let d_inner = n_groups * group_size;
    assert_eq!(y.len(), n_toks * d_inner);
    assert_eq!(w.len(), d_inner);
    let mut out = vec![0u16; n_toks * d_inner];

    for t in 0..n_toks {
        for g in 0..n_groups {
            let y_base = t * d_inner + g * group_size;
            let z_base = t * gate_stride + gate_offset + g * group_size;
            let w_base = g * group_size;
            let mut gated = vec![0.0_f64; group_size];
            let mut ss = 0.0_f64;
            for i in 0..group_size {
                let gv = bf16_to_f64(y[y_base + i]) * silu_f64(bf16_to_f64(z_in[z_base + i]));
                gated[i] = gv;
                ss += gv * gv;
            }
            let inv_rms = 1.0 / (ss / (group_size as f64) + eps).sqrt();
            for i in 0..group_size {
                out[y_base + i] = f64_to_bf16(gated[i] * inv_rms * f64::from(w[w_base + i]));
            }
        }
    }
    out
}

/// Pure-Rust `f64` oracle for `laminar_layernorm_bf16`:
/// `y[r, c] = bf16((x[r, c] - mean) / sqrt(var + eps) * gamma[c] + (has_bias ? beta[c] : 0))`.
#[must_use]
pub fn ref_layernorm_bf16(
    x: &[u16],
    gamma: &[u16],
    beta: Option<&[u16]>,
    rows: usize,
    dim: usize,
    eps: f64,
) -> Vec<u16> {
    assert_eq!(x.len(), rows * dim);
    assert_eq!(gamma.len(), dim);
    if let Some(b) = beta {
        assert_eq!(b.len(), dim);
    }
    let mut xb = u16_to_bytes(x);
    let mut gb = u16_to_bytes(gamma);
    let mut bb = beta.map_or_else(|| vec![0u8; dim.max(1) * 2], u16_to_bytes);
    let mut yb = vec![0u8; rows * dim * 2];
    run_f64_block_ir(
        "laminar_layernorm_bf16",
        &mut [&mut xb, &mut gb, &mut bb, &mut yb],
        &[
            EvalScalar::F64(eps),
            EvalScalar::U32(dim as u32),
            EvalScalar::U32(rows as u32),
            EvalScalar::U32(u32::from(beta.is_some())),
        ],
    );
    bytes_to_u16(&yb)
}

/// Pure-Rust `f64` oracle for `laminar_add_bias_bf16`:
/// `y[r, c] = bf16(x[r, c] + bias[c])`.
#[must_use]
pub fn ref_add_bias_bf16(x: &[u16], bias: &[u16], rows: usize, dim: usize) -> Vec<u16> {
    assert_eq!(x.len(), rows * dim);
    assert_eq!(bias.len(), dim);
    let mut xb = u16_to_bytes(x);
    let mut bb = u16_to_bytes(bias);
    let mut yb = vec![0u8; rows * dim * 2];
    run_f64_block_ir(
        "laminar_add_bias_bf16",
        &mut [&mut xb, &mut bb, &mut yb],
        &[EvalScalar::U32(dim as u32), EvalScalar::U32(rows as u32)],
    );
    bytes_to_u16(&yb)
}

/// Pure-Rust `f64` oracle for `laminar_clipped_swiglu_bf16`:
/// `g = clamp(gate, -limit, limit); u = clamp(up, -limit, limit);`
/// `y = bf16(g * sigmoid(alpha * g) * (u + up_offset))`.
#[must_use]
pub fn ref_clipped_swiglu_bf16(
    gate: &[u16],
    up: &[u16],
    alpha: f64,
    limit: f64,
    up_offset: f64,
) -> Vec<u16> {
    assert_eq!(gate.len(), up.len());
    let mut gb = u16_to_bytes(gate);
    let mut ub = u16_to_bytes(up);
    let mut ob = vec![0u8; gate.len() * 2];
    run_f64_block_ir(
        "laminar_clipped_swiglu_bf16",
        &mut [&mut gb, &mut ub, &mut ob],
        &[
            EvalScalar::U32(gate.len() as u32),
            EvalScalar::F64(alpha),
            EvalScalar::F64(limit),
            EvalScalar::F64(up_offset),
        ],
    );
    bytes_to_u16(&ob)
}

/// Pure-Rust `f64` oracle for `laminar_situ_bf16`:
/// `y[i] = bf16(x[i] * sigmoid(beta * x[i]) + linear_beta * x[i])`.
#[must_use]
pub fn ref_situ_bf16(x: &[u16], beta: f64, linear_beta: f64) -> Vec<u16> {
    let mut xb = u16_to_bytes(x);
    let mut ob = vec![0u8; x.len() * 2];
    run_f64_block_ir(
        "laminar_situ_bf16",
        &mut [&mut xb, &mut ob],
        &[
            EvalScalar::U32(x.len() as u32),
            EvalScalar::F64(beta),
            EvalScalar::F64(linear_beta),
        ],
    );
    bytes_to_u16(&ob)
}

/// Pure-Rust `f64` oracle for `laminar_attn_res_mix_bf16`:
/// Attention-over-Residuals (`RMSNorm(states) · q -> softmax -> weighted sum`).
#[must_use]
pub fn ref_attn_res_mix_bf16(
    states: &[u16],
    q: &[u16],
    norm_w: Option<&[u16]>,
    n_tokens: usize,
    num_states: usize,
    dim: usize,
    eps: f64,
) -> Vec<u16> {
    assert_eq!(states.len(), n_tokens * num_states * dim);
    assert_eq!(q.len(), dim);
    if let Some(w) = norm_w {
        assert_eq!(w.len(), dim);
    }
    let mut sb = u16_to_bytes(states);
    let mut qb = u16_to_bytes(q);
    let mut wb = norm_w.map_or_else(|| vec![0u8; dim.max(1) * 2], u16_to_bytes);
    let mut ob = vec![0u8; n_tokens * dim * 2];
    run_f64_block_ir(
        "laminar_attn_res_mix_bf16",
        &mut [&mut sb, &mut qb, &mut wb, &mut ob],
        &[
            EvalScalar::U32(n_tokens as u32),
            EvalScalar::U32(num_states as u32),
            EvalScalar::U32(dim as u32),
            EvalScalar::F64(eps),
            EvalScalar::U32(u32::from(norm_w.is_some())),
        ],
    );
    bytes_to_u16(&ob)
}

/// Pure-Rust `f64` oracle for `laminar_mhc_mix_bf16`:
/// Multi-stream Hyper-Connections (`streams_out[t, s_out, h] = sum_{s_in} H_res[s_out, s_in] * streams_in[t, s_in, h] + H_post[s_out] * branch[t, h]`).
#[must_use]
pub fn ref_mhc_mix_bf16(
    streams_in: &[u16],
    branch: &[u16],
    h_res: &[f32],
    h_post: &[f32],
    n_tokens: usize,
    num_streams: usize,
    dim: usize,
) -> Vec<u16> {
    assert_eq!(streams_in.len(), n_tokens * num_streams * dim);
    assert_eq!(branch.len(), n_tokens * dim);
    assert_eq!(h_res.len(), num_streams * num_streams);
    assert_eq!(h_post.len(), num_streams);
    let mut sib = u16_to_bytes(streams_in);
    let mut brb = u16_to_bytes(branch);
    let mut hrb = f32_to_bytes(h_res);
    let mut hpb = f32_to_bytes(h_post);
    let mut ob = vec![0u8; n_tokens * num_streams * dim * 2];
    run_f64_block_ir(
        "laminar_mhc_mix_bf16",
        &mut [&mut sib, &mut brb, &mut hrb, &mut hpb, &mut ob],
        &[
            EvalScalar::U32(n_tokens as u32),
            EvalScalar::U32(num_streams as u32),
            EvalScalar::U32(dim as u32),
        ],
    );
    bytes_to_u16(&ob)
}

/// Pure-Rust `f64` oracle for `laminar_conv1d_short_bf16`:
/// General causal depthwise short Conv1D over rolling shift state `[channels, k_size - 1]`
/// with optional bias and optional SiLU.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches laminar_conv1d_short_bf16 exact ABI parameters."
)]
#[must_use]
pub fn ref_conv1d_short_bf16(
    x: &[u16],
    conv_w: &[f32],
    conv_b: Option<&[f32]>,
    conv_state: &mut [f32],
    n_tokens: usize,
    channels: usize,
    k_size: usize,
    apply_silu: bool,
) -> Vec<u16> {
    let state_len = k_size.saturating_sub(1);
    assert_eq!(x.len(), n_tokens * channels);
    assert_eq!(conv_w.len(), channels * k_size);
    assert_eq!(conv_state.len(), channels * state_len);
    if let Some(b) = conv_b {
        assert_eq!(b.len(), channels);
    }
    let mut xb = u16_to_bytes(x);
    let mut wb = f32_to_bytes(conv_w);
    let mut bb = conv_b.map_or_else(|| vec![0u8; channels.max(1) * 4], f32_to_bytes);
    let mut sb = f32_to_bytes(conv_state);
    let mut ob = vec![0u8; n_tokens * channels * 2];
    run_f64_block_ir(
        "laminar_conv1d_short_bf16",
        &mut [&mut xb, &mut wb, &mut bb, &mut sb, &mut ob],
        &[
            EvalScalar::U32(n_tokens as u32),
            EvalScalar::U32(channels as u32),
            EvalScalar::U32(k_size as u32),
            EvalScalar::U32(u32::from(conv_b.is_some())),
            EvalScalar::U32(u32::from(apply_silu)),
        ],
    );
    copy_bytes_to_f32(&sb, conv_state);
    bytes_to_u16(&ob)
}

/// Pure-Rust `f64` oracle for `laminar_delta_rule_step_bf16`:
/// Gated Delta-Rule / KDA / GDN linear-attention recurrence (`state` layout `[n_heads, k_dim, v_dim]`).
#[expect(
    clippy::too_many_arguments,
    reason = "Matches laminar_delta_rule_step_bf16 exact ABI parameters."
)]
#[must_use]
pub fn ref_delta_rule_step_bf16(
    q: &[u16],
    k: &[u16],
    v: &[u16],
    decay: &[f32],
    beta: &[f32],
    state: &mut [f32],
    n_tokens: usize,
    n_heads: usize,
    k_dim: usize,
    v_dim: usize,
    vector_decay: bool,
) -> Vec<u16> {
    assert_eq!(q.len(), n_tokens * n_heads * k_dim);
    assert_eq!(k.len(), n_tokens * n_heads * k_dim);
    assert_eq!(v.len(), n_tokens * n_heads * v_dim);
    assert_eq!(
        decay.len(),
        if vector_decay {
            n_tokens * n_heads * k_dim
        } else {
            n_tokens * n_heads
        }
    );
    assert_eq!(beta.len(), n_tokens * n_heads);
    assert_eq!(state.len(), n_heads * k_dim * v_dim);
    let mut qb = u16_to_bytes(q);
    let mut kb = u16_to_bytes(k);
    let mut vb = u16_to_bytes(v);
    let mut db = f32_to_bytes(decay);
    let mut bb = f32_to_bytes(beta);
    let mut sb = f32_to_bytes(state);
    let mut ob = vec![0u8; n_tokens * n_heads * v_dim * 2];
    run_f64_block_ir(
        "laminar_delta_rule_step_bf16",
        &mut [
            &mut qb, &mut kb, &mut vb, &mut db, &mut bb, &mut sb, &mut ob,
        ],
        &[
            EvalScalar::U32(n_tokens as u32),
            EvalScalar::U32(n_heads as u32),
            EvalScalar::U32(k_dim as u32),
            EvalScalar::U32(v_dim as u32),
            EvalScalar::U32(u32::from(vector_decay)),
        ],
    );
    copy_bytes_to_f32(&sb, state);
    bytes_to_u16(&ob)
}

/// FP64 reference oracle for `laminar_mhc_sinkhorn_f32`.
/// Returns `(pre[N, S], post[N, S], comb[N, S, S])`.
#[must_use]
pub fn ref_mhc_sinkhorn_f32(
    mixes: &[f32],
    scale: &[f32],
    base: &[f32],
    n_tokens: usize,
    num_streams: usize,
    sinkhorn_iters: usize,
    eps: f64,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut mb = f32_to_bytes(mixes);
    let mut scb = f32_to_bytes(scale);
    let mut bb = f32_to_bytes(base);
    let mut pre_b = vec![0u8; n_tokens * num_streams * 4];
    let mut post_b = vec![0u8; n_tokens * num_streams * 4];
    let mut comb_b = vec![0u8; n_tokens * num_streams * num_streams * 4];
    run_f64_block_ir(
        "laminar_mhc_sinkhorn_f32",
        &mut [
            &mut mb,
            &mut scb,
            &mut bb,
            &mut pre_b,
            &mut post_b,
            &mut comb_b,
        ],
        &[
            EvalScalar::U32(n_tokens as u32),
            EvalScalar::U32(num_streams as u32),
            EvalScalar::U32(sinkhorn_iters as u32),
            EvalScalar::F64(eps),
        ],
    );
    (
        bytes_to_f32(&pre_b),
        bytes_to_f32(&post_b),
        bytes_to_f32(&comb_b),
    )
}

/// FP64 reference oracle for `laminar_mhc_pre_bf16`.
#[must_use]
pub fn ref_mhc_pre_bf16(
    x: &[u16],
    pre: &[f32],
    n_tokens: usize,
    num_streams: usize,
    dim: usize,
) -> Vec<u16> {
    let mut xb = u16_to_bytes(x);
    let mut pb = f32_to_bytes(pre);
    let mut yb = vec![0u8; n_tokens * dim * 2];
    run_f64_block_ir(
        "laminar_mhc_pre_bf16",
        &mut [&mut xb, &mut pb, &mut yb],
        &[
            EvalScalar::U32(n_tokens as u32),
            EvalScalar::U32(num_streams as u32),
            EvalScalar::U32(dim as u32),
        ],
    );
    bytes_to_u16(&yb)
}

/// FP64 reference oracle for `laminar_mhc_post_bf16` (column contraction `comb[t, j, k]`).
#[must_use]
pub fn ref_mhc_post_bf16(
    residual: &[u16],
    branch: &[u16],
    post: &[f32],
    comb: &[f32],
    n_tokens: usize,
    num_streams: usize,
    dim: usize,
) -> Vec<u16> {
    let mut rb = u16_to_bytes(residual);
    let mut brb = u16_to_bytes(branch);
    let mut pb = f32_to_bytes(post);
    let mut cb = f32_to_bytes(comb);
    let mut ob = vec![0u8; n_tokens * num_streams * dim * 2];
    run_f64_block_ir(
        "laminar_mhc_post_bf16",
        &mut [&mut rb, &mut brb, &mut pb, &mut cb, &mut ob],
        &[
            EvalScalar::U32(n_tokens as u32),
            EvalScalar::U32(num_streams as u32),
            EvalScalar::U32(dim as u32),
        ],
    );
    bytes_to_u16(&ob)
}

/// FP64 reference oracle for `laminar_gated_stream_inject_bf16`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_gated_stream_inject_bf16."
)]
#[must_use]
pub fn ref_gated_stream_inject_bf16(
    h: &[u16],
    key: &[u16],
    value: &[u16],
    qk_weight: &[u16],
    n_tokens: usize,
    num_streams: usize,
    dim: usize,
    eps: f64,
    clamp_min: f64,
) -> Vec<u16> {
    let mut hb = u16_to_bytes(h);
    let mut kb = u16_to_bytes(key);
    let mut vb = u16_to_bytes(value);
    let mut wb = u16_to_bytes(qk_weight);
    let mut ob = vec![0u8; n_tokens * num_streams * dim * 2];
    run_f64_block_ir(
        "laminar_gated_stream_inject_bf16",
        &mut [&mut hb, &mut kb, &mut vb, &mut wb, &mut ob],
        &[
            EvalScalar::U32(n_tokens as u32),
            EvalScalar::U32(num_streams as u32),
            EvalScalar::U32(dim as u32),
            EvalScalar::F64(eps),
            EvalScalar::F64(clamp_min),
        ],
    );
    bytes_to_u16(&ob)
}

/// FP64 reference oracle for `laminar_rope_interleaved_partial_bf16`.
#[expect(
    clippy::too_many_arguments,
    reason = "Matches the exact ABI of laminar_rope_interleaved_partial_bf16."
)]
#[must_use]
pub fn ref_rope_interleaved_partial_bf16(
    x: &[u16],
    cos_table: &[f32],
    sin_table: &[f32],
    pos_ids: &[u32],
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
    rope_offset: usize,
    rope_dim: usize,
    inverse: bool,
) -> Vec<u16> {
    let mut xb = u16_to_bytes(x);
    let mut cb = f32_to_bytes(cos_table);
    let mut sb = f32_to_bytes(sin_table);
    let mut pb = u32_to_bytes(pos_ids);
    run_f64_block_ir(
        "laminar_rope_interleaved_partial_bf16",
        &mut [&mut xb, &mut cb, &mut sb, &mut pb],
        &[
            EvalScalar::U32(n_tokens as u32),
            EvalScalar::U32(n_heads as u32),
            EvalScalar::U32(head_dim as u32),
            EvalScalar::U32(rope_offset as u32),
            EvalScalar::U32(rope_dim as u32),
            EvalScalar::U32(u32::from(inverse)),
        ],
    );
    bytes_to_u16(&xb)
}

/// Exact reference oracle for `laminar_topk_f32_i32`.
#[must_use]
pub fn ref_topk_f32_i32(
    scores: &[f32],
    n_rows: usize,
    len: usize,
    score_stride: usize,
    top_k: usize,
    index_offset: i32,
) -> Vec<i32> {
    let k_cap = top_k.min(512);
    let mut out = vec![-1_i32; n_rows * top_k];
    for r in 0..n_rows {
        let row = &scores[r * score_stride..r * score_stride + len];
        let mut valid: Vec<(usize, f32)> = row
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, v)| v.is_finite())
            .map(|(i, v)| (i, if v == 0.0 { 0.0 } else { v }))
            .collect();
        valid.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let keep = k_cap.min(valid.len());
        let mut picks: Vec<usize> = valid[..keep].iter().map(|&(i, _)| i).collect();
        picks.sort_unstable();
        for (j, &idx) in picks.iter().enumerate() {
            out[r * top_k + j] = i32::try_from(idx).unwrap_or(i32::MAX) + index_offset;
        }
    }
    out
}
