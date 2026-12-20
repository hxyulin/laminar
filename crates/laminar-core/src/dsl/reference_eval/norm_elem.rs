//! Normalization, elementwise, residual/mHC, Conv1D, GDN/Mamba-2 scan, and top-k `f64` reference oracles.

use crate::dsl::{spec::QuantEncoding, tile_ir::NormWeightMode};

use super::{
    bf16_to_f64, dequant_nvfp4_block16, f16_to_f64, f64_to_bf16, f64_to_f16, f64_to_fp8_e4m3,
    fp8_e4m3_to_f64, silu_f64, softplus_f64,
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
            let scaled = match mode {
                NormWeightMode::Standard | NormWeightMode::Centered => {
                    v * bf16_to_f64(w.expect("weight required")[c])
                }
                NormWeightMode::OnePlusW => v * (1.0 + bf16_to_f64(w.expect("weight required")[c])),
                NormWeightMode::Weightless => v,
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

    let post = ref_rmsnorm_bf16(
        sub_out,
        Some(w_post),
        rows,
        dim,
        post_eps,
        NormWeightMode::OnePlusW,
    );
    for (r, &p) in residual.iter_mut().zip(&post) {
        *r = f64_to_bf16(bf16_to_f64(*r) + bf16_to_f64(p));
    }
    if do_next {
        ref_rmsnorm_bf16(
            residual,
            Some(w_next),
            rows,
            dim,
            next_eps,
            NormWeightMode::OnePlusW,
        )
    } else {
        vec![0u16; rows * dim]
    }
}

/// Pure `f64` reference for `laminar_swiglu_bf16`: `y[i] = bf16(silu(gate[i]) * up[i])`.
#[must_use]
pub fn ref_swiglu_bf16(gate: &[u16], up: &[u16]) -> Vec<u16> {
    assert_eq!(gate.len(), up.len());
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| f64_to_bf16(silu_f64(bf16_to_f64(g)) * bf16_to_f64(u)))
        .collect()
}

/// Pure `f64` reference for `laminar_add_inplace_bf16`: `a[i] = bf16(a[i] + b[i])`.
pub fn ref_add_inplace_bf16(a: &mut [u16], b: &[u16]) {
    assert_eq!(a.len(), b.len());
    for (av, &bv) in a.iter_mut().zip(b) {
        *av = f64_to_bf16(bf16_to_f64(*av) + bf16_to_f64(bv));
    }
}

/// Pure `f64` reference for `laminar_argmax_f32` with deterministic lowest-index tie breaking.
#[must_use]
pub fn ref_argmax_f32(logits: &[f32], n_rows: usize, vocab: usize) -> Vec<u32> {
    assert_eq!(logits.len(), n_rows * vocab);
    let mut out = vec![0u32; n_rows];
    for r in 0..n_rows {
        let row = &logits[r * vocab..(r + 1) * vocab];
        let mut best_v = f64::NEG_INFINITY;
        let mut best_i = 0u32;
        for (i, &v) in row.iter().enumerate() {
            let vf = f64::from(v);
            if vf > best_v || (vf.to_bits() == best_v.to_bits() && (i as u32) < best_i) {
                best_v = vf;
                best_i = i as u32;
            }
        }
        out[r] = best_i;
    }
    out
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
    let half_h = hidden / 2;
    let n_blk = hidden / 16;
    let mut y = vec![0u16; token_ids.len() * hidden];

    for (row, &tok_u32) in token_ids.iter().enumerate() {
        let tok = tok_u32 as usize;
        let w_row = &w_u8[tok * half_h..(tok + 1) * half_h];
        let s_row = &sc_u8[tok * n_blk..(tok + 1) * n_blk];
        let y_row = &mut y[row * hidden..(row + 1) * hidden];

        let mut ss = 0.0_f64;
        for b in 0..n_blk {
            let vals = dequant_nvfp4_block16(&w_row[b * 8..(b + 1) * 8], s_row[b], gs2);
            for j in 0..16 {
                let v = vals[j];
                y_row[b * 16 + j] = f64_to_bf16(v);
                ss += v * v;
            }
        }
        if apply_norm {
            let inv = 1.0 / (ss / (hidden as f64) + eps).sqrt();
            for item in y_row.iter_mut() {
                *item = f64_to_bf16(bf16_to_f64(*item) * inv);
            }
        }
    }
    y
}

/// Input specification for [`ref_moe_router_topk`].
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

/// Output of [`ref_moe_router_topk`].
#[derive(Clone, Debug, PartialEq)]
pub struct MoeRouterOutput {
    /// Selected expert IDs `[num_tokens, topk]`.
    pub topk_ids: Vec<u32>,
    /// Selected expert routing weights `[num_tokens, topk]`.
    pub topk_weights: Vec<f32>,
}

/// Input specification for [`ref_moe_expert_nvfp4`] supporting both `SwiGlu` and `ClampedRelu2`.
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
    x_bf16
        .iter()
        .map(|&b| {
            let r = bf16_to_f64(b).max(0.0);
            f64_to_bf16(r * r)
        })
        .collect()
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
    let mut out = vec![0u16; rows * dim];
    for r in 0..rows {
        let base = r * dim;
        let mean = (0..dim).map(|c| bf16_to_f64(x[base + c])).sum::<f64>() / (dim as f64);
        let var = (0..dim)
            .map(|c| {
                let d = bf16_to_f64(x[base + c]) - mean;
                d * d
            })
            .sum::<f64>()
            / (dim as f64);
        let inv_std = 1.0 / (var + eps).sqrt();
        for c in 0..dim {
            let mut v = (bf16_to_f64(x[base + c]) - mean) * inv_std * bf16_to_f64(gamma[c]);
            if let Some(b) = beta {
                v += bf16_to_f64(b[c]);
            }
            out[base + c] = f64_to_bf16(v);
        }
    }
    out
}

/// Pure-Rust `f64` oracle for `laminar_add_bias_bf16`:
/// `y[r, c] = bf16(x[r, c] + bias[c])`.
#[must_use]
pub fn ref_add_bias_bf16(x: &[u16], bias: &[u16], rows: usize, dim: usize) -> Vec<u16> {
    assert_eq!(x.len(), rows * dim);
    assert_eq!(bias.len(), dim);
    let mut out = vec![0u16; rows * dim];
    for r in 0..rows {
        let base = r * dim;
        for c in 0..dim {
            out[base + c] = f64_to_bf16(bf16_to_f64(x[base + c]) + bf16_to_f64(bias[c]));
        }
    }
    out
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
    gate.iter()
        .zip(up.iter())
        .map(|(&g_bits, &u_bits)| {
            let g = bf16_to_f64(g_bits).clamp(-limit, limit);
            let u = bf16_to_f64(u_bits).clamp(-limit, limit);
            let sig = 1.0 / (1.0 + (-alpha * g).exp());
            f64_to_bf16(g * sig * (u + up_offset))
        })
        .collect()
}

/// Pure-Rust `f64` oracle for `laminar_situ_bf16`:
/// `y[i] = bf16(x[i] * sigmoid(beta * x[i]) + linear_beta * x[i])`.
#[must_use]
pub fn ref_situ_bf16(x: &[u16], beta: f64, linear_beta: f64) -> Vec<u16> {
    x.iter()
        .map(|&bits| {
            let v = bf16_to_f64(bits);
            let sig = 1.0 / (1.0 + (-beta * v).exp());
            f64_to_bf16(v * sig + linear_beta * v)
        })
        .collect()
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
    let mut out = vec![0u16; n_tokens * dim];
    for t in 0..n_tokens {
        let mut logits = vec![0.0_f64; num_states];
        for (k, logit_slot) in logits.iter_mut().enumerate().take(num_states) {
            let base = (t * num_states + k) * dim;
            let mut ss = 0.0_f64;
            let mut dot = 0.0_f64;
            for h in 0..dim {
                let sv = bf16_to_f64(states[base + h]);
                let nw = norm_w.map_or(1.0, |w| bf16_to_f64(w[h]));
                ss += sv * sv;
                dot += sv * nw * bf16_to_f64(q[h]);
            }
            let inv_rms = 1.0 / (ss / (dim as f64) + eps).sqrt();
            *logit_slot = dot * inv_rms;
        }
        let m_max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exp_vals: Vec<f64> = logits.iter().map(|&l| (l - m_max).exp()).collect();
        let w_sum: f64 = exp_vals.iter().sum::<f64>() + 1e-20;
        let weights: Vec<f64> = exp_vals.iter().map(|&e| e / w_sum).collect();

        for h in 0..dim {
            let mut acc = 0.0_f64;
            for (k, &wk) in weights.iter().enumerate() {
                acc += wk * bf16_to_f64(states[(t * num_states + k) * dim + h]);
            }
            out[t * dim + h] = f64_to_bf16(acc);
        }
    }
    out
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
    let mut out = vec![0u16; n_tokens * num_streams * dim];
    for t in 0..n_tokens {
        for s_out in 0..num_streams {
            let hp = f64::from(h_post[s_out]);
            for h in 0..dim {
                let mut acc = hp * bf16_to_f64(branch[t * dim + h]);
                for s_in in 0..num_streams {
                    acc += f64::from(h_res[s_out * num_streams + s_in])
                        * bf16_to_f64(streams_in[(t * num_streams + s_in) * dim + h]);
                }
                out[(t * num_streams + s_out) * dim + h] = f64_to_bf16(acc);
            }
        }
    }
    out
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
    let mut out = vec![0u16; n_tokens * channels];
    for c in 0..channels {
        let bias = conv_b.map_or(0.0_f64, |b| f64::from(b[c]));
        let st_base = c * state_len;
        let w_base = c * k_size;
        let mut st: Vec<f64> = (0..state_len)
            .map(|k| f64::from(conv_state[st_base + k]))
            .collect();
        for t in 0..n_tokens {
            let xt = bf16_to_f64(x[t * channels + c]);
            let mut acc = bias;
            for (k, &sv) in st.iter().enumerate() {
                acc += sv * f64::from(conv_w[w_base + k]);
            }
            acc += xt * f64::from(conv_w[w_base + state_len]);
            if state_len > 0 {
                for k in 0..(state_len - 1) {
                    st[k] = st[k + 1];
                }
                st[state_len - 1] = xt;
            }
            let val = if apply_silu { silu_f64(acc) } else { acc };
            out[t * channels + c] = f64_to_bf16(val);
        }
        for k in 0..state_len {
            conv_state[st_base + k] = st[k] as f32;
        }
    }
    out
}

/// Pure-Rust `f64` oracle for `laminar_delta_rule_step_bf16`:
/// Gated Delta-Rule / KDA / GDN linear-attention recurrence (`state` layout `[n_heads, k_dim, v_dim]`).
#[expect(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "Matches laminar_delta_rule_step_bf16 exact ABI parameters (q, k, v, h, t, d, j)."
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

    let mut st: Vec<f64> = state.iter().copied().map(f64::from).collect();
    let mut out = vec![0u16; n_tokens * n_heads * v_dim];
    for h in 0..n_heads {
        let h_base = h * k_dim * v_dim;
        for t in 0..n_tokens {
            let th = t * n_heads + h;
            let qk_base = th * k_dim;
            let v_base = th * v_dim;
            let b = f64::from(beta[th]);

            for j in 0..v_dim {
                let mut v_pred = 0.0_f64;
                for d in 0..k_dim {
                    let g = if vector_decay {
                        f64::from(decay[qk_base + d])
                    } else {
                        f64::from(decay[th])
                    };
                    let idx = h_base + d * v_dim + j;
                    st[idx] *= g;
                    v_pred += st[idx] * bf16_to_f64(k[qk_base + d]);
                }
                let delta = b * (bf16_to_f64(v[v_base + j]) - v_pred);
                let mut y_acc = 0.0_f64;
                for d in 0..k_dim {
                    let idx = h_base + d * v_dim + j;
                    st[idx] += bf16_to_f64(k[qk_base + d]) * delta;
                    y_acc += st[idx] * bf16_to_f64(q[qk_base + d]);
                }
                out[v_base + j] = f64_to_bf16(y_acc);
            }
        }
    }
    for (dst, src) in state.iter_mut().zip(st.iter()) {
        *dst = *src as f32;
    }
    out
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
    let s = num_streams;
    let ss = s * s;
    let stride = (2 + s) * s;
    let mut pre = vec![0.0_f32; n_tokens * s];
    let mut post = vec![0.0_f32; n_tokens * s];
    let mut comb = vec![0.0_f32; n_tokens * ss];
    let sc0 = f64::from(scale[0]);
    let sc1 = f64::from(scale[1]);
    let sc2 = f64::from(scale[2]);
    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());

    for t in 0..n_tokens {
        let mb = t * stride;
        for j in 0..s {
            let p_in = f64::from(mixes[mb + j]) * sc0 + f64::from(base[j]);
            pre[t * s + j] = (sigmoid(p_in) + eps) as f32;
            let q_in = f64::from(mixes[mb + s + j]) * sc1 + f64::from(base[s + j]);
            post[t * s + j] = (2.0 * sigmoid(q_in)) as f32;
        }
        let mut mat = vec![0.0_f64; ss];
        for idx in 0..ss {
            mat[idx] = f64::from(mixes[mb + 2 * s + idx]) * sc2 + f64::from(base[2 * s + idx]);
        }
        if sinkhorn_iters > 0 {
            // Iter 0: row-softmax + eps
            for j in 0..s {
                let mut rmax = f64::NEG_INFINITY;
                for k in 0..s {
                    rmax = rmax.max(mat[j * s + k]);
                }
                let mut rsum = 0.0_f64;
                for k in 0..s {
                    let ev = (mat[j * s + k] - rmax).exp();
                    mat[j * s + k] = ev;
                    rsum += ev;
                }
                for k in 0..s {
                    mat[j * s + k] = mat[j * s + k] / rsum + eps;
                }
            }
            // Iter 0: col-normalize
            for k in 0..s {
                let mut csum = 0.0_f64;
                for j in 0..s {
                    csum += mat[j * s + k];
                }
                let denom = csum + eps;
                for j in 0..s {
                    mat[j * s + k] /= denom;
                }
            }
            // Iters 1..sinkhorn_iters
            for _ in 1..sinkhorn_iters {
                for j in 0..s {
                    let mut rsum = 0.0_f64;
                    for k in 0..s {
                        rsum += mat[j * s + k];
                    }
                    let denom = rsum + eps;
                    for k in 0..s {
                        mat[j * s + k] /= denom;
                    }
                }
                for k in 0..s {
                    let mut csum = 0.0_f64;
                    for j in 0..s {
                        csum += mat[j * s + k];
                    }
                    let denom = csum + eps;
                    for j in 0..s {
                        mat[j * s + k] /= denom;
                    }
                }
            }
        }
        for idx in 0..ss {
            comb[t * ss + idx] = mat[idx] as f32;
        }
    }
    (pre, post, comb)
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
    let mut y = vec![0u16; n_tokens * dim];
    for t in 0..n_tokens {
        for d in 0..dim {
            let mut acc = 0.0_f64;
            for j in 0..num_streams {
                acc += f64::from(pre[t * num_streams + j])
                    * bf16_to_f64(x[(t * num_streams + j) * dim + d]);
            }
            y[t * dim + d] = f64_to_bf16(acc);
        }
    }
    y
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
    let s = num_streams;
    let mut out = vec![0u16; n_tokens * s * dim];
    for t in 0..n_tokens {
        for k in 0..s {
            let pk = f64::from(post[t * s + k]);
            for d in 0..dim {
                let mut acc = pk * bf16_to_f64(branch[t * dim + d]);
                for j in 0..s {
                    let c_jk = f64::from(comb[(t * s + j) * s + k]);
                    acc += c_jk * bf16_to_f64(residual[(t * s + j) * dim + d]);
                }
                out[(t * s + k) * dim + d] = f64_to_bf16(acc);
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_gated_stream_inject_bf16`.
#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "Matches the exact ABI and math notation (h2 / k2) of laminar_gated_stream_inject_bf16."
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
    let mut out = vec![0u16; n_tokens * num_streams * dim];
    for t in 0..n_tokens {
        for s in 0..num_streams {
            let base = (t * num_streams + s) * dim;
            let mut sum_h2 = 0.0_f64;
            let mut sum_k2 = 0.0_f64;
            let mut sum_dot = 0.0_f64;
            for d in 0..dim {
                let hv = bf16_to_f64(h[base + d]);
                let kv = bf16_to_f64(key[base + d]);
                let wv = bf16_to_f64(qk_weight[s * dim + d]);
                sum_h2 += hv * hv;
                sum_k2 += kv * kv;
                sum_dot += hv * wv * kv;
            }
            let rstd_h = 1.0 / (sum_h2 / (dim as f64) + eps).sqrt();
            let rstd_k = 1.0 / (sum_k2 / (dim as f64) + eps).sqrt();
            let dot = sum_dot * rstd_h * rstd_k / (dim as f64).sqrt();
            let mag = dot.abs().max(clamp_min).sqrt();
            let signed_mag = if dot < 0.0 { -mag } else { mag };
            let gate = 1.0 / (1.0 + (-signed_mag).exp());
            for d in 0..dim {
                let hv = bf16_to_f64(h[base + d]);
                let vv = bf16_to_f64(value[t * dim + d]);
                out[base + d] = f64_to_bf16(hv + gate * vv);
            }
        }
    }
    out
}

/// FP64 reference oracle for `laminar_rope_interleaved_partial_bf16`.
#[expect(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "Matches the exact ABI and math notation (a, b, c, s) of laminar_rope_interleaved_partial_bf16."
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
    let mut out = x.to_vec();
    let half_rope = rope_dim / 2;
    for (t, &pos_u32) in pos_ids.iter().enumerate().take(n_tokens) {
        let pos = pos_u32 as usize;
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim + rope_offset;
            for i in 0..half_rope {
                let c = f64::from(cos_table[pos * half_rope + i]);
                let s_raw = f64::from(sin_table[pos * half_rope + i]);
                let s = if inverse { -s_raw } else { s_raw };
                let a = bf16_to_f64(out[base + 2 * i]);
                let b = bf16_to_f64(out[base + 2 * i + 1]);
                out[base + 2 * i] = f64_to_bf16(a * c - b * s);
                out[base + 2 * i + 1] = f64_to_bf16(a * s + b * c);
            }
        }
    }
    out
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
