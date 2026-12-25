//! Tier-1 FP64 oracle verification suite for canonical `Hy4.1-flash-INT4` and `DFly2.1`
//! `BlockIr` / `ScalarKernel` primitives (`stdlib/core/{residual,attention,linear,moe,dfly}.lam`).

use laminar_core::dsl::{
    reference_eval::{bf16_to_f64, f64_to_bf16, f64_to_fp8_e4m3},
    scalar_codec::fp8_e4m3_to_f64,
};

use crate::parity::TestInputSuite;

use super::{
    DispatchStep, GpuExecutor, GuardedBufArg, OutputElemFormat, ScalarArg, VerifyCaseResult,
    VerifyConfig, VerifyContract, VerifyInputSuite, evaluate_output_contract, synth_bf16,
};

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_f64(x: f64) -> f64 {
    x * sigmoid_f64(x)
}

fn synth_f32_det(len: usize, seed: u64, scale: f64) -> Vec<f32> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..len)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            ((u * 2.0 - 1.0) * scale) as f32
        })
        .collect()
}

fn synth_packed_int4_u32(rows: usize, k: usize, seed: u64) -> Vec<u32> {
    let k_words = k.div_ceil(8);
    let mut state = seed ^ 0xA076_1D64_78BD_642F;
    let mut out = vec![0u32; rows * k_words];
    for w in &mut out {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        *w = (z as u32) ^ ((z >> 32) as u32);
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "Independent FP64 reference oracle mirrors exact kernel ABI arguments."
)]
fn ref_ihc_pre_mix_bf16(
    streams: &[u16],
    fn_w: &[f32],
    base: &[f32],
    scale: &[f32],
    n_tokens: usize,
    num_streams: usize,
    dim: usize,
    rms_eps: f64,
    hc_eps: f64,
    hc_mag: f64,
) -> (Vec<f64>, Vec<f64>) {
    let flat_dim = num_streams * dim;
    let mut out_hidden = vec![0.0f64; n_tokens * dim];
    let mut out_post = vec![0.0f64; n_tokens * num_streams];
    let pre_scale = f64::from(scale[0]);
    let post_scale = f64::from(scale[1]);
    for t in 0..n_tokens {
        let tok_base = t * flat_dim;
        let mut sum_sq = 0.0f64;
        for i in 0..flat_dim {
            let v = bf16_to_f64(streams[tok_base + i]);
            sum_sq += v * v;
        }
        let inv_rms = 1.0 / (sum_sq / (flat_dim as f64) + rms_eps).sqrt();
        let mut pre = vec![0.0f64; num_streams];
        for s in 0..num_streams {
            let mut dot_pre = 0.0f64;
            let mut dot_post = 0.0f64;
            for i in 0..flat_dim {
                let v = bf16_to_f64(streams[tok_base + i]);
                dot_pre += f64::from(fn_w[s * flat_dim + i]) * v;
                dot_post += f64::from(fn_w[(num_streams + s) * flat_dim + i]) * v;
            }
            pre[s] = sigmoid_f64(dot_pre * inv_rms * pre_scale + f64::from(base[s])) + hc_eps;
            out_post[t * num_streams + s] = hc_mag
                * sigmoid_f64(dot_post * inv_rms * post_scale + f64::from(base[num_streams + s]))
                + hc_eps;
        }
        for d in 0..dim {
            let mut acc = 0.0f64;
            for (s, &p) in pre.iter().enumerate() {
                acc += p * bf16_to_f64(streams[tok_base + s * dim + d]);
            }
            out_hidden[t * dim + d] = bf16_to_f64(f64_to_bf16(acc));
        }
    }
    (out_hidden, out_post)
}

fn ref_ihc_post_inject_bf16(
    streams: &[u16],
    block_out: &[u16],
    post: &[f32],
    n_tokens: usize,
    num_streams: usize,
    dim: usize,
) -> Vec<f64> {
    let mut out = vec![0.0f64; n_tokens * num_streams * dim];
    for t in 0..n_tokens {
        for s in 0..num_streams {
            let p = f64::from(post[t * num_streams + s]);
            for d in 0..dim {
                let idx = (t * num_streams + s) * dim + d;
                let v = bf16_to_f64(streams[idx]) + p * bf16_to_f64(block_out[t * dim + d]);
                out[idx] = bf16_to_f64(f64_to_bf16(v));
            }
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "Independent FP64 reference oracle mirrors exact kernel ABI arguments."
)]
fn ref_compressed_indexer_key_pool_f32(
    grouped_keys: &[f32],
    w_v: &[f32],
    w_g: &[f32],
    pos_bias: &[f32],
    norm_w: &[f32],
    n_groups: usize,
    group_size: usize,
    head_dim: usize,
    eps: f64,
) -> Vec<f64> {
    let mut out = vec![0.0f64; n_groups * head_dim];
    for g in 0..n_groups {
        let mut pooled = vec![0.0f64; head_dim];
        let mut sum_sq = 0.0f64;
        for d in 0..head_dim {
            let mut vals = vec![0.0f64; group_size];
            let mut gates = vec![0.0f64; group_size];
            let mut max_g = f64::NEG_INFINITY;
            for r in 0..group_size {
                let k_base = (g * group_size + r) * head_dim;
                let mut vd = 0.0f64;
                let mut gd = f64::from(pos_bias[r * head_dim + d]);
                for k in 0..head_dim {
                    let kv = f64::from(grouped_keys[k_base + k]);
                    vd += f64::from(w_v[d * head_dim + k]) * kv;
                    gd += f64::from(w_g[d * head_dim + k]) * kv;
                }
                vals[r] = vd;
                gates[r] = gd;
                if gd > max_g {
                    max_g = gd;
                }
            }
            let mut sum_e = 0.0f64;
            let mut acc_v = 0.0f64;
            for r in 0..group_size {
                let e = (gates[r] - max_g).exp();
                sum_e += e;
                acc_v += e * vals[r];
            }
            let p = acc_v / sum_e;
            pooled[d] = p;
            sum_sq += p * p;
        }
        let inv_rms = 1.0 / (sum_sq / (head_dim as f64) + eps).sqrt();
        for d in 0..head_dim {
            out[g * head_dim + d] = pooled[d] * inv_rms * f64::from(norm_w[d]);
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "Independent FP64 reference oracle mirrors exact kernel ABI arguments."
)]
fn ref_compressed_indexer_group_score_f32(
    q: &[f32],
    k_group: &[f32],
    weights: &[f32],
    n_queries: usize,
    n_groups: usize,
    n_heads: usize,
    head_dim: usize,
    scale: f64,
) -> Vec<f64> {
    let mut out = vec![0.0f64; n_queries * n_groups];
    for qi in 0..n_queries {
        for g in 0..n_groups {
            let mut total = 0.0f64;
            for h in 0..n_heads {
                let q_base = (qi * n_heads + h) * head_dim;
                let k_base = g * head_dim;
                let mut dot = 0.0f64;
                for d in 0..head_dim {
                    dot += f64::from(q[q_base + d]) * f64::from(k_group[k_base + d]);
                }
                let w = f64::from(weights[qi * n_heads + h]) * scale;
                total += w * dot.max(0.0);
            }
            out[qi * n_groups + g] = total;
        }
    }
    out
}

fn ref_gemm_fp8_b128_bf16(
    x: &[u16],
    w: &[u8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    k_dim: usize,
) -> Vec<f64> {
    let k_blocks = k_dim.div_ceil(128);
    let mut out = vec![0.0f64; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            let s_row = col / 128;
            let mut acc = 0.0f64;
            for kk in 0..k_dim {
                let xv = bf16_to_f64(x[row * k_dim + kk]);
                let wv = fp8_e4m3_to_f64(w[col * k_dim + kk]);
                let sc = f64::from(scales[s_row * k_blocks + kk / 128]);
                acc += xv * wv * sc;
            }
            out[row * cols + col] = bf16_to_f64(f64_to_bf16(acc));
        }
    }
    out
}

fn ref_gemm_int4_g128_bf16(
    x: &[u16],
    w_packed: &[u32],
    scales: &[u16],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f64> {
    let k_words = k.div_ceil(8);
    let k_groups = k.div_ceil(128);
    let mut out = vec![0.0f64; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f64;
            for kk in 0..k {
                let word = w_packed[col * k_words + kk / 8];
                let nib = (word >> ((kk & 7) * 4)) & 0xF;
                let qv = f64::from(nib) - 8.0;
                let sc = bf16_to_f64(scales[col * k_groups + kk / 128]);
                acc += bf16_to_f64(x[row * k + kk]) * qv * sc;
            }
            out[row * n + col] = bf16_to_f64(f64_to_bf16(acc));
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "Independent FP64 reference oracle mirrors exact kernel ABI arguments."
)]
fn ref_moe_int4_g128_gate_up_swiglu_bf16(
    x: &[u16],
    gate_up_packed: &[u32],
    gate_up_scales: &[u16],
    topk_ids: &[u32],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    num_experts: usize,
    swiglu_limit: f64,
) -> Vec<f64> {
    let k_words = hidden_dim.div_ceil(8);
    let k_groups = hidden_dim.div_ceil(128);
    let mut out = vec![0.0f64; num_tokens * topk * inter_dim];
    for tok in 0..num_tokens {
        for slot in 0..topk {
            let eid = topk_ids[tok * topk + slot] as usize;
            let out_base = (tok * topk + slot) * inter_dim;
            if eid >= num_experts {
                continue;
            }
            for col in 0..inter_dim {
                let g_row = eid * (2 * inter_dim) + col;
                let u_row = g_row + inter_dim;
                let mut g_acc = 0.0f64;
                let mut u_acc = 0.0f64;
                for kk in 0..hidden_dim {
                    let xv = bf16_to_f64(x[tok * hidden_dim + kk]);
                    let sh = (kk & 7) * 4;
                    let gw = gate_up_packed[g_row * k_words + kk / 8];
                    let uw = gate_up_packed[u_row * k_words + kk / 8];
                    let gq = f64::from((gw >> sh) & 0xF) - 8.0;
                    let uq = f64::from((uw >> sh) & 0xF) - 8.0;
                    let gsc = bf16_to_f64(gate_up_scales[g_row * k_groups + kk / 128]);
                    let usc = bf16_to_f64(gate_up_scales[u_row * k_groups + kk / 128]);
                    g_acc += xv * gq * gsc;
                    u_acc += xv * uq * usc;
                }
                let g_c = if swiglu_limit > 0.0 {
                    g_acc.min(swiglu_limit)
                } else {
                    g_acc
                };
                let u_c = if swiglu_limit > 0.0 {
                    u_acc.clamp(-swiglu_limit, swiglu_limit)
                } else {
                    u_acc
                };
                out[out_base + col] = bf16_to_f64(f64_to_bf16(silu_f64(g_c) * u_c));
            }
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "Independent FP64 reference oracle mirrors exact kernel ABI arguments."
)]
fn ref_moe_int4_g128_down_combine_bf16(
    h: &[u16],
    down_packed: &[u32],
    down_scales: &[u16],
    topk_ids: &[u32],
    topk_weights: &[f32],
    num_tokens: usize,
    topk: usize,
    hidden_dim: usize,
    inter_dim: usize,
    num_experts: usize,
) -> Vec<f64> {
    let i_words = inter_dim.div_ceil(8);
    let i_groups = inter_dim.div_ceil(128);
    let mut out = vec![0.0f64; num_tokens * hidden_dim];
    for tok in 0..num_tokens {
        for col in 0..hidden_dim {
            let mut combined = 0.0f64;
            for slot in 0..topk {
                let eid = topk_ids[tok * topk + slot] as usize;
                if eid >= num_experts {
                    continue;
                }
                let w_tok = f64::from(topk_weights[tok * topk + slot]);
                let row_id = eid * hidden_dim + col;
                let h_base = (tok * topk + slot) * inter_dim;
                let mut dot = 0.0f64;
                for kk in 0..inter_dim {
                    let word = down_packed[row_id * i_words + kk / 8];
                    let nib = (word >> ((kk & 7) * 4)) & 0xF;
                    let qv = f64::from(nib) - 8.0;
                    let sc = bf16_to_f64(down_scales[row_id * i_groups + kk / 128]);
                    dot += bf16_to_f64(h[h_base + kk]) * qv * sc;
                }
                combined += w_tok * dot;
            }
            out[tok * hidden_dim + col] = bf16_to_f64(f64_to_bf16(combined));
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "Independent FP64 reference oracle mirrors exact kernel ABI arguments."
)]
fn ref_dfly_mtp_fusion_bf16(
    emb: &[u16],
    hidden: &[u16],
    enorm_w: &[u16],
    hnorm_w: &[u16],
    gate_e: &[f32],
    gate_h: &[f32],
    n_rows: usize,
    dim: usize,
    eps: f64,
    emb_gate_scale: f64,
    hid_gate_scale: f64,
) -> Vec<f64> {
    let mut out = vec![0.0f64; n_rows * 2 * dim];
    for r in 0..n_rows {
        let mut sse = 0.0f64;
        let mut ssh = 0.0f64;
        for d in 0..dim {
            let ev = bf16_to_f64(emb[r * dim + d]);
            let hv = bf16_to_f64(hidden[r * dim + d]);
            sse += ev * ev;
            ssh += hv * hv;
        }
        let inv_e = 1.0 / (sse / (dim as f64) + eps).sqrt();
        let inv_h = 1.0 / (ssh / (dim as f64) + eps).sqrt();
        for d in 0..dim {
            let ev = bf16_to_f64(emb[r * dim + d]) * inv_e * bf16_to_f64(enorm_w[d]);
            let hv = bf16_to_f64(hidden[r * dim + d]) * inv_h * bf16_to_f64(hnorm_w[d]);
            out[r * 2 * dim + d] =
                bf16_to_f64(f64_to_bf16(ev * f64::from(gate_e[d]) * emb_gate_scale));
            out[r * 2 * dim + dim + d] =
                bf16_to_f64(f64_to_bf16(hv * f64::from(gate_h[d]) * hid_gate_scale));
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "Independent FP64 reference oracle mirrors exact kernel ABI arguments."
)]
fn ref_dfly_slot_scale_residual_bf16(
    h: &[u16],
    norm_w: &[u16],
    corr_out: &[u16],
    slot_scale: &[f32],
    conf_w: &[f32],
    n_slots: usize,
    dim: usize,
    eps: f64,
    conf_bias: f64,
) -> (Vec<f64>, Vec<f64>) {
    let mut out_hidden = vec![0.0f64; n_slots * dim];
    let mut out_conf = vec![0.0f64; n_slots];
    for slot in 0..n_slots {
        let mut ss = 0.0f64;
        for d in 0..dim {
            let hv = bf16_to_f64(h[slot * dim + d]);
            ss += hv * hv;
        }
        let inv_rms = 1.0 / (ss / (dim as f64) + eps).sqrt();
        let s_scale = f64::from(slot_scale[slot]);
        let mut dot = 0.0f64;
        for d in 0..dim {
            let hn = bf16_to_f64(h[slot * dim + d]) * inv_rms * bf16_to_f64(norm_w[d]);
            let cv = bf16_to_f64(corr_out[slot * dim + d]);
            let comb = hn + s_scale * cv;
            out_hidden[slot * dim + d] = bf16_to_f64(f64_to_bf16(comb));
            dot += comb * f64::from(conf_w[d]);
        }
        out_conf[slot] = sigmoid_f64(dot + conf_bias);
    }
    (out_hidden, out_conf)
}

#[expect(
    clippy::too_many_arguments,
    reason = "Independent FP64 reference oracle mirrors exact kernel ABI arguments."
)]
fn ref_mla_sparse_kv_share_attn_sink_bf16(
    q: &[u16],
    kv_cache: &[u16],
    topk_indices: &[i32],
    attn_sink: &[f32],
    n_tokens: usize,
    n_heads: usize,
    qk_dim: usize,
    v_dim: usize,
    kv_len: usize,
    topk: usize,
    q_pos0: usize,
    causal: bool,
    softmax_scale: f64,
) -> Vec<f64> {
    let mut out = vec![0.0f64; n_tokens * n_heads * v_dim];
    for t in 0..n_tokens {
        let max_valid_pos = q_pos0 + t;
        for (h, &sink_f32) in attn_sink.iter().enumerate().take(n_heads) {
            let q_base = (t * n_heads + h) * qk_dim;
            let out_base = (t * n_heads + h) * v_dim;
            let mut valid_scores: Vec<(usize, f64)> = Vec::new();
            let mut max_score = f64::NEG_INFINITY;
            for j in 0..topk {
                let raw = topk_indices[t * topk + j];
                let Ok(idx) = usize::try_from(raw) else {
                    continue;
                };
                if idx >= kv_len || (causal && idx > max_valid_pos) {
                    continue;
                }
                let kv_base = idx * qk_dim;
                let mut dot = 0.0f64;
                for d in 0..qk_dim {
                    dot += bf16_to_f64(q[q_base + d]) * bf16_to_f64(kv_cache[kv_base + d]);
                }
                let sc = dot * softmax_scale;
                if sc > max_score {
                    max_score = sc;
                }
                valid_scores.push((idx, sc));
            }
            if valid_scores.is_empty() {
                continue;
            }
            let sink_val = f64::from(sink_f32);
            let m_final = max_score.max(sink_val);
            let mut denom = (sink_val - m_final).exp();
            let mut acc = vec![0.0f64; v_dim];
            for (idx, sc) in valid_scores {
                let w = (sc - m_final).exp();
                denom += w;
                let kv_base = idx * qk_dim;
                for d in 0..v_dim {
                    acc[d] += w * bf16_to_f64(kv_cache[kv_base + d]);
                }
            }
            for d in 0..v_dim {
                out[out_base + d] = bf16_to_f64(f64_to_bf16(acc[d] / denom));
            }
        }
    }
    out
}

/// Verifies all 12 canonical `Hy4.1-flash-INT4` and `DFly2.1` primitives with independent FP64
/// reference oracles, 4 KiB quiet-NaN guard canaries, and bit-exact determinism checks.
#[expect(
    clippy::too_many_lines,
    reason = "Verifies all 12 canonical Hy4.1-flash-INT4 & DFly2.1 BlockIr/ScalarKernel operators."
)]
pub(super) fn verify_hy41_dfly_suite(
    exec: &mut GpuExecutor,
    cfg: &VerifyConfig,
    results: &mut Vec<VerifyCaseResult>,
) -> anyhow::Result<()> {
    let guard = cfg.guard_canary_bytes;
    let backend = exec.label().to_owned();

    // 1. laminar_ihc_pre_mix_bf16 (verifies BOTH out_hidden BF16 and out_post F32)
    if cfg.matches_kernel("laminar_ihc_pre_mix_bf16") {
        for &(case_name, n_tokens, num_streams, dim, suite_tag) in &[
            (
                "t3_s4_d130",
                3usize,
                4usize,
                130usize,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "t2_s4_d257",
                2usize,
                4usize,
                257usize,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let flat_dim = num_streams * dim;
            let streams = synth_bf16(
                n_tokens * flat_dim,
                TestInputSuite::NormalRandom,
                7101 + dim as u64,
            );
            let fn_w = synth_f32_det(2 * num_streams * flat_dim, 7102 + dim as u64, 0.25);
            let base = synth_f32_det(2 * num_streams, 7103 + dim as u64, 0.5);
            let scale = vec![0.35_f32, 0.45_f32];
            let (rms_eps, hc_eps, hc_mag) = (1e-6_f32, 1e-6_f32, 2.0_f32);
            let (exp_hidden, exp_post) = ref_ihc_pre_mix_bf16(
                &streams,
                &fn_w,
                &base,
                &scale,
                n_tokens,
                num_streams,
                dim,
                f64::from(rms_eps),
                f64::from(hc_eps),
                f64::from(hc_mag),
            );
            let bufs = vec![
                GuardedBufArg::input_bf16(&streams),
                GuardedBufArg::input_f32(&fn_w),
                GuardedBufArg::input_f32(&base),
                GuardedBufArg::input_f32(&scale),
                GuardedBufArg::output_bf16(n_tokens * dim),
                GuardedBufArg::output_f32(n_tokens * num_streams),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_ihc_pre_mix_bf16",
                buf_indices: vec![0, 1, 2, 3, 4, 5],
                scalars: vec![
                    ScalarArg::U32(n_tokens as u32),
                    ScalarArg::U32(num_streams as u32),
                    ScalarArg::U32(dim as u32),
                    ScalarArg::F32(rms_eps),
                    ScalarArg::F32(hc_eps),
                    ScalarArg::F32(hc_mag),
                ],
                grid: [n_tokens as u32, 1, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_ihc_pre_mix_bf16",
                &format!("{case_name}_hidden"),
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &exp_hidden,
                &out.run1[4],
                &out.run2[4],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.04,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
            results.push(evaluate_output_contract(
                "laminar_ihc_pre_mix_bf16",
                &format!("{case_name}_post"),
                suite_tag,
                &backend,
                OutputElemFormat::F32,
                &exp_post,
                &out.run1[5],
                &out.run2[5],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 1e-4,
                    max_rel_l2_err: 1e-4,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 2. laminar_ihc_post_inject_bf16
    if cfg.matches_kernel("laminar_ihc_post_inject_bf16") {
        let (n_tokens, num_streams, dim) = (3usize, 4usize, 131usize);
        let streams = synth_bf16(
            n_tokens * num_streams * dim,
            TestInputSuite::NormalRandom,
            7201,
        );
        let block_out = synth_bf16(n_tokens * dim, TestInputSuite::NormalRandom, 7202);
        let post = synth_f32_det(n_tokens * num_streams, 7203, 1.5);
        let expected =
            ref_ihc_post_inject_bf16(&streams, &block_out, &post, n_tokens, num_streams, dim);
        let bufs = vec![
            GuardedBufArg::inout_bf16(&streams),
            GuardedBufArg::input_bf16(&block_out),
            GuardedBufArg::input_f32(&post),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_ihc_post_inject_bf16",
            buf_indices: vec![0, 1, 2],
            scalars: vec![
                ScalarArg::U32(n_tokens as u32),
                ScalarArg::U32(num_streams as u32),
                ScalarArg::U32(dim as u32),
            ],
            grid: [num_streams as u32, n_tokens as u32, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_ihc_post_inject_bf16",
            "t3_s4_d131",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[0],
            &out.run2[0],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.03,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 3. laminar_compressed_indexer_key_pool_f32 (R=4 D=128 + general R=5 D=67)
    if cfg.matches_kernel("laminar_compressed_indexer_key_pool_f32") {
        for &(case_name, n_groups, group_size, head_dim, suite_tag) in &[
            (
                "g3_r4_d128",
                3usize,
                4usize,
                128usize,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "g2_r5_d67",
                2usize,
                5usize,
                67usize,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let seed = 7300 + (head_dim as u64);
            let grouped = synth_f32_det(n_groups * group_size * head_dim, seed + 1, 1.2);
            let w_v = synth_f32_det(head_dim * head_dim, seed + 2, 0.2);
            let w_g = synth_f32_det(head_dim * head_dim, seed + 3, 0.2);
            let pos_bias = synth_f32_det(group_size * head_dim, seed + 4, 0.4);
            let norm_w: Vec<f32> = (0..head_dim)
                .map(|i| 0.8 + ((i as f32) * 0.13).sin() * 0.3)
                .collect();
            let eps = 1e-6_f32;
            let expected = ref_compressed_indexer_key_pool_f32(
                &grouped,
                &w_v,
                &w_g,
                &pos_bias,
                &norm_w,
                n_groups,
                group_size,
                head_dim,
                f64::from(eps),
            );
            let bufs = vec![
                GuardedBufArg::input_f32(&grouped),
                GuardedBufArg::input_f32(&w_v),
                GuardedBufArg::input_f32(&w_g),
                GuardedBufArg::input_f32(&pos_bias),
                GuardedBufArg::input_f32(&norm_w),
                GuardedBufArg::output_f32(n_groups * head_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_compressed_indexer_key_pool_f32",
                buf_indices: vec![0, 1, 2, 3, 4, 5],
                scalars: vec![
                    ScalarArg::U32(n_groups as u32),
                    ScalarArg::U32(group_size as u32),
                    ScalarArg::U32(head_dim as u32),
                    ScalarArg::F32(eps),
                ],
                grid: [n_groups as u32, 1, 1],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_compressed_indexer_key_pool_f32",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::F32,
                &expected,
                &out.run1[5],
                &out.run2[5],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 2e-4,
                    max_rel_l2_err: 2e-4,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 4. laminar_compressed_indexer_group_score_f32
    if cfg.matches_kernel("laminar_compressed_indexer_group_score_f32") {
        let (n_queries, n_groups, n_heads, head_dim) = (3usize, 7usize, 8usize, 128usize);
        let scale = 1.0_f32 / ((n_heads as f32).sqrt() * (head_dim as f32).sqrt());
        let q = synth_f32_det(n_queries * n_heads * head_dim, 7401, 1.0);
        let k_group = synth_f32_det(n_groups * head_dim, 7402, 1.0);
        let weights = synth_f32_det(n_queries * n_heads, 7403, 1.5);
        let expected = ref_compressed_indexer_group_score_f32(
            &q,
            &k_group,
            &weights,
            n_queries,
            n_groups,
            n_heads,
            head_dim,
            f64::from(scale),
        );
        let bufs = vec![
            GuardedBufArg::input_f32(&q),
            GuardedBufArg::input_f32(&k_group),
            GuardedBufArg::input_f32(&weights),
            GuardedBufArg::output_f32(n_queries * n_groups),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_compressed_indexer_group_score_f32",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::U32(n_queries as u32),
                ScalarArg::U32(n_groups as u32),
                ScalarArg::U32(n_heads as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::F32(scale),
            ],
            grid: [n_groups as u32, n_queries as u32, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_compressed_indexer_group_score_f32",
            "q3_g7_h8_d128",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &expected,
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 2e-4,
                max_rel_l2_err: 2e-4,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 5. laminar_attn_sigmoid_gate_bf16
    if cfg.matches_kernel("laminar_attn_sigmoid_gate_bf16") {
        let n_elems = 517usize;
        let attn = synth_bf16(n_elems, TestInputSuite::NormalRandom, 7501);
        let gate = synth_bf16(n_elems, TestInputSuite::NormalRandom, 7502);
        let expected: Vec<f64> = attn
            .iter()
            .zip(&gate)
            .map(|(&a, &g)| bf16_to_f64(f64_to_bf16(bf16_to_f64(a) * sigmoid_f64(bf16_to_f64(g)))))
            .collect();
        let bufs = vec![
            GuardedBufArg::input_bf16(&attn),
            GuardedBufArg::input_bf16(&gate),
            GuardedBufArg::output_bf16(n_elems),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_attn_sigmoid_gate_bf16",
            buf_indices: vec![0, 1, 2],
            scalars: vec![ScalarArg::U32(n_elems as u32)],
            grid: [(n_elems as u32).div_ceil(256), 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_attn_sigmoid_gate_bf16",
            "n517",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[2],
            &out.run2[2],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.02,
                max_rel_l2_err: 1e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 6. laminar_gemm_fp8_b128_bf16 (M=1 4-row/warp fast path + BM=8 multi-block 128x128 + partial-tile tail)
    if cfg.matches_kernel("laminar_gemm_fp8_b128_bf16") {
        for &(case_name, m, n, k, suite_tag) in &[
            (
                "m1_n133_k256",
                1usize,
                133usize,
                256usize,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "m6_n133_k256",
                6usize,
                133usize,
                256usize,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "m9_n133_k256",
                9usize,
                133usize,
                256usize,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "m2_n17_k135_tail",
                2usize,
                17usize,
                135usize,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let seed = 7600 + (k as u64) + (m as u64) * 17;
            let x = synth_bf16(m * k, TestInputSuite::NormalRandom, seed + 1);
            let w_f32 = synth_f32_det(n * k, seed + 2, 3.0);
            let w: Vec<u8> = w_f32
                .iter()
                .map(|&v| f64_to_fp8_e4m3(f64::from(v)))
                .collect();
            let n_blocks = n.div_ceil(128);
            let k_blocks = k.div_ceil(128);
            let scales: Vec<f32> = (0..n_blocks * k_blocks)
                .map(|i| 0.05 + ((i as f32) * 0.37).sin().abs() * 0.15)
                .collect();
            let expected = ref_gemm_fp8_b128_bf16(&x, &w, &scales, m, n, k);
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u8(w),
                GuardedBufArg::input_f32(&scales),
                GuardedBufArg::output_bf16(m * n),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_gemm_fp8_b128_bf16",
                buf_indices: vec![0, 1, 2, 3],
                scalars: vec![
                    ScalarArg::U32(m as u32),
                    ScalarArg::U32(n as u32),
                    ScalarArg::U32(k as u32),
                ],
                grid: [
                    if m == 1 {
                        (n as u32).div_ceil(16)
                    } else {
                        (n as u32).div_ceil(4)
                    },
                    (m as u32).div_ceil(8),
                    1,
                ],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_gemm_fp8_b128_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[3],
                &out.run2[3],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.08,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 7. laminar_gemm_int4_g128_bf16 (M=1 fast path + BM=4 packed INT4 group-128 + partial-tile tail)
    if cfg.matches_kernel("laminar_gemm_int4_g128_bf16") {
        for &(case_name, m, n, k, suite_tag) in &[
            (
                "m1_n19_k256",
                1usize,
                19usize,
                256usize,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "m5_n19_k256",
                5usize,
                19usize,
                256usize,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "m2_n13_k136_tail",
                2usize,
                13usize,
                136usize,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let seed = 7700 + (k as u64) + (m as u64) * 19;
            let x = synth_bf16(m * k, TestInputSuite::NormalRandom, seed + 1);
            let w_packed = synth_packed_int4_u32(n, k, seed + 2);
            let k_groups = k.div_ceil(128);
            let scales: Vec<u16> = (0..n * k_groups)
                .map(|i| f64_to_bf16(0.02 + ((i as f64) * 0.41).cos().abs() * 0.08))
                .collect();
            let expected = ref_gemm_int4_g128_bf16(&x, &w_packed, &scales, m, n, k);
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u32(&w_packed),
                GuardedBufArg::input_bf16(&scales),
                GuardedBufArg::output_bf16(m * n),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_gemm_int4_g128_bf16",
                buf_indices: vec![0, 1, 2, 3],
                scalars: vec![
                    ScalarArg::U32(m as u32),
                    ScalarArg::U32(n as u32),
                    ScalarArg::U32(k as u32),
                ],
                grid: [(n as u32).div_ceil(4), (m as u32).div_ceil(4), 1],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_gemm_int4_g128_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[3],
                &out.run2[3],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.08,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 8. laminar_moe_int4_g128_gate_up_swiglu_bf16 (clipped limit=7.0 + unclamped + masked expert)
    if cfg.matches_kernel("laminar_moe_int4_g128_gate_up_swiglu_bf16") {
        for &(case_name, swiglu_limit, suite_tag) in &[
            (
                "clipped_lim7_masked",
                7.0_f32,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "unclamped_lim0",
                0.0_f32,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let (num_tokens, topk, hidden_dim, inter_dim, num_experts) =
                (2usize, 3usize, 256usize, 19usize, 5usize);
            let k_groups = hidden_dim.div_ceil(128);
            let x = synth_bf16(num_tokens * hidden_dim, TestInputSuite::NormalRandom, 7801);
            let gate_up_packed =
                synth_packed_int4_u32(num_experts * 2 * inter_dim, hidden_dim, 7802);
            let gate_up_scales: Vec<u16> = (0..num_experts * 2 * inter_dim * k_groups)
                .map(|i| f64_to_bf16(0.03 + ((i as f64) * 0.27).sin().abs() * 0.09))
                .collect();
            let topk_ids: Vec<u32> = vec![0, 3, 5, 4, 1, 2]; // 5 == num_experts masked sentinel!
            let expected = ref_moe_int4_g128_gate_up_swiglu_bf16(
                &x,
                &gate_up_packed,
                &gate_up_scales,
                &topk_ids,
                num_tokens,
                topk,
                hidden_dim,
                inter_dim,
                num_experts,
                f64::from(swiglu_limit),
            );
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_u32(&gate_up_packed),
                GuardedBufArg::input_bf16(&gate_up_scales),
                GuardedBufArg::input_u32(&topk_ids),
                GuardedBufArg::output_bf16(num_tokens * topk * inter_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_moe_int4_g128_gate_up_swiglu_bf16",
                buf_indices: vec![0, 1, 2, 3, 4],
                scalars: vec![
                    ScalarArg::U32(num_tokens as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(hidden_dim as u32),
                    ScalarArg::U32(inter_dim as u32),
                    ScalarArg::U32(num_experts as u32),
                    ScalarArg::F32(swiglu_limit),
                ],
                grid: [
                    (inter_dim as u32).div_ceil(4),
                    topk as u32,
                    num_tokens as u32,
                ],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_moe_int4_g128_gate_up_swiglu_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[4],
                &out.run2[4],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.15,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 9. laminar_moe_int4_g128_down_combine_bf16 (with masked expert sentinel)
    if cfg.matches_kernel("laminar_moe_int4_g128_down_combine_bf16") {
        let (num_tokens, topk, hidden_dim, inter_dim, num_experts) =
            (2usize, 3usize, 21usize, 256usize, 5usize);
        let i_groups = inter_dim.div_ceil(128);
        let h = synth_bf16(
            num_tokens * topk * inter_dim,
            TestInputSuite::NormalRandom,
            7901,
        );
        let down_packed = synth_packed_int4_u32(num_experts * hidden_dim, inter_dim, 7902);
        let down_scales: Vec<u16> = (0..num_experts * hidden_dim * i_groups)
            .map(|i| f64_to_bf16(0.02 + ((i as f64) * 0.31).cos().abs() * 0.06))
            .collect();
        let topk_ids: Vec<u32> = vec![1, 4, 5, 2, 0, 3]; // 5 == masked sentinel!
        let topk_weights: Vec<f32> = vec![0.6, 0.4, 0.25, 0.5, 0.3, 0.2];
        let expected = ref_moe_int4_g128_down_combine_bf16(
            &h,
            &down_packed,
            &down_scales,
            &topk_ids,
            &topk_weights,
            num_tokens,
            topk,
            hidden_dim,
            inter_dim,
            num_experts,
        );
        let bufs = vec![
            GuardedBufArg::input_bf16(&h),
            GuardedBufArg::input_u32(&down_packed),
            GuardedBufArg::input_bf16(&down_scales),
            GuardedBufArg::input_u32(&topk_ids),
            GuardedBufArg::input_f32(&topk_weights),
            GuardedBufArg::output_bf16(num_tokens * hidden_dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_int4_g128_down_combine_bf16",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(num_tokens as u32),
                ScalarArg::U32(topk as u32),
                ScalarArg::U32(hidden_dim as u32),
                ScalarArg::U32(inter_dim as u32),
                ScalarArg::U32(num_experts as u32),
            ],
            grid: [(hidden_dim as u32).div_ceil(4), num_tokens as u32, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_int4_g128_down_combine_bf16",
            "t2_k3_h21_i256_masked",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[5],
            &out.run2[5],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.10,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 10. laminar_dfly_mtp_fusion_bf16
    if cfg.matches_kernel("laminar_dfly_mtp_fusion_bf16") {
        let (n_rows, dim) = (3usize, 131usize);
        let emb = synth_bf16(n_rows * dim, TestInputSuite::NormalRandom, 8001);
        let hidden = synth_bf16(n_rows * dim, TestInputSuite::NormalRandom, 8002);
        let enorm_w = synth_bf16(dim, TestInputSuite::NormalRandom, 8003);
        let hnorm_w = synth_bf16(dim, TestInputSuite::NormalRandom, 8004);
        let gate_e = synth_f32_det(dim, 8005, 1.2);
        let gate_h = synth_f32_det(dim, 8006, 1.2);
        let (eps, emb_gate_scale, hid_gate_scale) = (1e-6_f32, 0.85_f32, 1.15_f32);
        let expected = ref_dfly_mtp_fusion_bf16(
            &emb,
            &hidden,
            &enorm_w,
            &hnorm_w,
            &gate_e,
            &gate_h,
            n_rows,
            dim,
            f64::from(eps),
            f64::from(emb_gate_scale),
            f64::from(hid_gate_scale),
        );
        let bufs = vec![
            GuardedBufArg::input_bf16(&emb),
            GuardedBufArg::input_bf16(&hidden),
            GuardedBufArg::input_bf16(&enorm_w),
            GuardedBufArg::input_bf16(&hnorm_w),
            GuardedBufArg::input_f32(&gate_e),
            GuardedBufArg::input_f32(&gate_h),
            GuardedBufArg::output_bf16(n_rows * 2 * dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_dfly_mtp_fusion_bf16",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6],
            scalars: vec![
                ScalarArg::U32(n_rows as u32),
                ScalarArg::U32(dim as u32),
                ScalarArg::F32(eps),
                ScalarArg::F32(emb_gate_scale),
                ScalarArg::F32(hid_gate_scale),
            ],
            grid: [n_rows as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_dfly_mtp_fusion_bf16",
            "r3_d131_gated",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[6],
            &out.run2[6],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.04,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 11. laminar_dfly_slot_scale_residual_bf16 (verifies BOTH out_hidden BF16 and out_conf F32)
    if cfg.matches_kernel("laminar_dfly_slot_scale_residual_bf16") {
        let (n_slots, dim) = (6usize, 131usize);
        let h = synth_bf16(n_slots * dim, TestInputSuite::NormalRandom, 8101);
        let norm_w = synth_bf16(dim, TestInputSuite::NormalRandom, 8102);
        let corr_out = synth_bf16(n_slots * dim, TestInputSuite::NormalRandom, 8103);
        let slot_scale = synth_f32_det(n_slots, 8104, 1.0);
        let conf_w = synth_f32_det(dim, 8105, 0.25);
        let (eps, conf_bias) = (1e-6_f32, -0.25_f32);
        let (exp_hidden, exp_conf) = ref_dfly_slot_scale_residual_bf16(
            &h,
            &norm_w,
            &corr_out,
            &slot_scale,
            &conf_w,
            n_slots,
            dim,
            f64::from(eps),
            f64::from(conf_bias),
        );
        let bufs = vec![
            GuardedBufArg::input_bf16(&h),
            GuardedBufArg::input_bf16(&norm_w),
            GuardedBufArg::input_bf16(&corr_out),
            GuardedBufArg::input_f32(&slot_scale),
            GuardedBufArg::input_f32(&conf_w),
            GuardedBufArg::output_bf16(n_slots * dim),
            GuardedBufArg::output_f32(n_slots),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_dfly_slot_scale_residual_bf16",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6],
            scalars: vec![
                ScalarArg::U32(n_slots as u32),
                ScalarArg::U32(dim as u32),
                ScalarArg::F32(eps),
                ScalarArg::F32(conf_bias),
            ],
            grid: [n_slots as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_dfly_slot_scale_residual_bf16",
            "s6_d131_hidden",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &exp_hidden,
            &out.run1[5],
            &out.run2[5],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.04,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
        results.push(evaluate_output_contract(
            "laminar_dfly_slot_scale_residual_bf16",
            "s6_d131_conf",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &exp_conf,
            &out.run1[6],
            &out.run2[6],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 1e-4,
                max_rel_l2_err: 1e-4,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 12. laminar_mla_sparse_kv_share_attn_sink_bf16 (absorbed MLA 576/512, causal + non-causal + all -1)
    if cfg.matches_kernel("laminar_mla_sparse_kv_share_attn_sink_bf16") {
        for &(case_name, qk_dim, v_dim, q_pos0, causal, all_invalid, suite_tag) in &[
            (
                "mla_576_512_causal_sink",
                576usize,
                512usize,
                14usize,
                true,
                false,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "mla_576_512_noncausal_sink",
                576usize,
                512usize,
                0usize,
                false,
                false,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
            (
                "mla_576_512_zero_valid",
                576usize,
                512usize,
                10usize,
                true,
                true,
                VerifyInputSuite::PartialTileAndRingWrap,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let (n_tokens, n_heads, kv_len, topk) = (3usize, 4usize, 24usize, 10usize);
            let softmax_scale = 1.0_f32 / (qk_dim as f32).sqrt();
            let seed =
                8200 + (q_pos0 as u64) + u64::from(causal) * 17 + u64::from(all_invalid) * 31;
            let q = synth_bf16(
                n_tokens * n_heads * qk_dim,
                TestInputSuite::NormalRandom,
                seed + 1,
            );
            let kv_cache = synth_bf16(kv_len * qk_dim, TestInputSuite::NormalRandom, seed + 2);
            let topk_indices: Vec<i32> = if all_invalid {
                vec![-1i32; n_tokens * topk]
            } else {
                (0..n_tokens * topk)
                    .map(|i| {
                        if i % 7 == 1 {
                            -1
                        } else if i % 13 == 12 {
                            // Deliberately include future/OOB index to test causal + bounds mask.
                            i32::try_from(kv_len).unwrap_or(0)
                        } else {
                            i32::try_from((i * 5 + 2) % kv_len).unwrap_or(0)
                        }
                    })
                    .collect()
            };
            let topk_u32: Vec<u32> = topk_indices.iter().map(|&v| v.cast_unsigned()).collect();
            let attn_sink: Vec<f32> = (0..n_heads).map(|h| -0.8 + (h as f32) * 0.65).collect();
            let expected = ref_mla_sparse_kv_share_attn_sink_bf16(
                &q,
                &kv_cache,
                &topk_indices,
                &attn_sink,
                n_tokens,
                n_heads,
                qk_dim,
                v_dim,
                kv_len,
                topk,
                q_pos0,
                causal,
                f64::from(softmax_scale),
            );
            let bufs = vec![
                GuardedBufArg::input_bf16(&q),
                GuardedBufArg::input_bf16(&kv_cache),
                GuardedBufArg::input_u32(&topk_u32),
                GuardedBufArg::input_f32(&attn_sink),
                GuardedBufArg::output_bf16(n_tokens * n_heads * v_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_mla_sparse_kv_share_attn_sink_bf16",
                buf_indices: vec![0, 1, 2, 3, 4],
                scalars: vec![
                    ScalarArg::U32(n_tokens as u32),
                    ScalarArg::U32(n_heads as u32),
                    ScalarArg::U32(qk_dim as u32),
                    ScalarArg::U32(v_dim as u32),
                    ScalarArg::U32(kv_len as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(q_pos0 as u32),
                    ScalarArg::U32(u32::from(causal)),
                    ScalarArg::F32(softmax_scale),
                ],
                grid: [n_heads as u32, n_tokens as u32, 1],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_mla_sparse_kv_share_attn_sink_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[4],
                &out.run2[4],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.04,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 13. laminar_bmm_strided_bf16 (M=1 fast path + BM=8 strided MLA projection)
    if cfg.matches_kernel("laminar_bmm_strided_bf16") {
        for &(case_name, m, n_heads, n, k, x_hs, y_hs, suite_tag) in &[
            (
                "m1_h4_n32_k24_strided",
                1usize,
                4usize,
                32usize,
                24usize,
                32usize,
                40usize,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "m6_h4_n19_k33_strided",
                6usize,
                4usize,
                19usize,
                33usize,
                40usize,
                24usize,
                VerifyInputSuite::NormalRandom,
            ),
            (
                "m9_h4_n19_k33_strided",
                9usize,
                4usize,
                19usize,
                33usize,
                40usize,
                24usize,
                VerifyInputSuite::NormalRandom,
            ),
        ] {
            if !cfg.stress && suite_tag != VerifyInputSuite::NormalRandom {
                continue;
            }
            let seed = 8300 + (m as u64) * 31 + (k as u64);
            let x = synth_bf16(m * n_heads * x_hs, TestInputSuite::NormalRandom, seed + 1);
            let w = synth_bf16(n_heads * n * k, TestInputSuite::NormalRandom, seed + 2);
            let y_init = synth_bf16(m * n_heads * y_hs, TestInputSuite::NormalRandom, seed + 3);
            let mut expected: Vec<f64> = y_init.iter().map(|&u| bf16_to_f64(u)).collect();
            for row in 0..m {
                for h in 0..n_heads {
                    let x_base = (row * n_heads + h) * x_hs;
                    let y_base = (row * n_heads + h) * y_hs;
                    for col in 0..n {
                        let w_base = (h * n + col) * k;
                        let mut acc = 0.0_f64;
                        for c in 0..k {
                            acc += bf16_to_f64(x[x_base + c]) * bf16_to_f64(w[w_base + c]);
                        }
                        expected[y_base + col] = acc;
                    }
                }
            }
            let bufs = vec![
                GuardedBufArg::input_bf16(&x),
                GuardedBufArg::input_bf16(&w),
                GuardedBufArg::inout_bf16(&y_init),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_bmm_strided_bf16",
                buf_indices: vec![0, 1, 2],
                scalars: vec![
                    ScalarArg::U32(m as u32),
                    ScalarArg::U32(n_heads as u32),
                    ScalarArg::U32(n as u32),
                    ScalarArg::U32(k as u32),
                    ScalarArg::U32(x_hs as u32),
                    ScalarArg::U32(y_hs as u32),
                ],
                grid: [
                    (n as u32).div_ceil(4),
                    n_heads as u32,
                    (m as u32).div_ceil(8),
                ],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_bmm_strided_bf16",
                case_name,
                suite_tag,
                &backend,
                OutputElemFormat::Bf16,
                &expected,
                &out.run1[2],
                &out.run2[2],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.08,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 14. laminar_mla_kv_rope_prep_bf16
    if cfg.matches_kernel("laminar_mla_kv_rope_prep_bf16") {
        let (n_toks, n_q, kv_lora, nope_dim, rope_dim, pos0, kv_dst_base) =
            (3usize, 4usize, 32usize, 16usize, 16usize, 7usize, 2usize);
        let qk_dim = nope_dim + rope_dim;
        let latent_dim = kv_lora + rope_dim;
        let max_ctx = kv_dst_base + n_toks + 2;
        let rms_eps = 1e-6_f32;
        let rope_theta = 1_000_000.0_f32;
        let q_buf = synth_bf16(n_toks * n_q * qk_dim, TestInputSuite::NormalRandom, 8401);
        let kv_a = synth_bf16(n_toks * latent_dim, TestInputSuite::NormalRandom, 8402);
        let kv_norm_w = synth_bf16(kv_lora, TestInputSuite::NormalRandom, 8403);
        let kv_cache_init = synth_bf16(max_ctx * latent_dim, TestInputSuite::NormalRandom, 8404);
        let q_abs_init = synth_bf16(
            n_toks * n_q * latent_dim,
            TestInputSuite::NormalRandom,
            8405,
        );
        let mut exp_kv: Vec<f64> = kv_cache_init.iter().map(|&u| bf16_to_f64(u)).collect();
        let mut exp_q: Vec<f64> = q_abs_init.iter().map(|&u| bf16_to_f64(u)).collect();
        for t in 0..n_toks {
            let pos = (pos0 + t) as f64;
            let sbase = t * latent_dim;
            let dbase = (kv_dst_base + t) * latent_dim;
            let mut ss = 0.0_f64;
            for d in 0..kv_lora {
                let v = bf16_to_f64(kv_a[sbase + d]);
                ss += v * v;
            }
            let inv_rms = 1.0 / (ss / (kv_lora as f64) + f64::from(rms_eps)).sqrt();
            for d in 0..kv_lora {
                exp_kv[dbase + d] =
                    bf16_to_f64(kv_a[sbase + d]) * inv_rms * bf16_to_f64(kv_norm_w[d]);
            }
            for i in 0..(rope_dim / 2) {
                let ang = pos * f64::from(rope_theta).powf(-((2 * i) as f64) / (rope_dim as f64));
                let (cs, sn) = (ang.cos(), ang.sin());
                let x0 = bf16_to_f64(kv_a[sbase + kv_lora + 2 * i]);
                let x1 = bf16_to_f64(kv_a[sbase + kv_lora + 2 * i + 1]);
                exp_kv[dbase + kv_lora + 2 * i] = x0 * cs - x1 * sn;
                exp_kv[dbase + kv_lora + 2 * i + 1] = x0 * sn + x1 * cs;
                for h in 0..n_q {
                    let qs = (t * n_q + h) * qk_dim + nope_dim + 2 * i;
                    let qd = (t * n_q + h) * latent_dim + kv_lora + 2 * i;
                    let q0 = bf16_to_f64(q_buf[qs]);
                    let q1 = bf16_to_f64(q_buf[qs + 1]);
                    exp_q[qd] = q0 * cs - q1 * sn;
                    exp_q[qd + 1] = q0 * sn + q1 * cs;
                }
            }
        }
        let bufs = vec![
            GuardedBufArg::input_bf16(&q_buf),
            GuardedBufArg::input_bf16(&kv_a),
            GuardedBufArg::input_bf16(&kv_norm_w),
            GuardedBufArg::inout_bf16(&kv_cache_init),
            GuardedBufArg::inout_bf16(&q_abs_init),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_mla_kv_rope_prep_bf16",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(n_toks as u32),
                ScalarArg::U32(n_q as u32),
                ScalarArg::U32(kv_lora as u32),
                ScalarArg::U32(nope_dim as u32),
                ScalarArg::U32(rope_dim as u32),
                ScalarArg::U32(pos0 as u32),
                ScalarArg::U32(kv_dst_base as u32),
                ScalarArg::F32(rms_eps),
                ScalarArg::F32(rope_theta),
            ],
            grid: [(n_q + 1) as u32, n_toks as u32, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_mla_kv_rope_prep_bf16",
            "kv_cache_norm_rope",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &exp_kv,
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.04,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
        results.push(evaluate_output_contract(
            "laminar_mla_kv_rope_prep_bf16",
            "q_abs_rope",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &exp_q,
            &out.run1[4],
            &out.run2[4],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.04,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 15. laminar_mla_swa_topk_i32
    if cfg.matches_kernel("laminar_mla_swa_topk_i32") {
        let (n_toks, topk_w, pos0, window) = (4usize, 6usize, 3usize, 5usize);
        let mut expected = vec![0.0_f64; n_toks * topk_w];
        for t in 0..n_toks {
            let pos = pos0 + t;
            let start = (pos + 1).saturating_sub(window);
            for j in 0..topk_w {
                let cand = start + j;
                let v_u32: u32 = if cand <= pos {
                    cand as u32
                } else {
                    (-1i32).cast_unsigned()
                };
                expected[t * topk_w + j] = f64::from(v_u32);
            }
        }
        let bufs = vec![GuardedBufArg::output_u32(n_toks * topk_w)];
        let steps = vec![DispatchStep {
            symbol: "laminar_mla_swa_topk_i32",
            buf_indices: vec![0],
            scalars: vec![
                ScalarArg::U32(n_toks as u32),
                ScalarArg::U32(topk_w as u32),
                ScalarArg::U32(pos0 as u32),
                ScalarArg::U32(window as u32),
            ],
            grid: [(topk_w as u32).div_ceil(128), n_toks as u32, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_mla_swa_topk_i32",
            "swa_window_wrap",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::U32,
            &expected,
            &out.run1[0],
            &out.run2[0],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.0,
                max_rel_l2_err: 0.0,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 16. laminar_indexer_tok_k_append_f32
    if cfg.matches_kernel("laminar_indexer_tok_k_append_f32") {
        let (n_toks, dim, dst_row_base) = (3usize, 128usize, 5usize);
        let src = synth_bf16(n_toks * dim, TestInputSuite::NormalRandom, 8501);
        let dst_init = synth_f32_det((dst_row_base + n_toks + 2) * dim, 8502, 1.0);
        let mut expected: Vec<f64> = dst_init.iter().map(|&v| f64::from(v)).collect();
        for t in 0..n_toks {
            for d in 0..dim {
                expected[(dst_row_base + t) * dim + d] = bf16_to_f64(src[t * dim + d]);
            }
        }
        let bufs = vec![
            GuardedBufArg::input_bf16(&src),
            GuardedBufArg::inout_f32(&dst_init),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_indexer_tok_k_append_f32",
            buf_indices: vec![0, 1],
            scalars: vec![
                ScalarArg::U32(n_toks as u32),
                ScalarArg::U32(dim as u32),
                ScalarArg::U32(dst_row_base as u32),
            ],
            grid: [n_toks as u32, 1, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_indexer_tok_k_append_f32",
            "t3_d128_off5",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &expected,
            &out.run1[1],
            &out.run2[1],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 1e-6,
                max_rel_l2_err: 1e-6,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 17. laminar_compressed_indexer_key_pool_rope_f32
    if cfg.matches_kernel("laminar_compressed_indexer_key_pool_rope_f32") {
        let (n_groups, group_size, head_dim, rope_offset, rope_dim) =
            (2usize, 4usize, 64usize, 32usize, 32usize);
        let (tok_row_base, grp_row_base, first_group_pos) = (4usize, 1usize, 3usize);
        let eps = 1e-6_f32;
        let rope_theta = 1_000_000.0_f32;
        let tok_keys = synth_f32_det((tok_row_base + n_groups * group_size) * head_dim, 8601, 1.0);
        let w_v = synth_f32_det(head_dim * head_dim, 8602, 0.2);
        let w_g = synth_f32_det(head_dim * head_dim, 8603, 0.2);
        let pos_bias = synth_f32_det(group_size * head_dim, 8604, 0.3);
        let norm_w = synth_f32_det(head_dim, 8605, 1.0);
        let grp_init = synth_f32_det((grp_row_base + n_groups + 1) * head_dim, 8606, 1.0);
        let mut expected: Vec<f64> = grp_init.iter().map(|&v| f64::from(v)).collect();
        for gi in 0..n_groups {
            let mut pooled = vec![0.0_f64; head_dim];
            let mut ss = 0.0_f64;
            for d in 0..head_dim {
                let mut g_dots = vec![0.0_f64; group_size];
                let mut v_dots = vec![0.0_f64; group_size];
                for r in 0..group_size {
                    let kb = (tok_row_base + gi * group_size + r) * head_dim;
                    let mut vd = 0.0_f64;
                    let mut gd = f64::from(pos_bias[r * head_dim + d]);
                    for k in 0..head_dim {
                        let kv = f64::from(tok_keys[kb + k]);
                        vd += f64::from(w_v[d * head_dim + k]) * kv;
                        gd += f64::from(w_g[d * head_dim + k]) * kv;
                    }
                    v_dots[r] = vd;
                    g_dots[r] = gd;
                }
                let mg = g_dots.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut se = 0.0_f64;
                let mut av = 0.0_f64;
                for r in 0..group_size {
                    let e = (g_dots[r] - mg).exp();
                    se += e;
                    av += e * v_dots[r];
                }
                pooled[d] = av / se;
                ss += pooled[d] * pooled[d];
            }
            let inv_rms = 1.0 / (ss / (head_dim as f64) + f64::from(eps)).sqrt();
            let mut rounded = vec![0.0_f64; head_dim];
            for d in 0..head_dim {
                rounded[d] = bf16_to_f64(f64_to_bf16(pooled[d] * inv_rms * f64::from(norm_w[d])));
            }
            let ob = (grp_row_base + gi) * head_dim;
            expected[ob..ob + rope_offset].copy_from_slice(&rounded[..rope_offset]);
            let pos = ((first_group_pos + gi) * group_size) as f64;
            for i in 0..(rope_dim / 2) {
                let ang = pos * f64::from(rope_theta).powf(-((2 * i) as f64) / (rope_dim as f64));
                let (cs, sn) = (ang.cos(), ang.sin());
                let x0 = rounded[rope_offset + 2 * i];
                let x1 = rounded[rope_offset + 2 * i + 1];
                expected[ob + rope_offset + 2 * i] = x0 * cs - x1 * sn;
                expected[ob + rope_offset + 2 * i + 1] = x0 * sn + x1 * cs;
            }
        }
        let bufs = vec![
            GuardedBufArg::input_f32(&tok_keys),
            GuardedBufArg::input_f32(&w_v),
            GuardedBufArg::input_f32(&w_g),
            GuardedBufArg::input_f32(&pos_bias),
            GuardedBufArg::input_f32(&norm_w),
            GuardedBufArg::inout_f32(&grp_init),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_compressed_indexer_key_pool_rope_f32",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(n_groups as u32),
                ScalarArg::U32(group_size as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::U32(rope_offset as u32),
                ScalarArg::U32(rope_dim as u32),
                ScalarArg::U32(tok_row_base as u32),
                ScalarArg::U32(grp_row_base as u32),
                ScalarArg::U32(first_group_pos as u32),
                ScalarArg::F32(eps),
                ScalarArg::F32(rope_theta),
            ],
            grid: [n_groups as u32, 1, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_compressed_indexer_key_pool_rope_f32",
            "g2_k4_d64_rope",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &expected,
            &out.run1[5],
            &out.run2[5],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 2e-2,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 18. laminar_engram_gated_residual_bf16
    if cfg.matches_kernel("laminar_engram_gated_residual_bf16") {
        let (n_toks, hc_mult, hidden) = (3usize, 4usize, 128usize);
        let eps = 1e-6_f32;
        let val_proj = synth_bf16(n_toks * hidden, TestInputSuite::NormalRandom, 8701);
        let key_projs = synth_bf16(
            hc_mult * n_toks * hidden,
            TestInputSuite::NormalRandom,
            8702,
        );
        let val_bias = synth_f32_det(hidden, 8703, 0.2);
        let key_biases = synth_f32_det(hc_mult * hidden, 8704, 0.2);
        let norm_key = synth_f32_det(hc_mult * hidden, 8705, 1.0);
        let norm_query = synth_f32_det(hc_mult * hidden, 8706, 1.0);
        let pre_gamma = synth_f32_det(hidden, 8707, 1.0);
        let hc_scales = synth_f32_det(hc_mult * hidden, 8708, 0.25);
        let active_mask = vec![1u32, 0u32, 1u32];
        let streams_init = synth_bf16(
            n_toks * hc_mult * hidden,
            TestInputSuite::NormalRandom,
            8709,
        );
        let mut expected: Vec<f64> = streams_init.iter().map(|&u| bf16_to_f64(u)).collect();
        for t in 0..n_toks {
            if active_mask[t] == 0 {
                continue;
            }
            let mut v_sq = 0.0_f64;
            let mut main_sig = vec![0.0_f64; hidden];
            for d in 0..hidden {
                let vv = bf16_to_f64(val_proj[t * hidden + d]) + f64::from(val_bias[d]);
                main_sig[d] = vv;
                v_sq += vv * vv;
            }
            let v_inv = 1.0 / (v_sq / (hidden as f64) + f64::from(eps)).sqrt();
            for d in 0..hidden {
                main_sig[d] *= v_inv * f64::from(pre_gamma[d]);
            }
            for s in 0..hc_mult {
                let kb = (s * n_toks + t) * hidden;
                let sb = (t * hc_mult + s) * hidden;
                let pb = s * hidden;
                let mut k_sq = 0.0_f64;
                let mut q_sq = 0.0_f64;
                for d in 0..hidden {
                    let kv = bf16_to_f64(key_projs[kb + d]) + f64::from(key_biases[pb + d]);
                    let qv = bf16_to_f64(streams_init[sb + d]);
                    k_sq += kv * kv;
                    q_sq += qv * qv;
                }
                let k_inv = 1.0 / (k_sq / (hidden as f64) + f64::from(eps)).sqrt();
                let q_inv = 1.0 / (q_sq / (hidden as f64) + f64::from(eps)).sqrt();
                let mut dot = 0.0_f64;
                for d in 0..hidden {
                    let kn = (bf16_to_f64(key_projs[kb + d]) + f64::from(key_biases[pb + d]))
                        * k_inv
                        * f64::from(norm_key[pb + d]);
                    let qn =
                        bf16_to_f64(streams_init[sb + d]) * q_inv * f64::from(norm_query[pb + d]);
                    dot += kn * qn;
                }
                let g_raw = dot / (hidden as f64).sqrt();
                let g_signed = g_raw.abs().max(1e-6).sqrt() * if g_raw < 0.0 { -1.0 } else { 1.0 };
                let gate = 1.0 / (1.0 + (-g_signed).exp());
                for d in 0..hidden {
                    expected[sb + d] = bf16_to_f64(streams_init[sb + d])
                        + (gate + f64::from(hc_scales[pb + d])) * main_sig[d];
                }
            }
        }
        let bufs = vec![
            GuardedBufArg::input_bf16(&val_proj),
            GuardedBufArg::input_bf16(&key_projs),
            GuardedBufArg::input_f32(&val_bias),
            GuardedBufArg::input_f32(&key_biases),
            GuardedBufArg::input_f32(&norm_key),
            GuardedBufArg::input_f32(&norm_query),
            GuardedBufArg::input_f32(&pre_gamma),
            GuardedBufArg::input_f32(&hc_scales),
            GuardedBufArg::input_u32(&active_mask),
            GuardedBufArg::inout_bf16(&streams_init),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_engram_gated_residual_bf16",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            scalars: vec![
                ScalarArg::U32(n_toks as u32),
                ScalarArg::U32(hc_mult as u32),
                ScalarArg::U32(hidden as u32),
                ScalarArg::F32(eps),
            ],
            grid: [n_toks as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_engram_gated_residual_bf16",
            "t3_s4_h128_masked",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[9],
            &out.run2[9],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.05,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 18. laminar_ihc_post_inject_pre_mix_bf16 (verifies streams + out_hidden + out_post)
    if cfg.matches_kernel("laminar_ihc_post_inject_pre_mix_bf16") {
        let (n_toks, num_streams, dim) = (3usize, 4usize, 64usize);
        let flat_dim = num_streams * dim;
        let streams_init = synth_bf16(n_toks * flat_dim, TestInputSuite::NormalRandom, 8801);
        let block_out = synth_bf16(n_toks * dim, TestInputSuite::NormalRandom, 8802);
        let prev_post = synth_f32_det(n_toks * num_streams, 8803, 1.5);
        let fn_w = synth_f32_det(2 * num_streams * flat_dim, 8804, 0.2);
        let base = synth_f32_det(2 * num_streams, 8805, 0.5);
        let scale = vec![0.35_f32, 0.45_f32];
        let (rms_eps, hc_eps, hc_mag) = (1e-6_f32, 1e-4_f32, 2.0_f32);

        let mut updated_streams = vec![0u16; n_toks * flat_dim];
        for t in 0..n_toks {
            for s in 0..num_streams {
                let pp = f64::from(prev_post[t * num_streams + s]);
                for d in 0..dim {
                    let idx = (t * num_streams + s) * dim + d;
                    let v =
                        pp * bf16_to_f64(block_out[t * dim + d]) + bf16_to_f64(streams_init[idx]);
                    updated_streams[idx] = f64_to_bf16(v);
                }
            }
        }
        let expected_streams: Vec<f64> = updated_streams.iter().map(|&u| bf16_to_f64(u)).collect();
        let (expected_hidden, expected_post) = ref_ihc_pre_mix_bf16(
            &updated_streams,
            &fn_w,
            &base,
            &scale,
            n_toks,
            num_streams,
            dim,
            f64::from(rms_eps),
            f64::from(hc_eps),
            f64::from(hc_mag),
        );
        let bufs = vec![
            GuardedBufArg::inout_bf16(&streams_init),
            GuardedBufArg::input_bf16(&block_out),
            GuardedBufArg::input_f32(&prev_post),
            GuardedBufArg::input_f32(&fn_w),
            GuardedBufArg::input_f32(&base),
            GuardedBufArg::input_f32(&scale),
            GuardedBufArg::output_bf16(n_toks * dim),
            GuardedBufArg::output_f32(n_toks * num_streams),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_ihc_post_inject_pre_mix_bf16",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7],
            scalars: vec![
                ScalarArg::U32(n_toks as u32),
                ScalarArg::U32(num_streams as u32),
                ScalarArg::U32(dim as u32),
                ScalarArg::F32(rms_eps),
                ScalarArg::F32(hc_eps),
                ScalarArg::F32(hc_mag),
            ],
            grid: [n_toks as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_ihc_post_inject_pre_mix_bf16",
            "t3_s4_d64_streams",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected_streams,
            &out.run1[0],
            &out.run2[0],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.03,
                max_rel_l2_err: 1e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
        results.push(evaluate_output_contract(
            "laminar_ihc_post_inject_pre_mix_bf16",
            "t3_s4_d64_hidden",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected_hidden,
            &out.run1[6],
            &out.run2[6],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.05,
                max_rel_l2_err: 1.5e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
        results.push(evaluate_output_contract(
            "laminar_ihc_post_inject_pre_mix_bf16",
            "t3_s4_d64_post",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &expected_post,
            &out.run1[7],
            &out.run2[7],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 2e-4,
                max_rel_l2_err: 2e-4,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 19. laminar_moe_int4_g128_gate_up_swiglu_csr_bf16 (1-token + 5-token shared expert + masked slot)
    if cfg.matches_kernel("laminar_moe_int4_g128_gate_up_swiglu_csr_bf16") {
        let (n_toks, topk, hidden_dim, inter_dim, num_experts) =
            (6usize, 2usize, 128usize, 16usize, 4usize);
        let swiglu_limit = 7.0_f32;
        let x = synth_bf16(n_toks * hidden_dim, TestInputSuite::NormalRandom, 8901);
        let k_words = hidden_dim.div_ceil(8);
        let k_groups = hidden_dim.div_ceil(128);
        let gu_packed: Vec<u32> = (0..num_experts * 2 * inter_dim * k_words)
            .map(|i| ((i as u32).wrapping_mul(0x9E37_79B9)) ^ 0x5A3C_91E7)
            .collect();
        let gu_scales = synth_bf16(
            num_experts * 2 * inter_dim * k_groups,
            TestInputSuite::NormalRandom,
            8902,
        );
        // Expert 0 hit by 5 tokens (>4 tests multi-chunk loop!), expert 1 hit by 1 token,
        // expert 2 hit by 3 tokens, plus masked u32::MAX slots.
        let topk_ids: Vec<u32> = vec![0, 2, 0, 1, 0, u32::MAX, 0, 2, 0, u32::MAX, 2, 3];
        // Build deterministic CSR matching `laminar_moe_csr_group_u32`.
        let mut unique_expert_ids = Vec::new();
        let mut csr_offsets = Vec::new();
        let mut sorted_tok_slot = Vec::new();
        for e in 0..num_experts as u32 {
            let mut slots = Vec::new();
            for (s, &id) in topk_ids.iter().enumerate() {
                if id == e {
                    slots.push(s as u32);
                }
            }
            if !slots.is_empty() {
                unique_expert_ids.push(e);
                csr_offsets.push(sorted_tok_slot.len() as u32);
                sorted_tok_slot.extend(slots);
            }
        }
        csr_offsets.push(sorted_tok_slot.len() as u32);
        let num_unique = unique_expert_ids.len() as u32;
        let max_u = (n_toks * topk).min(num_experts);
        unique_expert_ids.resize(max_u, 0);
        csr_offsets.resize(max_u + 1, sorted_tok_slot.len() as u32);
        sorted_tok_slot.resize(n_toks * topk, 0);
        let num_unique_buf = vec![num_unique];

        let mut expected = ref_moe_int4_g128_gate_up_swiglu_bf16(
            &x,
            &gu_packed,
            &gu_scales,
            &topk_ids,
            n_toks,
            topk,
            hidden_dim,
            inter_dim,
            num_experts,
            f64::from(swiglu_limit),
        );
        // Pre-zero output buffer so skipped masked slots match `expected` (0.0).
        let y_init = vec![0u16; n_toks * topk * inter_dim];
        for s in 0..n_toks * topk {
            if topk_ids[s] >= num_experts as u32 {
                for c in 0..inter_dim {
                    expected[s * inter_dim + c] = 0.0;
                }
            }
        }
        let bufs = vec![
            GuardedBufArg::input_bf16(&x),
            GuardedBufArg::input_u32(&gu_packed),
            GuardedBufArg::input_bf16(&gu_scales),
            GuardedBufArg::input_u32(&unique_expert_ids),
            GuardedBufArg::input_u32(&csr_offsets),
            GuardedBufArg::input_u32(&sorted_tok_slot),
            GuardedBufArg::input_u32(&num_unique_buf),
            GuardedBufArg::inout_bf16(&y_init),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_moe_int4_g128_gate_up_swiglu_csr_bf16",
            buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7],
            scalars: vec![
                ScalarArg::U32(n_toks as u32),
                ScalarArg::U32(topk as u32),
                ScalarArg::U32(hidden_dim as u32),
                ScalarArg::U32(inter_dim as u32),
                ScalarArg::U32(num_experts as u32),
                ScalarArg::F32(swiglu_limit),
            ],
            grid: [(inter_dim as u32).div_ceil(4), max_u as u32, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_moe_int4_g128_gate_up_swiglu_csr_bf16",
            "t6_k2_e4_multi_chunk_csr",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[7],
            &out.run2[7],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.15,
                max_rel_l2_err: 2.0e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 20. laminar_moe_int4_g128_down_csr_bf16 + 21. laminar_moe_weighted_combine_bf16
    if cfg.matches_kernel("laminar_moe_int4_g128_down_csr_bf16")
        || cfg.matches_kernel("laminar_moe_weighted_combine_bf16")
    {
        let (n_toks, topk, hidden_dim, inter_dim, num_experts) =
            (6usize, 2usize, 32usize, 128usize, 4usize);
        let h = synth_bf16(
            n_toks * topk * inter_dim,
            TestInputSuite::NormalRandom,
            9001,
        );
        let i_words = inter_dim.div_ceil(8);
        let i_groups = inter_dim.div_ceil(128);
        let dn_packed: Vec<u32> = (0..num_experts * hidden_dim * i_words)
            .map(|i| ((i as u32).wrapping_mul(0x85EB_CA6B)) ^ 0xA5A5_1357)
            .collect();
        let dn_scales = synth_bf16(
            num_experts * hidden_dim * i_groups,
            TestInputSuite::NormalRandom,
            9002,
        );
        let topk_ids: Vec<u32> = vec![0, 2, 0, 1, 0, u32::MAX, 0, 2, 0, u32::MAX, 2, 3];
        let topk_weights = synth_f32_det(n_toks * topk, 9003, 0.8);
        let mut unique_expert_ids = Vec::new();
        let mut csr_offsets = Vec::new();
        let mut sorted_tok_slot = Vec::new();
        for e in 0..num_experts as u32 {
            let mut slots = Vec::new();
            for (s, &id) in topk_ids.iter().enumerate() {
                if id == e {
                    slots.push(s as u32);
                }
            }
            if !slots.is_empty() {
                unique_expert_ids.push(e);
                csr_offsets.push(sorted_tok_slot.len() as u32);
                sorted_tok_slot.extend(slots);
            }
        }
        csr_offsets.push(sorted_tok_slot.len() as u32);
        let num_unique = unique_expert_ids.len() as u32;
        let max_u = (n_toks * topk).min(num_experts);
        unique_expert_ids.resize(max_u, 0);
        csr_offsets.resize(max_u + 1, sorted_tok_slot.len() as u32);
        sorted_tok_slot.resize(n_toks * topk, 0);
        let num_unique_buf = vec![num_unique];

        let mut expected_down = vec![0.0_f64; n_toks * topk * hidden_dim];
        let mut down_bf16 = vec![0u16; n_toks * topk * hidden_dim];
        for s in 0..n_toks * topk {
            let eid = topk_ids[s] as usize;
            if eid >= num_experts {
                continue;
            }
            for col in 0..hidden_dim {
                let row_id = eid * hidden_dim + col;
                let mut acc = 0.0_f64;
                for w_idx in 0..i_words {
                    let word = dn_packed[row_id * i_words + w_idx];
                    let sc = bf16_to_f64(dn_scales[row_id * i_groups + (w_idx >> 4)]);
                    let mut sub = 0.0_f64;
                    for nib in 0..8 {
                        let kk = w_idx * 8 + nib;
                        if kk < inter_dim {
                            let qv = f64::from(((word >> (nib * 4)) & 15).cast_signed() - 8);
                            sub += bf16_to_f64(h[s * inter_dim + kk]) * qv;
                        }
                    }
                    acc += sub * sc;
                }
                expected_down[s * hidden_dim + col] = acc;
                down_bf16[s * hidden_dim + col] = f64_to_bf16(acc);
            }
        }
        if cfg.matches_kernel("laminar_moe_int4_g128_down_csr_bf16") {
            let down_init = vec![0u16; n_toks * topk * hidden_dim];
            let bufs = vec![
                GuardedBufArg::input_bf16(&h),
                GuardedBufArg::input_u32(&dn_packed),
                GuardedBufArg::input_bf16(&dn_scales),
                GuardedBufArg::input_u32(&unique_expert_ids),
                GuardedBufArg::input_u32(&csr_offsets),
                GuardedBufArg::input_u32(&sorted_tok_slot),
                GuardedBufArg::input_u32(&num_unique_buf),
                GuardedBufArg::inout_bf16(&down_init),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_moe_int4_g128_down_csr_bf16",
                buf_indices: vec![0, 1, 2, 3, 4, 5, 6, 7],
                scalars: vec![
                    ScalarArg::U32(n_toks as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(hidden_dim as u32),
                    ScalarArg::U32(inter_dim as u32),
                    ScalarArg::U32(num_experts as u32),
                ],
                grid: [(hidden_dim as u32).div_ceil(4), max_u as u32, 1],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_moe_int4_g128_down_csr_bf16",
                "t6_k2_e4_multi_chunk_csr",
                VerifyInputSuite::NormalRandom,
                &backend,
                OutputElemFormat::Bf16,
                &expected_down,
                &out.run1[7],
                &out.run2[7],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.15,
                    max_rel_l2_err: 2.0e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
        if cfg.matches_kernel("laminar_moe_weighted_combine_bf16") {
            let mut expected_y = vec![0.0_f64; n_toks * hidden_dim];
            for t in 0..n_toks {
                for col in 0..hidden_dim {
                    let mut acc = 0.0_f64;
                    for s in 0..topk {
                        let sidx = t * topk + s;
                        if (topk_ids[sidx] as usize) < num_experts {
                            acc += f64::from(topk_weights[sidx])
                                * bf16_to_f64(down_bf16[sidx * hidden_dim + col]);
                        }
                    }
                    expected_y[t * hidden_dim + col] = acc;
                }
            }
            let bufs = vec![
                GuardedBufArg::input_bf16(&down_bf16),
                GuardedBufArg::input_u32(&topk_ids),
                GuardedBufArg::input_f32(&topk_weights),
                GuardedBufArg::output_bf16(n_toks * hidden_dim),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_moe_weighted_combine_bf16",
                buf_indices: vec![0, 1, 2, 3],
                scalars: vec![
                    ScalarArg::U32(n_toks as u32),
                    ScalarArg::U32(topk as u32),
                    ScalarArg::U32(hidden_dim as u32),
                    ScalarArg::U32(num_experts as u32),
                ],
                grid: [(hidden_dim as u32).div_ceil(256), n_toks as u32, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_moe_weighted_combine_bf16",
                "t6_k2_h32_masked",
                VerifyInputSuite::NormalRandom,
                &backend,
                OutputElemFormat::Bf16,
                &expected_y,
                &out.run1[3],
                &out.run2[3],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.05,
                    max_rel_l2_err: 1.5e-2,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 22. laminar_compressed_indexer_q_rope_f32
    if cfg.matches_kernel("laminar_compressed_indexer_q_rope_f32") {
        let (n_queries, n_heads, head_dim, rope_offset, rope_dim, pos0) =
            (3usize, 4usize, 128usize, 64usize, 64usize, 2051usize);
        let rope_theta = 1_000_000.0_f32;
        let q_in = synth_bf16(
            n_queries * n_heads * head_dim,
            TestInputSuite::NormalRandom,
            9101,
        );
        let w_in = synth_bf16(n_queries * n_heads, TestInputSuite::NormalRandom, 9102);
        let mut expected_q = vec![0.0_f64; n_queries * n_heads * head_dim];
        let mut expected_w = vec![0.0_f64; n_queries * n_heads];
        for q_idx in 0..n_queries {
            let pos = (pos0 + q_idx) as f64;
            for h in 0..n_heads {
                expected_w[q_idx * n_heads + h] = bf16_to_f64(w_in[q_idx * n_heads + h]);
                let base = (q_idx * n_heads + h) * head_dim;
                for d in 0..rope_offset {
                    expected_q[base + d] = bf16_to_f64(q_in[base + d]);
                }
                for i in 0..(rope_dim / 2) {
                    let ang =
                        pos * f64::from(rope_theta).powf(-((2 * i) as f64) / (rope_dim as f64));
                    let (cs, sn) = (ang.cos(), ang.sin());
                    let x0 = bf16_to_f64(q_in[base + rope_offset + 2 * i]);
                    let x1 = bf16_to_f64(q_in[base + rope_offset + 2 * i + 1]);
                    expected_q[base + rope_offset + 2 * i] = x0 * cs - x1 * sn;
                    expected_q[base + rope_offset + 2 * i + 1] = x0 * sn + x1 * cs;
                }
                for d in (rope_offset + rope_dim)..head_dim {
                    expected_q[base + d] = bf16_to_f64(q_in[base + d]);
                }
            }
        }
        let bufs = vec![
            GuardedBufArg::input_bf16(&q_in),
            GuardedBufArg::input_bf16(&w_in),
            GuardedBufArg::output_f32(n_queries * n_heads * head_dim),
            GuardedBufArg::output_f32(n_queries * n_heads),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_compressed_indexer_q_rope_f32",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::U32(n_queries as u32),
                ScalarArg::U32(n_heads as u32),
                ScalarArg::U32(head_dim as u32),
                ScalarArg::U32(rope_offset as u32),
                ScalarArg::U32(rope_dim as u32),
                ScalarArg::U32(pos0 as u32),
                ScalarArg::F32(rope_theta),
            ],
            grid: [n_heads as u32, n_queries as u32, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_compressed_indexer_q_rope_f32",
            "q3_h4_d128_pos2051_q",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &expected_q,
            &out.run1[2],
            &out.run2[2],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 2e-3,
                max_rel_l2_err: 2e-3,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
        results.push(evaluate_output_contract(
            "laminar_compressed_indexer_q_rope_f32",
            "q3_h4_d128_pos2051_w",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::F32,
            &expected_w,
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 1e-6,
                max_rel_l2_err: 1e-6,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 23. laminar_compressed_indexer_select_topk_i32 (avail <= budget, avail > budget, exact ties)
    if cfg.matches_kernel("laminar_compressed_indexer_select_topk_i32") {
        let (n_queries, n_groups, pos0, kpool, index_topk) =
            (4usize, 64usize, 18usize, 4usize, 24usize);
        let mut scores = synth_f32_det(n_queries * n_groups, 9201, 5.0);
        // Inject explicit tie cluster at the boundary in row 3 (avail = (18+3)/4 = 5, budget = 5)
        // and row 2 (with larger pos0 below). Also test avail > budget + exact ties!
        let (queries_tie, groups_tie, pos0_tie, kpool_tie, topk_tie) =
            (3usize, 80usize, 121usize, 4usize, 24usize);
        let mut scores_tie = synth_f32_det(queries_tie * groups_tie, 9202, 5.0);
        // Inject ties across multiple groups in row 1
        for g in [3usize, 7, 11, 15, 19, 23, 27] {
            scores_tie[groups_tie + g] = 4.25_f32;
        }
        // Inject negative zeros & identical zeros in row 2
        for g in 0..groups_tie {
            scores_tie[2 * groups_tie + g] = if g % 3 == 0 { 0.0_f32 } else { -0.0_f32 };
        }
        // Keep scores used for case 1 (avail <= budget: own_group = 4..5, prior_group_budget = 5)
        scores[0] = 3.5;
        scores[1] = 3.5;

        for (case_name, nq, ng, p0, kp, tk, sc) in [
            (
                "avail_le_budget_k4",
                n_queries,
                n_groups,
                pos0,
                kpool,
                index_topk,
                &scores,
            ),
            (
                "avail_gt_budget_ties_k4",
                queries_tie,
                groups_tie,
                pos0_tie,
                kpool_tie,
                topk_tie,
                &scores_tie,
            ),
        ] {
            let mut expected = vec![0.0_f64; nq * tk];
            for q_idx in 0..nq {
                let mut row_out = vec![-1i32; tk];
                let pos = p0 + q_idx;
                let own_group = pos / kp;
                let prior_budget = tk.saturating_sub(kp);
                let prior_group_budget = prior_budget / kp;
                let row_sc = &sc[q_idx * ng..(q_idx + 1) * ng];
                let mut cursor = 0usize;
                if own_group > 0 && prior_group_budget > 0 {
                    let avail = own_group.min(ng);
                    let take = prior_group_budget.min(avail);
                    let mut order: Vec<usize> = (0..avail).collect();
                    order.sort_by(|&a, &b| row_sc[b].total_cmp(&row_sc[a]).then_with(|| a.cmp(&b)));
                    for &g in order.iter().take(take) {
                        for r in 0..kp {
                            if cursor < prior_budget && cursor < tk {
                                row_out[cursor] = i32::try_from(g * kp + r).unwrap_or(i32::MAX);
                                cursor += 1;
                            }
                        }
                    }
                }
                let own_start = own_group * kp;
                for r in 0..kp {
                    let tok_pos = own_start + r;
                    let slot = prior_budget + r;
                    if tok_pos <= pos && slot < tk {
                        row_out[slot] = i32::try_from(tok_pos).unwrap_or(i32::MAX);
                    }
                }
                for (j, &v) in row_out.iter().enumerate() {
                    expected[q_idx * tk + j] = f64::from(v.cast_unsigned());
                }
            }
            let bufs = vec![
                GuardedBufArg::input_f32(sc),
                GuardedBufArg::output_u32(nq * tk),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_compressed_indexer_select_topk_i32",
                buf_indices: vec![0, 1],
                scalars: vec![
                    ScalarArg::U32(nq as u32),
                    ScalarArg::U32(ng as u32),
                    ScalarArg::U32(p0 as u32),
                    ScalarArg::U32(kp as u32),
                    ScalarArg::U32(tk as u32),
                ],
                grid: [nq as u32, 1, 1],
                block: [256, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_compressed_indexer_select_topk_i32",
                case_name,
                VerifyInputSuite::NormalRandom,
                &backend,
                OutputElemFormat::U32,
                &expected,
                &out.run1[1],
                &out.run2[1],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.0,
                    max_rel_l2_err: 0.0,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 24. laminar_compressed_indexer_expand_groups_i32
    if cfg.matches_kernel("laminar_compressed_indexer_expand_groups_i32") {
        let (n_queries, n_sel_groups, pos0, kpool, index_topk) =
            (3usize, 5usize, 41usize, 4usize, 24usize);
        let signed_group_ids: Vec<i32> = vec![
            0, 2, 5, 9, -1, // pos=41 -> own_group=10, all < 10 except -1
            1, 4, 10, 8, 3, // pos=42 -> own_group=10, 10 is filtered out!
            2, 6, 7, 9, 10, // pos=43 -> own_group=10, 10 is filtered out!
        ];
        let raw_bits_group_ids: Vec<u32> = signed_group_ids
            .iter()
            .map(|&v| v.cast_unsigned())
            .collect();
        let prior_budget = index_topk - kpool;
        let mut expected = vec![0.0_f64; n_queries * index_topk];
        for q_idx in 0..n_queries {
            let pos = pos0 + q_idx;
            let own_group = pos / kpool;
            for j in 0..index_topk {
                let val: i32 = if j < prior_budget {
                    let gi = j / kpool;
                    let r = j % kpool;
                    if gi < n_sel_groups {
                        let g_raw = signed_group_ids[q_idx * n_sel_groups + gi];
                        if let Ok(g_u) = usize::try_from(g_raw)
                            && g_u < own_group
                        {
                            i32::try_from(g_u * kpool + r).unwrap_or(i32::MAX)
                        } else {
                            -1
                        }
                    } else {
                        -1
                    }
                } else {
                    let r = j - prior_budget;
                    let tok_pos = own_group * kpool + r;
                    if r < kpool && tok_pos <= pos {
                        i32::try_from(tok_pos).unwrap_or(i32::MAX)
                    } else {
                        -1
                    }
                };
                expected[q_idx * index_topk + j] = f64::from(val.cast_unsigned());
            }
        }
        let bufs = vec![
            GuardedBufArg::input_u32(&raw_bits_group_ids),
            GuardedBufArg::output_u32(n_queries * index_topk),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_compressed_indexer_expand_groups_i32",
            buf_indices: vec![0, 1],
            scalars: vec![
                ScalarArg::U32(n_queries as u32),
                ScalarArg::U32(n_sel_groups as u32),
                ScalarArg::U32(pos0 as u32),
                ScalarArg::U32(kpool as u32),
                ScalarArg::U32(index_topk as u32),
            ],
            grid: [n_queries as u32, 1, 1],
            block: [128, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_compressed_indexer_expand_groups_i32",
            "q3_g5_k4_causal_filter",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::U32,
            &expected,
            &out.run1[1],
            &out.run2[1],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.0,
                max_rel_l2_err: 0.0,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 25. laminar_dfly_mtp_slot_add_bf16
    if cfg.matches_kernel("laminar_dfly_mtp_slot_add_bf16") {
        let (n_slots, n_gated, dim) = (8usize, 3usize, 128usize);
        let emb = synth_bf16(n_slots * dim, TestInputSuite::NormalRandom, 9001);
        let fused = synth_bf16(dim, TestInputSuite::NormalRandom, 9002);
        let gates = synth_f32_det(n_gated * dim, 9003, 0.5);
        let mut expected = vec![0.0_f64; n_slots * dim];
        for s in 0..n_slots {
            for d in 0..dim {
                let e = f64::from(f32::from_bits(u32::from(emb[s * dim + d]) << 16));
                let v = if s < n_gated {
                    let f = f64::from(f32::from_bits(u32::from(fused[d]) << 16));
                    let g = f64::from(gates[s * dim + d]);
                    g * f + e
                } else {
                    e
                };
                expected[s * dim + d] = v;
            }
        }
        let bufs = vec![
            GuardedBufArg::input_bf16(&emb),
            GuardedBufArg::input_bf16(&fused),
            GuardedBufArg::input_f32(&gates),
            GuardedBufArg::output_bf16(n_slots * dim),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_dfly_mtp_slot_add_bf16",
            buf_indices: vec![0, 1, 2, 3],
            scalars: vec![
                ScalarArg::U32(n_slots as u32),
                ScalarArg::U32(n_gated as u32),
                ScalarArg::U32(dim as u32),
            ],
            grid: [n_slots as u32, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_dfly_mtp_slot_add_bf16",
            "s8_g3_d128",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[3],
            &out.run2[3],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 2.5e-2,
                max_rel_l2_err: 2.0e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 26. laminar_dfly_build_draft_idx_i32
    if cfg.matches_kernel("laminar_dfly_build_draft_idx_i32") {
        let (block_size, ctx_len, ctx_k_len, row_idx, stride) =
            (8usize, 40usize, 12usize, 2usize, 16usize);
        let total_k = ctx_k_len + block_size;
        let mut slab = vec![-1i32; 4 * stride];
        let row_vals: [i32; 12] = [0, 3, 7, 15, 22, 39, 40, -1, 5, 11, 18, 33];
        for (j, &v) in row_vals.iter().enumerate() {
            slab[row_idx * stride + j] = v;
        }
        let slab_u32: Vec<u32> = slab.iter().map(|&v| v.cast_unsigned()).collect();
        for (case_name, causal, use_id) in [("topk_causal", 1u32, 0u32), ("id_full", 0u32, 1u32)] {
            let mut expected = vec![0.0_f64; block_size * total_k];
            for s in 0..block_size {
                let dlim = if causal != 0 { s + 1 } else { block_size };
                for j in 0..total_k {
                    let v: i32 = if j < ctx_k_len {
                        if use_id != 0 {
                            if j < ctx_len {
                                i32::try_from(j).unwrap_or(i32::MAX)
                            } else {
                                -1
                            }
                        } else {
                            let raw = slab[row_idx * stride + j];
                            if let Ok(ru) = usize::try_from(raw)
                                && ru < ctx_len
                            {
                                raw
                            } else {
                                -1
                            }
                        }
                    } else {
                        let d = j - ctx_k_len;
                        if d < dlim {
                            i32::try_from(ctx_len + d).unwrap_or(i32::MAX)
                        } else {
                            -1
                        }
                    };
                    expected[s * total_k + j] = f64::from(v.cast_unsigned());
                }
            }
            let bufs = vec![
                GuardedBufArg::input_u32(&slab_u32),
                GuardedBufArg::output_u32(block_size * total_k),
            ];
            let steps = vec![DispatchStep {
                symbol: "laminar_dfly_build_draft_idx_i32",
                buf_indices: vec![0, 1],
                scalars: vec![
                    ScalarArg::U32(block_size as u32),
                    ScalarArg::U32(ctx_len as u32),
                    ScalarArg::U32(ctx_k_len as u32),
                    ScalarArg::U32(row_idx as u32),
                    ScalarArg::U32(stride as u32),
                    ScalarArg::U32(causal),
                    ScalarArg::U32(use_id),
                ],
                grid: [block_size as u32, 1, 1],
                block: [128, 1, 1],
            }];
            let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
            results.push(evaluate_output_contract(
                "laminar_dfly_build_draft_idx_i32",
                case_name,
                VerifyInputSuite::NormalRandom,
                &backend,
                OutputElemFormat::U32,
                &expected,
                &out.run1[1],
                &out.run2[1],
                out.guard_corrupted,
                &VerifyContract {
                    max_abs_err: 0.0,
                    max_rel_l2_err: 0.0,
                    guard_canary_bytes: guard,
                    ..VerifyContract::default()
                },
            ));
        }
    }

    // 27. laminar_dfly_lc_add_argmax_conf_bf16
    if cfg.matches_kernel("laminar_dfly_lc_add_argmax_conf_bf16") {
        let (vocab, h_dim, lc_rank) = (1024usize, 128usize, 32usize);
        let scale = 1.15_f32;
        let conf_bias = -0.25_f32;
        let mut base_lg = synth_bf16(vocab, TestInputSuite::NormalRandom, 9010);
        let mut delta = synth_bf16(vocab, TestInputSuite::NormalRandom, 9011);
        base_lg[731] = (3.5_f32.to_bits() >> 16) as u16;
        delta[731] = (4.0_f32.to_bits() >> 16) as u16;
        let h_row = synth_bf16(h_dim, TestInputSuite::NormalRandom, 9012);
        let lc_feat = synth_bf16(lc_rank, TestInputSuite::NormalRandom, 9013);
        let conf_w = synth_f32_det(h_dim + lc_rank, 9014, 0.25);
        let mut best_v = f32::NEG_INFINITY;
        let mut best_i = 0u32;
        for v in 0..vocab {
            let bv = f32::from_bits(u32::from(base_lg[v]) << 16);
            let dv = f32::from_bits(u32::from(delta[v]) << 16);
            let val = scale.mul_add(dv, bv);
            if val > best_v {
                best_v = val;
                best_i = v as u32;
            }
        }
        let mut dot = f64::from(conf_bias);
        for d in 0..h_dim {
            dot += f64::from(conf_w[d]) * f64::from(f32::from_bits(u32::from(h_row[d]) << 16));
        }
        for r in 0..lc_rank {
            dot += f64::from(conf_w[h_dim + r])
                * f64::from(f32::from_bits(u32::from(lc_feat[r]) << 16));
        }
        let exp_conf = (1.0_f64 / (1.0_f64 + (-dot).exp())) as f32;
        let bufs = vec![
            GuardedBufArg::input_bf16(&base_lg),
            GuardedBufArg::input_bf16(&delta),
            GuardedBufArg::input_bf16(&h_row),
            GuardedBufArg::input_bf16(&lc_feat),
            GuardedBufArg::input_f32(&conf_w),
            GuardedBufArg::output_u32(2),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_dfly_lc_add_argmax_conf_bf16",
            buf_indices: vec![0, 1, 2, 3, 4, 5],
            scalars: vec![
                ScalarArg::U32(vocab as u32),
                ScalarArg::U32(h_dim as u32),
                ScalarArg::U32(lc_rank as u32),
                ScalarArg::F32(scale),
                ScalarArg::F32(conf_bias),
                ScalarArg::U32(1),
            ],
            grid: [1, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        let got_tok = u32::from_le_bytes(out.run1[5][0..4].try_into().unwrap());
        let got_conf = f32::from_le_bytes(out.run1[5][4..8].try_into().unwrap());
        let ok_tok = got_tok == best_i;
        let conf_err = (f64::from(got_conf) - f64::from(exp_conf)).abs();
        let expected_pair = [
            f64::from(best_i),
            if ok_tok && conf_err <= 1e-4 {
                f64::from(got_conf.to_bits())
            } else {
                f64::from(exp_conf.to_bits())
            },
        ];
        results.push(evaluate_output_contract(
            "laminar_dfly_lc_add_argmax_conf_bf16",
            "v1024_h128_r32_conf",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::U32,
            &expected_pair,
            &out.run1[5],
            &out.run2[5],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 0.0,
                max_rel_l2_err: 0.0,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    // 28. laminar_dfly_lc_embed_norm_concat_bf16
    if cfg.matches_kernel("laminar_dfly_lc_embed_norm_concat_bf16") {
        let (vocab, hidden, slot_idx, tok_stride) = (64usize, 128usize, 2usize, 2usize);
        let eps = 1e-6_f32;
        let tok_ids: Vec<u32> = vec![5, 0, 17, 0, 41, 0, 3, 0];
        let embed = synth_bf16(vocab * hidden, TestInputSuite::NormalRandom, 9020);
        let embed_norm = synth_bf16(hidden, TestInputSuite::NormalRandom, 9021);
        let normed_h = synth_bf16(4 * hidden, TestInputSuite::NormalRandom, 9022);
        let tok = tok_ids[slot_idx * tok_stride] as usize;
        let mut ssq = 0.0_f64;
        for d in 0..hidden {
            let v = bf16_to_f64(embed[tok * hidden + d]);
            ssq += v * v;
        }
        let inv_rms = (ssq / (hidden as f64) + f64::from(eps)).sqrt().recip();
        let mut expected = vec![0.0_f64; 2 * hidden];
        for d in 0..hidden {
            expected[d] = bf16_to_f64(normed_h[slot_idx * hidden + d]);
            let v = bf16_to_f64(embed[tok * hidden + d]);
            let w = bf16_to_f64(embed_norm[d]);
            expected[hidden + d] = v * inv_rms * w;
        }
        let bufs = vec![
            GuardedBufArg::input_u32(&tok_ids),
            GuardedBufArg::input_bf16(&embed),
            GuardedBufArg::input_bf16(&embed_norm),
            GuardedBufArg::input_bf16(&normed_h),
            GuardedBufArg::output_bf16(2 * hidden),
        ];
        let steps = vec![DispatchStep {
            symbol: "laminar_dfly_lc_embed_norm_concat_bf16",
            buf_indices: vec![0, 1, 2, 3, 4],
            scalars: vec![
                ScalarArg::U32(slot_idx as u32),
                ScalarArg::U32(tok_stride as u32),
                ScalarArg::U32(hidden as u32),
                ScalarArg::F32(eps),
            ],
            grid: [1, 1, 1],
            block: [256, 1, 1],
        }];
        let out = exec.run_guarded_twice(&bufs, &steps, guard)?;
        results.push(evaluate_output_contract(
            "laminar_dfly_lc_embed_norm_concat_bf16",
            "v64_h128_s2",
            VerifyInputSuite::NormalRandom,
            &backend,
            OutputElemFormat::Bf16,
            &expected,
            &out.run1[4],
            &out.run2[4],
            out.guard_corrupted,
            &VerifyContract {
                max_abs_err: 2e-2,
                max_rel_l2_err: 1e-2,
                guard_canary_bytes: guard,
                ..VerifyContract::default()
            },
        ));
    }

    Ok(())
}
