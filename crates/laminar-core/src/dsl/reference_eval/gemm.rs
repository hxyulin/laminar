//! NVFP4, FP8, INT8, and dense BF16 GEMM/GEMV `f64` reference oracles.

use crate::dsl::tiled_gemm_ir::OutputFusion;

use super::{bf16_to_f64, dequant_nvfp4_block16, f64_to_bf16, silu_f64};

/// Input specification for [`ref_gemm_nvfp4_w4a16`] across all [`OutputFusion`] topologies.
pub enum Nvfp4GemmInput<'a> {
    /// Single linear projection `Y = bf16((X @ W^T) * gs2)`.
    Single {
        w_u8: &'a [u8],
        sc_u8: &'a [u8],
        n: usize,
        gs2: f64,
    },
    /// Fused dual-weight SwiGLU `Y = bf16(silu((X @ W_gate^T) * gs2_gate) * ((X @ W_up^T) * gs2_up))`.
    DualSwiGlu {
        w_gate: &'a [u8],
        sc_gate: &'a [u8],
        w_up: &'a [u8],
        sc_up: &'a [u8],
        n: usize,
        gs2_gate: f64,
        gs2_up: f64,
    },
    /// Fused 4-way Q/K/V/Gate multi-projection sharing `X`.
    MultiConcat {
        w_q: &'a [u8],
        sc_q: &'a [u8],
        gs2_q: f64,
        w_k: &'a [u8],
        sc_k: &'a [u8],
        gs2_k: f64,
        w_v: &'a [u8],
        sc_v: &'a [u8],
        gs2_v: f64,
        w_g: &'a [u8],
        sc_g: &'a [u8],
        gs2_g: f64,
        n_q: usize,
        n_kv: usize,
    },
    /// LM-head projection producing FP32 logits with optional `out_mul` and `tanh` softcap.
    LmHead {
        w_u8: &'a [u8],
        sc_u8: &'a [u8],
        vocab: usize,
        gs2: f64,
        out_mul: f64,
        softcap: f64,
    },
}

/// Output bundle returned by [`ref_gemm_nvfp4_w4a16`].
#[derive(Clone, Debug, PartialEq)]
pub enum Nvfp4GemmOutput {
    /// BF16 output matrix `[m, n]` (for `Single` and `DualSwiGlu`).
    Bf16(Vec<u16>),
    /// 4-way BF16 outputs `(y_q, y_k, y_v, y_g)` for `MultiConcat`.
    MultiConcat {
        y_q: Vec<u16>,
        y_k: Vec<u16>,
        y_v: Vec<u16>,
        y_g: Vec<u16>,
    },
    /// FP32 logits `[m, vocab]` for `LmHead`.
    LogitsF32(Vec<f32>),
}

/// Computes exact `f64` matrix product `(X[m, k] @ W_nvfp4[n, k]^T) * gs2` as `Vec<f64>`.
fn gemm_nvfp4_f64_raw(
    x: &[u16],
    w_u8: &[u8],
    sc_u8: &[u8],
    m: usize,
    n: usize,
    k: usize,
    gs2: f64,
) -> Vec<f64> {
    assert_eq!(x.len(), m * k);
    assert!(k.is_multiple_of(16), "NVFP4 k must be multiple of 16");
    let half_k = k / 2;
    let n_blk = k / 16;
    assert_eq!(w_u8.len(), n * half_k);
    assert_eq!(sc_u8.len(), n * n_blk);

    // Pre-decode X to f64 once.
    let xf: Vec<f64> = x.iter().map(|&b| bf16_to_f64(b)).collect();
    let mut out = vec![0.0_f64; m * n];
    for row_n in 0..n {
        let w_row = &w_u8[row_n * half_k..(row_n + 1) * half_k];
        let s_row = &sc_u8[row_n * n_blk..(row_n + 1) * n_blk];
        // Decode one weight row in f64 (scaled by block E4M3 scale; multiply gs2 at end).
        let mut wf = vec![0.0_f64; k];
        for b in 0..n_blk {
            let blk = dequant_nvfp4_block16(&w_row[b * 8..(b + 1) * 8], s_row[b], 1.0);
            wf[b * 16..(b + 1) * 16].copy_from_slice(&blk);
        }
        for row_m in 0..m {
            let x_row = &xf[row_m * k..(row_m + 1) * k];
            let mut acc = 0.0_f64;
            for j in 0..k {
                acc += x_row[j] * wf[j];
            }
            out[row_m * n + row_n] = acc * gs2;
        }
    }
    out
}

/// Pure `f64` reference for NVFP4 W4A16 GEMV/GEMM across `Single`, `DualSwiGlu`, `MultiConcat`,
/// and `LmHead` (`OutputFusion`).
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "Standard matrix notation (x, m, k, g, u, y) matches linear algebra conventions."
)]
pub fn ref_gemm_nvfp4_w4a16(
    x: &[u16],
    m: usize,
    k: usize,
    input: &Nvfp4GemmInput<'_>,
) -> Nvfp4GemmOutput {
    match input {
        Nvfp4GemmInput::Single {
            w_u8,
            sc_u8,
            n,
            gs2,
        } => {
            let raw = gemm_nvfp4_f64_raw(x, w_u8, sc_u8, m, *n, k, *gs2);
            Nvfp4GemmOutput::Bf16(raw.into_iter().map(f64_to_bf16).collect())
        }
        Nvfp4GemmInput::DualSwiGlu {
            w_gate,
            sc_gate,
            w_up,
            sc_up,
            n,
            gs2_gate,
            gs2_up,
        } => {
            let g = gemm_nvfp4_f64_raw(x, w_gate, sc_gate, m, *n, k, *gs2_gate);
            let u = gemm_nvfp4_f64_raw(x, w_up, sc_up, m, *n, k, *gs2_up);
            let y = g
                .into_iter()
                .zip(u)
                .map(|(gv, uv)| f64_to_bf16(silu_f64(gv) * uv))
                .collect();
            Nvfp4GemmOutput::Bf16(y)
        }
        Nvfp4GemmInput::MultiConcat {
            w_q,
            sc_q,
            gs2_q,
            w_k,
            sc_k,
            gs2_k,
            w_v,
            sc_v,
            gs2_v,
            w_g,
            sc_g,
            gs2_g,
            n_q,
            n_kv,
        } => {
            let y_q = gemm_nvfp4_f64_raw(x, w_q, sc_q, m, *n_q, k, *gs2_q)
                .into_iter()
                .map(f64_to_bf16)
                .collect();
            let y_k = gemm_nvfp4_f64_raw(x, w_k, sc_k, m, *n_kv, k, *gs2_k)
                .into_iter()
                .map(f64_to_bf16)
                .collect();
            let y_v = gemm_nvfp4_f64_raw(x, w_v, sc_v, m, *n_kv, k, *gs2_v)
                .into_iter()
                .map(f64_to_bf16)
                .collect();
            let y_g = gemm_nvfp4_f64_raw(x, w_g, sc_g, m, *n_q, k, *gs2_g)
                .into_iter()
                .map(f64_to_bf16)
                .collect();
            Nvfp4GemmOutput::MultiConcat { y_q, y_k, y_v, y_g }
        }
        Nvfp4GemmInput::LmHead {
            w_u8,
            sc_u8,
            vocab,
            gs2,
            out_mul,
            softcap,
        } => {
            let raw = gemm_nvfp4_f64_raw(x, w_u8, sc_u8, m, *vocab, k, gs2 * out_mul);
            let logits = raw
                .into_iter()
                .map(|mut v| {
                    if *softcap > 0.0 {
                        v = *softcap * (v / *softcap).tanh();
                    }
                    v as f32
                })
                .collect();
            Nvfp4GemmOutput::LogitsF32(logits)
        }
    }
}

/// Convenience helper returning the [`OutputFusion`] tag corresponding to an [`Nvfp4GemmInput`].
#[must_use]
pub const fn nvfp4_gemm_fusion_kind(input: &Nvfp4GemmInput<'_>) -> OutputFusion {
    match input {
        Nvfp4GemmInput::Single { .. } => OutputFusion::Single,
        Nvfp4GemmInput::DualSwiGlu { .. } => OutputFusion::DualSwiGlu,
        Nvfp4GemmInput::MultiConcat { .. } => OutputFusion::MultiConcat,
        Nvfp4GemmInput::LmHead { .. } => OutputFusion::LmHead,
    }
}

/// Pure `f64` reference for dense BF16 GEMM (`Y[m, n] = bf16(X[m, k] @ W[n, k]^T)`).
#[must_use]
#[expect(
    clippy::many_single_char_names,
    reason = "Standard matrix dimensions (x, w, m, n, k, y)."
)]
pub fn ref_gemm_bf16(x: &[u16], w: &[u16], m: usize, n: usize, k: usize) -> Vec<u16> {
    assert_eq!(x.len(), m * k);
    assert_eq!(w.len(), n * k);
    let xf: Vec<f64> = x.iter().map(|&b| bf16_to_f64(b)).collect();
    let wf: Vec<f64> = w.iter().map(|&b| bf16_to_f64(b)).collect();
    let mut y = vec![0u16; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0_f64;
            for j in 0..k {
                acc += xf[r * k + j] * wf[c * k + j];
            }
            y[r * n + c] = f64_to_bf16(acc);
        }
    }
    y
}

/// FP64 reference oracle for `laminar_gemm_fp8_b32_ue8m0_bf16`.
#[expect(
    clippy::many_single_char_names,
    reason = "Matches the exact matrix dimensions (m, n, k) and operands (x, w, y) of GEMM."
)]
#[must_use]
pub fn ref_gemm_fp8_b32_ue8m0_bf16(
    x: &[u16],
    w: &[u8],
    scale: &[u8],
    m: usize,
    n: usize,
    k: usize,
    s_stride: usize,
) -> Vec<u16> {
    let mut xb = super::u16_to_bytes(x);
    let mut wb = w.to_vec();
    let mut sb = scale.to_vec();
    let mut yb = vec![0u8; m * n * 2];
    super::run_f64_block_ir(
        "laminar_gemm_fp8_b32_ue8m0_bf16",
        &mut [&mut xb, &mut wb, &mut sb, &mut yb],
        &[
            crate::dsl::eval_block_ir::EvalScalar::U32(m as u32),
            crate::dsl::eval_block_ir::EvalScalar::U32(n as u32),
            crate::dsl::eval_block_ir::EvalScalar::U32(k as u32),
            crate::dsl::eval_block_ir::EvalScalar::U32(s_stride as u32),
        ],
    );
    super::bytes_to_u16(&yb)
}

/// FP64 reference oracle for `laminar_gemv_int8_rowwise_f32`.
#[expect(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    reason = "Matches the exact ABI and matrix dimensions (m, n, k) of laminar_gemv_int8_rowwise_f32."
)]
#[must_use]
pub fn ref_gemv_int8_rowwise_f32(
    x: &[u16],
    w_q: &[i8],
    w_scale: &[f32],
    m: usize,
    n: usize,
    k: usize,
    out_mul: f64,
    softcap: f64,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0_f64;
            for c in 0..k {
                acc += bf16_to_f64(x[row * k + c]) * f64::from(w_q[col * k + c]);
            }
            let mut v = acc * f64::from(w_scale[col]) * out_mul;
            if softcap > 0.0 {
                v = softcap * (v / softcap).tanh();
            }
            out[row * n + col] = v as f32;
        }
    }
    out
}
