//! FWHT-256, AbsVQ (4D-256 / 4096 / 8D-256 / 8D-16), and CSR grouped MoE `f64` reference oracles.
//!
//! BlockIr-backed ops (`fwht256_*`, `moe_csr_group_u32`, `moe_mxfp4_gate_up_swiglu`,
//! `moe_nvfp4_pe_*`) delegate directly to `eval_block_ir(EvalPrecision::F64)`. All AbsVQ & CSR
//! MoE variants share unified dot-product & dense/CSR loops.

use crate::dsl::eval_block_ir::EvalScalar;

use super::{
    apply_clamped_swiglu_f64, bf16_to_f64, bytes_to_f32, bytes_to_u16, bytes_to_u32,
    dequant_mxfp4_block32, dequant_nvfp4_block16, eval_moe_gate_up_csr_f64,
    eval_moe_w2_combine_csr_f64, f16_to_f64, f32_to_bytes, f64_to_bf16, prepare_fwht256_rows_f64,
    run_f64_block_ir, u16_to_bytes, u32_to_bytes,
};

/// Output tuple from [`ref_moe_csr_group_u32`]:
/// `(unique_expert_ids, csr_offsets, sorted_tok_slot, num_unique)`.
pub type MoeCsrGroupOutput = (Vec<u32>, Vec<u32>, Vec<u32>, u32);

/// FP64 reference oracle for `laminar_fwht256_bf16_to_f32`.
#[must_use]
pub fn ref_fwht256_bf16_to_f32(src: &[u16], rows: usize, k: usize) -> Vec<f32> {
    let mut sb = u16_to_bytes(src);
    let mut db = vec![0u8; rows * k * 4];
    run_f64_block_ir(
        "laminar_fwht256_bf16_to_f32",
        &mut [&mut sb, &mut db],
        &[EvalScalar::U32(rows as u32), EvalScalar::U32(k as u32)],
    );
    bytes_to_f32(&db)
}

/// FP64 reference oracle for `laminar_fwht256_bf16`.
#[must_use]
pub fn ref_fwht256_bf16(src: &[u16], rows: usize, k: usize) -> Vec<u16> {
    assert_eq!(k % 256, 0);
    let mut sb = u16_to_bytes(src);
    let mut db = vec![0u8; rows * k * 2];
    run_f64_block_ir(
        "laminar_fwht256_bf16",
        &mut [&mut sb, &mut db],
        &[EvalScalar::U32(rows as u32), EvalScalar::U32(k as u32)],
    );
    bytes_to_u16(&db)
}

/// Exact reference oracle for `laminar_moe_csr_group_u32`.
#[must_use]
pub fn ref_moe_csr_group_u32(topk_ids: &[u32], num_experts: usize) -> MoeCsrGroupOutput {
    let n_exp = num_experts.min(512);
    let mut tb = u32_to_bytes(topk_ids);
    let mut ue_b = vec![0u8; n_exp.max(1) * 4];
    let mut off_b = vec![0u8; (n_exp + 1) * 4];
    let mut sts_b = vec![0u8; topk_ids.len().max(1) * 4];
    let mut nu_b = vec![0u8; 4];
    run_f64_block_ir(
        "laminar_moe_csr_group_u32",
        &mut [&mut tb, &mut ue_b, &mut off_b, &mut sts_b, &mut nu_b],
        &[
            EvalScalar::U32(topk_ids.len() as u32),
            EvalScalar::U32(num_experts as u32),
        ],
    );
    let num_unique = bytes_to_u32(&nu_b)[0];
    let nu = num_unique as usize;
    let mut unique_expert_ids = bytes_to_u32(&ue_b);
    unique_expert_ids.truncate(nu);
    let mut csr_offsets = bytes_to_u32(&off_b);
    csr_offsets.truncate(nu + 1);
    let mut sorted_tok_slot = bytes_to_u32(&sts_b);
    sorted_tok_slot.truncate(csr_offsets[nu] as usize);
    (unique_expert_ids, csr_offsets, sorted_tok_slot, num_unique)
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
    let mut xb = u16_to_bytes(x);
    let mut idb = u32_to_bytes(topk_ids);
    let mut wgq = w_gate_q.to_vec();
    let mut wgs = w_gate_s.to_vec();
    let mut wuq = w_up_q.to_vec();
    let mut wus = w_up_s.to_vec();
    let mut ob = vec![0u8; num_tokens * topk * inter_dim * 2];
    run_f64_block_ir(
        "laminar_moe_mxfp4_gate_up_swiglu",
        &mut [
            &mut xb, &mut idb, &mut wgq, &mut wgs, &mut wuq, &mut wus, &mut ob,
        ],
        &[
            EvalScalar::U32(num_tokens as u32),
            EvalScalar::U32(topk as u32),
            EvalScalar::U32(hidden_dim as u32),
            EvalScalar::U32(inter_dim as u32),
            EvalScalar::F64(swiglu_limit),
        ],
    );
    bytes_to_u16(&ob)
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
    let mut xb = u16_to_bytes(x);
    let mut idb = u32_to_bytes(topk_ids);
    let mut wgq = w_gate_q.to_vec();
    let mut wgs = w_gate_s.to_vec();
    let mut wgg = f32_to_bytes(w_gate_gs2);
    let mut wuq = w_up_q.to_vec();
    let mut wus = w_up_s.to_vec();
    let mut wug = f32_to_bytes(w_up_gs2);
    let mut ob = vec![0u8; num_tokens * topk * inter_dim * 2];
    run_f64_block_ir(
        "laminar_moe_nvfp4_pe_gate_up_swiglu",
        &mut [
            &mut xb, &mut idb, &mut wgq, &mut wgs, &mut wgg, &mut wuq, &mut wus, &mut wug, &mut ob,
        ],
        &[
            EvalScalar::U32(num_tokens as u32),
            EvalScalar::U32(topk as u32),
            EvalScalar::U32(hidden_dim as u32),
            EvalScalar::U32(inter_dim as u32),
            EvalScalar::F64(swiglu_limit),
        ],
    );
    bytes_to_u16(&ob)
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
    let mut hb = u16_to_bytes(expert_hidden);
    let mut idb = u32_to_bytes(topk_ids);
    let mut wb = f32_to_bytes(topk_weights);
    let mut wq = w2_q.to_vec();
    let mut ws = w2_s.to_vec();
    let mut wg = f32_to_bytes(w_gs2);
    let mut ob = vec![0u8; num_tokens * latent_dim * 2];
    run_f64_block_ir(
        "laminar_moe_nvfp4_pe_w2_combine",
        &mut [
            &mut hb, &mut idb, &mut wb, &mut wq, &mut ws, &mut wg, &mut ob,
        ],
        &[
            EvalScalar::U32(num_tokens as u32),
            EvalScalar::U32(topk as u32),
            EvalScalar::U32(latent_dim as u32),
            EvalScalar::U32(hidden_dim as u32),
        ],
    );
    bytes_to_u16(&ob)
}

// ============================================================================
// Unified AbsVQ Row Dot-Product & Dense/CSR MoE Helpers
// ============================================================================

#[derive(Clone, Copy)]
enum AbsVqKind {
    V4d256,
    V4096,
    V8d256,
    V8d16,
}

impl AbsVqKind {
    const fn chunk_bytes(self) -> usize {
        match self {
            Self::V4d256 => 96,
            Self::V4096 => 80,
            Self::V8d256 => 64,
            Self::V8d16 => 48,
        }
    }

    fn dot_rot_f64(
        self,
        rx: &[f64],
        q_row: &[u8],
        s_row: &[u16],
        cb_u8: &[u8],
        dim: usize,
        group_shift: usize,
    ) -> f64 {
        let ch_bytes = self.chunk_bytes();
        let n_chunks = dim / 256;
        let mut acc = 0.0_f64;
        for ch in 0..n_chunks {
            let c0 = ch * 256;
            let ch_q = &q_row[ch * ch_bytes..(ch + 1) * ch_bytes];
            for ln in 0..32 {
                let s_idx = (c0 + ln * 8) >> group_shift;
                let sc64 = f16_to_f64(s_row[s_idx]) * 0.015_625;
                let mut sub = 0.0_f64;
                match self {
                    Self::V4d256 => {
                        let idx0 = usize::from(ch_q[ln * 2]);
                        let idx1 = usize::from(ch_q[ln * 2 + 1]);
                        let sgn = ch_q[64 + ln];
                        for j in 0..4 {
                            let c0v = f64::from(cb_u8[idx0 * 4 + j]);
                            let c1v = f64::from(cb_u8[idx1 * 4 + j]);
                            let w0 = if ((sgn >> j) & 1) != 0 { -c0v } else { c0v };
                            let w1 = if ((sgn >> (j + 4)) & 1) != 0 {
                                -c1v
                            } else {
                                c1v
                            };
                            sub += w0 * rx[c0 + ln * 8 + j] + w1 * rx[c0 + ln * 8 + 4 + j];
                        }
                    }
                    Self::V4096 | Self::V8d256 | Self::V8d16 => {
                        let (idx, sgn) = match self {
                            Self::V4096 => {
                                let po = (ln >> 1) * 3;
                                let i = if (ln & 1) == 0 {
                                    usize::from(ch_q[po]) | (usize::from(ch_q[po + 1] & 0x0F) << 8)
                                } else {
                                    usize::from(ch_q[po + 1] >> 4)
                                        | (usize::from(ch_q[po + 2]) << 4)
                                };
                                (i, ch_q[48 + ln])
                            }
                            Self::V8d256 => (usize::from(ch_q[ln * 2]), ch_q[ln * 2 + 1]),
                            Self::V8d16 => {
                                let nb = ch_q[ln >> 1];
                                let i =
                                    usize::from(if (ln & 1) == 0 { nb & 0x0F } else { nb >> 4 });
                                (i, ch_q[16 + ln])
                            }
                            Self::V4d256 => unreachable!(),
                        };
                        for j in 0..8 {
                            let cv = f64::from(cb_u8[idx * 8 + j]);
                            let wv = if ((sgn >> j) & 1) != 0 { -cv } else { cv };
                            sub += wv * rx[c0 + ln * 8 + j];
                        }
                    }
                }
                acc += sub * sc64;
            }
        }
        acc
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "Unified FP64 AbsVQ dense Gate+Up+SwiGLU across all 4 AbsVQ layouts."
)]
fn eval_absvq_gate_up_dense(
    kind: AbsVqKind,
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
    let row_bytes = (hidden_dim / 256) * kind.chunk_bytes();
    let row_scales = hidden_dim >> group_shift;
    let x_rot = prepare_fwht256_rows_f64(x, num_tokens, hidden_dim, false);
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for t in 0..num_tokens {
        let rx = &x_rot[t * hidden_dim..(t + 1) * hidden_dim];
        for s in 0..topk {
            let ts = t * topk + s;
            let e = topk_ids[ts] as usize;
            for n in 0..inter_dim {
                let erow = e * inter_dim + n;
                let g = kind.dot_rot_f64(
                    rx,
                    &w_gate_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w_gate_s[erow * row_scales..(erow + 1) * row_scales],
                    cb_u8,
                    hidden_dim,
                    group_shift,
                );
                let u = kind.dot_rot_f64(
                    rx,
                    &w_up_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w_up_s[erow * row_scales..(erow + 1) * row_scales],
                    cb_u8,
                    hidden_dim,
                    group_shift,
                );
                out[ts * inter_dim + n] = f64_to_bf16(apply_clamped_swiglu_f64(g, u, swiglu_limit));
            }
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "Unified FP64 AbsVQ dense W2+Combine across all 4 AbsVQ layouts."
)]
fn eval_absvq_w2_dense(
    kind: AbsVqKind,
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
    let row_bytes = (hidden_dim / 256) * kind.chunk_bytes();
    let row_scales = hidden_dim >> group_shift;
    let h_rot = prepare_fwht256_rows_f64(expert_hidden, num_tokens * topk, hidden_dim, false);
    let mut out = vec![0u16; num_tokens * latent_dim];
    for t in 0..num_tokens {
        for d in 0..latent_dim {
            let mut tot = 0.0_f64;
            for s in 0..topk {
                let ts = t * topk + s;
                let e = topk_ids[ts] as usize;
                let erow = e * latent_dim + d;
                let acc = kind.dot_rot_f64(
                    &h_rot[ts * hidden_dim..(ts + 1) * hidden_dim],
                    &w2_q[erow * row_bytes..(erow + 1) * row_bytes],
                    &w2_s[erow * row_scales..(erow + 1) * row_scales],
                    cb_u8,
                    hidden_dim,
                    group_shift,
                );
                tot += f64::from(topk_weights[ts]) * acc;
            }
            out[t * latent_dim + d] = f64_to_bf16(tot);
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "Unified FP64 AbsVQ CSR Gate+Up+SwiGLU across all 4 AbsVQ layouts."
)]
fn eval_absvq_gate_up_csr(
    kind: AbsVqKind,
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
    let gs = group_shift as usize;
    let row_bytes = (hidden_dim / 256) * kind.chunk_bytes();
    let row_scales = hidden_dim >> gs;
    let x_rot = prepare_fwht256_rows_f64(x, num_tokens, hidden_dim, pre_rotated);
    eval_moe_gate_up_csr_f64(
        unique_expert_ids,
        csr_offsets,
        sorted_tok_slot,
        num_unique,
        num_tokens,
        topk,
        inter_dim,
        f64::from(swiglu_limit),
        |tok_idx, e, n| {
            let rx = &x_rot[tok_idx * hidden_dim..(tok_idx + 1) * hidden_dim];
            let erow = e * inter_dim + n;
            let ag = kind.dot_rot_f64(
                rx,
                &w_gate_q[erow * row_bytes..(erow + 1) * row_bytes],
                &w_gate_s[erow * row_scales..(erow + 1) * row_scales],
                cb_u8,
                hidden_dim,
                gs,
            );
            let au = kind.dot_rot_f64(
                rx,
                &w_up_q[erow * row_bytes..(erow + 1) * row_bytes],
                &w_up_s[erow * row_scales..(erow + 1) * row_scales],
                cb_u8,
                hidden_dim,
                gs,
            );
            (ag, au)
        },
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "Unified FP64 AbsVQ CSR W2+Combine across all 4 AbsVQ layouts."
)]
fn eval_absvq_w2_csr(
    kind: AbsVqKind,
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
    let gs = group_shift as usize;
    let row_bytes = (hidden_dim / 256) * kind.chunk_bytes();
    let row_scales = hidden_dim >> gs;
    let h_rot = prepare_fwht256_rows_f64(expert_hidden, num_tokens * topk, hidden_dim, pre_rotated);
    eval_moe_w2_combine_csr_f64(
        topk_weights,
        unique_expert_ids,
        csr_offsets,
        sorted_tok_slot,
        num_unique,
        num_tokens,
        topk,
        latent_dim,
        |ts, e, d| {
            let erow = e * latent_dim + d;
            kind.dot_rot_f64(
                &h_rot[ts * hidden_dim..(ts + 1) * hidden_dim],
                &w2_q[erow * row_bytes..(erow + 1) * row_bytes],
                &w2_s[erow * row_scales..(erow + 1) * row_scales],
                cb_u8,
                hidden_dim,
                gs,
            )
        },
    )
}

macro_rules! def_absvq_moe_refs {
    ($kind:expr, $gu:ident, $w2:ident, $gu_csr:ident, $w2_csr:ident, $gs_ty:ty, $lim_ty:ty) => {
        /// FP64 reference oracle for AbsVQ dense Gate+Up+SwiGLU.
        #[expect(
            clippy::too_many_arguments,
            reason = "Matches exact canonical MoE ABI."
        )]
        #[must_use]
        pub fn $gu(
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
            group_shift: $gs_ty,
            swiglu_limit: $lim_ty,
        ) -> Vec<u16> {
            eval_absvq_gate_up_dense(
                $kind,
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
                group_shift as usize,
                f64::from(swiglu_limit),
            )
        }

        /// FP64 reference oracle for AbsVQ dense W2+Combine.
        #[expect(
            clippy::too_many_arguments,
            reason = "Matches exact canonical MoE ABI."
        )]
        #[must_use]
        pub fn $w2(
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
            eval_absvq_w2_dense(
                $kind,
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
            )
        }

        /// FP64 reference oracle for AbsVQ CSR Gate+Up+SwiGLU.
        #[expect(
            clippy::too_many_arguments,
            reason = "Matches exact canonical MoE ABI."
        )]
        #[must_use]
        pub fn $gu_csr(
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
            eval_absvq_gate_up_csr(
                $kind,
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
            )
        }

        /// FP64 reference oracle for AbsVQ CSR W2+Combine.
        #[expect(
            clippy::too_many_arguments,
            reason = "Matches exact canonical MoE ABI."
        )]
        #[must_use]
        pub fn $w2_csr(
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
            eval_absvq_w2_csr(
                $kind,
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
            )
        }
    };
}

def_absvq_moe_refs!(
    AbsVqKind::V4d256,
    ref_moe_absvq4d256_gate_up_swiglu,
    ref_moe_absvq4d256_w2_combine,
    ref_moe_absvq4d256_gate_up_swiglu_csr,
    ref_moe_absvq4d256_w2_combine_csr,
    usize,
    f64
);
def_absvq_moe_refs!(
    AbsVqKind::V4096,
    ref_moe_absvq4096_gate_up_swiglu,
    ref_moe_absvq4096_w2_combine,
    ref_moe_absvq4096_gate_up_swiglu_csr,
    ref_moe_absvq4096_w2_combine_csr,
    u32,
    f32
);
def_absvq_moe_refs!(
    AbsVqKind::V8d256,
    ref_moe_absvq8d256_gate_up_swiglu,
    ref_moe_absvq8d256_w2_combine,
    ref_moe_absvq8d256_gate_up_swiglu_csr,
    ref_moe_absvq8d256_w2_combine_csr,
    usize,
    f64
);
def_absvq_moe_refs!(
    AbsVqKind::V8d16,
    ref_moe_absvq8d16_gate_up_swiglu,
    ref_moe_absvq8d16_w2_combine,
    ref_moe_absvq8d16_gate_up_swiglu_csr,
    ref_moe_absvq8d16_w2_combine_csr,
    usize,
    f64
);

fn nvfp4_dot_row_f64(x_row: &[u16], w_q: &[u8], w_s: &[u8], gs2: f64) -> f64 {
    let n_blk = x_row.len() / 16;
    let mut acc = 0.0_f64;
    for b in 0..n_blk {
        let w = dequant_nvfp4_block16(&w_q[b * 8..(b + 1) * 8], w_s[b], gs2);
        for j in 0..16 {
            acc += w[j] * bf16_to_f64(x_row[b * 16 + j]);
        }
    }
    acc
}

fn mxfp4_dot_row_f64(x_row: &[u16], w_q: &[u8], w_s: &[u8]) -> f64 {
    let n_blk = x_row.len() / 32;
    let mut acc = 0.0_f64;
    for b in 0..n_blk {
        let w = dequant_mxfp4_block32(&w_q[b * 16..(b + 1) * 16], w_s[b]);
        for j in 0..32 {
            acc += w[j] * bf16_to_f64(x_row[b * 32 + j]);
        }
    }
    acc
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
    let row_q = hidden_dim / 2;
    let row_s = hidden_dim / 16;
    eval_moe_gate_up_csr_f64(
        unique_expert_ids,
        csr_offsets,
        sorted_tok_slot,
        num_unique,
        num_tokens,
        topk,
        inter_dim,
        f64::from(swiglu_limit),
        |tok_idx, e, n| {
            let x_row = &x[tok_idx * hidden_dim..(tok_idx + 1) * hidden_dim];
            let erow = e * inter_dim + n;
            let ag = nvfp4_dot_row_f64(
                x_row,
                &w_gate_q[erow * row_q..(erow + 1) * row_q],
                &w_gate_s[erow * row_s..(erow + 1) * row_s],
                f64::from(w_gate_gs2[e]),
            );
            let au = nvfp4_dot_row_f64(
                x_row,
                &w_up_q[erow * row_q..(erow + 1) * row_q],
                &w_up_s[erow * row_s..(erow + 1) * row_s],
                f64::from(w_up_gs2[e]),
            );
            (ag, au)
        },
    )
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
    let row_q = hidden_dim / 2;
    let row_s = hidden_dim / 16;
    eval_moe_w2_combine_csr_f64(
        topk_weights,
        unique_expert_ids,
        csr_offsets,
        sorted_tok_slot,
        num_unique,
        num_tokens,
        topk,
        latent_dim,
        |ts, e, d| {
            let erow = e * latent_dim + d;
            nvfp4_dot_row_f64(
                &expert_hidden[ts * hidden_dim..(ts + 1) * hidden_dim],
                &w2_q[erow * row_q..(erow + 1) * row_q],
                &w2_s[erow * row_s..(erow + 1) * row_s],
                f64::from(w_gs2[e]),
            )
        },
    )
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
    let row_q = hidden_dim / 2;
    let row_s = hidden_dim / 32;
    eval_moe_gate_up_csr_f64(
        unique_expert_ids,
        csr_offsets,
        sorted_tok_slot,
        num_unique,
        num_tokens,
        topk,
        inter_dim,
        f64::from(swiglu_limit),
        |tok_idx, e, n| {
            let x_row = &x[tok_idx * hidden_dim..(tok_idx + 1) * hidden_dim];
            let erow = e * inter_dim + n;
            let ag = mxfp4_dot_row_f64(
                x_row,
                &w_gate_q[erow * row_q..(erow + 1) * row_q],
                &w_gate_s[erow * row_s..(erow + 1) * row_s],
            );
            let au = mxfp4_dot_row_f64(
                x_row,
                &w_up_q[erow * row_q..(erow + 1) * row_q],
                &w_up_s[erow * row_s..(erow + 1) * row_s],
            );
            (ag, au)
        },
    )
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
    let row_q = hidden_dim / 2;
    let row_s = hidden_dim / 32;
    eval_moe_w2_combine_csr_f64(
        topk_weights,
        unique_expert_ids,
        csr_offsets,
        sorted_tok_slot,
        num_unique,
        num_tokens,
        topk,
        latent_dim,
        |ts, e, d| {
            let erow = e * latent_dim + d;
            mxfp4_dot_row_f64(
                &expert_hidden[ts * hidden_dim..(ts + 1) * hidden_dim],
                &w2_q[erow * row_q..(erow + 1) * row_q],
                &w2_s[erow * row_s..(erow + 1) * row_s],
            )
        },
    )
}
