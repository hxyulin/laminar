//! Independent Pure-Rust `f64` Reference Semantics Engine for Laminar's Declarative IR.
//!
//! Provides crystal-clear, hardware-independent `f64` golden reference evaluators for Laminar's
//! canonical operations (`ScalarKernel`, `TiledGemmDesc`, `AttentionDesc`, `MoeDesc`, `Scan`,
//! `UtilityDesc`), paired with exact IEEE-754 / OCP bit-level conversion helpers for:
//! - `BF16` (round-to-nearest-even)
//! - `F16` (IEEE binary16 round-to-nearest-even)
//! - `FP8 E4M3FN` (OCP: max `448.0`, subnormal `1/512`, `0x7F`/`0xFF` = NaN, no Inf)
//! - `FP4 E2M1` (OCP/NVIDIA NVFP4: exact 16-entry LUT `±{0, 0.5, 1, 1.5, 2, 3, 4, 6}`)
//! - `UE8M0` (OCP MXFP4/MXFP8 power-of-two exponent scales `2^(e - 127)`)
//! - `NVFP4` block-16 + global `gs2`, `MXFP4`/`MXFP8` block-32, and per-row `INT8`.
//!
//! Zero GPU dependencies, zero `unsafe`, 100% deterministic.

mod attn;
mod dflash;
mod gemm;
mod moe;
mod moe_absvq;
mod moe_qtip;
mod moe_t16;
mod norm_elem;
mod quant;
#[cfg(test)]
mod tests;

pub use attn::{
    ref_gqa_attn_bf16, ref_gqa_attn_bf16_batched, ref_gqa_attn_bf16_splitk, ref_gqa_attn_nvfp4,
    ref_gqa_attn_nvfp4_batched, ref_gqa_attn_sink_bf16, ref_indexer_score_bf16,
    ref_qk_norm_kv_append_nvfp4, ref_qk_norm_kv_append_nvfp4_batched,
    ref_qk_norm_rope_kv_append_bf16, ref_qk_norm_rope_kv_append_bf16_batched,
    ref_sparse_kv_attn_sink_bf16, ref_sparse_kv_attn_sink_nvfp4,
};
pub use dflash::{
    DflashTopkRef, SampleTopkpRef, ref_dflash_attn_bf16, ref_dflash_conv_apply,
    ref_dflash_pack_taps, ref_dflash_qk_norm_rope_kv_append, ref_dflash_selector_score,
    ref_dflash_topk_vocab, ref_sample_topkp_dflash_f32,
};
pub use gemm::{
    Nvfp4GemmInput, Nvfp4GemmOutput, nvfp4_gemm_fusion_kind, ref_gemm_bf16,
    ref_gemm_fp8_b32_ue8m0_bf16, ref_gemm_nvfp4_w4a16, ref_gemv_int8_rowwise_f32,
};
pub use moe::{
    moe_expert_activation, moe_router_mode, ref_moe_bf16_down_combine, ref_moe_bf16_gate_up_swiglu,
    ref_moe_bf16_w1_relu2, ref_moe_expert_nvfp4, ref_moe_mxfp4_w1_act, ref_moe_mxfp4_w2_combine,
    ref_moe_nvfp4_w2_combine, ref_moe_router_group_topk, ref_moe_router_topk,
};
pub use moe_absvq::{
    MoeCsrGroupOutput, ref_fwht256_bf16, ref_fwht256_bf16_to_f32,
    ref_moe_absvq4d256_gate_up_swiglu, ref_moe_absvq4d256_gate_up_swiglu_csr,
    ref_moe_absvq4d256_w2_combine, ref_moe_absvq4d256_w2_combine_csr,
    ref_moe_absvq8d16_gate_up_swiglu, ref_moe_absvq8d16_gate_up_swiglu_csr,
    ref_moe_absvq8d16_w2_combine, ref_moe_absvq8d16_w2_combine_csr,
    ref_moe_absvq8d256_gate_up_swiglu, ref_moe_absvq8d256_gate_up_swiglu_csr,
    ref_moe_absvq8d256_w2_combine, ref_moe_absvq8d256_w2_combine_csr,
    ref_moe_absvq4096_gate_up_swiglu, ref_moe_absvq4096_gate_up_swiglu_csr,
    ref_moe_absvq4096_w2_combine, ref_moe_absvq4096_w2_combine_csr, ref_moe_csr_group_u32,
    ref_moe_mxfp4_gate_up_swiglu, ref_moe_mxfp4_gate_up_swiglu_csr, ref_moe_mxfp4_w2_combine_csr,
    ref_moe_nvfp4_pe_gate_up_swiglu, ref_moe_nvfp4_pe_gate_up_swiglu_csr,
    ref_moe_nvfp4_pe_w2_combine, ref_moe_nvfp4_pe_w2_combine_csr,
};
pub use moe_qtip::{ref_moe_qtip_v2_gate_up_swiglu_csr, ref_moe_qtip_v2_w2_combine_csr};
pub use moe_t16::{
    ref_ldlq_batched_chol256_f32, ref_ldlq_t16_gain_stats, ref_moe_t16_gate_up_swiglu_csr,
    ref_moe_t16_w2_combine_csr, t16_decode_i8, t16_decode_unit_f64, t16_encode_chunk_cpu,
};
pub use norm_elem::{
    DeltaRuleConfig, Mamba2Conv1dOutput, Mamba2SsdScanOutput, MoeExpertNvfp4Input, MoeRouterInput,
    MoeRouterOutput, gdn_decay_f64, ref_add_bias_bf16, ref_add_inplace_bf16, ref_argmax_f32,
    ref_attn_res_mix_bf16, ref_clipped_swiglu_bf16, ref_conv1d_short_bf16,
    ref_delta_rule_step_bf16, ref_embed_nvfp4_bf16, ref_gated_stream_inject_bf16,
    ref_layernorm_bf16, ref_mamba_rmsnorm_gated_bf16, ref_mamba2_conv1d_silu, ref_mamba2_ssd_scan,
    ref_mhc_mix_bf16, ref_mhc_post_bf16, ref_mhc_pre_bf16, ref_mhc_sinkhorn_f32,
    ref_post_norm_add_rmsnorm_bf16, ref_relu2_bf16, ref_rmsnorm_bf16,
    ref_rope_interleaved_partial_bf16, ref_scan_delta_rule, ref_situ_bf16, ref_swiglu_bf16,
    ref_topk_f32_i32,
};
pub use quant::{
    QuantActFp8Ref, QuantActNvfp4Ref, ref_dequant_absvq4d256_f64, ref_dequant_absvq8d16_f64,
    ref_dequant_absvq8d256_f64, ref_dequant_absvq4096_f64, ref_quant_act_fp8_e4m3,
    ref_quant_act_nvfp4, ref_quant_nvfp4_to_absvq4d256, ref_quant_nvfp4_to_absvq8d16,
    ref_quant_nvfp4_to_absvq8d256, ref_quant_nvfp4_to_absvq4096, ref_quant_pack_nvfp4_b16_bf16,
};

pub use crate::dsl::scalar_codec::{
    E2M1_TABLE_F64, bf16_to_f64, dequant_int8_row, dequant_mxfp4_block32, dequant_mxfp8_block32,
    dequant_nvfp4_block16, f16_to_f64, f64_to_bf16, f64_to_f16, f64_to_fp4_e2m1, f64_to_fp8_e4m3,
    f64_to_ue8m0, fp4_e2m1_to_f64, fp8_e4m3_to_f64, ue8m0_to_f64,
};

#[inline]
pub(super) fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub(super) fn silu_f64(x: f64) -> f64 {
    x * sigmoid_f64(x)
}

#[inline]
pub(super) fn softplus_f64(x: f64) -> f64 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

pub(super) fn fwht256_in_place_f64(v: &mut [f64; 256]) {
    let mut step = 1usize;
    while step < 256 {
        let mut i = 0usize;
        while i < 256 {
            for j in 0..step {
                let a = v[i + j];
                let b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
            i += step * 2;
        }
        step <<= 1;
    }
    for x in v.iter_mut() {
        *x *= 0.0625;
    }
}

pub(super) fn u16_to_bytes(src: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 2);
    for &v in src {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub(super) fn bytes_to_u16(src: &[u8]) -> Vec<u16> {
    src.as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect()
}

pub(super) fn copy_bytes_to_u16(src: &[u8], dst: &mut [u16]) {
    for (d, &c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
        *d = u16::from_le_bytes(c);
    }
}

pub(super) fn u32_to_bytes(src: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 4);
    for &v in src {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub(super) fn bytes_to_u32(src: &[u8]) -> Vec<u32> {
    src.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

pub(super) fn i32_to_bytes(src: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 4);
    for &v in src {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub(super) fn bytes_to_i32(src: &[u8]) -> Vec<i32> {
    src.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect()
}

pub(super) fn f32_to_bytes(src: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(src.len() * 4);
    for &v in src {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub(super) fn bytes_to_f32(src: &[u8]) -> Vec<f32> {
    src.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

pub(super) fn copy_bytes_to_f32(src: &[u8], dst: &mut [f32]) {
    for (d, &c) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
        *d = f32::from_le_bytes(c);
    }
}

pub(super) fn apply_clamped_swiglu_f64(gate: f64, up: f64, limit: f64) -> f64 {
    let (g, u) = if limit > 0.0 {
        (gate.min(limit), up.clamp(-limit, limit))
    } else {
        (gate, up)
    };
    silu_f64(g) * u
}

pub(super) fn prepare_fwht256_rows_f64(
    src: &[u16],
    rows: usize,
    dim: usize,
    pre_rotated: bool,
) -> Vec<f64> {
    let n_chunks = dim / 256;
    let mut out = vec![0.0_f64; rows * dim];
    for r in 0..rows {
        for ch in 0..n_chunks {
            let mut buf = [0.0_f64; 256];
            let base = r * dim + ch * 256;
            for j in 0..256 {
                buf[j] = bf16_to_f64(src[base + j]);
            }
            if !pre_rotated {
                fwht256_in_place_f64(&mut buf);
            }
            out[base..base + 256].copy_from_slice(&buf);
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shared FP64 CSR gate+up+SwiGLU loop across AbsVQ/MXFP4/NVFP4/QTIP/T16."
)]
pub(super) fn eval_moe_gate_up_csr_f64(
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    num_tokens: usize,
    topk: usize,
    inter_dim: usize,
    swiglu_limit: f64,
    mut dot_gate_up: impl FnMut(usize, usize, usize) -> (f64, f64),
) -> Vec<u16> {
    let mut out = vec![0u16; num_tokens * topk * inter_dim];
    for u in 0..num_unique {
        let e = unique_expert_ids[u] as usize;
        let start = csr_offsets[u] as usize;
        let end = csr_offsets[u + 1] as usize;
        for &ts_u32 in &sorted_tok_slot[start..end] {
            let ts = ts_u32 as usize;
            let tok_idx = ts / topk;
            for n in 0..inter_dim {
                let (ag, au) = dot_gate_up(tok_idx, e, n);
                out[ts * inter_dim + n] =
                    f64_to_bf16(apply_clamped_swiglu_f64(ag, au, swiglu_limit));
            }
        }
    }
    out
}

#[expect(
    clippy::too_many_arguments,
    reason = "Shared FP64 CSR W2+weighted-combine loop across AbsVQ/MXFP4/NVFP4/QTIP/T16."
)]
pub(super) fn eval_moe_w2_combine_csr_f64(
    topk_weights: &[f32],
    unique_expert_ids: &[u32],
    csr_offsets: &[u32],
    sorted_tok_slot: &[u32],
    num_unique: usize,
    num_tokens: usize,
    topk: usize,
    latent_dim: usize,
    mut dot_w2: impl FnMut(usize, usize, usize) -> f64,
) -> Vec<u16> {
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
                acc_out[tok_idx * latent_dim + d] += wt * dot_w2(ts, e, d);
            }
        }
    }
    acc_out.into_iter().map(f64_to_bf16).collect()
}

pub(super) fn run_f64_block_ir(
    symbol: &str,
    bufs: &mut [&mut [u8]],
    scalars: &[crate::dsl::eval_block_ir::EvalScalar],
) {
    crate::dsl::eval_block_ir::eval_canonical_block_ir(
        symbol,
        bufs,
        scalars,
        crate::dsl::eval_block_ir::EvalPrecision::F64,
    )
    .unwrap_or_else(|e| panic!("eval_block_ir(F64) failed for `{symbol}`: {e}"));
}
