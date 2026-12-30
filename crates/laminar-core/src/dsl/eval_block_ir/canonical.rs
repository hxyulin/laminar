//! Cached canonical `BlockKernel` registry and launch-geometry resolver.

use std::collections::HashMap;
use std::sync::OnceLock;

use anyhow::Context as _;

use crate::dsl::{canonical::canonical_core_programs, lower_to_block_ir::try_lower_to_block_ir};

use super::{CompiledBlockKernel, EvalPrecision, EvalScalar, eval_compiled_block_ir};

fn canonical_compiled_cache() -> &'static HashMap<String, CompiledBlockKernel> {
    static CACHE: OnceLock<HashMap<String, CompiledBlockKernel>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut map = HashMap::new();
        for prog in canonical_core_programs() {
            if let Some(Ok((kernel, _))) = try_lower_to_block_ir(&prog)
                && let Ok(compiled) = CompiledBlockKernel::compile(&kernel)
            {
                map.insert(compiled.name.clone(), compiled);
            }
        }
        map
    })
}

/// Returns the cached slot-compiled [`CompiledBlockKernel`] for a canonical `BlockIr` symbol.
#[must_use]
pub fn canonical_compiled_block_kernel(symbol: &str) -> Option<&'static CompiledBlockKernel> {
    canonical_compiled_cache().get(symbol)
}

/// Resolves the exact `(grid, block)` launch geometry from `scalars` for any canonical
/// `BLOCK_IR_CANONICAL_KERNEL_NAMES` kernel.
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Maps canonical BlockIr kernel names to their runtime (grid, block) launch tuples."
)]
pub fn canonical_block_launch(
    symbol: &str,
    scalars: &[EvalScalar],
) -> Option<([u32; 3], [u32; 3])> {
    let u = |i: usize| scalars.get(i).map(|s| s.as_u32());
    match symbol {
        // Row-per-CTA 256-thread reductions
        "laminar_rmsnorm_bf16" | "laminar_add_rmsnorm_bf16" | "laminar_layernorm_bf16" => {
            Some(([u(2)?, 1, 1], [256, 1, 1]))
        }
        "laminar_post_norm_add_rmsnorm_bf16" | "laminar_embed_nvfp4_bf16" => {
            Some(([u(3)?, 1, 1], [256, 1, 1]))
        }
        // 1D elementwise & 2D/4D spatial 256-thread grids (scalars[0] = n_elems / total_out)
        "laminar_swiglu_bf16"
        | "laminar_relu2_bf16"
        | "laminar_clipped_swiglu_bf16"
        | "laminar_situ_bf16"
        | "laminar_gelu_bf16"
        | "laminar_geglu_bf16"
        | "laminar_add_inplace_bf16"
        | "laminar_scale_add_bf16"
        | "laminar_bf16_logits_scale_f32"
        | "laminar_attn_sigmoid_gate_bf16"
        | "laminar_conv2d_nchw_f32"
        | "laminar_dwconv2d_nchw_f32"
        | "laminar_maxpool2d_nchw_f32"
        | "laminar_bilinear_resize_add_nchw_f32" => {
            Some(([u(0)?.div_ceil(256), 1, 1], [256, 1, 1]))
        }
        // Row/head-per-CTA (scalars[1] = rows / n_heads)
        "laminar_add_bias_bf16"
        | "laminar_row_mean_center_bf16"
        | "laminar_delta_rule_step_bf16" => Some(([u(1)?, 1, 1], [256, 1, 1])),
        // Row/token-per-CTA 256-thread (scalars[0] = n_tokens / rows / m / n_rows / blk_size)
        "laminar_attn_res_mix_bf16"
        | "laminar_v_residual_lerp_bf16"
        | "laminar_gated_ple_mix_bf16"
        | "laminar_ssmax_q_scale_bf16"
        | "laminar_moe_gather_bf16"
        | "laminar_argmax_bf16"
        | "laminar_argmax_f32"
        | "laminar_topk_f32_i32"
        | "laminar_sample_topkp_dflash_f32"
        | "laminar_quant_act_nvfp4"
        | "laminar_quant_act_fp8_e4m3"
        | "laminar_dflash_topk_vocab"
        | "laminar_moe_router_softmax_topk"
        | "laminar_moe_router_group_topk"
        | "laminar_softmax2d_spatial_f32"
        | "laminar_mhc_pre_rmsnorm_bf16"
        | "laminar_ihc_pre_mix_bf16"
        | "laminar_ihc_post_inject_pre_mix_bf16"
        | "laminar_dfly_mtp_fusion_bf16"
        | "laminar_dfly_mtp_slot_add_bf16"
        | "laminar_dfly_slot_scale_residual_bf16"
        | "laminar_engram_gated_residual_bf16"
        | "laminar_compressed_indexer_select_topk_i32" => Some(([u(0)?, 1, 1], [256, 1, 1])),
        // Single-CTA 256-thread deterministic unique-expert CSR grouping & DFly2.1 LC ops
        "laminar_moe_csr_group_u32"
        | "laminar_dfly_lc_add_argmax_conf_bf16"
        | "laminar_dfly_lc_embed_norm_concat_bf16" => Some(([1, 1, 1], [256, 1, 1])),
        // Routed expert dense Gate+Up+SwiGLU & W1+Act
        "laminar_moe_bf16_gate_up_swiglu"
        | "laminar_moe_nvfp4_gate_up_swiglu"
        | "laminar_moe_nvfp4_pe_gate_up_swiglu"
        | "laminar_moe_mxfp4_gate_up_swiglu"
        | "laminar_moe_bf16_w1_relu2"
        | "laminar_moe_nvfp4_w1_relu2"
        | "laminar_moe_nvfp4_w1_act"
        | "laminar_moe_mxfp4_w1_act"
        | "laminar_moe_int4_g128_gate_up_swiglu_bf16" => {
            Some(([u(3)?.div_ceil(4), u(1)?, u(0)?], [128, 1, 1]))
        }
        // Routed expert dense Down+Combine
        "laminar_moe_bf16_down_combine"
        | "laminar_moe_nvfp4_w2_combine"
        | "laminar_moe_mxfp4_w2_combine"
        | "laminar_moe_nvfp4_pe_w2_combine"
        | "laminar_moe_int4_g128_down_combine_bf16" => {
            Some(([u(2)?.div_ceil(4), u(0)?, 1], [128, 1, 1]))
        }
        // CSR-grouped INT4-G128 MoE & weighted combine
        "laminar_moe_int4_g128_gate_up_swiglu_csr_bf16" => Some((
            [u(3)?.div_ceil(4), (u(0)? * u(1)?).min(u(4)?).max(1), 1],
            [128, 1, 1],
        )),
        "laminar_moe_int4_g128_down_csr_bf16" => Some((
            [u(2)?.div_ceil(4), (u(0)? * u(1)?).min(u(4)?).max(1), 1],
            [128, 1, 1],
        )),
        // 32-thread warp-per-(row, expert) router GEMM: scalars = [m, n, k], grid = [n, m, 1]
        "laminar_moe_router_gemm_bf16_f32" => Some(([u(1)?, u(0)?, 1], [32, 1, 1])),
        // 32-thread 2D FWHT256: scalars = [rows, k], grid = [k / 256, rows, 1]
        "laminar_fwht256_bf16_to_f32" | "laminar_fwht256_bf16" => {
            Some(([u(1)? / 256, u(0)?, 1], [32, 1, 1]))
        }
        // 64-thread row-per-CTA
        "laminar_mhc_sinkhorn_f32" | "laminar_quant_pack_nvfp4_b16_bf16" => {
            Some(([u(0)?, 1, 1], [64, 1, 1]))
        }
        // 128-thread token/group-per-CTA
        "laminar_moe_router_sigmoid_bias_topk"
        | "laminar_compressed_indexer_key_pool_f32"
        | "laminar_indexer_tok_k_append_f32"
        | "laminar_compressed_indexer_key_pool_rope_f32"
        | "laminar_compressed_indexer_expand_groups_i32"
        | "laminar_dfly_build_draft_idx_i32" => Some(([u(0)?, 1, 1], [128, 1, 1])),
        // mHC & stream ops: [n_tokens, num_streams, dim, ...]
        "laminar_mhc_mix_bf16"
        | "laminar_gated_stream_inject_bf16"
        | "laminar_attn_res_pack_bf16" => Some(([u(0)?, u(1)?, 1], [256, 1, 1])),
        "laminar_mhc_pre_bf16"
        | "laminar_moe_weighted_combine_bf16"
        | "laminar_moe_scatter_combine_bf16" => {
            Some(([u(2)?.div_ceil(256), u(0)?, 1], [256, 1, 1]))
        }
        "laminar_mhc_post_bf16" => Some(([u(2)?.div_ceil(256), u(1)?, u(0)?], [256, 1, 1])),
        // Conv1d & Mamba-2 SSM
        "laminar_conv1d_short_bf16" | "laminar_mamba2_conv1d_silu" => {
            Some(([u(1)?.div_ceil(256), 1, 1], [256, 1, 1]))
        }
        "laminar_conv1d_silu_batched_bf16" => Some(([u(1)?.div_ceil(256), u(0)?, 1], [256, 1, 1])),
        "laminar_mamba2_ssd_scan" => Some(([u(2)?.div_ceil(4), u(1)?, 1], [128, 1, 1])),
        "laminar_mamba_rmsnorm_gated_bf16" | "laminar_ihc_post_inject_bf16" => {
            Some(([u(1)?, u(0)?, 1], [256, 1, 1]))
        }
        // GEMMs
        "laminar_gemm_bf16" => Some(([u(1)?.div_ceil(16), u(0)?.div_ceil(16), 1], [128, 1, 1])),
        "laminar_gemv_bf16" | "laminar_lm_head_bf16_f32" | "laminar_gemv_bf16_dual_act" => {
            Some(([u(1)?.div_ceil(2), u(0)?, 1], [256, 1, 1]))
        }
        "laminar_gemv_bf16_qkv" => {
            Some(([(u(1)? + u(2)? + u(3)?).div_ceil(2), u(0)?, 1], [256, 1, 1]))
        }
        "laminar_gemm_bf16_small_n" => {
            Some(([u(1)?.div_ceil(4), u(0)?.div_ceil(2), 1], [256, 1, 1]))
        }
        "laminar_gemm_fp8_b32_ue8m0_bf16" => {
            Some(([u(1)?.div_ceil(4), u(0)?.div_ceil(8), 1], [128, 1, 1]))
        }
        "laminar_gemm_fp8_b128_bf16" => {
            let m = u(0)?;
            let n = u(1)?;
            let gx = if m == 1 {
                n.div_ceil(16)
            } else {
                n.div_ceil(4)
            };
            Some(([gx, m.div_ceil(8), 1], [128, 1, 1]))
        }
        "laminar_gemm_int4_g128_bf16" => {
            Some(([u(1)?.div_ceil(4), u(0)?.div_ceil(4), 1], [128, 1, 1]))
        }
        "laminar_bmm_strided_bf16" => {
            Some(([u(2)?.div_ceil(4), u(1)?, u(0)?.div_ceil(8)], [128, 1, 1]))
        }
        "laminar_mla_kv_rope_prep_bf16" => Some(([u(1)? + 1, u(0)?, 1], [128, 1, 1])),
        "laminar_mla_swa_topk_i32" => Some(([u(1)?.div_ceil(128), u(0)?, 1], [128, 1, 1])),
        // DFlash-2
        "laminar_dflash_attn_bf16" => Some(([u(3)?, u(1)?, 1], [128, 1, 1])),
        "laminar_dflash_conv_apply" | "laminar_dflash_pack_taps" => {
            Some(([u(1)?.div_ceil(256), u(0)?, 1], [256, 1, 1]))
        }
        "laminar_dflash_selector_score" => Some(([u(2)?, u(1)?, 1], [256, 1, 1])),
        "laminar_dflash_qk_norm_rope_kv_append" => {
            let (n_toks, n_q, n_kv, do_q) = (u(1)?, u(2)?, u(3)?, u(8)?);
            let gx = if do_q != 0 { n_q + n_kv } else { n_kv };
            Some(([gx, n_toks, 1], [64, 1, 1]))
        }
        // Attention & RoPE
        "laminar_gqa_attn_bf16" | "laminar_gqa_attn_sink_bf16" => {
            Some(([u(2)?, u(1)?, 1], [128, 1, 1]))
        }
        "laminar_gqa_attn_bf16_batched"
        | "laminar_gqa_attn_bf16_batched_indexed"
        | "laminar_sparse_kv_attn_sink_bf16"
        | "laminar_sparse_kv_attn_sink_nvfp4"
        | "laminar_compressed_indexer_group_score_f32"
        | "laminar_compressed_indexer_q_rope_f32"
        | "laminar_mla_sparse_kv_share_attn_sink_bf16" => Some(([u(1)?, u(0)?, 1], [128, 1, 1])),
        "laminar_gqa_attn_bf16_group64_batched" => Some(([u(2)?, u(0)?, 1], [256, 1, 1])),
        "laminar_gqa_attn_bf16_splitk" => Some(([u(2)?, u(1)?, u(9)?], [128, 1, 1])),
        "laminar_gqa_attn_bf16_batched_splitk" => Some(([u(1)?, u(0)?, u(8)?], [128, 1, 1])),
        "laminar_gqa_attn_nvfp4_splitk" => Some(([u(2)?, u(1)?, u(6)?], [128, 1, 1])),
        "laminar_gqa_attn_nvfp4_splitk_batched" => Some(([u(1)?, u(0)?, u(5)?], [128, 1, 1])),
        "laminar_gqa_attn_splitk_reduce" => Some(([u(1)?, u(0)?, 1], [u(2)?.max(1), 1, 1])),
        "laminar_indexer_score_bf16" => Some(([u(3)?, u(0)?, 1], [128, 1, 1])),
        "laminar_rope_interleaved_partial_bf16" => Some(([u(1)?, u(0)?, 1], [64, 1, 1])),
        "laminar_rope_kv_append_bf16"
        | "laminar_rope_partial_kv_append_bf16"
        | "laminar_qk_norm_rope_kv_append_bf16" => Some(([u(2)? + u(3)?, u(1)?, 1], [64, 1, 1])),
        "laminar_rope_kv_append_bf16_batched"
        | "laminar_rope_partial_kv_append_bf16_batched"
        | "laminar_weighted_qk_norm_rope_kv_append_bf16_batched"
        | "laminar_qk_norm_rope_kv_append_bf16_batched"
        | "laminar_qk_norm_rope_kv_append_bf16_batched_indexed" => {
            Some(([u(1)? + u(2)?, u(0)?, 1], [64, 1, 1]))
        }
        "laminar_qk_norm_kv_append_nvfp4" => {
            Some(([u(2)? + u(3)?, u(1)?, 1], [u(4)?.max(1), 1, 1]))
        }
        "laminar_qk_norm_kv_append_nvfp4_batched" => {
            Some(([u(1)? + u(2)?, u(0)?, 1], [u(3)?.max(1), 1, 1]))
        }
        _ => None,
    }
}

/// Evaluates any canonical `BlockIr` kernel via the cached slot-compiled interpreter.
///
/// # Errors
/// Returns an error if `symbol` is not a canonical `BlockIr` kernel or if execution fails.
pub fn eval_canonical_block_ir(
    symbol: &str,
    bufs: &mut [&mut [u8]],
    scalars: &[EvalScalar],
    prec: EvalPrecision,
) -> anyhow::Result<()> {
    if symbol == "laminar_rope_kv_append_bf16" {
        let u = |idx: usize| -> anyhow::Result<u32> {
            match scalars.get(idx) {
                Some(EvalScalar::U32(v)) => Ok(*v),
                _ => {
                    anyhow::bail!("laminar_rope_kv_append_bf16: missing u32 scalar at index {idx}")
                }
            }
        };
        let (pos0, n_toks, head_dim, kv_cap, is_ring) = (u(0)?, u(1)?, u(4)?, u(6)?, u(7)?);
        anyhow::ensure!(
            head_dim > 0 && head_dim.is_multiple_of(2),
            "laminar_rope_kv_append_bf16: head_dim ({head_dim}) must be positive and even"
        );
        let end = pos0.checked_add(n_toks).ok_or_else(|| {
            anyhow::anyhow!(
                "laminar_rope_kv_append_bf16: pos0 ({pos0}) + n_toks ({n_toks}) overflows u32"
            )
        })?;
        if is_ring != 0 {
            anyhow::ensure!(
                kv_cap > 0 && n_toks <= kv_cap,
                "laminar_rope_kv_append_bf16: invalid ring kv_cap={kv_cap} for n_toks={n_toks}"
            );
        } else {
            anyhow::ensure!(
                end <= kv_cap,
                "laminar_rope_kv_append_bf16: linear end ({end}) exceeds kv_cap ({kv_cap})"
            );
        }
    } else if matches!(
        symbol,
        "laminar_rope_kv_append_bf16_batched"
            | "laminar_weighted_qk_norm_rope_kv_append_bf16_batched"
    ) {
        let u = |idx: usize| -> anyhow::Result<u32> {
            match scalars.get(idx) {
                Some(EvalScalar::U32(v)) => Ok(*v),
                _ => anyhow::bail!("{symbol}: missing u32 scalar at index {idx}"),
            }
        };
        let is_weighted = symbol == "laminar_weighted_qk_norm_rope_kv_append_bf16_batched";
        let (head_dim, kv_cap, is_ring) = if is_weighted {
            (u(3)?, u(6)?, u(7)?)
        } else {
            (u(3)?, u(5)?, u(6)?)
        };
        anyhow::ensure!(
            head_dim > 0 && head_dim.is_multiple_of(2),
            "{symbol}: head_dim ({head_dim}) must be positive and even"
        );
        if is_ring != 0 {
            anyhow::ensure!(kv_cap > 0, "{symbol}: ring mode requires kv_cap > 0");
        }
    }
    let compiled = canonical_compiled_block_kernel(symbol)
        .with_context(|| format!("canonical BlockKernel `{symbol}` not found in BlockIr cache"))?;
    let (grid, block) = canonical_block_launch(symbol, scalars).with_context(|| {
        format!("cannot derive launch geometry for canonical BlockKernel `{symbol}`")
    })?;
    eval_compiled_block_ir(compiled, bufs, scalars, grid, block, prec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::lower_to_block_ir::BLOCK_IR_CANONICAL_KERNEL_NAMES;

    #[test]
    fn all_42_canonical_block_kernels_compile_into_slot_ir() {
        for name in BLOCK_IR_CANONICAL_KERNEL_NAMES {
            let compiled = canonical_compiled_block_kernel(name);
            assert!(
                compiled.is_some(),
                "canonical BlockKernel `{name}` failed to compile into CompiledBlockKernel"
            );
        }
        assert_eq!(
            canonical_compiled_cache().len(),
            BLOCK_IR_CANONICAL_KERNEL_NAMES.len()
        );
    }
}
