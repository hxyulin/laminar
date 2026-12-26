//! Canonical Apple10 Metal 4 (`__METAL_VERSION__ >= 400`, `mpp::tensor_ops::matmul2d`) fast-path
//! kernel catalog, feature flags, and exact `#[repr(C)]` parameter structs.
//!
//! Always compiled (independent of `backend-metal`) so [`crate::dsl::CanonicalBundleSpec`] and
//! downstream runtimes (e.g. Siphon) can share exact ABI structs and symbol registries across all
//! build targets.

use serde::{Deserialize, Serialize};

/// Canonical names of all 23 Apple10 Metal 4 (`mpp::tensor_ops::matmul2d`) fast-path kernels
/// emitted under `#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)`.
pub const CANONICAL_METAL4_KERNEL_NAMES: &[&str] = &[
    // FP8 E4M3 + Block-32x32 UE8M0 Neural Accelerator GEMMs (7)
    "laminar_fp8_b32_gemm_m4_64x32x64",
    "laminar_fp8_b32_gemm_m4_128x64x64",
    "laminar_fp8_b32_gemm_m4_64x32x64_rope",
    "laminar_grouped_fp8_b32_m4_64x32x64",
    "laminar_grouped_fp8_b32_m4_128x64x64",
    "laminar_fp8_b32_gate_up_swiglu_m4_64x32x64",
    "laminar_fp8_b32_gate_up_swiglu_m4_128x64x64",
    // NVFP4 E2M1 + Block-16 FP8-E4M3 Neural Accelerator GEMMs (11)
    "laminar_nvfp4_gemm_m4_64x32x64",
    "laminar_nvfp4_gemm_m4_128x64x64",
    "laminar_nvfp4_gemm_m4_64x32x64_f32",
    "laminar_nvfp4_gemm_m4_64x32x64_rope",
    "laminar_grouped_nvfp4_m4_64x32x64",
    "laminar_grouped_nvfp4_m4_128x64x64",
    "laminar_nvfp4_gate_up_swiglu_m4_64x32x64",
    "laminar_nvfp4_gate_up_swiglu_m4_128x64x64",
    "laminar_nvfp4_gemm_m4_sk4_8x16x64",
    "laminar_nvfp4_gemm_m4_sk7_8x16x64",
    "laminar_nvfp4_gemm_m4_sk14_8x16x64",
    "laminar_nvfp4_gemm_m4_alu_sk4_8x16x64",
    "laminar_nvfp4_gemm_m4_alu_sk7_8x16x64",
    "laminar_nvfp4_gemm_m4_alu_sk14_8x16x64",
    "laminar_nvfp4_gemm_m4_64x32x128_db",
    "laminar_nvfp4_gemm_m4_128x32x128_db",
    "laminar_nvfp4_gemm_m4_256x32x256_sb",
    "laminar_nvfp4_gemm_m4_256x32x256_db",
    "laminar_lm_head_nvfp4_f32_fast_m2_8",
    // Rowwise INT8 LM Head, Direct-Device BF16 Scaled GEMM, & Split-K mHC Projection (3)
    "laminar_gemm_int8_rowwise_m4_64x32x64",
    "laminar_bf16_gemm_f32_scale_m4_64x32x64",
    "laminar_mhc_proj_m4_64x32x64",
    // T16 (K=2, 3) Direct-Device-A Metal 4 Prefill (BM=16, 32, 64) (12)
    "laminar_t16_k2_gu_prefill_m4_16",
    "laminar_t16_k3_gu_prefill_m4_16",
    "laminar_t16_k2_gu_prefill_m4_32",
    "laminar_t16_k3_gu_prefill_m4_32",
    "laminar_t16_k2_gu_prefill_m4_64",
    "laminar_t16_k3_gu_prefill_m4_64",
    "laminar_t16_k2_w2_prefill_m4_16",
    "laminar_t16_k3_w2_prefill_m4_16",
    "laminar_t16_k2_w2_prefill_m4_32",
    "laminar_t16_k3_w2_prefill_m4_32",
    "laminar_t16_k2_w2_prefill_m4_64",
    "laminar_t16_k3_w2_prefill_m4_64",
    // Shared-KV NVFP4 MQA FlashAttention (hd=512, 32Q & 64Q) (2)
    "laminar_sparse_kv_attn_32q_m4_nvfp4_hd512",
    "laminar_sparse_kv_attn_64q_m4_nvfp4_hd512",
    // Dense BF16, FP8-B128, Strided BMM, and CSR INT4-G128 MoE Metal 4 Neural Accelerator GEMMs (10)
    "laminar_gemm_bf16_m4_16x32x64",
    "laminar_gemm_bf16_m4_64x32x64",
    "laminar_gemm_bf16_m4_128x64x64",
    "laminar_gemm_fp8_b128_m4_16x32x64",
    "laminar_gemm_fp8_b128_m4_64x32x64",
    "laminar_gemm_fp8_b128_m4_128x64x64",
    "laminar_gemm_fp8_b128_m4_64x32x64_db",
    "laminar_gemm_fp8_b128_m4_128x32x64_db",
    "laminar_gemm_fp8_b128_m4_256x32x128_db",
    "laminar_gemm_fp8_b128_m4_256x32x256_db",
    "laminar_gemm_fp8_b128_m4_sk8_8x16x32",
    "laminar_gemm_fp8_b128_m4_sk12_8x16x32",
    "laminar_gemm_fp8_b128_m4_sk8_ld64_8x16x64",
    "laminar_gemm_fp8_b128_m4_sk12_8x16x64",
    "laminar_bmm_strided_bf16_m4_16x32x64",
    "laminar_bmm_strided_bf16_m4_64x32x64",
    "laminar_bmm_strided_bf16_m4_64x64x64",
    "laminar_moe_int4_g128_gu_csr_m4",
    "laminar_moe_int4_g128_gu_csr_m4_32",
    "laminar_moe_int4_g128_dn_csr_m4",
    "laminar_moe_int4_g128_dn_csr_m4_32",
    "laminar_moe_int4_g128_gu_csr_m4_fast",
    "laminar_moe_int4_g128_dn_csr_m4_fast",
    "laminar_moe_int4_g128_gu_csr_m4_prefill",
    "laminar_moe_int4_g128_dn_csr_m4_prefill",
    "laminar_moe_router_gemm_m4_16x32x64",
    "laminar_moe_router_gemm_m4_64x32x64",
    "laminar_mla_sparse_kv_share_attn_sink_m4_32h",
    "laminar_mla_sparse_kv_share_attn_sink_m4_32h_fast",
    "laminar_mla_sparse_kv_share_attn_sink_m4_32h_splitk",
    "laminar_compressed_indexer_group_score_m4_prefill",
];

/// Canonical names of the 51 MSL 3.1+ companion / fast-path kernels paired with the Metal 4
/// fast paths (always available on both MSL 3.1 and Metal 4.0).
pub const CANONICAL_METAL4_AUX_KERNEL_NAMES: &[&str] = &[
    // Overflow-proof 4r_h4 FP8 GEMM (t1..t8) (8)
    "laminar_fp8_b32_gemm_4r_h4_bf16_t1",
    "laminar_fp8_b32_gemm_4r_h4_bf16_t2",
    "laminar_fp8_b32_gemm_4r_h4_bf16_t3",
    "laminar_fp8_b32_gemm_4r_h4_bf16_t4",
    "laminar_fp8_b32_gemm_4r_h4_bf16_t5",
    "laminar_fp8_b32_gemm_4r_h4_bf16_t6",
    "laminar_fp8_b32_gemm_4r_h4_bf16_t7",
    "laminar_fp8_b32_gemm_4r_h4_bf16_t8",
    // Overflow-proof 4r_h4 FP8 GEMM + Tail Interleaved RoPE (t1..t8) (8)
    "laminar_fp8_b32_gemm_4r_h4_rope_bf16_t1",
    "laminar_fp8_b32_gemm_4r_h4_rope_bf16_t2",
    "laminar_fp8_b32_gemm_4r_h4_rope_bf16_t3",
    "laminar_fp8_b32_gemm_4r_h4_rope_bf16_t4",
    "laminar_fp8_b32_gemm_4r_h4_rope_bf16_t5",
    "laminar_fp8_b32_gemm_4r_h4_rope_bf16_t6",
    "laminar_fp8_b32_gemm_4r_h4_rope_bf16_t7",
    "laminar_fp8_b32_gemm_4r_h4_rope_bf16_t8",
    // Overflow-proof 4r_h4 Grouped FP8 GEMM (t1..t8) (8)
    "laminar_grouped_fp8_4r_h4_bf16_t1",
    "laminar_grouped_fp8_4r_h4_bf16_t2",
    "laminar_grouped_fp8_4r_h4_bf16_t3",
    "laminar_grouped_fp8_4r_h4_bf16_t4",
    "laminar_grouped_fp8_4r_h4_bf16_t5",
    "laminar_grouped_fp8_4r_h4_bf16_t6",
    "laminar_grouped_fp8_4r_h4_bf16_t7",
    "laminar_grouped_fp8_4r_h4_bf16_t8",
    // Overflow-proof 2r_h4 FP8 Gate+Up+SwiGLU (t1..t8) (8)
    "laminar_fp8_gate_up_swiglu_2r_h4_bf16_t1",
    "laminar_fp8_gate_up_swiglu_2r_h4_bf16_t2",
    "laminar_fp8_gate_up_swiglu_2r_h4_bf16_t3",
    "laminar_fp8_gate_up_swiglu_2r_h4_bf16_t4",
    "laminar_fp8_gate_up_swiglu_2r_h4_bf16_t5",
    "laminar_fp8_gate_up_swiglu_2r_h4_bf16_t6",
    "laminar_fp8_gate_up_swiglu_2r_h4_bf16_t7",
    "laminar_fp8_gate_up_swiglu_2r_h4_bf16_t8",
    // Fused T=1 4r_h4 Rowwise INT8 GEMV + F32 Base Logits Add + t1..t8 Rowwise INT8 GEMM (9)
    "laminar_gemv_int8_rowwise_add_base_f32",
    "laminar_gemv_int8_rowwise_t8_f32_t1",
    "laminar_gemv_int8_rowwise_t8_f32_t2",
    "laminar_gemv_int8_rowwise_t8_f32_t3",
    "laminar_gemv_int8_rowwise_t8_f32_t4",
    "laminar_gemv_int8_rowwise_t8_f32_t5",
    "laminar_gemv_int8_rowwise_t8_f32_t6",
    "laminar_gemv_int8_rowwise_t8_f32_t7",
    "laminar_gemv_int8_rowwise_t8_f32_t8",
    // Specialized BF16 GEMM -> F32 * scale (t1..t8) (8)
    "laminar_bf16_gemm_f32_scale_fast_t1",
    "laminar_bf16_gemm_f32_scale_fast_t2",
    "laminar_bf16_gemm_f32_scale_fast_t3",
    "laminar_bf16_gemm_f32_scale_fast_t4",
    "laminar_bf16_gemm_f32_scale_fast_t5",
    "laminar_bf16_gemm_f32_scale_fast_t6",
    "laminar_bf16_gemm_f32_scale_fast_t7",
    "laminar_bf16_gemm_f32_scale_fast_t8",
    // High-throughput TG-LUT NVFP4 GEMM (bf16, f32, rope, grouped, gate_up_swiglu; t1..t8) (40)
    "laminar_nvfp4_gemm_4r_h4_bf16_t1",
    "laminar_nvfp4_gemm_4r_h4_bf16_t2",
    "laminar_nvfp4_gemm_4r_h4_bf16_t3",
    "laminar_nvfp4_gemm_4r_h4_bf16_t4",
    "laminar_nvfp4_gemm_4r_h4_bf16_t5",
    "laminar_nvfp4_gemm_4r_h4_bf16_t6",
    "laminar_nvfp4_gemm_4r_h4_bf16_t7",
    "laminar_nvfp4_gemm_4r_h4_bf16_t8",
    "laminar_nvfp4_gemm_4r_h4_f32_t1",
    "laminar_nvfp4_gemm_4r_h4_f32_t2",
    "laminar_nvfp4_gemm_4r_h4_f32_t3",
    "laminar_nvfp4_gemm_4r_h4_f32_t4",
    "laminar_nvfp4_gemm_4r_h4_f32_t5",
    "laminar_nvfp4_gemm_4r_h4_f32_t6",
    "laminar_nvfp4_gemm_4r_h4_f32_t7",
    "laminar_nvfp4_gemm_4r_h4_f32_t8",
    "laminar_nvfp4_gemm_4r_h4_rope_bf16_t1",
    "laminar_nvfp4_gemm_4r_h4_rope_bf16_t2",
    "laminar_nvfp4_gemm_4r_h4_rope_bf16_t3",
    "laminar_nvfp4_gemm_4r_h4_rope_bf16_t4",
    "laminar_nvfp4_gemm_4r_h4_rope_bf16_t5",
    "laminar_nvfp4_gemm_4r_h4_rope_bf16_t6",
    "laminar_nvfp4_gemm_4r_h4_rope_bf16_t7",
    "laminar_nvfp4_gemm_4r_h4_rope_bf16_t8",
    "laminar_grouped_nvfp4_4r_h4_bf16_t1",
    "laminar_grouped_nvfp4_4r_h4_bf16_t2",
    "laminar_grouped_nvfp4_4r_h4_bf16_t3",
    "laminar_grouped_nvfp4_4r_h4_bf16_t4",
    "laminar_grouped_nvfp4_4r_h4_bf16_t5",
    "laminar_grouped_nvfp4_4r_h4_bf16_t6",
    "laminar_grouped_nvfp4_4r_h4_bf16_t7",
    "laminar_grouped_nvfp4_4r_h4_bf16_t8",
    "laminar_nvfp4_gate_up_swiglu_2r_h4_bf16_t1",
    "laminar_nvfp4_gate_up_swiglu_2r_h4_bf16_t2",
    "laminar_nvfp4_gate_up_swiglu_2r_h4_bf16_t3",
    "laminar_nvfp4_gate_up_swiglu_2r_h4_bf16_t4",
    "laminar_nvfp4_gate_up_swiglu_2r_h4_bf16_t5",
    "laminar_nvfp4_gate_up_swiglu_2r_h4_bf16_t6",
    "laminar_nvfp4_gate_up_swiglu_2r_h4_bf16_t7",
    "laminar_nvfp4_gate_up_swiglu_2r_h4_bf16_t8",
    // Zero-TGEMEM Apple10 NVFP4 fast decode (M=1) & 2-phase split-X verify (M=2..8) (14)
    "laminar_nvfp4_gemm_fast_u4_16l1r_t1",
    "laminar_nvfp4_gemm_fast_u2_16l1r_t1",
    "laminar_nvfp4_gemm_fast_32l4r_t2",
    "laminar_nvfp4_gemm_fast_32l4r_t3",
    "laminar_nvfp4_gemm_fast_32l4r_t4",
    "laminar_nvfp4_gemm_fast_32l4r_t5",
    "laminar_nvfp4_gemm_fast_32l4r_t6",
    "laminar_nvfp4_gemm_fast_32l2r_t2",
    "laminar_nvfp4_gemm_fast_32l2r_t3",
    "laminar_nvfp4_gemm_fast_32l2r_t4",
    "laminar_nvfp4_gemm_fast_32l2r_t5",
    "laminar_nvfp4_gemm_fast_32l2r_t6",
    "laminar_nvfp4_gemm_fast_32l2r_t7",
    "laminar_nvfp4_gemm_fast_32l2r_t8",
    // Zero-FP4-LUT ALU NVFP4 M=1..6 fast paths (6)
    "laminar_nvfp4_gemm_alu_32l1r_32_t1",
    "laminar_nvfp4_gemm_alu_coop64_2r_t2",
    "laminar_nvfp4_gemm_alu_coop64_2r_t3",
    "laminar_nvfp4_gemm_alu_coop64_2r_t4",
    "laminar_nvfp4_gemm_alu_coop64_2r_t5",
    "laminar_nvfp4_gemm_alu_coop64_2r_t6",
    "laminar_lm_head_nvfp4_f32_fast_m1",
    // Shared-KV NVFP4 LUT Attention (hd=512, 1Q & 2Q low-batch fast paths) (2)
    "laminar_sparse_kv_attn_1q_lut_nvfp4_hd512",
    "laminar_sparse_kv_attn_2q_lut_nvfp4_hd512",
    // Split-K mHC Row Sum-Squares Companion (1)
    "laminar_mhc_row_sumsq_bf16",
    // T16 Multi-Bucket Prefill Companions (6)
    "laminar_t16_gather_x_sorted_bf16",
    "laminar_t16_k2_gu_prefill_sc_r2",
    "laminar_t16_k3_gu_prefill_sc_r2",
    "laminar_t16_k2_w2_prefill_ep_r4",
    "laminar_t16_k3_w2_prefill_ep_r4",
    "laminar_t16_slot_combine_bf16",
    // T16 Quad-LUT Verify (T=1..11, BF16 & F16 inputs) + BF16->F16 FWHT-256 (9)
    "laminar_t16_k2_gu_verify_quad_r2",
    "laminar_t16_k3_gu_verify_quad_r2",
    "laminar_t16_k2_w2_ep_verify_quad_r4",
    "laminar_t16_k3_w2_ep_verify_quad_r4",
    "laminar_t16_k2_gu_verify_quad_r2_f16",
    "laminar_t16_k3_gu_verify_quad_r2_f16",
    "laminar_t16_k2_w2_ep_verify_quad_r4_f16",
    "laminar_t16_k3_w2_ep_verify_quad_r4_f16",
    "laminar_fwht256_bf16_to_f16",
    // Macro-Fused mHC Post+Pre+RMSNorm & WKV Norm+RoPE+NVFP4 SWA (2)
    "laminar_mhc_post_and_pre_rmsnorm_hc4_bf16",
    "laminar_wkv_norm_rope_swa_nvfp4_hd512",
    // Dense BF16, FP8-B128, Strided BMM, and INT4-G128 MoE zero-TGEMEM M=1..8 companions (25)
    "laminar_gemm_bf16_fast_1r_128b",
    "laminar_gemm_bf16_fast_2r_128b",
    "laminar_gemm_bf16_fast_4r_128b",
    "laminar_gemm_bf16_fast_coop_1r",
    "laminar_gemm_bf16_fast_t2",
    "laminar_gemm_bf16_fast_t3",
    "laminar_gemm_bf16_fast_t4",
    "laminar_gemm_bf16_fast_t5",
    "laminar_gemm_bf16_fast_t6",
    "laminar_gemm_bf16_fast_t7",
    "laminar_gemm_bf16_fast_t8",
    "laminar_gemm_bf16_fast_16l2r_t2",
    "laminar_gemm_bf16_fast_16l2r_t3",
    "laminar_gemm_bf16_fast_16l2r_t4",
    "laminar_gemm_bf16_fast_16l2r_t5",
    "laminar_gemm_bf16_fast_16l2r_t6",
    "laminar_gemm_bf16_fast_16l2r_t7",
    "laminar_gemm_bf16_fast_16l2r_t8",
    "laminar_gemm_fp8_b128_fast_2r_u4",
    "laminar_gemm_fp8_b128_fast_4r_u4",
    "laminar_gemm_fp8_b128_fast_2r_u4_256",
    "laminar_gemm_fp8_b128_fast_2r_u2",
    "laminar_gemm_fp8_b128_fast_2r_u2_256",
    "laminar_gemm_fp8_b128_fast_t2",
    "laminar_gemm_fp8_b128_fast_t3",
    "laminar_gemm_fp8_b128_fast_t4",
    "laminar_gemm_fp8_b128_fast_t5",
    "laminar_gemm_fp8_b128_fast_t6",
    "laminar_gemm_fp8_b128_fast_t7",
    "laminar_gemm_fp8_b128_fast_t8",
    "laminar_gemm_fp8_b128_fast_u4_t2",
    "laminar_gemm_fp8_b128_fast_u4_t3",
    "laminar_gemm_fp8_b128_fast_u4_t4",
    "laminar_gemm_fp8_b128_fast_u4_t5",
    "laminar_gemm_fp8_b128_fast_u4_t6",
    "laminar_gemm_fp8_b128_fast_u4_t7",
    "laminar_gemm_fp8_b128_fast_u4_t8",
    "laminar_gemm_fp8_b128_fast_u4_16l1r_t2",
    "laminar_gemm_fp8_b128_fast_u4_16l1r_t3",
    "laminar_gemm_fp8_b128_fast_u4_16l1r_t4",
    "laminar_gemm_fp8_b128_fast_u4_16l1r_t5",
    "laminar_gemm_fp8_b128_fast_u4_16l1r_t6",
    "laminar_gemm_fp8_b128_fast_u4_16l1r_t7",
    "laminar_gemm_fp8_b128_fast_u4_16l1r_t8",
    "laminar_gemm_fp8_b128_fast_u4_8l1r_t2",
    "laminar_gemm_fp8_b128_fast_u4_8l1r_t3",
    "laminar_gemm_fp8_b128_fast_u4_8l1r_t4",
    "laminar_gemm_fp8_b128_fast_u4_8l1r_t5",
    "laminar_gemm_fp8_b128_fast_u4_8l1r_t6",
    "laminar_gemm_fp8_b128_fast_u4_8l1r_t7",
    "laminar_gemm_fp8_b128_fast_u4_8l1r_t8",
    // Zero-LUT ALU FP8-B128 M=1..8 decode/verify fast paths (19)
    "laminar_gemm_fp8_b128_alu_32l2r_256_t1",
    "laminar_gemm_fp8_b128_alu_32l1r_32_t1",
    "laminar_gemm_fp8_b128_alu_16l1r_t2",
    "laminar_gemm_fp8_b128_alu_16l1r_t3",
    "laminar_gemm_fp8_b128_alu_16l1r_t4",
    "laminar_gemm_fp8_b128_alu_16l1r_t5",
    "laminar_gemm_fp8_b128_alu_16l1r_t6",
    "laminar_gemm_fp8_b128_alu_16l1r_t7",
    "laminar_gemm_fp8_b128_alu_16l1r_t8",
    "laminar_gemm_fp8_b128_alu_8l1r_t4",
    "laminar_gemm_fp8_b128_alu_8l1r_t5",
    "laminar_gemm_fp8_b128_alu_8l1r_t6",
    "laminar_gemm_fp8_b128_alu_8l1r_t7",
    "laminar_gemm_fp8_b128_alu_8l1r_t8",
    "laminar_gemm_fp8_b128_alu_coop64_t2",
    "laminar_gemm_fp8_b128_alu_coop64_t3",
    "laminar_gemm_fp8_b128_alu_coop64_t4",
    "laminar_gemm_fp8_b128_alu_coop64_t5",
    "laminar_gemm_fp8_b128_alu_coop64_t6",
    "laminar_gemm_int4_g128_fast_u4_16l",
    "laminar_gemm_int4_g128_fast_u4_4l",
    "laminar_gemm_int4_g128_fast_u4_coop",
    "laminar_gemm_int4_g128_fast_u4_m8",
    "laminar_bmm_strided_bf16_fast_m1_2r_128b",
    "laminar_bmm_strided_bf16_fast_2r",
    "laminar_bmm_strided_bf16_fast_128b_t2",
    "laminar_bmm_strided_bf16_fast_128b_t3",
    "laminar_bmm_strided_bf16_fast_128b_t4",
    "laminar_bmm_strided_bf16_fast_128b_t5",
    "laminar_bmm_strided_bf16_fast_128b_t6",
    "laminar_bmm_strided_bf16_fast_128b_t7",
    "laminar_bmm_strided_bf16_fast_128b_t8",
    "laminar_bmm_strided_bf16_fast_128b_8l2r_t2",
    "laminar_bmm_strided_bf16_fast_128b_8l2r_t3",
    "laminar_bmm_strided_bf16_fast_128b_8l2r_t4",
    "laminar_bmm_strided_bf16_fast_128b_8l2r_t5",
    "laminar_bmm_strided_bf16_fast_128b_8l2r_t6",
    "laminar_bmm_strided_bf16_fast_128b_8l2r_t7",
    "laminar_bmm_strided_bf16_fast_128b_8l2r_t8",
    "laminar_moe_int4_g128_gu_fast_2r_u2",
    "laminar_moe_int4_g128_gu_fast_u4_16l",
    "laminar_moe_int4_g128_dn_per_exp_u4_16l_2r",
    "laminar_moe_weighted_combine_fast_bf4",
    "laminar_moe_int4_g128_dn_fast_2r_u2",
    "laminar_moe_int4_g128_gu_csr_fast_u2",
    "laminar_moe_int4_g128_gu_csr_fast_u4_16l",
    "laminar_moe_int4_g128_dn_csr_fast_u2",
    "laminar_moe_int4_g128_dn_csr_fast_u4_16l",
    // Zero-spill INT4-G128 MoE M=1 single-stage combine & M=2..8 CSR fast paths (10)
    "laminar_moe_int4_g128_gu_m1_fast_u4_16l",
    "laminar_moe_int4_g128_gu_m1_fast_u2_16l",
    "laminar_moe_int4_g128_dn_combine_fast_s16_2r_u4",
    "laminar_moe_int4_g128_dn_combine_fast_s16_2r_u2",
    "laminar_moe_int4_g128_dn_combine_fast_s8_2r_u4",
    "laminar_moe_int4_g128_dn_combine_fast_s8_2r_u2",
    "laminar_moe_int4_g128_gu_csr_zspill_u4_16l",
    "laminar_moe_int4_g128_gu_csr_zspill_u2_16l",
    "laminar_moe_int4_g128_dn_csr_zspill_u4_16l_2r",
    "laminar_moe_int4_g128_dn_csr_zspill_u2_16l_2r",
    // MLA Shared-KV SIMD-1Q/Split-4, SwiGLU/Add, Parallel DFly LC, Router GEMM, Top-K, RMSNorm & iHC (17)
    "laminar_mla_sparse_kv_share_attn_sink_fast_1q",
    "laminar_mla_sparse_kv_share_attn_sink_fast_split4",
    "laminar_swiglu_bf16_fast_bf4",
    "laminar_add_inplace_bf16_fast_bf4",
    "laminar_dfly_lc_add_argmax_part_bf4",
    "laminar_dfly_lc_add_argmax_reduce_conf_bf4",
    "laminar_moe_router_gemm_fast_coop_1r",
    "laminar_moe_router_gemm_fast_t2",
    "laminar_moe_router_gemm_fast_t3",
    "laminar_moe_router_gemm_fast_t4",
    "laminar_moe_router_gemm_fast_t5",
    "laminar_moe_router_gemm_fast_t6",
    "laminar_moe_router_gemm_fast_t7",
    "laminar_moe_router_gemm_fast_t8",
    "laminar_moe_router_group_topk_fast",
    "laminar_moe_csr_group_u32_fast",
    "laminar_rmsnorm_bf16_fast_bf4",
    "laminar_ihc_post_inject_pre_mix_bf16_fast_f4",
    "laminar_compressed_indexer_group_score_fast_f4",
    // Hy4.1 Engram, Indexer Key Pool, MLA KV+Q RoPE Prep, Fused iHC+RMSNorm & DFly fast paths (9)
    "laminar_engram_gated_residual_bf16_fast",
    "laminar_compressed_indexer_key_pool_rope_f32_fast",
    "laminar_mla_kv_rope_prep_bf16_fast_h1",
    "laminar_mla_kv_rope_prep_bf16_fast_h4",
    "laminar_ihc_post_inject_pre_mix_rmsnorm_bf16_fast_f4",
    "laminar_ihc_post_inject_pre_mix_rmsnorm_split_s1_f4",
    "laminar_ihc_post_inject_pre_mix_rmsnorm_split_s2_f4",
    "laminar_dfly_lc_embed_norm_concat_bf16_fast_bf4",
    "laminar_rmsnorm_add_inplace_bf16_fast_bf4",
    "laminar_mla_splitk_reduce_bf16",
    "laminar_argmax_f32_fast_f4",
    // Decode fusion, high-BW M=1 MoE DN+Combine, compressed indexer, and DFly2.1 fast paths (10)
    "laminar_moe_int4_g128_dn_combine_fast_m1",
    "laminar_ihc_post_inject_add_pre_mix_rmsnorm_bf16_fast_f4",
    "laminar_ihc_post_inject_add_pre_mix_rmsnorm_split_s1_f4",
    "laminar_ihc_post_inject_add_pre_mix_rmsnorm_split_s2_f4",
    "laminar_indexer_rmsnorm_tok_k_append_f32_fast",
    "laminar_compressed_indexer_q_rope_f32_fast",
    "laminar_compressed_indexer_select_expand_topk_i32_fast",
    "laminar_dfly_mtp_fusion_bf16_fast_bf4",
    "laminar_dfly_mtp_slot_add_bf16_fast_bf4",
    "laminar_dfly_build_draft_idx_i32_fast_i4",
    // Prefill / long-context indexer & grouped router MSL 3.1+ companions (2)
    "laminar_compressed_indexer_group_score_fast_m2_8",
    "laminar_moe_router_group_topk_grouped_fast",
];

/// Feature toggles selecting which Apple10 Metal 4 and MSL 3.1+ fast-path families are emitted
/// into a Metal TU.
#[expect(
    clippy::struct_excessive_bools,
    reason = "Orthogonal Metal 4 / MSL 3.1+ fast-path families map 1-to-1 onto emitted shader sections."
)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Metal4FastPathFlags {
    /// FP8 E4M3 + block-32x32 UE8M0 Neural Accelerator GEMM, grouped GEMM, and fused Gate+Up+SwiGLU
    /// (`64x32x64` & `128x64x64`).
    pub fp8_b32: bool,
    /// Overflow-proof MSL 3.1+ `4r_h4` / `2r_h4` FP8 GEMM (`t1..t8`), fused `4r_h4_rope` (`t1..t8`),
    /// grouped `4r_h4` (`t1..t8`), and Gate+Up+SwiGLU `2r_h4` (`t1..t8`).
    pub fp8_4r_h4: bool,
    /// High-throughput TG-LUT `4r`/`2r` NVFP4 (`t1..t8`, BF16/F32/RoPE/grouped/Gate+Up+SwiGLU)
    /// and Apple10 Metal 4 NVFP4 `matmul2d` (`64x32x64` & `128x64x64`) fast paths.
    pub nvfp4_fast: bool,
    /// Rowwise INT8 LM head GEMM (`64x32x64` Metal 4) + fused T=1 `4r_h4` INT8 GEMV + F32 base add.
    pub int8_rowwise: bool,
    /// Direct-device BF16 `f32`-scaled GEMM (`64x32x64`, zero TG memory).
    pub bf16_scale: bool,
    /// Direct-device Split-K BF16 mHC projection (`64x32x64`) + row sum-squares companion kernel.
    pub mhc_proj: bool,
    /// `T16` (`K=2, 3`) `8 KiB` Pair-LUT multi-bucket prefill (gather, scalar `bc=1..4`,
    /// Direct-Device-A Metal 4 `BM=16/32/64`, and vectorized top-K slot combine).
    pub t16_prefill: bool,
    /// `T16` (`K=2, 3`) `"T16Q"` Quad-LUT verify fast paths (`T=1..11`, `R=2` Gate+Up & `R=4` EP
    /// W2, both `bf16` and `f16` activation inputs) + `laminar_fwht256_bf16_to_f16`.
    pub t16_verify: bool,
    /// Macro-fused MSL 3.1+ `mhc_post_and_pre_rmsnorm_hc4_bf16` & `wkv_norm_rope_swa_nvfp4_hd512`.
    pub macro_fused: bool,
    /// Shared-KV NVFP4 MQA FlashAttention (`hd=512`, `32Q` and `64Q` tiles, with optional fused
    /// inverse tail RoPE epilogue).
    pub sparse_kv_attn_nvfp4_hd512: bool,
    /// Lean dense BF16 GEMV/GEMM (`1r`/`2r`/`4r`/`coop`, `t2..t8`) + Metal 4 `matmul2d`
    /// (`16x32x64`, `64x32x64`, `128x64x64`) fast paths without MoE/MLA/Hy4.1 kernels.
    #[serde(default)]
    pub dense_bf16_fast: bool,
    /// Zero-TGEMEM `M=1..8` GEMV/MoE + Metal 4 `matmul2d` prefill fast paths for Dense BF16,
    /// FP8-B128, Strided BF16 BMM, and INT4-G128 MoE.
    pub dense_moe_fast: bool,
}

impl Metal4FastPathFlags {
    /// All Apple10 Metal 4 and MSL 3.1+ fast-path families enabled.
    #[must_use]
    pub const fn all() -> Self {
        Self {
            fp8_b32: true,
            fp8_4r_h4: true,
            nvfp4_fast: true,
            int8_rowwise: true,
            bf16_scale: true,
            mhc_proj: true,
            t16_prefill: true,
            t16_verify: true,
            macro_fused: true,
            sparse_kv_attn_nvfp4_hd512: true,
            dense_bf16_fast: true,
            dense_moe_fast: true,
        }
    }

    /// Returns `true` if no fast-path family is enabled.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        !(self.fp8_b32
            || self.fp8_4r_h4
            || self.nvfp4_fast
            || self.int8_rowwise
            || self.bf16_scale
            || self.mhc_proj
            || self.t16_prefill
            || self.t16_verify
            || self.macro_fused
            || self.sparse_kv_attn_nvfp4_hd512
            || self.dense_bf16_fast
            || self.dense_moe_fast)
    }

    /// Returns the ordered list of Metal 4 (`mpp::tensor_ops::matmul2d`) kernel names selected.
    #[expect(
        clippy::too_many_lines,
        reason = "Lists all orthogonal Apple10 Metal 4 kernel symbols selected by flags."
    )]
    #[must_use]
    pub fn selected_metal4_kernel_names(self) -> Vec<&'static str> {
        let mut names = Vec::with_capacity(CANONICAL_METAL4_KERNEL_NAMES.len());
        if self.fp8_b32 {
            names.extend_from_slice(&[
                "laminar_fp8_b32_gemm_m4_64x32x64",
                "laminar_fp8_b32_gemm_m4_128x64x64",
                "laminar_fp8_b32_gemm_m4_64x32x64_rope",
                "laminar_grouped_fp8_b32_m4_64x32x64",
                "laminar_grouped_fp8_b32_m4_128x64x64",
                "laminar_fp8_b32_gate_up_swiglu_m4_64x32x64",
                "laminar_fp8_b32_gate_up_swiglu_m4_128x64x64",
            ]);
        }
        if self.nvfp4_fast {
            names.extend_from_slice(&[
                "laminar_nvfp4_gemm_m4_64x32x64",
                "laminar_nvfp4_gemm_m4_128x64x64",
                "laminar_nvfp4_gemm_m4_64x32x64_f32",
                "laminar_nvfp4_gemm_m4_64x32x64_rope",
                "laminar_grouped_nvfp4_m4_64x32x64",
                "laminar_grouped_nvfp4_m4_128x64x64",
                "laminar_nvfp4_gate_up_swiglu_m4_64x32x64",
                "laminar_nvfp4_gate_up_swiglu_m4_128x64x64",
                "laminar_nvfp4_gemm_m4_sk4_8x16x64",
                "laminar_nvfp4_gemm_m4_sk7_8x16x64",
                "laminar_nvfp4_gemm_m4_sk14_8x16x64",
                "laminar_nvfp4_gemm_m4_alu_sk4_8x16x64",
                "laminar_nvfp4_gemm_m4_alu_sk7_8x16x64",
                "laminar_nvfp4_gemm_m4_alu_sk14_8x16x64",
                "laminar_nvfp4_gemm_m4_64x32x128_db",
                "laminar_nvfp4_gemm_m4_128x32x128_db",
                "laminar_nvfp4_gemm_m4_256x32x256_sb",
                "laminar_nvfp4_gemm_m4_256x32x256_db",
                "laminar_lm_head_nvfp4_f32_fast_m2_8",
            ]);
        }
        if self.int8_rowwise {
            names.push("laminar_gemm_int8_rowwise_m4_64x32x64");
        }
        if self.bf16_scale {
            names.push("laminar_bf16_gemm_f32_scale_m4_64x32x64");
        }
        if self.mhc_proj {
            names.push("laminar_mhc_proj_m4_64x32x64");
        }
        if self.t16_prefill {
            names.extend_from_slice(&[
                "laminar_t16_k2_gu_prefill_m4_16",
                "laminar_t16_k3_gu_prefill_m4_16",
                "laminar_t16_k2_gu_prefill_m4_32",
                "laminar_t16_k3_gu_prefill_m4_32",
                "laminar_t16_k2_gu_prefill_m4_64",
                "laminar_t16_k3_gu_prefill_m4_64",
                "laminar_t16_k2_w2_prefill_m4_16",
                "laminar_t16_k3_w2_prefill_m4_16",
                "laminar_t16_k2_w2_prefill_m4_32",
                "laminar_t16_k3_w2_prefill_m4_32",
                "laminar_t16_k2_w2_prefill_m4_64",
                "laminar_t16_k3_w2_prefill_m4_64",
            ]);
        }
        if self.sparse_kv_attn_nvfp4_hd512 {
            names.extend_from_slice(&[
                "laminar_sparse_kv_attn_32q_m4_nvfp4_hd512",
                "laminar_sparse_kv_attn_64q_m4_nvfp4_hd512",
            ]);
        }
        if self.dense_bf16_fast || self.dense_moe_fast {
            names.extend_from_slice(&[
                "laminar_gemm_bf16_m4_16x32x64",
                "laminar_gemm_bf16_m4_64x32x64",
                "laminar_gemm_bf16_m4_128x64x64",
            ]);
        }
        if self.dense_moe_fast {
            names.extend_from_slice(&[
                "laminar_gemm_fp8_b128_m4_16x32x64",
                "laminar_gemm_fp8_b128_m4_64x32x64",
                "laminar_gemm_fp8_b128_m4_128x64x64",
                "laminar_gemm_fp8_b128_m4_64x32x64_db",
                "laminar_gemm_fp8_b128_m4_128x32x64_db",
                "laminar_gemm_fp8_b128_m4_256x32x128_db",
                "laminar_gemm_fp8_b128_m4_256x32x256_db",
                "laminar_gemm_fp8_b128_m4_sk8_8x16x32",
                "laminar_gemm_fp8_b128_m4_sk12_8x16x32",
                "laminar_gemm_fp8_b128_m4_sk8_ld64_8x16x64",
                "laminar_gemm_fp8_b128_m4_sk12_8x16x64",
                "laminar_bmm_strided_bf16_m4_16x32x64",
                "laminar_bmm_strided_bf16_m4_64x32x64",
                "laminar_bmm_strided_bf16_m4_64x64x64",
                "laminar_moe_int4_g128_gu_csr_m4",
                "laminar_moe_int4_g128_gu_csr_m4_32",
                "laminar_moe_int4_g128_dn_csr_m4",
                "laminar_moe_int4_g128_dn_csr_m4_32",
                "laminar_moe_int4_g128_gu_csr_m4_fast",
                "laminar_moe_int4_g128_dn_csr_m4_fast",
                "laminar_moe_int4_g128_gu_csr_m4_prefill",
                "laminar_moe_int4_g128_dn_csr_m4_prefill",
                "laminar_moe_router_gemm_m4_16x32x64",
                "laminar_moe_router_gemm_m4_64x32x64",
                "laminar_mla_sparse_kv_share_attn_sink_m4_32h",
                "laminar_mla_sparse_kv_share_attn_sink_m4_32h_fast",
                "laminar_mla_sparse_kv_share_attn_sink_m4_32h_splitk",
                "laminar_compressed_indexer_group_score_m4_prefill",
            ]);
        }
        names
    }

    /// Returns the ordered list of MSL 3.1+ companion kernel names selected.
    #[expect(
        clippy::too_many_lines,
        reason = "Lists all orthogonal MSL 3.1+ companion kernel symbols selected by flags."
    )]
    #[must_use]
    pub fn selected_aux_kernel_names(self) -> Vec<&'static str> {
        let mut names = Vec::with_capacity(CANONICAL_METAL4_AUX_KERNEL_NAMES.len());
        if self.fp8_4r_h4 {
            names.extend_from_slice(&[
                "laminar_fp8_b32_gemm_4r_h4_bf16_t1",
                "laminar_fp8_b32_gemm_4r_h4_bf16_t2",
                "laminar_fp8_b32_gemm_4r_h4_bf16_t3",
                "laminar_fp8_b32_gemm_4r_h4_bf16_t4",
                "laminar_fp8_b32_gemm_4r_h4_bf16_t5",
                "laminar_fp8_b32_gemm_4r_h4_bf16_t6",
                "laminar_fp8_b32_gemm_4r_h4_bf16_t7",
                "laminar_fp8_b32_gemm_4r_h4_bf16_t8",
                "laminar_fp8_b32_gemm_4r_h4_rope_bf16_t1",
                "laminar_fp8_b32_gemm_4r_h4_rope_bf16_t2",
                "laminar_fp8_b32_gemm_4r_h4_rope_bf16_t3",
                "laminar_fp8_b32_gemm_4r_h4_rope_bf16_t4",
                "laminar_fp8_b32_gemm_4r_h4_rope_bf16_t5",
                "laminar_fp8_b32_gemm_4r_h4_rope_bf16_t6",
                "laminar_fp8_b32_gemm_4r_h4_rope_bf16_t7",
                "laminar_fp8_b32_gemm_4r_h4_rope_bf16_t8",
                "laminar_grouped_fp8_4r_h4_bf16_t1",
                "laminar_grouped_fp8_4r_h4_bf16_t2",
                "laminar_grouped_fp8_4r_h4_bf16_t3",
                "laminar_grouped_fp8_4r_h4_bf16_t4",
                "laminar_grouped_fp8_4r_h4_bf16_t5",
                "laminar_grouped_fp8_4r_h4_bf16_t6",
                "laminar_grouped_fp8_4r_h4_bf16_t7",
                "laminar_grouped_fp8_4r_h4_bf16_t8",
                "laminar_fp8_gate_up_swiglu_2r_h4_bf16_t1",
                "laminar_fp8_gate_up_swiglu_2r_h4_bf16_t2",
                "laminar_fp8_gate_up_swiglu_2r_h4_bf16_t3",
                "laminar_fp8_gate_up_swiglu_2r_h4_bf16_t4",
                "laminar_fp8_gate_up_swiglu_2r_h4_bf16_t5",
                "laminar_fp8_gate_up_swiglu_2r_h4_bf16_t6",
                "laminar_fp8_gate_up_swiglu_2r_h4_bf16_t7",
                "laminar_fp8_gate_up_swiglu_2r_h4_bf16_t8",
            ]);
        }
        if self.int8_rowwise {
            names.extend_from_slice(&[
                "laminar_gemv_int8_rowwise_add_base_f32",
                "laminar_gemv_int8_rowwise_t8_f32_t1",
                "laminar_gemv_int8_rowwise_t8_f32_t2",
                "laminar_gemv_int8_rowwise_t8_f32_t3",
                "laminar_gemv_int8_rowwise_t8_f32_t4",
                "laminar_gemv_int8_rowwise_t8_f32_t5",
                "laminar_gemv_int8_rowwise_t8_f32_t6",
                "laminar_gemv_int8_rowwise_t8_f32_t7",
                "laminar_gemv_int8_rowwise_t8_f32_t8",
            ]);
        }
        if self.bf16_scale {
            names.extend_from_slice(&[
                "laminar_bf16_gemm_f32_scale_fast_t1",
                "laminar_bf16_gemm_f32_scale_fast_t2",
                "laminar_bf16_gemm_f32_scale_fast_t3",
                "laminar_bf16_gemm_f32_scale_fast_t4",
                "laminar_bf16_gemm_f32_scale_fast_t5",
                "laminar_bf16_gemm_f32_scale_fast_t6",
                "laminar_bf16_gemm_f32_scale_fast_t7",
                "laminar_bf16_gemm_f32_scale_fast_t8",
            ]);
        }
        if self.nvfp4_fast {
            names.extend_from_slice(&[
                "laminar_nvfp4_gemm_4r_h4_bf16_t1",
                "laminar_nvfp4_gemm_4r_h4_bf16_t2",
                "laminar_nvfp4_gemm_4r_h4_bf16_t3",
                "laminar_nvfp4_gemm_4r_h4_bf16_t4",
                "laminar_nvfp4_gemm_4r_h4_bf16_t5",
                "laminar_nvfp4_gemm_4r_h4_bf16_t6",
                "laminar_nvfp4_gemm_4r_h4_bf16_t7",
                "laminar_nvfp4_gemm_4r_h4_bf16_t8",
                "laminar_nvfp4_gemm_4r_h4_f32_t1",
                "laminar_nvfp4_gemm_4r_h4_f32_t2",
                "laminar_nvfp4_gemm_4r_h4_f32_t3",
                "laminar_nvfp4_gemm_4r_h4_f32_t4",
                "laminar_nvfp4_gemm_4r_h4_f32_t5",
                "laminar_nvfp4_gemm_4r_h4_f32_t6",
                "laminar_nvfp4_gemm_4r_h4_f32_t7",
                "laminar_nvfp4_gemm_4r_h4_f32_t8",
                "laminar_nvfp4_gemm_4r_h4_rope_bf16_t1",
                "laminar_nvfp4_gemm_4r_h4_rope_bf16_t2",
                "laminar_nvfp4_gemm_4r_h4_rope_bf16_t3",
                "laminar_nvfp4_gemm_4r_h4_rope_bf16_t4",
                "laminar_nvfp4_gemm_4r_h4_rope_bf16_t5",
                "laminar_nvfp4_gemm_4r_h4_rope_bf16_t6",
                "laminar_nvfp4_gemm_4r_h4_rope_bf16_t7",
                "laminar_nvfp4_gemm_4r_h4_rope_bf16_t8",
                "laminar_grouped_nvfp4_4r_h4_bf16_t1",
                "laminar_grouped_nvfp4_4r_h4_bf16_t2",
                "laminar_grouped_nvfp4_4r_h4_bf16_t3",
                "laminar_grouped_nvfp4_4r_h4_bf16_t4",
                "laminar_grouped_nvfp4_4r_h4_bf16_t5",
                "laminar_grouped_nvfp4_4r_h4_bf16_t6",
                "laminar_grouped_nvfp4_4r_h4_bf16_t7",
                "laminar_grouped_nvfp4_4r_h4_bf16_t8",
                "laminar_nvfp4_gate_up_swiglu_2r_h4_bf16_t1",
                "laminar_nvfp4_gate_up_swiglu_2r_h4_bf16_t2",
                "laminar_nvfp4_gate_up_swiglu_2r_h4_bf16_t3",
                "laminar_nvfp4_gate_up_swiglu_2r_h4_bf16_t4",
                "laminar_nvfp4_gate_up_swiglu_2r_h4_bf16_t5",
                "laminar_nvfp4_gate_up_swiglu_2r_h4_bf16_t6",
                "laminar_nvfp4_gate_up_swiglu_2r_h4_bf16_t7",
                "laminar_nvfp4_gate_up_swiglu_2r_h4_bf16_t8",
                "laminar_nvfp4_gemm_fast_u4_16l1r_t1",
                "laminar_nvfp4_gemm_fast_u2_16l1r_t1",
                "laminar_nvfp4_gemm_fast_32l4r_t2",
                "laminar_nvfp4_gemm_fast_32l4r_t3",
                "laminar_nvfp4_gemm_fast_32l4r_t4",
                "laminar_nvfp4_gemm_fast_32l4r_t5",
                "laminar_nvfp4_gemm_fast_32l4r_t6",
                "laminar_nvfp4_gemm_fast_32l2r_t2",
                "laminar_nvfp4_gemm_fast_32l2r_t3",
                "laminar_nvfp4_gemm_fast_32l2r_t4",
                "laminar_nvfp4_gemm_fast_32l2r_t5",
                "laminar_nvfp4_gemm_fast_32l2r_t6",
                "laminar_nvfp4_gemm_fast_32l2r_t7",
                "laminar_nvfp4_gemm_fast_32l2r_t8",
                "laminar_nvfp4_gemm_alu_32l1r_32_t1",
                "laminar_nvfp4_gemm_alu_coop64_2r_t2",
                "laminar_nvfp4_gemm_alu_coop64_2r_t3",
                "laminar_nvfp4_gemm_alu_coop64_2r_t4",
                "laminar_nvfp4_gemm_alu_coop64_2r_t5",
                "laminar_nvfp4_gemm_alu_coop64_2r_t6",
                "laminar_lm_head_nvfp4_f32_fast_m1",
            ]);
        }
        if self.sparse_kv_attn_nvfp4_hd512 {
            names.extend_from_slice(&[
                "laminar_sparse_kv_attn_1q_lut_nvfp4_hd512",
                "laminar_sparse_kv_attn_2q_lut_nvfp4_hd512",
            ]);
        }
        if self.mhc_proj {
            names.push("laminar_mhc_row_sumsq_bf16");
        }
        if self.t16_prefill {
            names.extend_from_slice(&[
                "laminar_t16_gather_x_sorted_bf16",
                "laminar_t16_k2_gu_prefill_sc_r2",
                "laminar_t16_k3_gu_prefill_sc_r2",
                "laminar_t16_k2_w2_prefill_ep_r4",
                "laminar_t16_k3_w2_prefill_ep_r4",
                "laminar_t16_slot_combine_bf16",
            ]);
        }
        if self.t16_verify {
            names.extend_from_slice(&[
                "laminar_t16_k2_gu_verify_quad_r2",
                "laminar_t16_k3_gu_verify_quad_r2",
                "laminar_t16_k2_w2_ep_verify_quad_r4",
                "laminar_t16_k3_w2_ep_verify_quad_r4",
                "laminar_t16_k2_gu_verify_quad_r2_f16",
                "laminar_t16_k3_gu_verify_quad_r2_f16",
                "laminar_t16_k2_w2_ep_verify_quad_r4_f16",
                "laminar_t16_k3_w2_ep_verify_quad_r4_f16",
                "laminar_fwht256_bf16_to_f16",
            ]);
        }
        if self.macro_fused {
            names.extend_from_slice(&[
                "laminar_mhc_post_and_pre_rmsnorm_hc4_bf16",
                "laminar_wkv_norm_rope_swa_nvfp4_hd512",
            ]);
        }
        if self.dense_bf16_fast || self.dense_moe_fast {
            names.extend_from_slice(&[
                "laminar_gemm_bf16_fast_1r_128b",
                "laminar_gemm_bf16_fast_2r_128b",
                "laminar_gemm_bf16_fast_4r_128b",
                "laminar_gemm_bf16_fast_coop_1r",
                "laminar_gemm_bf16_fast_t2",
                "laminar_gemm_bf16_fast_t3",
                "laminar_gemm_bf16_fast_t4",
                "laminar_gemm_bf16_fast_t5",
                "laminar_gemm_bf16_fast_t6",
                "laminar_gemm_bf16_fast_t7",
                "laminar_gemm_bf16_fast_t8",
                "laminar_gemm_bf16_fast_16l2r_t2",
                "laminar_gemm_bf16_fast_16l2r_t3",
                "laminar_gemm_bf16_fast_16l2r_t4",
                "laminar_gemm_bf16_fast_16l2r_t5",
                "laminar_gemm_bf16_fast_16l2r_t6",
                "laminar_gemm_bf16_fast_16l2r_t7",
                "laminar_gemm_bf16_fast_16l2r_t8",
            ]);
        }
        if self.dense_moe_fast {
            names.extend_from_slice(&[
                "laminar_gemm_fp8_b128_fast_2r_u4",
                "laminar_gemm_fp8_b128_fast_4r_u4",
                "laminar_gemm_fp8_b128_fast_2r_u4_256",
                "laminar_gemm_fp8_b128_fast_2r_u2",
                "laminar_gemm_fp8_b128_fast_2r_u2_256",
                "laminar_gemm_fp8_b128_fast_t2",
                "laminar_gemm_fp8_b128_fast_t3",
                "laminar_gemm_fp8_b128_fast_t4",
                "laminar_gemm_fp8_b128_fast_t5",
                "laminar_gemm_fp8_b128_fast_t6",
                "laminar_gemm_fp8_b128_fast_t7",
                "laminar_gemm_fp8_b128_fast_t8",
                "laminar_gemm_fp8_b128_fast_u4_t2",
                "laminar_gemm_fp8_b128_fast_u4_t3",
                "laminar_gemm_fp8_b128_fast_u4_t4",
                "laminar_gemm_fp8_b128_fast_u4_t5",
                "laminar_gemm_fp8_b128_fast_u4_t6",
                "laminar_gemm_fp8_b128_fast_u4_t7",
                "laminar_gemm_fp8_b128_fast_u4_t8",
                "laminar_gemm_fp8_b128_fast_u4_16l1r_t2",
                "laminar_gemm_fp8_b128_fast_u4_16l1r_t3",
                "laminar_gemm_fp8_b128_fast_u4_16l1r_t4",
                "laminar_gemm_fp8_b128_fast_u4_16l1r_t5",
                "laminar_gemm_fp8_b128_fast_u4_16l1r_t6",
                "laminar_gemm_fp8_b128_fast_u4_16l1r_t7",
                "laminar_gemm_fp8_b128_fast_u4_16l1r_t8",
                "laminar_gemm_fp8_b128_fast_u4_8l1r_t2",
                "laminar_gemm_fp8_b128_fast_u4_8l1r_t3",
                "laminar_gemm_fp8_b128_fast_u4_8l1r_t4",
                "laminar_gemm_fp8_b128_fast_u4_8l1r_t5",
                "laminar_gemm_fp8_b128_fast_u4_8l1r_t6",
                "laminar_gemm_fp8_b128_fast_u4_8l1r_t7",
                "laminar_gemm_fp8_b128_fast_u4_8l1r_t8",
                "laminar_gemm_fp8_b128_alu_32l2r_256_t1",
                "laminar_gemm_fp8_b128_alu_32l1r_32_t1",
                "laminar_gemm_fp8_b128_alu_16l1r_t2",
                "laminar_gemm_fp8_b128_alu_16l1r_t3",
                "laminar_gemm_fp8_b128_alu_16l1r_t4",
                "laminar_gemm_fp8_b128_alu_16l1r_t5",
                "laminar_gemm_fp8_b128_alu_16l1r_t6",
                "laminar_gemm_fp8_b128_alu_16l1r_t7",
                "laminar_gemm_fp8_b128_alu_16l1r_t8",
                "laminar_gemm_fp8_b128_alu_8l1r_t4",
                "laminar_gemm_fp8_b128_alu_8l1r_t5",
                "laminar_gemm_fp8_b128_alu_8l1r_t6",
                "laminar_gemm_fp8_b128_alu_8l1r_t7",
                "laminar_gemm_fp8_b128_alu_8l1r_t8",
                "laminar_gemm_fp8_b128_alu_coop64_t2",
                "laminar_gemm_fp8_b128_alu_coop64_t3",
                "laminar_gemm_fp8_b128_alu_coop64_t4",
                "laminar_gemm_fp8_b128_alu_coop64_t5",
                "laminar_gemm_fp8_b128_alu_coop64_t6",
                "laminar_gemm_int4_g128_fast_u4_16l",
                "laminar_gemm_int4_g128_fast_u4_4l",
                "laminar_gemm_int4_g128_fast_u4_coop",
                "laminar_gemm_int4_g128_fast_u4_m8",
                "laminar_bmm_strided_bf16_fast_m1_2r_128b",
                "laminar_bmm_strided_bf16_fast_2r",
                "laminar_bmm_strided_bf16_fast_128b_t2",
                "laminar_bmm_strided_bf16_fast_128b_t3",
                "laminar_bmm_strided_bf16_fast_128b_t4",
                "laminar_bmm_strided_bf16_fast_128b_t5",
                "laminar_bmm_strided_bf16_fast_128b_t6",
                "laminar_bmm_strided_bf16_fast_128b_t7",
                "laminar_bmm_strided_bf16_fast_128b_t8",
                "laminar_bmm_strided_bf16_fast_128b_8l2r_t2",
                "laminar_bmm_strided_bf16_fast_128b_8l2r_t3",
                "laminar_bmm_strided_bf16_fast_128b_8l2r_t4",
                "laminar_bmm_strided_bf16_fast_128b_8l2r_t5",
                "laminar_bmm_strided_bf16_fast_128b_8l2r_t6",
                "laminar_bmm_strided_bf16_fast_128b_8l2r_t7",
                "laminar_bmm_strided_bf16_fast_128b_8l2r_t8",
                "laminar_moe_int4_g128_gu_fast_2r_u2",
                "laminar_moe_int4_g128_gu_fast_u4_16l",
                "laminar_moe_int4_g128_dn_per_exp_u4_16l_2r",
                "laminar_moe_weighted_combine_fast_bf4",
                "laminar_moe_int4_g128_dn_fast_2r_u2",
                "laminar_moe_int4_g128_gu_csr_fast_u2",
                "laminar_moe_int4_g128_gu_csr_fast_u4_16l",
                "laminar_moe_int4_g128_dn_csr_fast_u2",
                "laminar_moe_int4_g128_dn_csr_fast_u4_16l",
                "laminar_moe_int4_g128_gu_m1_fast_u4_16l",
                "laminar_moe_int4_g128_gu_m1_fast_u2_16l",
                "laminar_moe_int4_g128_dn_combine_fast_s16_2r_u4",
                "laminar_moe_int4_g128_dn_combine_fast_s16_2r_u2",
                "laminar_moe_int4_g128_dn_combine_fast_s8_2r_u4",
                "laminar_moe_int4_g128_dn_combine_fast_s8_2r_u2",
                "laminar_moe_int4_g128_gu_csr_zspill_u4_16l",
                "laminar_moe_int4_g128_gu_csr_zspill_u2_16l",
                "laminar_moe_int4_g128_dn_csr_zspill_u4_16l_2r",
                "laminar_moe_int4_g128_dn_csr_zspill_u2_16l_2r",
                "laminar_mla_sparse_kv_share_attn_sink_fast_1q",
                "laminar_mla_sparse_kv_share_attn_sink_fast_split4",
                "laminar_swiglu_bf16_fast_bf4",
                "laminar_add_inplace_bf16_fast_bf4",
                "laminar_dfly_lc_add_argmax_part_bf4",
                "laminar_dfly_lc_add_argmax_reduce_conf_bf4",
                "laminar_moe_router_gemm_fast_coop_1r",
                "laminar_moe_router_gemm_fast_t2",
                "laminar_moe_router_gemm_fast_t3",
                "laminar_moe_router_gemm_fast_t4",
                "laminar_moe_router_gemm_fast_t5",
                "laminar_moe_router_gemm_fast_t6",
                "laminar_moe_router_gemm_fast_t7",
                "laminar_moe_router_gemm_fast_t8",
                "laminar_moe_router_group_topk_fast",
                "laminar_moe_csr_group_u32_fast",
                "laminar_rmsnorm_bf16_fast_bf4",
                "laminar_ihc_post_inject_pre_mix_bf16_fast_f4",
                "laminar_compressed_indexer_group_score_fast_f4",
                "laminar_engram_gated_residual_bf16_fast",
                "laminar_compressed_indexer_key_pool_rope_f32_fast",
                "laminar_mla_kv_rope_prep_bf16_fast_h1",
                "laminar_mla_kv_rope_prep_bf16_fast_h4",
                "laminar_ihc_post_inject_pre_mix_rmsnorm_bf16_fast_f4",
                "laminar_ihc_post_inject_pre_mix_rmsnorm_split_s1_f4",
                "laminar_ihc_post_inject_pre_mix_rmsnorm_split_s2_f4",
                "laminar_dfly_lc_embed_norm_concat_bf16_fast_bf4",
                "laminar_rmsnorm_add_inplace_bf16_fast_bf4",
                "laminar_mla_splitk_reduce_bf16",
                "laminar_argmax_f32_fast_f4",
                "laminar_moe_int4_g128_dn_combine_fast_m1",
                "laminar_ihc_post_inject_add_pre_mix_rmsnorm_bf16_fast_f4",
                "laminar_ihc_post_inject_add_pre_mix_rmsnorm_split_s1_f4",
                "laminar_ihc_post_inject_add_pre_mix_rmsnorm_split_s2_f4",
                "laminar_indexer_rmsnorm_tok_k_append_f32_fast",
                "laminar_compressed_indexer_q_rope_f32_fast",
                "laminar_compressed_indexer_select_expand_topk_i32_fast",
                "laminar_dfly_mtp_fusion_bf16_fast_bf4",
                "laminar_dfly_mtp_slot_add_bf16_fast_bf4",
                "laminar_dfly_build_draft_idx_i32_fast_i4",
                "laminar_compressed_indexer_group_score_fast_m2_8",
                "laminar_moe_router_group_topk_grouped_fast",
            ]);
        }
        names
    }
}

/// ABI parameter struct for `laminar_fp8_b32_gemm_m4_{64x32x64,128x64x64}` (`[[buffer(4)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaminarFp8GemmM4Params {
    /// Batch / token count `M`.
    pub m: u32,
    /// Output features `N`.
    pub n: u32,
    /// Input features `K` (`K % 64 == 0`).
    pub k: u32,
    /// Scale matrix row stride in UE8M0 blocks (`>= ceil(K / 32)`).
    pub s_stride: u32,
    /// Non-zero to accumulate `y += x @ w^T` in place; zero to overwrite `y`.
    pub add_inplace: u32,
}

/// ABI parameter struct for `laminar_grouped_fp8_b32_m4_{64x32x64,128x64x64}` (`[[buffer(4)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaminarGroupedFp8M4Params {
    /// Batch / token count `M`.
    pub m: u32,
    /// Number of independent groups (`grid.z = o_groups`).
    pub o_groups: u32,
    /// Output rank per group.
    pub o_rank: u32,
    /// Input dimension per group (`group_in % 64 == 0`).
    pub group_in: u32,
    /// Scale matrix row stride in UE8M0 blocks.
    pub s_stride: u32,
}

/// ABI parameter struct for `laminar_fp8_b32_gate_up_swiglu_m4_{64x32x64,128x64x64}` (`[[buffer(6)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaminarFp8GateUpM4Params {
    /// Batch / token count `M`.
    pub m: u32,
    /// Intermediate output features `N`.
    pub n: u32,
    /// Input features `K` (`K % 64 == 0`).
    pub k: u32,
    /// Scale matrix row stride in UE8M0 blocks.
    pub s_stride: u32,
    /// Symmetric clamp limit for gate and up projections (`<= 0.0` disables clamping).
    pub limit: f32,
}

/// ABI parameter struct for `laminar_gemm_int8_rowwise_m4_64x32x64` (`[[buffer(4)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaminarInt8RowwiseM4Params {
    /// Batch / token count `M`.
    pub m: u32,
    /// Vocabulary / output features `N`.
    pub n: u32,
    /// Input features `K` (`K % 64 == 0`).
    pub k: u32,
}

/// ABI parameter struct for `laminar_bf16_gemm_f32_scale_m4_64x32x64` (`[[buffer(3)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaminarBf16GemmScaleM4Params {
    /// Batch / token count `M`.
    pub m: u32,
    /// Output features `N`.
    pub n: u32,
    /// Input features `K` (`K % 64 == 0`).
    pub k: u32,
    /// Output scalar multiplier applied in FP32.
    pub scale: f32,
}

/// ABI parameter struct for `laminar_mhc_proj_m4_64x32x64` (`[[buffer(3)]]`) and
/// `laminar_mhc_row_sumsq_bf16` (`[[buffer(2)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaminarMhcProjM4Params {
    /// Batch / token count `M`.
    pub m: u32,
    /// Number of mHC mixing projection outputs (`mixes_out` stride is `mix_hc + 1`).
    pub mix_hc: u32,
    /// Flattened stream dimension `hc * dim` (`hc_dim % (k_split * 64) == 0`).
    pub hc_dim: u32,
    /// Number of Split-K partitions along `hc_dim`.
    pub k_split: u32,
}

/// ABI parameter struct for `laminar_t16_gather_x_sorted_bf16` (`[[buffer(3)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaminarT16GatherSortedParams {
    /// Total routed token-expert slots (`num_tokens * topk`).
    pub total_slots: u32,
    /// Routed top-K experts per token.
    pub topk: u32,
    /// Hidden dimension (`hidden_dim % 4 == 0`).
    pub hidden_dim: u32,
}

/// ABI parameter struct for `laminar_t16_k{2,3}_gu_prefill_{sc_r2,m4_16,m4_32,m4_64}` (`[[buffer(11)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaminarT16PrefillGuParams {
    /// Number of input tokens `T`.
    pub num_tokens: u32,
    /// Routed top-K experts per token.
    pub topk: u32,
    /// Input hidden dimension (`hidden_dim % 256 == 0`).
    pub hidden_dim: u32,
    /// Expert intermediate dimension.
    pub inter_dim: u32,
    /// Log2 scale group size (`group_size = 1 << group_shift`).
    pub group_shift: u32,
    /// SwiGLU clamp limit (`<= 0.0` disables clamping; gate clamped `<= limit`, up `[-limit, limit]`).
    pub swiglu_limit: f32,
    /// Inclusive minimum expert token count `bc` handled by this bucket.
    pub min_bc: u32,
    /// Exclusive maximum expert token count `bc` handled by this bucket.
    pub max_bc_excl: u32,
    /// Grid Z split factor across `bc` tiles (`>= 1`).
    pub grid_z: u32,
}

/// ABI parameter struct for `laminar_t16_k{2,3}_w2_prefill_{ep_r4,m4_16,m4_32,m4_64}` (`[[buffer(10)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaminarT16PrefillW2Params {
    /// Number of input tokens `T`.
    pub num_tokens: u32,
    /// Routed top-K experts per token.
    pub topk: u32,
    /// Output latent / hidden dimension.
    pub latent_dim: u32,
    /// Input expert intermediate dimension (`hidden_dim % 256 == 0`).
    pub hidden_dim: u32,
    /// Log2 scale group size (`group_size = 1 << group_shift`).
    pub group_shift: u32,
    /// Inclusive minimum expert token count `bc` handled by this bucket.
    pub min_bc: u32,
    /// Exclusive maximum expert token count `bc` handled by this bucket.
    pub max_bc_excl: u32,
    /// Grid Z split factor across `bc` tiles (`>= 1`).
    pub grid_z: u32,
}

/// ABI parameter struct for `laminar_t16_slot_combine_bf16` (`[[buffer(2)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaminarT16SlotCombineParams {
    /// Number of input tokens `T`.
    pub num_tokens: u32,
    /// Routed top-K experts per token.
    pub topk: u32,
    /// Output latent / hidden dimension.
    pub latent_dim: u32,
}

/// ABI parameter struct for `laminar_sparse_kv_attn_{32q,64q}_m4_nvfp4_hd512` (`[[buffer(13)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaminarSparseKvAttnNvfp4M4Params {
    /// Query token count `T`.
    pub n_tokens: u32,
    /// Query head count (`H`).
    pub n_heads: u32,
    /// Starting sequence position of token `0`.
    pub start_pos: u32,
    /// Sliding-window capacity `W`.
    pub win: u32,
    /// Number of top-K compressed KV index slots per token.
    pub n_comp_slots: u32,
    /// Valid compressed KV table length.
    pub comp_len: u32,
    /// Non-zero when SWA ring buffer has wrapped (`new_q`/`new_s` hold positions `>= start_pos`).
    pub wrapped: u32,
    /// Softmax attention logit scale (`1 / sqrt(head_dim)`).
    pub softmax_scale: f32,
    /// Tail interleaved inverse RoPE dimension (`0` disables; `1..=64` rotates `[512 - d .. 512)`).
    pub inv_rope_dim: u32,
}

/// ABI parameter struct for `laminar_fp8_b32_gemm_4r_h4_bf16_t1..t8` (`[[buffer(4)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaminarFp8Gemm4rH4Params {
    /// Output features `N`.
    pub n: u32,
    /// Input features `K` (`K % 128 == 0`).
    pub k: u32,
    /// Scale matrix row stride in UE8M0 blocks (`>= ceil(K / 32)`).
    pub s_stride: u32,
    /// Non-zero to accumulate `y += x @ w^T` in place; zero to overwrite `y`.
    pub add_inplace: u32,
}

/// ABI parameter struct for `laminar_fp8_b32_gemm_4r_h4_rope_bf16_t1..t8` (`[[buffer(7)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaminarFp8Gemm4rH4RopeParams {
    /// Output features `N`.
    pub n: u32,
    /// Input features `K` (`K % 128 == 0`).
    pub k: u32,
    /// Scale matrix row stride in UE8M0 blocks (`>= ceil(K / 32)`).
    pub s_stride: u32,
    /// Per-head dimension (`head_dim % 4 == 0`).
    pub head_dim: u32,
    /// Tail interleaved forward RoPE dimension (`0` disables; rotates `[head_dim - rope_dim .. head_dim)`).
    pub rope_dim: u32,
}

/// ABI parameter struct for `laminar_grouped_fp8_4r_h4_bf16_t1..t8` (`[[buffer(4)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaminarGroupedFp84rH4Params {
    /// Number of independent groups (`grid.z = o_groups`).
    pub o_groups: u32,
    /// Output rank per group (`o_rank % 4 == 0`).
    pub o_rank: u32,
    /// Input dimension per group (`group_in % 128 == 0`).
    pub group_in: u32,
    /// Scale matrix row stride in UE8M0 blocks.
    pub s_stride: u32,
}

/// ABI parameter struct for `laminar_fp8_gate_up_swiglu_2r_h4_bf16_t1..t8` (`[[buffer(6)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaminarFp8GateUp2rH4Params {
    /// Intermediate output features `N`.
    pub n: u32,
    /// Input features `K` (`K % 128 == 0`).
    pub k: u32,
    /// Scale matrix row stride in UE8M0 blocks.
    pub s_stride: u32,
    /// Symmetric clamp limit for gate and up projections (`<= 0.0` disables clamping).
    pub limit: f32,
}

/// ABI parameter struct for `laminar_gemv_int8_rowwise_add_base_f32` (`[[buffer(5)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaminarInt8RowwiseAddBaseParams {
    /// Vocabulary / output features `N`.
    pub n: u32,
    /// Input features `K` (`K % 128 == 0`).
    pub k: u32,
}

/// ABI parameter struct for `laminar_t16_k{2,3}_gu_verify_quad_r2{,_f16}` (`[[buffer(11)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaminarT16VerifyGuParams {
    /// Number of input tokens `T`.
    pub num_tokens: u32,
    /// Routed top-K experts per token.
    pub topk: u32,
    /// Input hidden dimension (`hidden_dim % 256 == 0`).
    pub hidden_dim: u32,
    /// Expert intermediate dimension.
    pub inter_dim: u32,
    /// Log2 scale group size (`group_size = 1 << group_shift`).
    pub group_shift: u32,
    /// SwiGLU clamp limit (`<= 0.0` disables clamping; gate `<= limit`, up `[-limit, limit]`).
    pub swiglu_limit: f32,
}

/// ABI parameter struct for `laminar_t16_k{2,3}_w2_ep_verify_quad_r4{,_f16}` (`[[buffer(10)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaminarT16VerifyW2Params {
    /// Number of input tokens `T`.
    pub num_tokens: u32,
    /// Routed top-K experts per token.
    pub topk: u32,
    /// Output latent / hidden dimension.
    pub latent_dim: u32,
    /// Input expert intermediate dimension (`hidden_dim % 256 == 0`).
    pub hidden_dim: u32,
    /// Log2 scale group size (`group_size = 1 << group_shift`).
    pub group_shift: u32,
}

/// ABI parameter struct for `laminar_fwht256_bf16_to_f16` (`[[buffer(2)]]`), matching
/// `laminar_fwht256_bf16` ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaminarFwht256Params {
    /// Number of rows to transform.
    pub rows: u32,
    /// Row width in elements (`k % 256 == 0`).
    pub k: u32,
}

/// ABI parameter struct for `laminar_mhc_post_and_pre_rmsnorm_hc4_bf16` (`[[buffer(9)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaminarMhcPostPreRmsParams {
    /// Number of tokens `T` (`grid.x = n_tokens`).
    pub n_tokens: u32,
    /// Hidden dimension (`dim % 4 == 0`).
    pub dim: u32,
    /// Non-zero to sum `branch_a + branch_b` (2-branch FFN/shared merge); zero for 1-branch.
    pub has_branch_b: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
}

/// ABI parameter struct for `laminar_mla_sparse_kv_share_attn_sink_m4_32h_splitk` (`[[buffer(5)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaminarMlaSparseKvShareSplitKParams {
    /// Number of query tokens `M`.
    pub n_tokens: u32,
    /// Number of query heads (`n_heads % 32 == 0`).
    pub n_heads: u32,
    /// Query/Key dimension (`576`).
    pub qk_dim: u32,
    /// Value dimension (`512`).
    pub v_dim: u32,
    /// Number of rows currently valid in `kv_cache`.
    pub kv_len: u32,
    /// Number of sparse top-K indices per token.
    pub topk: u32,
    /// Starting sequence position of query token 0.
    pub q_pos0: u32,
    /// Non-zero to enforce causal masking (`kv_pos <= q_pos0 + t`).
    pub causal: u32,
    /// Attention softmax scale (`1 / sqrt(qk_dim)`).
    pub softmax_scale: f32,
    /// Number of KV splits (`grid.z = n_splits`).
    pub n_splits: u32,
}

/// ABI parameter struct for `laminar_mla_splitk_reduce_bf16` (`[[buffer(4)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaminarMlaSplitKReduceParams {
    /// Number of query tokens `M`.
    pub n_tokens: u32,
    /// Number of query heads (`grid.x = n_heads`).
    pub n_heads: u32,
    /// Number of KV splits to combine (`>= 1`).
    pub n_splits: u32,
}

/// ABI parameter struct for `laminar_fp8_b32_gemm_m4_64x32x64_rope` (`[[buffer(7)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaminarFp8GemmM4RopeParams {
    /// Batch / token count `M`.
    pub m: u32,
    /// Output features `N`.
    pub n: u32,
    /// Input features `K` (`K % 64 == 0`).
    pub k: u32,
    /// Scale matrix row stride in UE8M0 blocks (`>= ceil(K / 32)`).
    pub s_stride: u32,
    /// Per-head dimension (`head_dim % 32 == 0`).
    pub head_dim: u32,
    /// Tail interleaved forward RoPE dimension (`0` disables; rotates `[head_dim - rope_dim .. head_dim)`).
    pub rope_dim: u32,
}

/// ABI parameter struct for `laminar_bf16_gemm_f32_scale_fast_t1..t8` (`[[buffer(3)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaminarBf16GemmScaleFastParams {
    /// Output features `N`.
    pub n: u32,
    /// Input features `K` (`K % 128 == 0`).
    pub k: u32,
    /// Output scalar multiplier applied in FP32.
    pub scale: f32,
}

/// ABI parameter struct for `laminar_nvfp4_gemm_4r_h4_{bf16,f32}_t1..t8` (`[[buffer(4)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaminarNvfp4Gemm4rParams {
    /// Output features `N`.
    pub n: u32,
    /// Input features `K` (`K % 256 == 0`).
    pub k: u32,
    /// Global NVFP4 tensor scale (`gs2`).
    pub gs2: f32,
    /// Non-zero to accumulate `y += x @ w^T` in place (BF16 only).
    pub add_inplace: u32,
}

/// ABI parameter struct for `laminar_nvfp4_gemm_4r_h4_rope_bf16_t1..t8` (`[[buffer(7)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaminarNvfp4Gemm4rRopeParams {
    /// Output features `N`.
    pub n: u32,
    /// Input features `K` (`K % 256 == 0`).
    pub k: u32,
    /// Global NVFP4 tensor scale (`gs2`).
    pub gs2: f32,
    /// Per-head dimension.
    pub head_dim: u32,
    /// Tail interleaved forward RoPE dimension.
    pub rope_dim: u32,
}

/// ABI parameter struct for `laminar_grouped_nvfp4_4r_h4_bf16_t1..t8` (`[[buffer(4)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaminarGroupedNvfp44rParams {
    /// Number of independent groups (`grid.z = o_groups`).
    pub o_groups: u32,
    /// Output rank per group.
    pub o_rank: u32,
    /// Input dimension per group (`group_in % 256 == 0`).
    pub group_in: u32,
    /// Global NVFP4 tensor scale (`gs2`).
    pub gs2: f32,
}

/// ABI parameter struct for `laminar_nvfp4_gate_up_swiglu_2r_h4_bf16_t1..t8` (`[[buffer(6)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaminarNvfp4GateUp2rParams {
    /// Intermediate output features `N`.
    pub n: u32,
    /// Input features `K` (`K % 256 == 0`).
    pub k: u32,
    /// Gate projection global NVFP4 tensor scale (`gs1`).
    pub gs1: f32,
    /// Up projection global NVFP4 tensor scale (`gs3`).
    pub gs3: f32,
    /// Clamp limit (`<= 0.0` disables; gate `<= limit`, up `[-limit, limit]`).
    pub limit: f32,
}

/// ABI parameter struct for `laminar_nvfp4_gemm_m4_{64x32x64,128x64x64,64x32x64_f32}` (`[[buffer(4)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaminarNvfp4GemmM4Params {
    /// Batch / token count `M`.
    pub m: u32,
    /// Output features `N`.
    pub n: u32,
    /// Input features `K` (`K % 64 == 0`).
    pub k: u32,
    /// Global NVFP4 tensor scale (`gs2`).
    pub gs2: f32,
    /// Non-zero to accumulate `y += x @ w^T` in place (BF16 only).
    pub add_inplace: u32,
}

/// ABI parameter struct for `laminar_nvfp4_gemm_m4_64x32x64_rope` (`[[buffer(7)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaminarNvfp4GemmM4RopeParams {
    /// Batch / token count `M`.
    pub m: u32,
    /// Output features `N`.
    pub n: u32,
    /// Input features `K` (`K % 64 == 0`).
    pub k: u32,
    /// Global NVFP4 tensor scale (`gs2`).
    pub gs2: f32,
    /// Per-head dimension (`head_dim % 32 == 0`).
    pub head_dim: u32,
    /// Tail interleaved forward RoPE dimension.
    pub rope_dim: u32,
}

/// ABI parameter struct for `laminar_grouped_nvfp4_m4_{64x32x64,128x64x64}` (`[[buffer(4)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaminarGroupedNvfp4M4Params {
    /// Batch / token count `M`.
    pub m: u32,
    /// Number of independent groups (`grid.z = o_groups`).
    pub o_groups: u32,
    /// Output rank per group.
    pub o_rank: u32,
    /// Input dimension per group (`group_in % 64 == 0`).
    pub group_in: u32,
    /// Global NVFP4 tensor scale (`gs2`).
    pub gs2: f32,
}

/// ABI parameter struct for `laminar_nvfp4_gate_up_swiglu_m4_{64x32x64,128x64x64}` (`[[buffer(6)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaminarNvfp4GateUpM4Params {
    /// Batch / token count `M`.
    pub m: u32,
    /// Intermediate output features `N`.
    pub n: u32,
    /// Input features `K` (`K % 64 == 0`).
    pub k: u32,
    /// Gate projection global NVFP4 tensor scale (`gs1`).
    pub gs1: f32,
    /// Up projection global NVFP4 tensor scale (`gs3`).
    pub gs3: f32,
    /// Clamp limit (`<= 0.0` disables; gate `<= limit`, up `[-limit, limit]`).
    pub limit: f32,
}

/// ABI parameter struct for `laminar_wkv_norm_rope_swa_nvfp4_hd512` (`[[buffer(11)]]`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaminarWkvNormRopeSwaNvfp4Params {
    /// Number of rows / tokens (`grid.x = n_rows`).
    pub n_rows: u32,
    /// Head dimension (`512`).
    pub head_dim: u32,
    /// Tail interleaved partial RoPE dimension (`0` disables; rotates `[512 - rope_dim .. 512)`).
    pub rope_dim: u32,
    /// Starting sequence position for ring-buffer slot indexing.
    pub start_pos: u32,
    /// Sliding-window ring-buffer capacity.
    pub win_size: u32,
    /// Non-zero to write quantized NVFP4 rows into `ring_q` / `ring_s`.
    pub write_ring: u32,
    /// Non-zero (when `write_ring != 0`) to save overwritten ring rows into `undo_q` / `undo_s`.
    pub record_undo: u32,
    /// Non-zero to also write quantized NVFP4 rows into `stage_q` / `stage_s`.
    pub do_stage: u32,
    /// Row offset inside `stage_q` / `stage_s` when `do_stage != 0`.
    pub stage_row_offset: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
}

/// ABI parameter struct for `laminar_lm_head_nvfp4_f32_fast_{m1,m2_8}` (`[[buffer(4)]]`),
/// matching canonical `laminar_lm_head_nvfp4_f32` (`LmHeadParams`, 24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaminarLmHeadNvfp4Params {
    /// Global NVFP4 tensor scale (`gs2`).
    pub gs2: f32,
    /// Post-projection logit multiplier.
    pub out_mul: f32,
    /// Logit softcapping threshold (`<= 0.0` disables; `> 0.0` applies `softcap * tanh(v / softcap)`).
    pub softcap: f32,
    /// Batch / token count `M`.
    pub m: u32,
    /// Vocabulary size `V`.
    pub vocab: u32,
    /// Hidden dimension `K` (`K % 16 == 0`).
    pub k: u32,
}

/// ABI parameter struct for `laminar_argmax_f32_fast_f4` (`[[buffer(2)]]`),
/// matching canonical `laminar_argmax_f32` (8 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaminarArgmaxF32Params {
    /// Number of rows (`grid.x = n_rows`).
    pub n_rows: u32,
    /// Vocabulary size `V`.
    pub vocab: u32,
}
