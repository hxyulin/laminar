//! Siphon's **Tile-Schedule Kernel DSL** and multi-backend lowerers.
//!
//! Expresses Siphon's real high-performance kernels declaratively as a [`KernelProgram`]
//! (`KernelBody` + `TileSchedule` + `Vec<EpilogueOp>`) and lowers validated schedules into:
//! - CUDA C++ for NVIDIA Ada (`sm_89`) and Blackwell (`sm_120a`)
//! - Apple Silicon Metal Shading Language (MSL 3.x)
//! - Vulkan 1.3 GLSL 4.60 (`GL_KHR_shader_subgroup_arithmetic` + `GL_KHR_cooperative_matrix`)
//! - C++20 host CPU SIMD (AVX-512, AVX2+FMA, ARM NEON)

pub mod abi;
pub mod attention_ir;
pub mod block_comptime;
pub mod block_dsl;
pub mod block_ir;
pub mod block_passes;
pub mod builder;
pub mod canonical;
pub mod codec;
pub mod codec_proofs;
pub mod contract_ir;
#[cfg(feature = "backend-cpu-cpp")]
pub mod cpu_microkernels;
pub mod cuda_modules;
pub mod dflash_ir;
#[cfg(feature = "backend-cpu-cpp")]
pub mod emit_block_cpu;
#[cfg(feature = "backend-cuda")]
pub mod emit_block_cuda;
#[cfg(feature = "backend-keel")]
pub mod emit_block_keel;
#[cfg(feature = "backend-level-zero")]
pub mod emit_block_l0;
#[cfg(feature = "backend-metal")]
pub mod emit_block_metal;
#[cfg(feature = "backend-rocm")]
pub mod emit_block_rocm;
#[cfg(feature = "backend-vulkan")]
pub mod emit_block_vulkan;
#[cfg(feature = "backend-wgsl")]
pub mod emit_block_wgsl;
#[cfg(feature = "backend-cpu-cpp")]
pub mod emit_scalar_cpu;
pub mod epilogue;
pub mod epilogue_expr;
pub mod eval_block_ir;
pub mod ext;
#[cfg(feature = "backend-cuda")]
pub mod lower_attention_cuda;
#[cfg(feature = "backend-metal")]
pub mod lower_attention_metal;
#[cfg(feature = "backend-vulkan")]
pub mod lower_canonical_vulkan;
#[cfg(feature = "backend-cuda")]
pub mod lower_contract_cuda;
#[cfg(feature = "backend-metal")]
pub mod lower_contract_metal;
#[cfg(feature = "backend-cpu-cpp")]
pub mod lower_cpu;
#[cfg(feature = "backend-cuda")]
pub mod lower_cuda;
#[cfg(feature = "backend-cuda")]
pub mod lower_dflash_cuda;
#[cfg(feature = "backend-metal")]
pub mod lower_dflash_metal;
#[cfg(feature = "backend-cuda")]
pub mod lower_dosa_cuda;
#[cfg(feature = "backend-metal")]
pub mod lower_dosa_metal;
#[cfg(feature = "backend-level-zero")]
pub mod lower_level_zero;
#[cfg(feature = "backend-metal")]
pub mod lower_metal;
#[cfg(feature = "backend-cuda")]
pub mod lower_moe_cuda;
#[cfg(feature = "backend-metal")]
pub mod lower_moe_metal;
mod lower_qtip_cuda;
#[cfg(feature = "backend-metal")]
mod lower_qtip_metal;
#[cfg(feature = "backend-rocm")]
pub mod lower_rocm;
#[cfg(feature = "backend-cuda")]
pub mod lower_scan_cuda;
#[cfg(feature = "backend-cuda")]
mod lower_scan_cuda_gdn;
#[cfg(feature = "backend-metal")]
pub mod lower_scan_metal;
#[cfg(feature = "backend-cuda")]
mod lower_sparse_attn_cuda;
#[cfg(feature = "backend-metal")]
mod lower_sparse_attn_metal;
mod lower_t16_cuda;
mod lower_t16_metal;
#[cfg(feature = "backend-cuda")]
pub mod lower_tiled_gemm_cuda;
#[cfg(feature = "backend-cuda")]
mod lower_tiled_gemm_cuda_nvfp4;
#[cfg(feature = "backend-metal")]
pub mod lower_tiled_gemm_metal;
#[cfg(feature = "backend-metal")]
mod lower_tiled_gemm_metal_nvfp4;
pub mod lower_to_block_ir;
mod lower_to_block_ir_frontier;
mod lower_to_block_ir_frontier_ext;
pub mod lower_to_block_ir_horizon2;
pub mod lower_to_block_ir_horizon3;
mod lower_to_block_ir_phase2b;
mod lower_to_block_ir_phase3;
mod lower_to_block_ir_phase4;
mod lower_to_block_ir_phase4_sample;
#[cfg(feature = "backend-cuda")]
pub mod lower_turboquant_cuda;
#[cfg(feature = "backend-metal")]
pub mod lower_turboquant_metal;
#[cfg(feature = "backend-cuda")]
pub mod lower_utility_cuda;
#[cfg(feature = "backend-cuda")]
mod lower_utility_ldlq_cuda;
#[cfg(feature = "backend-metal")]
pub mod lower_utility_metal;
#[cfg(feature = "backend-vulkan")]
pub mod lower_vulkan;
#[cfg(feature = "backend-webgl")]
pub mod lower_webgl;
#[cfg(feature = "backend-wgsl")]
pub mod lower_wgsl;
pub mod lowered_verifier;
pub mod manifest;
pub mod memory_model;
pub mod metal4_abi;
pub mod moe_ir;
pub mod presets;
pub mod quant;
#[cfg(feature = "reference-eval")]
pub mod reference_eval;
pub mod scalar_codec;
pub(crate) mod scalar_helpers;
pub mod scalar_ir;
pub mod scan_ir;
pub mod schedule;
pub mod spec;
pub mod stdlib;
pub mod tactic;
pub mod tiled_gemm_ir;
pub mod tune;
pub mod utility_ir;
#[cfg(feature = "vision")]
pub mod vision;
#[cfg(all(feature = "vision", feature = "backend-cpu-cpp"))]
pub mod vision_cpu;
#[cfg(all(feature = "vision", feature = "backend-level-zero"))]
pub mod vision_l0;
#[cfg(feature = "vision")]
pub mod vision_l0_cnn;

use serde::{Deserialize, Serialize};

pub use abi::{
    KernelAbi, KernelAbiParam, KernelLaunchMeta, ScalarParam, emit_canonical_rust_param_structs,
};
pub use attention_ir::{
    AttentionBatchMode, AttentionMaskKind, AttentionOp, AttentionSpec, OutputGateKind, PosEncKind,
    QkNormKind,
};
pub use block_comptime::{BlockComptimeValue, has_unspecialized_comptime, specialize_block_kernel};
pub use block_ir::{
    AlignProof, AsyncCopyOp, AtomicOp, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel,
    BlockQuantAccess, BlockReduceOp, BlockStmt, BlockType, BlockUnaryOp, CodecConvertOp,
    CopyTileOp, ForStep, FragStoreOp, LaneStmt, LaunchGeometry, MemSpace, MmaAccumOp,
    MmaSourceKind, MmaTailGuard, MmaTileOp, PdlOp, QuantDecodeMode, ScalarType, SharedAlloc,
    SwizzleMode, SyncKind, SyncOp as BlockSyncOp, SyncScope, SynthesizedBarrier, TileMmaCompute,
    TileMmaDirectDst, Uniformity, VecLoadStore,
};
pub use block_passes::{
    BlockPassError, BlockPassReport, run_block_passes, synthesize_memory_barriers,
    verify_alignment_bounds_and_codecs, verify_shared_memory_epochs, verify_uniformity,
};
pub use builder::{KernelBuilder, LamModuleBuilder};
pub use canonical::{
    CANONICAL_CORE_KERNEL_NAMES, CANONICAL_FRONTIER_KERNEL_NAMES, CANONICAL_SPATIAL_KERNEL_NAMES,
    CanonicalAttentionKind, CanonicalBundleSpec, CanonicalKvPrecision, CanonicalMoeKind,
    CanonicalOpSet, CanonicalWeightPrecision, DecoderKernelRequirements, canonical_core_programs,
    canonical_spatial_programs, emit_canonical_decoder_cuda_source,
    emit_canonical_decoder_level_zero_source, emit_canonical_decoder_metal_source,
    emit_canonical_decoder_rocm_source, emit_canonical_decoder_vulkan_shaders,
    emit_canonical_metal4_fast_paths_source, kernel_pattern_matches,
    select_canonical_decoder_programs,
};
pub use codec::{CompanionNaming, CudaCodecTier, FormatCodec};
pub use codec_proofs::{
    AbsVqBf16ProofSummary, Fp4PackProofSummary, Fp4ScalePairProofSummary, SwaRingProofSummary,
    absvq_sign_bf16u4_words, e2m1_nibble_to_f16_bits, e2m1_u16_to_h4_bits, e4m3_to_f32_alu,
    prove_absvq_u8_bf16_exhaustive, prove_bf16_exhaustive, prove_fp4_e2m1_all_u16_packs,
    prove_fp4_e2m1_x_e4m3_all_pairs, prove_fp8_e4m3_exhaustive, prove_fp16_exhaustive,
    prove_swa_ring_buffer_exhaustive,
};
pub use contract_ir::{AbsVqVariant, ContractGeometry, ContractSpec};
#[cfg(feature = "backend-cpu-cpp")]
pub use cpu_microkernels::{CpuMmaShape, cpu_mma_shape, resolve_cpu_mma};
pub use cuda_modules::{STDLIB_CUDA_MODULES, emit_cuda_stdlib_module};
pub use dflash_ir::{DflashOp, DflashSpec};
#[cfg(feature = "backend-cpu-cpp")]
pub use emit_block_cpu::{emit_block_kernel_cpu, scalar_kernel_cpu_grid_exprs};
#[cfg(feature = "backend-cuda")]
pub use emit_block_cuda::emit_block_kernel_cuda;
#[cfg(feature = "backend-keel")]
pub use emit_block_keel::emit_block_kernel_keel;
#[cfg(feature = "backend-level-zero")]
pub use emit_block_l0::emit_block_kernel_l0;
#[cfg(feature = "backend-metal")]
pub use emit_block_metal::emit_block_kernel_metal;
#[cfg(feature = "backend-vulkan")]
pub use emit_block_vulkan::emit_block_kernel_vulkan;
pub use epilogue::{EpilogueContext, EpilogueOp, EpilogueRequirements};
pub use epilogue_expr::{
    IndexCmpOp, IndexCond, IndexExpr, NormWeightMode, TileBinaryOp, TileExpr, TileMacroOp,
    TileParam, TileReduceKind, TileUnaryOp,
};
pub use eval_block_ir::{
    CompiledBlockKernel, EvalPrecision, EvalScalar, canonical_block_launch,
    canonical_compiled_block_kernel, eval_block_ir, eval_canonical_block_ir,
    eval_compiled_block_ir,
};
pub use ext::{CustomKernelOp, InlineTarget, PdlMode, SourceLoc};
#[cfg(feature = "backend-level-zero")]
pub use lower_level_zero::{
    emit_level_zero_conv2d_fsv16, level_zero_contract_conv2d_dispatch,
    level_zero_conv2d_fsv16_dispatch, level_zero_conv2d_fsv16_tile,
};
pub use lower_qtip_cuda::QTIP_GAUSS_LUT_256_F16_BITS;
pub use lower_t16_cuda::{
    T16_GAUSS_INV_RMS_F32, T16_GAUSS_INV_RMS_F64, T16_GAUSS_LUT_256_I8, T16_GAUSS_S10_FLAG,
    T16_GAUSS_S12_FLAG, T16_INV_RMS_F32, T16_INV_RMS_F64, T16_MUL, T16_S12_STATE_BITS,
    T16_SCALE_UE4M4_FLAG, T16_STATE_BITS, t16_decode_i8, t16_f32_to_ue4m4, t16_gauss_decode_i8,
    t16_ue4m4_to_f16_bits, t16_ue4m4_to_f32,
};
pub use lower_t16_metal::{
    T16_METAL_PAIR_LUT_MAGIC, T16_METAL_PAIR12_I8_LUT_MAGIC, T16_METAL_PAIR12_LUT_MAGIC,
    T16_METAL_QUAD_LUT_MAGIC, build_t12_metal_pair_lut_16k_i8_raw_bytes,
    build_t12_metal_pair_lut_32k_raw_bytes, build_t12_metal_pair_lut_bytes,
    build_t12_metal_pair_lut_i8_bytes, build_t16_metal_lut_bytes, build_t16_metal_lut_bytes_gauss,
    build_t16_metal_pair_lut_8k_raw_bytes, build_t16_metal_pair_lut_8k_raw_bytes_gauss,
    build_t16_metal_pair_lut_bytes, build_t16_metal_pair_lut_bytes_gauss,
};
pub use lower_to_block_ir::{
    BLOCK_IR_CANONICAL_KERNEL_NAMES, BLOCK_IR_FRONTIER_KERNEL_NAMES,
    BLOCK_IR_HORIZON2_KERNEL_NAMES, BLOCK_IR_HORIZON3_KERNEL_NAMES, BLOCK_IR_PHASE1_KERNEL_NAMES,
    BLOCK_IR_PHASE2A_KERNEL_NAMES, BLOCK_IR_PHASE2B_KERNEL_NAMES, BLOCK_IR_PHASE3_KERNEL_NAMES,
    BLOCK_IR_PHASE4_KERNEL_NAMES, BLOCK_IR_SPATIAL_KERNEL_NAMES, apply_schedule_transforms,
    try_lower_to_block_ir,
};
pub use lowered_verifier::{
    LoweredBackend, LoweredHazard, LoweredHazardKind, LoweredVerificationReport,
    verify_emitted_abi, verify_emitted_kernel, verify_lowered_source, verify_program_lowered,
};
pub use manifest::{DispatchKey, LaminarManifest, ManifestEntry, sha256_hex};
pub use memory_model::{
    AccessKind, AccessScope, BackendMemoryModel, BackendMemorySpec, BackendMemoryViolation,
    BackendSyncOp, BackendSyncRule, BackendViolationKind, BarrierScope, CtaMemoryModel, HazardKind,
    MemoryProxy, MemoryRace, MemorySpace, MetalMemFlags, SharedAccess, SharedRegion, SyncOp,
    VulkanMemoryBarrier, verify_program_memory_model,
};
pub use metal4_abi::{
    CANONICAL_METAL4_AUX_KERNEL_NAMES, CANONICAL_METAL4_KERNEL_NAMES,
    LaminarBf16GemmScaleFastParams, LaminarBf16GemmScaleM4Params, LaminarFp8GateUp2rH4Params,
    LaminarFp8GateUpM4Params, LaminarFp8Gemm4rH4Params, LaminarFp8Gemm4rH4RopeParams,
    LaminarFp8GemmM4Params, LaminarFp8GemmM4RopeParams, LaminarFwht256Params,
    LaminarGroupedFp8M4Params, LaminarGroupedFp84rH4Params, LaminarGroupedNvfp4M4Params,
    LaminarGroupedNvfp44rParams, LaminarInt8RowwiseAddBaseParams, LaminarInt8RowwiseM4Params,
    LaminarMhcPostPreRmsParams, LaminarMhcProjM4Params, LaminarNvfp4GateUp2rParams,
    LaminarNvfp4GateUpM4Params, LaminarNvfp4Gemm4rParams, LaminarNvfp4Gemm4rRopeParams,
    LaminarNvfp4GemmM4Params, LaminarNvfp4GemmM4RopeParams, LaminarSparseKvAttnNvfp4M4Params,
    LaminarT16GatherSortedParams, LaminarT16PrefillGuParams, LaminarT16PrefillW2Params,
    LaminarT16SlotCombineParams, LaminarT16VerifyGuParams, LaminarT16VerifyW2Params,
    LaminarWkvNormRopeSwaNvfp4Params, Metal4FastPathFlags,
};
pub use moe_ir::{MoeActivation, MoeBatchMode, MoeOp, MoeRouterMode, MoeSpec, MoeWeightEnc};
pub use presets::{PRESET_NAMES, all_presets, preset_by_name};
pub use quant::{BlockQuantSpec, QuantFormat, ScaleDType, TileLayout};
#[cfg(feature = "reference-eval")]
pub use reference_eval::{
    DeltaRuleConfig, DflashTopkRef, MoeCsrGroupOutput, MoeExpertNvfp4Input, MoeRouterInput,
    MoeRouterOutput, Nvfp4GemmInput, Nvfp4GemmOutput, QuantActFp8Ref, QuantActNvfp4Ref,
    SampleTopkpRef, gdn_decay_f64, ref_add_bias_bf16, ref_add_inplace_bf16, ref_argmax_f32,
    ref_attn_res_mix_bf16, ref_clipped_swiglu_bf16, ref_conv1d_short_bf16,
    ref_delta_rule_step_bf16, ref_dequant_absvq4d256_f64, ref_dequant_absvq8d16_f64,
    ref_dequant_absvq8d256_f64, ref_dequant_absvq4096_f64, ref_dflash_attn_bf16,
    ref_dflash_conv_apply, ref_dflash_pack_taps, ref_dflash_qk_norm_rope_kv_append,
    ref_dflash_selector_score, ref_dflash_topk_vocab, ref_embed_nvfp4_bf16, ref_fwht256_bf16,
    ref_fwht256_bf16_to_f32, ref_gated_stream_inject_bf16, ref_gemm_bf16,
    ref_gemm_fp8_b32_ue8m0_bf16, ref_gemm_nvfp4_w4a16, ref_gemv_int8_rowwise_f32,
    ref_gqa_attn_bf16, ref_gqa_attn_bf16_batched, ref_gqa_attn_bf16_splitk, ref_gqa_attn_nvfp4,
    ref_gqa_attn_nvfp4_batched, ref_gqa_attn_sink_bf16, ref_indexer_score_bf16, ref_layernorm_bf16,
    ref_ldlq_batched_chol256_f32, ref_ldlq_t16_gain_stats, ref_mhc_mix_bf16, ref_mhc_post_bf16,
    ref_mhc_pre_bf16, ref_mhc_sinkhorn_f32, ref_moe_absvq4d256_gate_up_swiglu,
    ref_moe_absvq4d256_gate_up_swiglu_csr, ref_moe_absvq4d256_w2_combine,
    ref_moe_absvq4d256_w2_combine_csr, ref_moe_absvq8d16_gate_up_swiglu,
    ref_moe_absvq8d16_gate_up_swiglu_csr, ref_moe_absvq8d16_w2_combine,
    ref_moe_absvq8d16_w2_combine_csr, ref_moe_absvq8d256_gate_up_swiglu,
    ref_moe_absvq8d256_gate_up_swiglu_csr, ref_moe_absvq8d256_w2_combine,
    ref_moe_absvq8d256_w2_combine_csr, ref_moe_absvq4096_gate_up_swiglu,
    ref_moe_absvq4096_gate_up_swiglu_csr, ref_moe_absvq4096_w2_combine,
    ref_moe_absvq4096_w2_combine_csr, ref_moe_bf16_down_combine, ref_moe_bf16_gate_up_swiglu,
    ref_moe_csr_group_u32, ref_moe_expert_nvfp4, ref_moe_mxfp4_gate_up_swiglu,
    ref_moe_mxfp4_gate_up_swiglu_csr, ref_moe_mxfp4_w1_act, ref_moe_mxfp4_w2_combine,
    ref_moe_mxfp4_w2_combine_csr, ref_moe_nvfp4_pe_gate_up_swiglu,
    ref_moe_nvfp4_pe_gate_up_swiglu_csr, ref_moe_nvfp4_pe_w2_combine,
    ref_moe_nvfp4_pe_w2_combine_csr, ref_moe_nvfp4_w2_combine, ref_moe_qtip_v2_gate_up_swiglu_csr,
    ref_moe_qtip_v2_w2_combine_csr, ref_moe_router_group_topk, ref_moe_router_topk,
    ref_moe_t16_gate_up_swiglu_csr, ref_moe_t16_w2_combine_csr, ref_post_norm_add_rmsnorm_bf16,
    ref_qk_norm_kv_append_nvfp4, ref_qk_norm_kv_append_nvfp4_batched,
    ref_qk_norm_rope_kv_append_bf16, ref_qk_norm_rope_kv_append_bf16_batched,
    ref_quant_act_fp8_e4m3, ref_quant_act_nvfp4, ref_quant_nvfp4_to_absvq4d256,
    ref_quant_nvfp4_to_absvq8d16, ref_quant_nvfp4_to_absvq8d256, ref_quant_nvfp4_to_absvq4096,
    ref_quant_pack_nvfp4_b16_bf16, ref_rmsnorm_bf16, ref_rope_interleaved_partial_bf16,
    ref_sample_topkp_dflash_f32, ref_scan_delta_rule, ref_situ_bf16, ref_sparse_kv_attn_sink_bf16,
    ref_sparse_kv_attn_sink_nvfp4, ref_swiglu_bf16, ref_topk_f32_i32,
};
pub use scalar_codec::{
    E2M1_TABLE_F64, bf16_to_f64, dequant_int8_row, dequant_mxfp4_block32, dequant_mxfp8_block32,
    dequant_nvfp4_block16, f16_to_f64, f64_to_bf16, f64_to_f16, f64_to_fp4_e2m1, f64_to_fp8_e4m3,
    f64_to_ue8m0, fp4_e2m1_to_f64, fp8_e4m3_to_f64, ue8m0_to_f64,
};
pub use scalar_ir::{
    ScalarBinaryOp, ScalarBound, ScalarDomain, ScalarExpr, ScalarIndex, ScalarKernelSpec,
    ScalarReduceOp, ScalarStmt, ScalarUnaryOp, lower_scalar_kernel_to_block_ir,
    lower_scalar_kernel_to_block_ir_with_schedule,
};
pub use scan_ir::{ScanExecMode, ScanKind, ScanSpec};
pub use schedule::{
    BindAxis, CUDA_MAX_SMEM_BYTES, KReductionOrder, L2Swizzle, LoadPolicy, METAL_MAX_SMEM_BYTES,
    MmaInst, OccupancyContract, PdlPolicy, PdlTrigger, ReduceScope, ScheduleTransform,
    StageCopyKind, StagingMode, TargetArch, TileSchedule, VULKAN_MAX_SMEM_BYTES,
    VectorizeProofHint, WarpSpecialize,
};
pub use spec::{
    ArgRole, HcInjectMode, KernelArgSpec, KernelBody, KernelProgram, MemLayout, QuantEncoding,
};
pub use stdlib::{
    KernelStdlib, MISTRAL5_KERNEL_NAMES, STDLIB_CORE_SUBMODULE_SOURCES, STDLIB_CUSTOM_NAMES,
    STDLIB_EMBEDDED_SOURCES, STDLIB_PATH_ENV, STDLIB_SUITE_SOURCES, StdlibEntry, StdlibOrigin,
    all_stdlib_custom_kernels, builtin_program, embedded_program, embedded_stdlib_vfs_lookup,
    mistral5_suite_programs, stdlib_flash_decode_splitkv, stdlib_q4_g64_affine_gemv,
    stdlib_qwen4_experts_down_combine_nvfp4_decode,
};
pub use tactic::{KernelContract, KernelRequirements, KernelTactic, ResolvedTacticCandidate};
pub use tiled_gemm_ir::{OutputFusion, TiledGemmSpec, TiledGemmSwizzle};
pub use tune::{
    KNOWN_SCHEDULE_FIELDS, KNOWN_TARGET_PROPS, TuneBinOp, TuneConstraint, TuneExpr, TuneParam,
    TuneSpace, TuneUnaryOp, TuneValue, lookup_target_prop, schedule_context_for,
};
pub use utility_ir::{UtilityOp, UtilitySpec};
#[cfg(feature = "vision")]
pub use vision::{
    VisionDType, VisionKernelSpec, VisionLayout, emit_vision_vulkan,
    emit_vision_vulkan_with_layout, f16_bits_to_f32, f32_to_f16_bits, fsv16_to_nchw,
    is_winograd_fsv16_eligible, nchw_to_fsv16, nchw_to_nhwc_pad4, nhwc_pad4_to_nchw,
    pack_weights_oihw_to_fsv16, pack_weights_oihw_to_nhwc_v4, pack_weights_oihw_to_oc4,
    pack_weights_oihw_to_winograd_fsv16, reference_bgr_to_nv12_f64,
    reference_bilinear_upsample_add_f64, reference_conv2d_fused_f64,
    reference_dsnt2d_soft_argmax_f64, reference_gap_gmp_mlp_f64,
    reference_warp_projective_crop_f64,
};
#[cfg(all(feature = "vision", feature = "backend-cpu-cpp"))]
pub use vision_cpu::{
    CpuVisionOpKind, LaminarCpuOp, emit_cpu_vision_library, pack_weights_oihw_to_cpu_f32_oc8,
    pack_weights_oihw_to_cpu_vnni_oc16_ic4,
};
#[cfg(all(feature = "vision", feature = "backend-level-zero"))]
pub use vision_l0::{
    emit_l0_bayer_rg8_to_nv12, emit_l0_warp_projective_crop_bayer_rg8, emit_level_zero_vision,
    l0_bayer_rg8_to_nv12_dispatch_dims, l0_warp_projective_crop_bayer_rg8_dispatch_dims,
    level_zero_dispatch_dims, reference_bayer_rg8_to_bgr,
};
#[cfg(feature = "vision")]
pub use vision_l0_cnn::{
    L0Activation, L0ResidualMode, L0VisionSpec, emit_level_zero_cnn, level_zero_cnn_dispatch_dims,
    pack_nchw_i8_to_dp4a_isv64, pack_nchw_u8_to_dp4a_isv64, pack_weights_dw3x3_to_fsv16,
    pack_weights_oihw_to_dp4a_osv16_isv64, pack_weights_oihw_to_osv16_isv16,
    reference_bgr_letterbox_stem_f64, reference_c2psa_attn_pe_f64, reference_conv2d_dp4a_i8_f64,
    reference_conv2d_l0_f64, reference_dwconv3x3_f64, reference_sppf_maxpool5x5_f64,
};

/// Canonical symbol names emitted by [`emit_dosa_indexer_cuda_source`] and
/// [`emit_dosa_indexer_metal_source`].
pub const DOSA_INDEXER_KERNEL_NAMES: &[&str] = &[
    "laminar_dosa_fold_q_f32w",
    "laminar_dosa_fold_q_bf16w",
    "laminar_dosa_screen_keys_bf16",
    "laminar_dosa_screen_keys_i8",
    "laminar_dosa_screen_keys_fp8",
    "laminar_dosa_screen_keys_int4",
    "laminar_dosa_select_candidates_i32",
    "laminar_dosa_rerank_bf16",
    "laminar_dosa_rerank_i8",
    "laminar_dosa_rerank_bf16w_bf16",
    "laminar_dosa_rerank_bf16w_fp8",
    "laminar_dosa_rerank_bf16w_int4",
    "laminar_dosa_topk_remap_i32",
    "laminar_dosa_topk_remap_u32",
];

/// Emits the canonical DoSA++ (`flash-indexer`) CUDA C++ kernel bundle for `arch`.
///
/// # Errors
/// Returns an error if `laminar-core` was built without the `backend-cuda` feature.
pub fn emit_dosa_indexer_cuda_source(arch: TargetArch) -> anyhow::Result<String> {
    #[cfg(feature = "backend-cuda")]
    {
        Ok(lower_dosa_cuda::emit_dosa_indexer_cuda_source_inner(arch))
    }
    #[cfg(not(feature = "backend-cuda"))]
    {
        let _ = arch;
        anyhow::bail!("laminar-core was built without the `backend-cuda` feature")
    }
}

/// Emits the canonical DoSA++ (`flash-indexer`) Apple Silicon Metal (MSL 3.1) kernel bundle.
///
/// # Errors
/// Returns an error if `laminar-core` was built without the `backend-metal` feature.
pub fn emit_dosa_indexer_metal_source() -> anyhow::Result<String> {
    #[cfg(feature = "backend-metal")]
    {
        Ok(lower_dosa_metal::emit_dosa_indexer_metal_source_inner())
    }
    #[cfg(not(feature = "backend-metal"))]
    {
        anyhow::bail!("laminar-core was built without the `backend-metal` feature")
    }
}

/// Canonical symbol names emitted by [`emit_turboquant_cuda_source`] and
/// [`emit_turboquant_metal_source`].
pub const TURBOQUANT_KERNEL_NAMES: &[&str] = &[
    "laminar_turboquant_encode_tq2qjl_hd512_bf16",
    "laminar_turboquant_encode_tq3_hd512_bf16",
    "laminar_turboquant_sparse_attn_tq2qjl_hd512_bf16",
    "laminar_turboquant_sparse_attn_tq3_hd512_bf16",
];

/// Emits the canonical `TurboQuant` (`PolarQuant`/FWHT + 2/3-bit Lloyd-Max + 1-bit QJL) CUDA C++
/// kernel bundle for `arch`.
///
/// # Errors
/// Returns an error if `laminar-core` was built without the `backend-cuda` feature.
pub fn emit_turboquant_cuda_source(arch: TargetArch) -> anyhow::Result<String> {
    #[cfg(feature = "backend-cuda")]
    {
        Ok(lower_turboquant_cuda::emit_turboquant_cuda_source_inner(
            arch,
        ))
    }
    #[cfg(not(feature = "backend-cuda"))]
    {
        let _ = arch;
        anyhow::bail!("laminar-core was built without the `backend-cuda` feature")
    }
}

/// Emits the canonical `TurboQuant` Apple Silicon Metal (MSL 3.1) kernel bundle.
///
/// # Errors
/// Returns an error if `laminar-core` was built without the `backend-metal` feature.
pub fn emit_turboquant_metal_source() -> anyhow::Result<String> {
    #[cfg(feature = "backend-metal")]
    {
        Ok(lower_turboquant_metal::emit_turboquant_metal_source_inner())
    }
    #[cfg(not(feature = "backend-metal"))]
    {
        anyhow::bail!("laminar-core was built without the `backend-metal` feature")
    }
}

/// Validates and lowers `program` into target backend source code for `arch`.
///
/// Returns an error if `laminar-core` was built without the corresponding `backend-*` feature.
pub fn emit_kernel(
    program: &KernelProgram,
    arch: TargetArch,
) -> anyhow::Result<EmittedKernelSource> {
    program.emit(arch)
}

/// Lowers `program` into CUDA C++ source for `arch`.
///
/// Returns an error if `laminar-core` was built without the `backend-cuda` feature.
pub fn emit_cuda(program: &KernelProgram, arch: TargetArch) -> anyhow::Result<EmittedKernelSource> {
    #[cfg(feature = "backend-cuda")]
    {
        lower_cuda::emit_cuda(program, arch)
    }
    #[cfg(not(feature = "backend-cuda"))]
    {
        let _ = (program, arch);
        anyhow::bail!("laminar-core was built without the `backend-cuda` feature")
    }
}

/// Lowers a slice of `programs` into a single self-contained CUDA C++ source bundle for `arch`.
///
/// Returns an error if `laminar-core` was built without the `backend-cuda` feature.
pub fn emit_cuda_bundle(programs: &[KernelProgram], arch: TargetArch) -> anyhow::Result<String> {
    #[cfg(feature = "backend-cuda")]
    {
        lower_cuda::emit_cuda_bundle(programs, arch)
    }
    #[cfg(not(feature = "backend-cuda"))]
    {
        let _ = (programs, arch);
        anyhow::bail!("laminar-core was built without the `backend-cuda` feature")
    }
}

/// Lowers `program` into AMD ROCm / HIP C++ source for `arch` (`TargetArch::RocmGfx1201`).
///
/// Returns an error if `laminar-core` was built without the `backend-rocm` feature.
pub fn emit_rocm(program: &KernelProgram, arch: TargetArch) -> anyhow::Result<EmittedKernelSource> {
    #[cfg(feature = "backend-rocm")]
    {
        lower_rocm::emit_rocm(program, arch)
    }
    #[cfg(not(feature = "backend-rocm"))]
    {
        let _ = (program, arch);
        anyhow::bail!("laminar-core was built without the `backend-rocm` feature")
    }
}

/// Lowers a slice of `programs` into a single self-contained AMD ROCm / HIP C++ source bundle
/// for `arch` (`TargetArch::RocmGfx1201`).
///
/// Returns an error if `laminar-core` was built without the `backend-rocm` feature.
pub fn emit_rocm_bundle(programs: &[KernelProgram], arch: TargetArch) -> anyhow::Result<String> {
    #[cfg(feature = "backend-rocm")]
    {
        lower_rocm::emit_rocm_bundle(programs, arch)
    }
    #[cfg(not(feature = "backend-rocm"))]
    {
        let _ = (programs, arch);
        anyhow::bail!("laminar-core was built without the `backend-rocm` feature")
    }
}

/// Lowers `program` into Apple Metal Shading Language (MSL) source.
///
/// Returns an error if `laminar-core` was built without the `backend-metal` feature.
pub fn emit_metal(program: &KernelProgram) -> anyhow::Result<EmittedKernelSource> {
    #[cfg(feature = "backend-metal")]
    {
        lower_metal::emit_metal(program)
    }
    #[cfg(not(feature = "backend-metal"))]
    {
        let _ = program;
        anyhow::bail!("laminar-core was built without the `backend-metal` feature")
    }
}

/// Lowers a slice of `programs` into a single self-contained Apple Metal (MSL) source bundle.
///
/// Returns an error if `laminar-core` was built without the `backend-metal` feature.
pub fn emit_metal_bundle(programs: &[KernelProgram]) -> anyhow::Result<String> {
    #[cfg(feature = "backend-metal")]
    {
        lower_metal::emit_metal_bundle(programs)
    }
    #[cfg(not(feature = "backend-metal"))]
    {
        let _ = programs;
        anyhow::bail!("laminar-core was built without the `backend-metal` feature")
    }
}

/// Lowers `program` into Vulkan GLSL 4.60 compute shader source.
///
/// Returns an error if `laminar-core` was built without the `backend-vulkan` feature.
pub fn emit_vulkan(program: &KernelProgram) -> anyhow::Result<EmittedKernelSource> {
    #[cfg(feature = "backend-vulkan")]
    {
        lower_vulkan::emit_vulkan(program)
    }
    #[cfg(not(feature = "backend-vulkan"))]
    {
        let _ = program;
        anyhow::bail!("laminar-core was built without the `backend-vulkan` feature")
    }
}

/// Lowers `program` into C++20 host CPU SIMD source for `arch`.
///
/// Returns an error if `laminar-core` was built without the `backend-cpu-cpp` feature.
pub fn emit_cpu(program: &KernelProgram, arch: TargetArch) -> anyhow::Result<EmittedKernelSource> {
    #[cfg(feature = "backend-cpu-cpp")]
    {
        lower_cpu::emit_cpu(program, arch)
    }
    #[cfg(not(feature = "backend-cpu-cpp"))]
    {
        let _ = (program, arch);
        anyhow::bail!("laminar-core was built without the `backend-cpu-cpp` feature")
    }
}

/// Lowers a slice of `programs` into a single C++20 host CPU SIMD source bundle for `arch`.
///
/// Returns an error if `laminar-core` was built without the `backend-cpu-cpp` feature.
pub fn emit_cpu_bundle(
    bundle_name: &str,
    programs: &[KernelProgram],
    arch: TargetArch,
) -> anyhow::Result<EmittedKernelSource> {
    #[cfg(feature = "backend-cpu-cpp")]
    {
        lower_cpu::emit_cpu_bundle(bundle_name, programs, arch)
    }
    #[cfg(not(feature = "backend-cpu-cpp"))]
    {
        let _ = (bundle_name, programs, arch);
        anyhow::bail!("laminar-core was built without the `backend-cpu-cpp` feature")
    }
}

/// Lowers `program` into Intel Level Zero OpenCL-C 2.0 source.
///
/// Returns an error if `laminar-core` was built without the `backend-level-zero` feature.
pub fn emit_level_zero(
    program: &KernelProgram,
    target: &crate::target::TargetSpec,
) -> anyhow::Result<EmittedKernelSource> {
    #[cfg(feature = "backend-level-zero")]
    {
        lower_level_zero::emit_level_zero(program, target)
    }
    #[cfg(not(feature = "backend-level-zero"))]
    {
        let _ = (program, target);
        anyhow::bail!("laminar-core was built without the `backend-level-zero` feature")
    }
}

/// Lowers `program` into WebGPU WGSL 1.0 compute shader source.
///
/// Returns an error if `laminar-core` was built without the `backend-wgsl` feature.
pub fn emit_wgsl(
    program: &KernelProgram,
    target: &crate::target::TargetSpec,
) -> anyhow::Result<EmittedKernelSource> {
    #[cfg(feature = "backend-wgsl")]
    {
        lower_wgsl::emit_wgsl(program, target)
    }
    #[cfg(not(feature = "backend-wgsl"))]
    {
        let _ = (program, target);
        anyhow::bail!("laminar-core was built without the `backend-wgsl` feature")
    }
}

/// Lowers `program` into WebGL2 (`#version 300 es`) fragment-compute shader source.
///
/// Returns an error if `laminar-core` was built without the `backend-webgl` feature.
pub fn emit_webgl(
    program: &KernelProgram,
    target: &crate::target::TargetSpec,
) -> anyhow::Result<EmittedKernelSource> {
    #[cfg(feature = "backend-webgl")]
    {
        lower_webgl::emit_webgl(program, target)
    }
    #[cfg(not(feature = "backend-webgl"))]
    {
        let _ = (program, target);
        anyhow::bail!("laminar-core was built without the `backend-webgl` feature")
    }
}

/// Lowers a slice of `programs` into a single Intel Level Zero OpenCL-C 2.0 source bundle.
///
/// Returns an error if `laminar-core` was built without the `backend-level-zero` feature.
pub fn emit_level_zero_bundle(
    programs: &[KernelProgram],
    target: &crate::target::TargetSpec,
) -> anyhow::Result<String> {
    #[cfg(feature = "backend-level-zero")]
    {
        lower_level_zero::emit_level_zero_bundle(programs, target)
    }
    #[cfg(not(feature = "backend-level-zero"))]
    {
        let _ = (programs, target);
        anyhow::bail!("laminar-core was built without the `backend-level-zero` feature")
    }
}

/// Lowers `program` into Keel SSA IR text for JIT compilation.
///
/// Returns an error if `laminar-core` was built without the `backend-keel` feature.
pub fn emit_keel_ir(program: &KernelProgram, arch: TargetArch) -> anyhow::Result<String> {
    #[cfg(feature = "backend-keel")]
    {
        emit_block_keel::emit_keel_ir(program, arch)
    }
    #[cfg(not(feature = "backend-keel"))]
    {
        let _ = (program, arch);
        anyhow::bail!("laminar-core was built without the `backend-keel` feature")
    }
}

/// Emitted backend source artifact and launch metadata returned by all DSL lowerers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmittedKernelSource {
    /// Logical program name from [`KernelProgram::name`].
    pub program_name: String,
    /// Target architecture that generated this source.
    pub arch: TargetArch,
    /// File extension without leading dot (`"cu"`, `"metal"`, `"comp"`, `"cpp"`).
    pub file_ext: String,
    /// Entry-point function/kernel symbol name.
    pub entry_symbol: String,
    /// Complete emitted kernel source text.
    pub source: String,
    /// Suggested compiler flags for NVRTC / nvcc / metal / glslangValidator / clang++.
    pub compile_flags: Vec<String>,
    /// Suggested launch grid `[x, y, z]`.
    pub launch_grid: [u32; 3],
    /// Suggested launch block / threadgroup / workgroup `[x, y, z]`.
    pub launch_block: [u32; 3],
    /// Dynamic shared/threadgroup memory allocation in bytes.
    pub dynamic_smem_bytes: usize,
    /// `true` when the emitted kernel upholds Siphon's PDL pointer & wait ordering invariants.
    pub pdl_safe: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_program_lam_round_trip() {
        let stdlib = KernelStdlib::with_builtins();
        assert_eq!(stdlib.len(), 12);
        for entry in stdlib.entries() {
            let lam = entry.program.to_lam();
            let parsed = KernelProgram::from_lam(&lam).expect("parse program from .lam");
            assert_eq!(
                entry.program, parsed,
                "round-trip mismatch for {}",
                entry.program.name
            );
        }
        // Verify all embedded stdlib/*.lam files are canonically formatted.
        for &(file, src) in STDLIB_EMBEDDED_SOURCES {
            let progs = crate::lang::parse_lam(src)
                .unwrap_or_else(|e| panic!("embedded stdlib/{file} failed to parse: {e}"));
            assert_eq!(
                crate::lang::format_lam_file(&progs),
                src,
                "embedded stdlib/{file} is not canonically formatted"
            );
        }
    }

    #[test]
    fn schedule_validation_rejects_blackwell_features_on_sm89_and_adapts_cleanly() {
        let mut prog = presets::qwen4_nvfp4_gemv_k2048();
        // Preset has PDL enabled -> must fail on sm_89 without adapt.
        let err = prog
            .validate(TargetArch::CudaSm89)
            .expect_err("PDL must be rejected on sm_89");
        assert!(
            err.to_string().contains("PDL"),
            "unexpected sm_89 PDL error: {err}"
        );

        // TMA must be rejected on sm_89.
        prog.schedule.pdl = PdlPolicy::disabled();
        prog.schedule.load_policy = LoadPolicy::TmaBulk;
        assert!(prog.validate(TargetArch::CudaSm89).is_err());

        // Blackwell FP4 MMA must be rejected on sm_89.
        prog.schedule.load_policy = LoadPolicy::CpAsync;
        prog.schedule.mma = MmaInst::CudaMxf4Nvf4Sm120;
        assert!(prog.validate(TargetArch::CudaSm89).is_err());

        // Cluster reduction must be rejected on sm_89.
        prog.schedule.mma = MmaInst::None;
        prog.schedule.reduce_scope = ReduceScope::Cluster { size: 4 };
        assert!(prog.validate(TargetArch::CudaSm89).is_err());

        // adapt_for_arch(CudaSm89) must cleanly lower everything so validate() succeeds.
        let mut full_blackwell = presets::qwen4_nvfp4_gemv_k2048();
        full_blackwell.schedule.load_policy = LoadPolicy::TmaBulk;
        full_blackwell.schedule.mma = MmaInst::CudaMxf4Nvf4Sm120;
        full_blackwell.schedule.reduce_scope = ReduceScope::Cluster { size: 8 };
        let adapted = full_blackwell.adapted_for(TargetArch::CudaSm89);
        adapted
            .validate(TargetArch::CudaSm89)
            .expect("adapted sm_89 schedule must validate cleanly");
        assert!(!adapted.schedule.pdl.enabled);
        assert_eq!(adapted.schedule.load_policy, LoadPolicy::CpAsync);
        assert_eq!(adapted.schedule.reduce_scope, ReduceScope::Block);

        // DGX Spark GB10 (sm_121a) keeps PDL/TMA/FP4 MMA and portable clusters <= 8,
        // rejects non-portable cluster16, and adapts cluster16 cleanly to cluster8.
        for alias in [
            "cuda-sm121a",
            "cuda-sm121",
            "sm_121a",
            "sm121a",
            "sm_121",
            "sm121",
            "gb10",
            "dgx-spark",
        ] {
            assert_eq!(
                alias.parse::<TargetArch>().expect("parse sm121a alias"),
                TargetArch::CudaSm121a
            );
        }
        full_blackwell
            .validate(TargetArch::CudaSm121a)
            .expect("cluster8 + TMA + FP4 + PDL must validate on sm_121a");
        full_blackwell.schedule.reduce_scope = ReduceScope::Cluster { size: 16 };
        assert!(full_blackwell.validate(TargetArch::CudaSm121a).is_err());
        let adapted_spark = full_blackwell.adapted_for(TargetArch::CudaSm121a);
        adapted_spark
            .validate(TargetArch::CudaSm121a)
            .expect("adapted sm_121a schedule must validate cleanly");
        assert!(adapted_spark.schedule.pdl.enabled);
        assert_eq!(adapted_spark.schedule.load_policy, LoadPolicy::TmaBulk);
        assert_eq!(adapted_spark.schedule.mma, MmaInst::CudaMxf4Nvf4Sm120);
        assert_eq!(
            adapted_spark.schedule.reduce_scope,
            ReduceScope::Cluster { size: 8 }
        );
    }

    #[test]
    fn schedule_validation_catches_smem_preload_threads_vec_and_spills() {
        let base = presets::qwen4_bf16_tiled_gemm_verify();

        // preload_stages > stages
        let mut bad_preload = base.clone();
        bad_preload.schedule.preload_stages = bad_preload.schedule.stages + 1;
        assert!(bad_preload.validate(TargetArch::CudaSm120a).is_err());

        // block_threads not a multiple of 32
        let mut bad_threads = base.clone();
        bad_threads.schedule.block_threads = 100;
        assert!(bad_threads.validate(TargetArch::CudaSm120a).is_err());

        // non-power-of-two vec_bytes
        let mut bad_vec = base.clone();
        bad_vec.schedule.vec_bytes = 12;
        assert!(bad_vec.validate(TargetArch::CudaSm120a).is_err());

        // max_spills > 0
        let mut bad_spills = base.clone();
        bad_spills.schedule.occupancy.max_spills = 16;
        assert!(bad_spills.validate(TargetArch::CudaSm120a).is_err());

        // SMEM overflow on CUDA (> 99 KB)
        let mut bad_cuda_smem = base.clone();
        bad_cuda_smem.schedule.occupancy.max_dynamic_smem = CUDA_MAX_SMEM_BYTES + 1024;
        assert!(bad_cuda_smem.validate(TargetArch::CudaSm120a).is_err());
        assert!(bad_cuda_smem.validate(TargetArch::CudaSm89).is_err());

        // SMEM overflow on Metal (> 32 KB)
        let mut bad_metal_smem = base.adapted_for(TargetArch::Metal);
        bad_metal_smem.schedule.occupancy.max_dynamic_smem = METAL_MAX_SMEM_BYTES + 1024;
        assert!(bad_metal_smem.validate(TargetArch::Metal).is_err());
    }

    #[test]
    fn pdl_safety_audit_forbids_restrict_on_activations_and_orders_wait_after_preload() {
        let pdl_presets = [
            presets::qwen4_nvfp4_gemv_k2048(),
            presets::qwen4_nvfp4_gate_up_swiglu(),
            presets::qwen4_rms_norm_quant_mxfp8(),
            presets::qwen4_moe_down_combine_nvfp4(),
        ];

        for preset in pdl_presets {
            assert!(preset.schedule.pdl.enabled);
            let emitted = preset
                .emit(TargetArch::CudaSm120a)
                .expect("PDL preset must emit cleanly on sm_120a");
            assert!(emitted.pdl_safe);

            // Extract the kernel parameter list between `void <sym>(` and `) {`.
            let sig_start = emitted
                .source
                .find(&format!("void {}(", emitted.entry_symbol))
                .expect("kernel signature must exist");
            let sig_rest = &emitted.source[sig_start..];
            let sig_end = sig_rest.find(") {").expect("kernel parameter list end");
            let params_block = &sig_rest[..sig_end];

            // Verify ActivationIn / Metadata pointers NEVER have `__restrict__`.
            for forbidden in [
                "__restrict__ x",
                "__restrict__ residual",
                "__restrict__ expert_in",
                "__restrict__ expert_ids",
                "__restrict__ expert_weights",
            ] {
                assert!(
                    !params_block.contains(forbidden),
                    "PDL violation in {}: found `{forbidden}` in signature:\n{params_block}",
                    preset.name
                );
            }

            // Never emit `.nc` global loads in PDL-active kernels.
            assert!(
                !emitted.source.contains("ld.global.nc"),
                "PDL violation in {}: emitted non-coherent ld.global.nc",
                preset.name
            );

            // Verify branch-guarded `pdl_wait()` is emitted.
            assert!(
                emitted.source.contains("if (pdl_active)")
                    && emitted.source.contains("siphon_dsl::pdl_wait();"),
                "PDL kernel {} must emit branch-guarded pdl_wait()",
                preset.name
            );

            // For presets with weight preload before wait, verify preload appears BEFORE pdl_wait()
            // and activation SMEM staging appears AFTER pdl_wait().
            if matches!(
                preset.body,
                KernelBody::QuantGemv { .. } | KernelBody::SwiGluFused { .. }
            ) {
                let kernel_body = &sig_rest[sig_end..];
                let preload_pos = kernel_body
                    .find("load_weight_evict")
                    .expect("weight preload must appear");
                let wait_pos = kernel_body
                    .find("siphon_dsl::pdl_wait();")
                    .expect("pdl_wait must appear");
                let act_pos = kernel_body
                    .find("siphon_dsl::load_act_f32(x,")
                    .expect("activation load must appear");
                assert!(
                    preload_pos < wait_pos && wait_pos < act_pos,
                    "PDL ordering violated in {}: preload={preload_pos}, wait={wait_pos}, act={act_pos}",
                    preset.name
                );
            }
        }
    }

    #[test]
    fn all_presets_emit_cleanly_across_all_five_backend_families() {
        let targets = [
            TargetArch::CudaSm89,
            TargetArch::CudaSm120a,
            TargetArch::CudaSm121a,
            TargetArch::Metal,
            TargetArch::VulkanCoopMat,
            TargetArch::CpuNeon,
            TargetArch::CpuAvx512,
            TargetArch::CpuAvx2,
        ];

        for preset in all_presets() {
            for arch in targets {
                let adapted = preset.adapted_for(arch);
                let emitted = adapted.emit(arch).unwrap_or_else(|e| {
                    panic!("failed to emit preset {} for {arch}: {e:#}", preset.name)
                });
                assert_ne!(emitted.source, "");
                assert_eq!(emitted.arch, arch);
                assert_eq!(emitted.file_ext, arch.file_ext());

                match arch {
                    TargetArch::CudaSm75
                    | TargetArch::CudaSm80
                    | TargetArch::CudaSm86
                    | TargetArch::CudaSm89 => {
                        assert!(emitted.source.contains("e2m1x2_to_f16x2_sm89"));
                        assert!(emitted.source.contains("__launch_bounds__"));
                        assert!(emitted.source.contains("extern \"C\" __global__"));
                    }
                    TargetArch::CudaSm90a => {
                        assert!(emitted.source.contains("make_wgmma_desc_sw128"));
                        assert!(emitted.source.contains("__launch_bounds__"));
                        assert!(emitted.source.contains("extern \"C\" __global__"));
                    }
                    TargetArch::CudaSm120a | TargetArch::CudaSm121a => {
                        assert!(emitted.source.contains("cvt.rn.f16x2.e2m1x2"));
                        assert!(
                            emitted
                                .source
                                .contains("createpolicy.fractional.L2::evict_first")
                        );
                        assert!(emitted.source.contains("extern \"C\" __global__"));
                    }
                    TargetArch::RocmGfx1201 => {
                        assert!(emitted.source.contains("extern \"C\" __global__"));
                        assert!(emitted.source.contains("namespace laminar_rocm"));
                    }
                    TargetArch::Metal => {
                        assert!(emitted.source.contains("#include <metal_stdlib>"));
                        assert!(emitted.source.contains("kernel void "));
                    }
                    TargetArch::VulkanCoopMat => {
                        assert!(emitted.source.contains("#version 460"));
                        assert!(emitted.source.contains("GL_KHR_shader_subgroup_arithmetic"));
                    }
                    TargetArch::LevelZero => {
                        assert!(emitted.source.contains("kernel void "));
                    }
                    TargetArch::WebGpu => {
                        assert!(emitted.source.contains("@compute"));
                    }
                    TargetArch::WebGl2 => {
                        assert!(emitted.source.contains("#version 300 es"));
                    }
                    TargetArch::CpuAvx512 => {
                        assert!(emitted.source.contains("avx512f,avx512vl"));
                        assert!(emitted.source.contains("_mm512_fmadd_ps"));
                    }
                    TargetArch::CpuAvx2 => {
                        assert!(emitted.source.contains("avx2,fma"));
                        assert!(emitted.source.contains("_mm256_fmadd_ps"));
                    }
                    TargetArch::CpuNeon => {
                        assert!(emitted.source.contains("#include <arm_neon.h>"));
                        assert!(emitted.source.contains("vfmaq_f32"));
                    }
                }
            }
        }
    }

    #[test]
    fn cuda_tiled_gemm_emits_cp_async_and_bf16_mma() {
        let gemm = presets::qwen4_bf16_tiled_gemm_verify();
        for arch in [TargetArch::CudaSm89, TargetArch::CudaSm120a] {
            let emitted = gemm.emit(arch).expect("BF16 tiled GEMM must emit");
            assert!(emitted.source.contains("cp.async.cg.shared.global"));
            assert!(
                emitted
                    .source
                    .contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32")
            );
            assert!(emitted.source.contains("siphon_dsl::cp_async16_cg"));
            assert!(emitted.source.contains("siphon_dsl::mma_bf16_m16n8k16"));
        }

        let metal = gemm
            .adapted_for(TargetArch::Metal)
            .emit(TargetArch::Metal)
            .expect("Metal GEMM");
        assert!(metal.source.contains("simdgroup_float8x8"));
        assert!(metal.source.contains("simdgroup_multiply_accumulate"));

        let vulkan = gemm
            .adapted_for(TargetArch::VulkanCoopMat)
            .emit(TargetArch::VulkanCoopMat)
            .expect("Vulkan coopmat GEMM");
        assert!(vulkan.source.contains("GL_KHR_cooperative_matrix"));
        assert!(vulkan.source.contains("coopMatMulAdd"));
        // MatC must NOT be `writeonly` because AddResidual reads it back.
        assert!(!vulkan.source.contains("writeonly buffer MatC"));
    }

    #[test]
    fn recurrent_gdn_step_emits_cleanly_across_all_backends() {
        let gdn = KernelProgram {
            name: "qwen4_gdn_recurrent_step".to_owned(),
            entry_symbol: None,
            body: KernelBody::RecurrentGdnStep {
                head_dim: 128,
                num_heads: 16,
                state_enc: QuantEncoding::F32,
                num_k_heads: 0,
                l2_norm_qk: false,
                gated_rmsnorm: false,
            },
            schedule: TileSchedule {
                block_threads: 128,
                rows_per_warp: 1,
                tile_m: 128,
                tile_n: 128,
                tile_k: 128,
                split_k: 1,
                vec_bytes: 16,
                unroll: 2,
                load_policy: LoadPolicy::CachedCa,
                stages: 1,
                preload_stages: 0,
                pdl: PdlPolicy::disabled(),
                reduce_scope: ReduceScope::Warp,
                mma: MmaInst::None,
                staging: StagingMode::Smem,
                k_reduce: KReductionOrder::Default,
                l2_swizzle: L2Swizzle::None,
                warp_spec: WarpSpecialize::None,
                occupancy: OccupancyContract::default(),
                transforms: Vec::new(),
            },
            epilogue: vec![EpilogueOp::Clamp {
                min: -32.0,
                max: 32.0,
            }],
            tune_space: None,
            description: "Gated DeltaNet recurrent state update".to_owned(),
        };

        for arch in TargetArch::ALL {
            let emitted = gdn
                .adapted_for(arch)
                .emit(arch)
                .expect("GDN recurrent step must emit cleanly");
            assert_ne!(emitted.source, "");
        }
    }

    #[test]
    fn blackwell_mxf4nvf4_tc_gemm_and_cluster16_gemv_emit_genuine_ptx_and_sm89_fallbacks() {
        assert_eq!(PRESET_NAMES.len(), 9);
        assert_eq!(all_presets().len(), 9);

        // 1. Blackwell mxf4nvf4 Tensor Core GEMM
        let tc = presets::qwen4_nvfp4_tc_gemm_sm120();
        let tc_sm120 = tc
            .emit(TargetArch::CudaSm120a)
            .expect("mxf4nvf4 GEMM must emit on sm_120a");
        assert!(tc_sm120.source.contains(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1."
        ));
        assert!(tc_sm120.source.contains("e2m1.f32.ue4m3"));
        assert!(
            tc_sm120
                .source
                .contains("siphon_dsl::mma_mxf4nvf4_m16n8k64")
        );
        assert!(tc_sm120.source.contains("cp.async.cg.shared.global"));
        assert!(tc_sm120.source.contains("#if SIPHON_HAS_BLACKWELL_FP4"));

        let tc_sm89 = tc
            .adapted_for(TargetArch::CudaSm89)
            .emit(TargetArch::CudaSm89)
            .expect("adapted mxf4nvf4 GEMM must emit on sm_89");
        assert!(tc_sm89.source.contains("e2m1x2_to_f16x2_sm89"));
        assert!(tc_sm89.source.contains("__hfma2"));

        // 2. Blackwell cluster16 DSMEM cross-CTA GEMV
        let c16 = presets::qwen4_nvfp4_gemv_cluster16_sm120();
        let c16_sm120 = c16
            .emit(TargetArch::CudaSm120a)
            .expect("cluster16 GEMV must emit on sm_120a");
        assert!(c16_sm120.source.contains("SIPHON_CLUSTER16_DIMS(16)"));
        assert!(c16_sm120.source.contains("mov.u32 %0, %%cluster_ctarank;"));
        assert!(c16_sm120.source.contains("mapa.shared::cluster.u32"));
        assert!(c16_sm120.source.contains("ld.shared::cluster.f32"));
        assert!(
            c16_sm120
                .source
                .contains("barrier.cluster.arrive.release.aligned;")
        );
        assert!(
            c16_sm120
                .source
                .contains("barrier.cluster.wait.acquire.aligned;")
        );
        assert!(
            c16_sm120
                .source
                .contains("#if !SIPHON_SM89 && SIPHON_CLUSTER16")
        );
        assert!(c16_sm120.launch_grid[0].is_multiple_of(16));

        let c16_sm89 = c16
            .adapted_for(TargetArch::CudaSm89)
            .emit(TargetArch::CudaSm89)
            .expect("adapted cluster16 GEMV must emit on sm_89");
        assert!(
            !c16_sm89
                .source
                .contains("SIPHON_CLUSTER16_DIMS(16) __launch_bounds__")
        );
    }

    #[test]
    fn qwen4_experts_gate_up_nvfp4_decode_matches_exact_dropin_abi_and_pdl_safety() {
        let prog = presets::qwen4_experts_gate_up_nvfp4_decode();
        let sm120 = prog
            .emit(TargetArch::CudaSm120a)
            .expect("drop-in preset must emit on sm_120a");
        assert_eq!(sm120.entry_symbol, "qwen4_experts_gate_up_nvfp4_decode");
        assert_eq!(sm120.launch_grid, [1024, 1, 1]);
        assert_eq!(sm120.launch_block, [128, 1, 1]);
        assert_eq!(sm120.dynamic_smem_bytes, 0);
        assert!(sm120.pdl_safe);
        assert!(!sm120.source.contains("ld.global.nc"));

        let sig_start = sm120
            .source
            .find("void qwen4_experts_gate_up_nvfp4_decode(")
            .expect("drop-in signature must exist");
        let sig_rest = &sm120.source[sig_start..];
        let sig_end = sig_rest.find(") {").expect("signature end");
        let params_block = &sig_rest[..sig_end];
        for expected in [
            "const __nv_bfloat16* x,",
            "const int32_t* topk_ids,",
            "const uint8_t* __restrict__ gate_w,",
            "const uint8_t* __restrict__ gate_s,",
            "const float* __restrict__ gate_s2,",
            "const uint8_t* __restrict__ up_w,",
            "const uint8_t* __restrict__ up_s,",
            "const float* __restrict__ up_s2,",
            "__nv_bfloat16* __restrict__ mid,",
            "int top_k,",
            "int inter,",
            "int hidden",
        ] {
            assert!(
                params_block.contains(expected),
                "missing expected drop-in ABI param `{expected}` in:\n{params_block}"
            );
        }
        assert!(!params_block.contains("__restrict__ x"));
        assert!(!params_block.contains("__restrict__ topk_ids"));

        let body = &sig_rest[sig_end..];
        let wait_pos = body.find("siphon_dsl::pdl_wait();").expect("pdl_wait");
        let trig_pos = body
            .find("siphon_dsl::pdl_trigger();")
            .expect("pdl_trigger");
        let topk_pos = body.find("topk_ids[slot]").expect("topk_ids load");
        assert!(wait_pos < trig_pos && trig_pos < topk_pos);
        assert!(!body.contains("__shared__"));
        assert!(!body.contains("__syncthreads"));

        // Verify .lam omits `grouped_experts` when None and round-trips cleanly.
        let non_grouped_lam = presets::qwen4_nvfp4_gate_up_swiglu().to_lam();
        assert!(!non_grouped_lam.contains("grouped_experts"));
        let parsed = KernelProgram::from_lam(&non_grouped_lam).expect("parse swiglu .lam");
        assert_eq!(parsed, presets::qwen4_nvfp4_gate_up_swiglu());
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verifies all 3 stdlib custom kernels, PDL __restrict__ stripping, and min_sm checks."
    )]
    fn custom_kernel_op_emits_across_all_backends_and_enforces_pdl_and_min_sm() {
        use std::collections::BTreeMap;

        // 1. Verify all 3 self-hosted stdlib CustomKernelOp programs emit across all 7 TargetArchs.
        let stdlib = KernelStdlib::with_builtins();
        assert_eq!(stdlib.len(), 12);
        for name in STDLIB_CUSTOM_NAMES {
            let entry = stdlib.entry(name).expect("stdlib kernel exists");
            let expected_origin = if matches!(entry.program.body, KernelBody::Custom(_)) {
                StdlibOrigin::StdlibCustom
            } else {
                StdlibOrigin::Builtin
            };
            assert_eq!(entry.origin, expected_origin);
            for arch in TargetArch::ALL {
                let adapted = entry.program.adapted_for(arch);
                if let KernelBody::Custom(custom) = &adapted.body
                    && let Some(InlineTarget::CudaPtx { min_sm, .. }) = custom.resolve_target(arch)
                    && arch.cuda_sm_num().is_some_and(|sm| *min_sm > sm)
                {
                    assert!(adapted.emit(arch).is_err());
                    continue;
                }
                let emitted = adapted.emit(arch).unwrap_or_else(|e| {
                    panic!("stdlib custom kernel {name} failed on {arch}: {e:#}")
                });
                assert_ne!(emitted.source, "");
                assert_eq!(emitted.arch, arch);
                assert!(emitted.pdl_safe);
            }
        }

        // 2. Verify PDL safety on stdlib_qwen4_experts_down_combine_nvfp4_decode:
        //    exact ABI symbol name, NO __restrict__ on ActivationIn/Metadata, 40-load preload before pdl_wait().
        let dc = stdlib_qwen4_experts_down_combine_nvfp4_decode();
        let dc_sm120 = dc
            .emit(TargetArch::CudaSm120a)
            .expect("down_combine emits on sm_120a");
        assert_eq!(
            dc_sm120.entry_symbol,
            "qwen4_experts_down_combine_nvfp4_decode"
        );
        let sig_start = dc_sm120
            .source
            .find("void qwen4_experts_down_combine_nvfp4_decode(")
            .expect("exact drop-in signature");
        let sig_rest = &dc_sm120.source[sig_start..];
        let sig_end = sig_rest.find(") {").expect("signature end");
        let params = &sig_rest[..sig_end];
        for forbidden in [
            "__restrict__ mid",
            "__restrict__ topk_ids",
            "__restrict__ topk_weights",
            "__restrict__ shared_out",
            "__restrict__ shared_gate",
        ] {
            assert!(
                !params.contains(forbidden),
                "PDL violation: found `{forbidden}` in:\n{params}"
            );
        }
        for required in [
            "const uint8_t* __restrict__ down_w",
            "const uint8_t* __restrict__ down_s",
            "const float* __restrict__ down_s2",
        ] {
            assert!(
                params.contains(required),
                "missing expected read-only restrict param `{required}` in:\n{params}"
            );
        }
        assert!(!dc_sm120.source.contains("ld.global.nc"));
        let body = &sig_rest[sig_end..];
        let preload_pos = body.find("load_weight_u2_evict").expect("weight preload");
        let wait_pos = body.find("siphon_dsl::pdl_wait();").expect("pdl_wait");
        let mid_pos = body.find("dot16_e2m1_bf16(mp,").expect("mid consumer");
        assert!(preload_pos < wait_pos && wait_pos < mid_pos);

        // 3. Verify min_sm = 120 custom PTX kernel is rejected on sm_89 and accepted on sm_120a,
        //    and auto-wraps pdl_wait() + strips __restrict__ on ActivationIn!
        let mut sm120_only_targets = BTreeMap::new();
        sm120_only_targets.insert(
            "cuda".to_owned(),
            InlineTarget::CudaPtx {
                min_sm: 120,
                includes: Vec::new(),
                helper_code: String::new(),
                body_code: "    out[threadIdx.x] = act_in[threadIdx.x] * weight[threadIdx.x];"
                    .to_owned(),
                uses_pdl: true,
                pdl_mode: None,
                source_loc: SourceLoc::default(),
            },
        );
        let custom_sm120 = KernelProgram {
            name: "custom_tcgen05_probe".to_owned(),
            entry_symbol: None,
            body: KernelBody::Custom(CustomKernelOp {
                op_name: "custom_tcgen05_probe".to_owned(),
                dim_params: Vec::new(),
                args: vec![
                    KernelArgSpec {
                        name: "weight".to_owned(),
                        role: ArgRole::ReadOnlyWeight,
                        encoding: QuantEncoding::F32,
                        layout: MemLayout::RowMajor,
                        read_only: true,
                        shape: None,
                    },
                    KernelArgSpec {
                        name: "act_in".to_owned(),
                        role: ArgRole::ActivationIn,
                        encoding: QuantEncoding::F32,
                        layout: MemLayout::RowMajor,
                        read_only: true,
                        shape: None,
                    },
                    KernelArgSpec {
                        name: "out".to_owned(),
                        role: ArgRole::Output,
                        encoding: QuantEncoding::F32,
                        layout: MemLayout::RowMajor,
                        read_only: false,
                        shape: None,
                    },
                ],
                scalar_params: Vec::new(),
                param_order: Vec::new(),
                grid_expr: [1, 1, 1],
                grid_sym: None,
                smem_bytes: 0,
                targets: sm120_only_targets,
                uses_preludes: Vec::new(),
                preludes: BTreeMap::new(),
                fallback_op: None,
                doc: "Blackwell-only custom PTX probe".to_owned(),
            }),
            schedule: TileSchedule {
                block_threads: 32,
                rows_per_warp: 1,
                tile_m: 1,
                tile_n: 32,
                tile_k: 32,
                split_k: 1,
                vec_bytes: 16,
                unroll: 1,
                load_policy: LoadPolicy::CachedCa,
                stages: 1,
                preload_stages: 0,
                pdl: PdlPolicy {
                    enabled: true,
                    wait_after_preload: false,
                    trigger: PdlTrigger::AfterStore,
                },
                reduce_scope: ReduceScope::Warp,
                mma: MmaInst::None,
                staging: StagingMode::Smem,
                k_reduce: KReductionOrder::Default,
                l2_swizzle: L2Swizzle::None,
                warp_spec: WarpSpecialize::None,
                occupancy: OccupancyContract::default(),
                transforms: Vec::new(),
            },
            epilogue: Vec::new(),
            tune_space: None,
            description: "Blackwell-only min_sm=120 test".to_owned(),
        };
        let err = custom_sm120
            .adapted_for(TargetArch::CudaSm89)
            .validate(TargetArch::CudaSm89)
            .expect_err("min_sm=120 must be rejected on sm_89");
        assert!(err.to_string().contains("min_sm") || err.to_string().contains("SM >= 120"));

        let emitted = custom_sm120
            .emit(TargetArch::CudaSm120a)
            .expect("min_sm=120 emits on sm_120a");
        assert!(emitted.source.contains("const float* __restrict__ weight"));
        assert!(!emitted.source.contains("__restrict__ act_in"));
        assert!(emitted.source.contains("siphon_dsl::pdl_wait();"));
        assert!(emitted.source.contains("siphon_dsl::pdl_trigger();"));
    }

    #[test]
    fn kernel_stdlib_lam_export_and_reload_round_trip() {
        let dir = std::env::temp_dir().join(format!(
            "laminar_dsl_stdlib_roundtrip_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let original = KernelStdlib::with_builtins();
        assert_eq!(original.len(), 12);

        let exported = original
            .export_lam_dir(&dir)
            .expect("export stdlib .lam dir");
        assert_eq!(exported, 12);

        let mut reloaded = KernelStdlib::new();
        let loaded = reloaded.load_dir(&dir).expect("load stdlib .lam dir");
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(loaded, 12);
        assert_eq!(reloaded.names(), original.names());

        for name in original.names() {
            assert_eq!(
                original.get(name),
                reloaded.get(name),
                ".lam round-trip mismatch for stdlib kernel {name}"
            );
            assert_eq!(
                reloaded.entry(name).expect("entry").origin,
                StdlibOrigin::ExternalLam
            );
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verifies all new/upgraded attention, MLA, GDN, conv1d, SSM, and RoPE ops across all 7 TargetArchs."
    )]
    fn generic_attention_and_sequence_mixing_ops_emit_across_all_backends() {
        let base_sched = TileSchedule {
            block_threads: 128,
            rows_per_warp: 1,
            tile_m: 16,
            tile_n: 32,
            tile_k: 64,
            split_k: 1,
            vec_bytes: 16,
            unroll: 2,
            load_policy: LoadPolicy::CachedCa,
            stages: 1,
            preload_stages: 0,
            pdl: PdlPolicy {
                enabled: true,
                wait_after_preload: false,
                trigger: PdlTrigger::AfterStore,
            },
            reduce_scope: ReduceScope::Warp,
            mma: MmaInst::None,
            staging: StagingMode::Smem,
            k_reduce: KReductionOrder::Default,
            l2_swizzle: L2Swizzle::None,
            warp_spec: WarpSpecialize::None,
            occupancy: OccupancyContract::default(),
            transforms: Vec::new(),
        };

        let programs = vec![
            KernelProgram {
                name: "test_gqa_shared_gated".to_owned(),
                entry_symbol: None,
                body: KernelBody::AttentionDecode {
                    head_dim: 256,
                    num_q_heads: 24,
                    num_kv_heads: 4,
                    kv_enc: QuantEncoding::Fp8E4m3,
                    split_kv: 4,
                    sliding_window: None,
                    sink_tokens: 0,
                    logit_softcap: None,
                    gqa_group_shared: true,
                    output_gate: true,
                    paged_block_size: None,
                },
                schedule: base_sched.clone(),
                epilogue: Vec::new(),
                tune_space: None,
                description: "GQA-6 shared KV gated attention".to_owned(),
            },
            KernelProgram {
                name: "test_gqa_swa_sink_softcap_paged".to_owned(),
                entry_symbol: None,
                body: KernelBody::AttentionDecode {
                    head_dim: 128,
                    num_q_heads: 32,
                    num_kv_heads: 8,
                    kv_enc: QuantEncoding::Bf16,
                    split_kv: 4,
                    sliding_window: Some(4096),
                    sink_tokens: 4,
                    logit_softcap: Some(50.0),
                    gqa_group_shared: false,
                    output_gate: false,
                    paged_block_size: Some(16),
                },
                schedule: base_sched.clone(),
                epilogue: Vec::new(),
                tune_space: None,
                description: "SWA + sinks + softcap + paged KV decode".to_owned(),
            },
            KernelProgram {
                name: "test_split_reduce".to_owned(),
                entry_symbol: None,
                body: KernelBody::AttentionSplitReduce {
                    head_dim: 256,
                    num_q_heads: 24,
                    split_kv: 4,
                    out_enc: QuantEncoding::Bf16,
                    output_gate: false,
                },
                schedule: base_sched.clone(),
                epilogue: Vec::new(),
                tune_space: None,
                description: "FlashDecoding stage-2 LSE reduce".to_owned(),
            },
            KernelProgram {
                name: "test_prefill_gqa".to_owned(),
                entry_symbol: None,
                body: KernelBody::AttentionPrefill {
                    head_dim: 128,
                    num_q_heads: 24,
                    num_kv_heads: 4,
                    sliding_window: Some(4096),
                    logit_softcap: Some(30.0),
                    causal: true,
                    save_lse: false,
                    varlen: false,
                    out_enc: None,
                },
                schedule: base_sched.clone(),
                epilogue: Vec::new(),
                tune_space: None,
                description: "Causal GQA prefill".to_owned(),
            },
            KernelProgram {
                name: "test_mla_deepseek".to_owned(),
                entry_symbol: None,
                body: KernelBody::MlaDecode {
                    kv_lora_rank: 512,
                    qk_rope_head_dim: 64,
                    v_head_dim: 128,
                    num_q_heads: 128,
                    kv_enc: QuantEncoding::Fp8E4m3,
                    split_kv: 4,
                },
                schedule: base_sched.clone(),
                epilogue: Vec::new(),
                tune_space: None,
                description: "DeepSeek MLA absorbed decode".to_owned(),
            },
            KernelProgram {
                name: "test_gdn_qwen27b".to_owned(),
                entry_symbol: None,
                body: KernelBody::RecurrentGdnStep {
                    head_dim: 128,
                    num_heads: 48,
                    state_enc: QuantEncoding::F32,
                    num_k_heads: 16,
                    l2_norm_qk: true,
                    gated_rmsnorm: true,
                },
                schedule: base_sched.clone(),
                epilogue: Vec::new(),
                tune_space: None,
                description: "Qwen 27B 16K/48V GDN step".to_owned(),
            },
            KernelProgram {
                name: "test_causal_conv1d".to_owned(),
                entry_symbol: None,
                body: KernelBody::CausalConv1dStep {
                    channels: 10240,
                    kernel_size: 4,
                    silu: true,
                    act_enc: QuantEncoding::Bf16,
                },
                schedule: base_sched.clone(),
                epilogue: Vec::new(),
                tune_space: None,
                description: "Depthwise causal conv1d + SiLU".to_owned(),
            },
            KernelProgram {
                name: "test_mamba2_ssm".to_owned(),
                entry_symbol: None,
                body: KernelBody::RecurrentSsmStep {
                    num_heads: 64,
                    head_dim: 64,
                    d_state: 128,
                    state_enc: QuantEncoding::F32,
                },
                schedule: base_sched.clone(),
                epilogue: Vec::new(),
                tune_space: None,
                description: "Mamba-2 SSD recurrent step".to_owned(),
            },
            KernelProgram {
                name: "test_rope_qknorm_kv_write".to_owned(),
                entry_symbol: None,
                body: KernelBody::RopeQkNormKvWrite {
                    head_dim: 256,
                    num_q_heads: 24,
                    num_kv_heads: 4,
                    rot_dim: 64,
                    rope_theta: 10_000_000.0,
                    one_plus_weight: true,
                    qk_norm: true,
                    kv_enc: QuantEncoding::Fp8E4m3,
                },
                schedule: base_sched,
                epilogue: Vec::new(),
                tune_space: None,
                description: "Partial RoPE + 1+w QK-RMSNorm + FP8 KV write".to_owned(),
            },
        ];

        for prog in &programs {
            // Verify .lam round-trip idempotency.
            let lam = prog.to_lam();
            let parsed = KernelProgram::from_lam(&lam)
                .unwrap_or_else(|e| panic!("failed to round-trip {}: {e}", prog.name));
            assert_eq!(&parsed, prog, "round-trip mismatch for {}", prog.name);

            for arch in TargetArch::ALL {
                let adapted = prog.adapted_for(arch);
                let emitted = adapted
                    .emit(arch)
                    .unwrap_or_else(|e| panic!("failed to emit {} for {arch}: {e:#}", prog.name));
                assert_ne!(emitted.source, "");
                assert!(emitted.pdl_safe);
                if arch == TargetArch::CudaSm120a {
                    assert!(
                        emitted.source.contains("siphon_dsl::pdl_wait();"),
                        "{} missing pdl_wait on sm_120a",
                        prog.name
                    );
                    assert!(
                        !emitted.source.contains("ld.global.nc"),
                        "{} emitted forbidden ld.global.nc under PDL",
                        prog.name
                    );
                }
            }
        }
    }

    #[test]
    fn fa2_lse_round_trip_and_cuda_emit() {
        let fwd_lam = r"
kernel fa2_fwd_lse {
    op attention_prefill(
        head_dim = 128,
        q_heads = 32,
        kv_heads = 8,
        causal = true,
        save_lse = true,
    );
    schedule {
        threads: 128,
        tile: (64, 64, 128),
        rows_per_warp: 1,
        split_k: 1,
        vec_bytes: 16,
        unroll: 4,
        load: cp_async,
        stages: 2,
        preload: 0,
        reduce: warp,
        mma: cuda_m16n8k16_bf16,
    }
}
";
        let bwd_lam = r"
kernel fa2_bwd_kv_outer {
    op attention_bwd(
        head_dim = 128,
        q_heads = 32,
        kv_heads = 8,
        causal = true,
        act = bf16,
        use_lse = true,
    );
    schedule {
        threads: 256,
        tile: (64, 64, 128),
        rows_per_warp: 1,
        split_k: 1,
        vec_bytes: 16,
        unroll: 4,
        load: cp_async,
        stages: 2,
        preload: 0,
        reduce: warp,
        mma: cuda_m16n8k16_bf16,
    }
}
";
        let fwd = KernelProgram::from_lam(fwd_lam).expect("parse fa2_fwd_lse");
        assert_eq!(
            KernelProgram::from_lam(&fwd.to_lam()).expect("round-trip fa2_fwd_lse"),
            fwd
        );
        let fwd_cu = fwd.emit(TargetArch::CudaSm89).expect("emit fa2_fwd_lse");
        assert!(fwd_cu.source.contains("float* __restrict__ lse"));

        let bwd = KernelProgram::from_lam(bwd_lam).expect("parse fa2_bwd_kv_outer");
        assert_eq!(
            KernelProgram::from_lam(&bwd.to_lam()).expect("round-trip fa2_bwd_kv_outer"),
            bwd
        );
        let bwd_cu = bwd
            .emit(TargetArch::CudaSm89)
            .expect("emit fa2_bwd_kv_outer");
        assert!(bwd_cu.source.contains("void fa2_bwd_kv_outer_prep("));
        assert!(bwd_cu.source.contains("void fa2_bwd_kv_outer("));
        assert!(bwd_cu.source.contains("void fa2_bwd_kv_outer_dq_cast("));
    }

    #[test]
    fn fp8_transpose_and_vec_bwd_cuda_emit() {
        let fp8_tn = KernelProgram::from_lam(
            r"
kernel fp8_dw {
    op tiled_gemm(m = 4096, n = 4096, k = 2048, weight = fp8_e4m3, act = fp8_e4m3, out = bf16, trans_a = true, trans_b = false, accumulate = true);
    schedule { threads: 256, tile: (64, 128, 64), rows_per_warp: 1, split_k: 1, vec_bytes: 16, unroll: 4, load: cp_async, stages: 4, preload: 0, reduce: warp, mma: cuda_m16n8k16_bf16, }
}
",
        )
        .expect("parse fp8_dw");
        let fp8_cu = fp8_tn.emit(TargetArch::CudaSm89).expect("emit fp8_dw");
        assert!(fp8_cu.source.contains("ldmatrix_x4_trans_smem"));
        assert!(fp8_cu.source.contains("0x6420u"));
        assert!(fp8_cu.source.contains("mma_fp8_m16n8k32"));

        let rms_fp8 = KernelProgram::from_lam(
            r"
kernel rms_fp8_out {
    op rms_norm(hidden = 4096, eps = 1e-5, one_plus_weight = false);
    schedule { threads: 256, tile: (1, 1, 4096), rows_per_warp: 1, split_k: 1, vec_bytes: 16, unroll: 4, load: cached_ca, stages: 1, preload: 0, reduce: block, mma: none, }
    epilogue { quantize_out(fp8_e4m3); }
}
",
        )
        .expect("parse rms_fp8_out");
        let rms_cu = rms_fp8
            .emit(TargetArch::CudaSm89)
            .expect("emit rms_fp8_out");
        assert!(rms_cu.source.contains("pack_e4m3x2_f32"));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "End-to-end emission regression test for varlen FA2, MXFP8, and sm_89 SwiGLU."
    )]
    fn varlen_fa2_bf16_out_mxfp8_and_sm89_swiglu_no_zero_array() {
        // 1. Varlen Tensor Core FA2 Fwd + KV-Outer Bwd with direct BF16 out/d_k/d_v
        let prefill_prog = KernelProgram::from_lam(
            r"
kernel fa2_varlen_fwd_bf16 {
    op attention_prefill(head_dim = 64, q_heads = 12, kv_heads = 4, causal = true, save_lse = true, varlen = true, out = bf16);
    schedule { threads: 128, tile: (64, 64, 64), rows_per_warp: 1, split_k: 1, vec_bytes: 16, unroll: 1, load: cp_async, stages: 1, preload: 0, reduce: warp, mma: cuda_m16n8k16_bf16, }
}
",
        )
        .expect("parse fa2_varlen_fwd_bf16");
        assert_eq!(
            KernelProgram::from_lam(&prefill_prog.to_lam()).expect("roundtrip varlen fwd"),
            prefill_prog
        );
        let fwd_cu = prefill_prog
            .emit(TargetArch::CudaSm120a)
            .expect("emit varlen fwd");
        assert!(fwd_cu.source.contains("mma_bf16_m16n8k16"));
        assert!(fwd_cu.source.contains("__nv_bfloat16*"));
        assert!(fwd_cu.source.contains("__floats2bfloat162_rn"));
        assert!(fwd_cu.source.contains("cu_seqlens"));

        let backward_prog = KernelProgram::from_lam(
            r"
kernel fa2_varlen_bwd_bf16 {
    op attention_bwd(head_dim = 64, q_heads = 12, kv_heads = 4, causal = true, act = bf16, use_lse = true, varlen = true, out = bf16);
    schedule { threads: 256, tile: (64, 64, 64), rows_per_warp: 1, split_k: 1, vec_bytes: 16, unroll: 1, load: cp_async, stages: 1, preload: 0, reduce: warp, mma: cuda_m16n8k16_bf16, }
}
",
        )
        .expect("parse fa2_varlen_bwd_bf16");
        assert_eq!(
            KernelProgram::from_lam(&backward_prog.to_lam()).expect("roundtrip varlen bwd"),
            backward_prog
        );
        let bwd_cu = backward_prog
            .emit(TargetArch::CudaSm120a)
            .expect("emit varlen bwd");
        assert!(bwd_cu.source.contains("void fa2_varlen_bwd_bf16_prep("));
        assert!(bwd_cu.source.contains("void fa2_varlen_bwd_bf16("));
        assert!(bwd_cu.source.contains("void fa2_varlen_bwd_bf16_dq_cast("));
        assert!(bwd_cu.source.contains("__nv_bfloat16* __restrict__ d_k"));
        assert!(bwd_cu.source.contains("__nv_bfloat16* __restrict__ d_v"));

        // 2. 1x32 MXFP8 quantize + Blackwell mxf8f6f4 GEMM across backends
        let q_mxfp8 = KernelProgram::from_lam(
            r"
kernel quant_mxfp8_768 {
    op quantize_mxfp8(cols = 768, act = bf16);
    schedule { threads: 256, tile: (1, 1, 768), rows_per_warp: 1, split_k: 1, vec_bytes: 16, unroll: 1, load: cached_ca, stages: 1, preload: 0, reduce: warp, mma: none, }
}
",
        )
        .expect("parse quant_mxfp8_768");
        assert_eq!(
            KernelProgram::from_lam(&q_mxfp8.to_lam()).expect("roundtrip quant_mxfp8"),
            q_mxfp8
        );
        for arch in [
            TargetArch::CudaSm120a,
            TargetArch::CudaSm89,
            TargetArch::Metal,
            TargetArch::VulkanCoopMat,
            TargetArch::CpuNeon,
        ] {
            let emitted = q_mxfp8
                .adapted_for(arch)
                .emit(arch)
                .expect("emit quant_mxfp8");
            assert_ne!(emitted.source, "");
        }

        let gemm_mxf8 = KernelProgram::from_lam(
            r"
kernel gemm_mxf8_bw {
    op tiled_gemm(m = 1024, n = 1024, k = 1024, weight = mxfp8, act = mxfp8, out = bf16);
    schedule { threads: 128, tile: (64, 64, 64), rows_per_warp: 1, split_k: 1, vec_bytes: 16, unroll: 1, load: cp_async, stages: 1, preload: 0, reduce: warp, mma: cuda_mxf8_sm120, }
}
",
        )
        .expect("parse gemm_mxf8_bw");
        let gemm_cu = gemm_mxf8
            .emit(TargetArch::CudaSm120a)
            .expect("emit gemm_mxf8 sm120a");
        assert!(
            gemm_cu
                .source
                .contains("kind::mxf8f6f4.block_scale.scale_vec::1X")
        );
        assert!(gemm_cu.source.contains("mma_mxf8_m16n8k32"));
        let gemm_sm89 = gemm_mxf8
            .adapted_for(TargetArch::CudaSm89)
            .emit(TargetArch::CudaSm89)
            .expect("emit gemm_mxf8 sm89");
        assert!(gemm_sm89.source.contains("mma_mxf8_m16n8k32"));

        // 3. SwiGluFused on sm_89 must NOT emit zero-sized wg_pre/wu_pre arrays
        let swiglu = KernelProgram::from_lam(
            r"
kernel swiglu_sm89_check {
    op swiglu_fused(hidden = 2048, intermediate = 5120, weight = int4_g32, act = bf16, out = bf16);
    schedule { threads: 128, tile: (1, 1, 2048), rows_per_warp: 2, split_k: 1, vec_bytes: 16, unroll: 1, load: streaming_cs, stages: 1, preload: 0, reduce: warp, mma: none, }
    epilogue { silu_mul_gate(); }
}
",
        )
        .expect("parse swiglu_sm89_check");
        let swiglu_cu = swiglu
            .emit(TargetArch::CudaSm89)
            .expect("emit swiglu_sm89_check");
        assert!(!swiglu_cu.source.contains("wg_pre["));
        assert!(!swiglu_cu.source.contains("wu_pre["));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Verifies all 14 INT8 and generalized HINT4XL kernels across all 6 backend targets."
    )]
    fn int8_tc_dp4a_and_hint4xl_kernels_emit_across_backends() {
        let src = include_str!("../../../../stdlib/int8_kernels.lam");
        let programs = crate::lang::parse_lam(src).expect("parse stdlib/int8_kernels.lam");
        assert_eq!(programs.len(), 14);

        for prog in &programs {
            // Every kernel must emit cleanly on both Ada sm_89 and Blackwell sm_120a.
            let cu_sm89 = prog
                .adapted_for(TargetArch::CudaSm89)
                .emit(TargetArch::CudaSm89)
                .expect("emit CUDA sm_89");
            let cu_sm120 = prog
                .adapted_for(TargetArch::CudaSm120a)
                .emit(TargetArch::CudaSm120a)
                .expect("emit CUDA sm_120a");
            assert_ne!(cu_sm89.source, "");
            assert_ne!(cu_sm120.source, "");

            match prog.name.as_str() {
                "int8_gemm_tc_128x128" | "int8_gemm_tc_128x128_i32" => {
                    assert!(
                        cu_sm89
                            .source
                            .contains("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32")
                    );
                    assert!(cu_sm89.source.contains("siphon_dsl::mma_int8_m16n8k32"));
                    assert!(cu_sm89.source.contains("int32_t acc[kSubM][kSubN][4]"));
                    assert!(cu_sm89.source.contains("cp_async16_cg_smem"));
                    assert!(prog.tune_space.is_some());
                }
                "int8_gemm_scaled_tc_128x128" | "int8_gemm_scaled_tc_64x128" => {
                    assert!(cu_sm89.source.contains("siphon_dsl::mma_int8_m16n8k32"));
                    assert!(cu_sm89.source.contains("scale_a"));
                    assert!(cu_sm89.source.contains("scale_b"));
                    assert!(cu_sm89.source.contains("cp_async16_cg_smem"));
                    assert!(prog.tune_space.is_some());
                }
                "rmsnorm_res_quant_int8_k4096" => {
                    assert!(cu_sm89.source.contains("pack_i8x4_f32"));
                    assert!(cu_sm89.source.contains("out_scales[row] = row_scale"));
                    assert!(cu_sm120.source.contains("pdl_wait()"));
                    assert!(prog.tune_space.is_some());
                }
                "rope_qknorm_kv_write_int8_d128" => {
                    assert!(cu_sm89.source.contains("amax / 127.0f"));
                    assert!(cu_sm89.source.contains("int8_t* k_cache"));
                    assert!(prog.tune_space.is_some());
                }
                "attention_decode_int8_kv_d128" => {
                    assert!(cu_sm89.source.contains("siphon_dsl::decode_i8x4"));
                    assert!(cu_sm89.source.contains("const int8_t* k_cache"));
                    assert!(prog.tune_space.is_some());
                }
                "int8_gemv_dp4a_k4096" | "int8_swiglu_dp4a_k2048" => {
                    assert!(cu_sm89.source.contains("siphon_dsl::dot16_i8_dp4a"));
                    assert!(cu_sm89.source.contains("int8_t x_smem_i8[]"));
                    assert!(cu_sm120.source.contains("pdl_wait()"));
                    assert!(prog.tune_space.is_some());
                }
                "int8_moe_gate_up_dp4a" => {
                    assert!(cu_sm89.source.contains("siphon_dsl::dot16_i8_dp4a"));
                    assert!(cu_sm89.source.contains("expert_ids"));
                    assert!(cu_sm89.source.contains("expert_row_offset"));
                    assert!(cu_sm120.source.contains("pdl_wait()"));
                    assert!(prog.tune_space.is_some());
                }
                "int8_moe_combine_k512" => {
                    assert!(cu_sm89.source.contains("siphon_dsl::dot4_i8_f4"));
                    assert!(prog.tune_space.is_some());
                }
                "stdlib_hint4xl_gemv_dp4a" => {
                    assert!(cu_sm89.source.contains("kLaminarGemvH256SignMask"));
                    assert!(cu_sm89.source.contains("laminar_gemv_decode_lut16_8w"));
                    assert!(cu_sm89.source.contains("__dp4a"));
                }
                "stdlib_hint4xl_gate_up_dp4a" => {
                    assert!(cu_sm89.source.contains("kLaminarH256SignMask"));
                    assert!(cu_sm89.source.contains("laminar_decode_lut16_8w"));
                    assert!(cu_sm89.source.contains("__dp4a"));
                    assert!(cu_sm89.source.contains("num_blks"));
                }
                "stdlib_hint4xl_down_combine_dp4a" => {
                    assert!(cu_sm89.source.contains("kLaminarDnH256SignMask"));
                    assert!(cu_sm89.source.contains("laminar_dn_decode_lut16_8w"));
                    assert!(cu_sm89.source.contains("__dp4a"));
                    assert!(cu_sm89.source.contains("num_blks"));
                }
                other => panic!("unexpected kernel {other}"),
            }

            // ALL 14 kernels (including generalized HINT4XL) must emit cleanly across
            // Metal, Vulkan/RDNA, CPU AVX-512, and CPU NEON.
            for arch in [
                TargetArch::Metal,
                TargetArch::VulkanCoopMat,
                TargetArch::CpuAvx512,
                TargetArch::CpuNeon,
            ] {
                let emitted = prog
                    .adapted_for(arch)
                    .emit(arch)
                    .unwrap_or_else(|e| panic!("emit {} on {arch}: {e}", prog.name));
                assert_ne!(emitted.source, "");
            }
        }

        #[cfg(feature = "graph")]
        {
            // Verify consumer GeForce 2x INT8 vs BF16/FP8-F32 roofline in cost_model.
            let rtx4090 = crate::target::TargetSpec::from_preset("rtx4090").expect("rtx4090");
            let rtx5090 = crate::target::TargetSpec::from_preset("rtx5090").expect("rtx5090");
            let i8_4090 = crate::cost_model::peak_tflops_for(&rtx4090, MmaInst::CudaM16n8k32Int8);
            let bf_4090 = crate::cost_model::peak_tflops_for(&rtx4090, MmaInst::CudaM16n8k16Bf16);
            assert!(i8_4090 >= bf_4090 * 1.95 && i8_4090 > 650.0);
            let i8_5090 = crate::cost_model::peak_tflops_for(&rtx5090, MmaInst::CudaM16n8k32Int8);
            let bf_5090 = crate::cost_model::peak_tflops_for(&rtx5090, MmaInst::CudaM16n8k16Bf16);
            assert!(i8_5090 >= bf_5090 * 1.95 && i8_5090 > 830.0);
        }

        // Verify embedded_program lookup and multi-kernel emit_cuda_bundle isolation.
        let bundle_progs: Vec<KernelProgram> = [
            "stdlib_hint4xl_gate_up_dp4a",
            "stdlib_hint4xl_down_combine_dp4a",
            "qwen4_rms_norm_1p",
            "qwen4_experts_gate_up_nvfp4_decode",
            "qwen4_experts_down_combine_nvfp4_decode",
        ]
        .into_iter()
        .map(|name| embedded_program(name).unwrap_or_else(|| panic!("missing embedded {name}")))
        .collect();
        let bundled =
            emit_cuda_bundle(&bundle_progs, TargetArch::CudaSm89).expect("emit_cuda_bundle sm_89");
        assert!(bundled.contains("namespace laminar_k_0"));
        assert!(bundled.contains("namespace laminar_k_4"));
        assert!(bundled.contains("void stdlib_hint4xl_gate_up_dp4a("));
        assert!(bundled.contains("void qwen4_experts_down_combine_nvfp4_decode("));
        assert!(
            !bundled.contains("namespace siphon_hint4"),
            "non-HINT4-prelude bundles must not emit siphon_hint4 tables"
        );

        // Verify all 24 HINT4L/HINT4XL kernels resolve and emit a single siphon_hint4 prelude.
        let hint4_names = [
            "hint4_h256_quant_b256f",
            "hint4_h256_quant_b256f_rm",
            "hint4_h256_rot_bf16_to_f16",
            "hint4_repack_codes_paired",
            "hint4l_gemm_b256f_128x64",
            "hint4l_gemm_b256f_64x128",
            "hint4xl_gemm_b256f_128x64",
            "hint4xl_gemm_b256f_64x128",
            "hint4l_moe_gate_up_swiglu_prefill_128x64",
            "hint4l_moe_gate_up_swiglu_prefill_64x128",
            "hint4xl_moe_gate_up_swiglu_prefill_128x64",
            "hint4xl_moe_gate_up_swiglu_prefill_64x128",
            "hint4l_moe_gate_up_swiglu_decode_dp4a",
            "stdlib_hint4xl_gate_up_dp4a",
            "hint4l_moe_gate_up_swiglu_decode_w4a16",
            "hint4xl_moe_gate_up_swiglu_decode_w4a16",
            "hint4l_moe_down_combine_decode_dp4a",
            "stdlib_hint4xl_down_combine_dp4a",
            "hint4l_moe_down_combine_decode_w4a16",
            "hint4xl_moe_down_combine_decode_w4a16",
            "hint4l_moe_gate_up_swiglu_grouped",
            "hint4xl_moe_gate_up_swiglu_grouped",
            "hint4l_moe_down_grouped",
            "hint4xl_moe_down_grouped",
        ];
        let hint4_progs: Vec<KernelProgram> = hint4_names
            .iter()
            .map(|name| embedded_program(name).unwrap_or_else(|| panic!("missing hint4 {name}")))
            .collect();
        for arch in [TargetArch::CudaSm89, TargetArch::CudaSm120a] {
            let cu = emit_cuda_bundle(&hint4_progs, arch).expect("emit_cuda_bundle hint4");
            assert_eq!(
                cu.matches("namespace siphon_hint4 {").count(),
                1,
                "siphon_hint4 prelude must be emitted exactly once on {arch}"
            );
            for name in hint4_names {
                assert!(
                    cu.contains(&format!("void {name}(")),
                    "missing entry {name} in HINT4 bundle on {arch}"
                );
            }
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "End-to-end test covering both register-direct MMA GEMV and L2-swizzled TMA GEMM roundtrip + codegen."
    )]
    fn first_class_register_direct_mma_gemv_and_l2_swizzled_tma_gemm_roundtrip_and_codegen() {
        use crate::{
            codegen_rust::{HostCodegenTarget, emit_rust_bindings},
            lang::{format_lam, parse_lam_module, parse_lam_single},
        };

        // 1. Register-direct zero-SMEM mma_bf16_m16n8k16 small-M FP8 GEMV with row-invariant tree.
        let reg_fp8_lam = r#"
#[doc("Zero-SMEM register-direct mma_bf16_m16n8k16 FP8 small-M GEMV with 0-ULP row-invariant K-tree.")]
#[pdl(wait_after_preload = true, trigger = early_stage(0))]
#[occupancy(min_blocks = 6, max_spills = 0)]
kernel test_fp8_mma_reg_direct {
    op quant_gemv(
        m = 2048,
        k = 512,
        weight = fp8_e4m3,
        act = bf16,
        out = bf16,
    );
    schedule {
        threads: 256,
        rows_per_warp: 1,
        tile: (16, 8, 512),
        split_k: 1,
        vec_bytes: 16,
        unroll: 4,
        load: evict_first_l2,
        stages: 1,
        preload: 1,
        reduce: block,
        mma: cuda_m16n8k16_bf16,
        staging: register_direct,
        k_reduce: row_invariant_tree,
    }
}
"#;
        let prog = parse_lam_single(reg_fp8_lam).expect("parse register_direct FP8 GEMV");
        assert_eq!(prog.schedule.staging, StagingMode::RegisterDirect);
        assert_eq!(prog.schedule.k_reduce, KReductionOrder::RowInvariantTree);
        let formatted = format_lam(&prog);
        assert!(formatted.contains("staging: register_direct,"));
        assert!(formatted.contains("k_reduce: row_invariant_tree,"));
        assert_eq!(
            parse_lam_single(&formatted).expect("reparse register_direct"),
            prog
        );

        let emitted = prog
            .emit(TargetArch::CudaSm120a)
            .expect("emit register_direct CUDA");
        assert!(emitted.source.contains("row_invariant_tree=true"));
        assert!(emitted.source.contains("siphon_dsl::load_weight_u4_evict"));
        assert!(emitted.source.contains("siphon_dsl::e4m3x2_to_bf16x2"));
        assert!(emitted.source.contains("siphon_dsl::mma_bf16_m16n8k16"));
        assert!(
            emitted
                .source
                .contains("s_red[6][reg][lane] + s_red[7][reg][lane]")
        );
        assert!(
            prog.schedule.estimate_smem_bytes(&prog.body) <= 8192,
            "register-direct GEMV must have zero weight SMEM"
        );

        // 2. 2D L2-swizzled TMA / warp-specialized FP8 & INT8 TC GEMM with automatic carveout = 100.
        let tma_gemm_lam = r#"
#[doc("2D L2-swizzled TMA warp-specialized FP8 TC GEMM with automatic SMEM carveout.")]
#[occupancy(min_blocks = 2, max_spills = 0, smem_carveout = 100)]
kernel test_fp8_tma_swizzled_gemm {
    op tiled_gemm(
        m = 2048,
        n = 2048,
        k = 2048,
        weight = fp8_e4m3,
        act = fp8_e4m3,
        out = bf16,
    );
    schedule {
        threads: 288,
        rows_per_warp: 1,
        tile: (128, 128, 64),
        split_k: 1,
        vec_bytes: 16,
        unroll: 2,
        load: tma_bulk,
        stages: 3,
        preload: 1,
        reduce: block,
        mma: cuda_m16n8k32_fp8_f16_accum,
        l2_swizzle: col_group(4),
        warp_spec: producer_consumer(1, 8),
    }
}
"#;
        let module = parse_lam_module(tma_gemm_lam).expect("parse TMA swizzled GEMM");
        let gemm = &module.kernels[0];
        assert_eq!(gemm.schedule.l2_swizzle, L2Swizzle::ColGroup { group_n: 4 });
        assert_eq!(
            gemm.schedule.warp_spec,
            WarpSpecialize::ProducerConsumer {
                producer_warps: 1,
                consumer_warps: 8,
            }
        );
        assert_eq!(gemm.schedule.occupancy.smem_carveout, Some(100));
        let gfmt = format_lam(gemm);
        assert!(gfmt.contains("smem_carveout = 100"));
        assert!(gfmt.contains("l2_swizzle: col_group(4),"));
        assert!(gfmt.contains("warp_spec: producer_consumer(1, 8),"));
        assert_eq!(parse_lam_single(&gfmt).expect("reparse TMA gemm"), *gemm);

        let gemm_cu = gemm
            .emit(TargetArch::CudaSm120a)
            .expect("emit TMA swizzled GEMM");
        assert!(
            gemm_cu
                .source
                .contains("PREFERRED_SHARED_MEMORY_CARVEOUT = 100")
        );
        assert!(gemm_cu.source.contains("constexpr int kGroupN = 4;"));
        assert!(gemm_cu.source.contains("constexpr int kProducerWarps = 1;"));
        assert!(gemm_cu.source.contains("constexpr int kConsumerWarps = 8;"));
        assert!(
            gemm_cu
                .source
                .contains("constexpr bool kUseTmaBulk = true;")
        );

        let rust_bindings = emit_rust_bindings(
            &module,
            HostCodegenTarget::CudaRust,
            TargetArch::CudaSm120a,
            "SwizzledTestKernels",
        )
        .expect("emit Rust bindings with carveout");
        assert!(
            rust_bindings.contains("CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT"),
            "generated Rust bindings must configure PREFERRED_SHARED_MEMORY_CARVEOUT"
        );
    }
}
