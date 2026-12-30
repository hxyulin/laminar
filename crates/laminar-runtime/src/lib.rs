//! **laminar-runtime** — In-process GPU/CPU execution runtime, persistent kernel disk cache,
//! pluggable allocators, zero-copy DLPack interop, CUDA Graph capture/replay, Apple Silicon
//! Metal execution, and distributed collective backends (`InProcessRingComm` + `NcclLoader`).

pub mod allocator;
pub mod audit;
pub(crate) mod audit_ptx_mcm;
pub mod audit_rocm;
#[cfg(feature = "autotune")]
pub mod autotune;
#[cfg(feature = "autotune")]
pub mod autotune_rocm;
pub mod cache;
pub mod comm;
pub mod cpu;
pub mod cpu_pool;
pub mod cpu_rust;
pub mod cuda;
pub mod dlpack;
pub mod dynlib;
pub mod ffi;
pub mod host;
pub mod metal;
pub mod metal_bench;
#[cfg(feature = "autotune")]
pub mod metal_tools;
pub mod parity;
#[cfg(feature = "verify")]
pub mod perf_ledger;
pub mod rocm;
#[cfg(feature = "verify")]
pub mod verify;
#[cfg(feature = "vulkan")]
pub mod vulkan;
#[cfg(feature = "wgpu")]
pub mod wgpu_rt;

pub use allocator::{BufferHandle, DeviceAllocator, HostBufferAllocator};
pub use audit::{
    AuditCache, AuditConfig, AuditPolicy, AuditStructFieldConfig, AuditViolation,
    CombinedAuditReport, InstructionMix, KernelAuditContract, LocalMemSite, PtxAuditReport,
    PtxKernelAudit, SassAuditReport, SassKernelAudit, SassLoadTrace, StructFieldLayout,
    ViolationKind, audit_cache_key, audit_compiled_kernel, audit_cubin_file, audit_ptx_source,
    audit_sass_text, audit_sass_text_with_resources, discover_cuda_sources,
    parse_cuda_kernel_signatures,
};
pub use audit_rocm::{
    RocmAuditOutput, RocmDisasmKernel, RocmKernelMetadata, audit_hsaco_bytes, audit_hsaco_file,
    audit_rocm_hip_source, audit_rocm_metadata, discover_rocm_sources, parse_amdgpu_objdump_disasm,
    parse_hsaco_metadata, parse_llvm_readelf_notes,
};
#[cfg(feature = "autotune")]
pub use autotune::{
    AutotuneCandidateResult, AutotuneConfig, AutotuneReport, TacticCandidateResult,
    TacticTuneReport, audit_cuda_candidates, autotune_contract, autotune_cuda_kernel,
    contract_from_program, schedule_override_from_program,
};
#[cfg(feature = "autotune")]
pub use autotune_rocm::{audit_rocm_candidates, autotune_rocm_contract, autotune_rocm_kernel};
pub use cache::KernelCache;
pub use comm::{CommBackend, CommOp, InProcessRingComm, NcclLoader};
pub use cpu::{CompiledCpuKernel, CpuSimdRuntime};
pub use cpu_pool::{RustHybridPool, ScratchArena, TilePartition, partition_tile_range};
pub use cpu_rust::{
    E2M1_LUT, FP8_E4M3_LUT, RUST_CPU_CANONICAL_KERNELS, RustCpuRuntime, RustCpuScalar, UE8M0_LUT,
    bf16_to_f32, f32_to_bf16, f32_to_e2m1, f32_to_fp8_e4m3, fp8_e4m3_to_f32_const, swa_ring_slot,
    ue8m0_to_f32_const,
};
pub use cuda::{
    CapturedCudaGraph, CompiledCudaArtifacts, CuDevicePtr, CuEvent, CuFunction, CuGraph,
    CuGraphExec, CuModule, CuStream, CudaRuntime, PtxCompilerKind, PtxasStats,
    compile_cubin_cached, compile_cubin_with_stats, compile_cubin_with_stats_and_flags,
    compile_cuda_jit_pipeline, compile_cuda_jit_pipeline_with_flags, compile_ptx_cached,
    compile_ptx_cached_with_flags, compile_ptx_nvrtc, compile_ptx_nvrtc_with_flags,
    compile_ptx_to_cubin_with_stats, cuda_compiler_version_tag, find_cuda_include_dirs,
    find_cuobjdump, find_nvcc, find_ptxas, parse_ptxas_stats, preprocess_cuda_source,
};
pub use dlpack::{
    DLDataType, DLDevice, DLDeviceType, DLManagedTensor, DLTensor, consume_dlpack_cpu,
    into_dlpack_cpu,
};
pub use metal::{
    MetalBuffer, MetalFnConstant, MetalLanguageVersion, MetalLibrary, MetalPipeline,
    MetalPipelineOptions, MetalPipelineStats, MetalRuntime,
};
pub use metal_bench::{
    MetalBenchConfig, MetalBenchDtype, MetalBenchParity, MetalBenchReport, SLC_COLD_TARGET_BYTES,
    gemm_bytes_per_iter, infer_gemm_launch, parse_u32_triple, run_metal_bench,
};
#[cfg(feature = "autotune")]
pub use metal_tools::{
    APPLE_GPU_MAX_TG_MEM_BYTES, MetalAuditReport, audit_metal_candidates, audit_metal_program,
    autotune_metal_contract, autotune_metal_kernel,
};
pub use parity::{
    BlockSample, BufferParityMetrics, CustomBlockQuant, CustomNumberFormat, Hint4XlBlockQuant,
    NumberFormat, ParityReport, ParityTolerance, QuantRole, ScaleTransform, TensorFormat,
    TestInputSuite, compare_buffers, synthesize_buffer, synthesize_buffer_for_role,
};
#[cfg(feature = "verify")]
pub use perf_ledger::{
    DEFAULT_MAX_REGRESSION_PCT, KernelComparisonRow, KernelLedgerEntry, LedgerComparisonReport,
    LedgerEntryStatus, PERF_LEDGER_SCHEMA_VERSION, PerfLedger, ProveConfig, ProveReport,
    compare_ledgers, prove_canonical_kernels,
};
pub use rocm::{
    CapturedHipGraph, CompiledRocmArtifacts, HipCompilerKind, HipDevicePtr, HipEvent, HipFunction,
    HipGraph, HipGraphExec, HipModule, HipStream, RocmDeviceInfo, RocmRuntime, ScopedHipEvent,
    compile_hsaco_cached, compile_hsaco_hipcc, compile_hsaco_hiprtc, compile_rocm_jit_pipeline,
    find_hipcc, find_llvm_objdump, find_llvm_readelf, find_rocm_tool, rocm_compiler_version_tag,
    rocm_is_available,
};
#[cfg(feature = "verify")]
pub use verify::{
    ADVERSARIAL_PRODUCER_SYMBOL, AdversarialPdlCaseKind, AdversarialPdlCaseResult,
    AdversarialPdlReport, BF16_QNAN_BITS, DEFAULT_ADVERSARIAL_DELAY_CYCLES,
    DEFAULT_GUARD_CANARY_BYTES, F32_QNAN_BITS, GuardCanaryPattern, KernelContractCheck,
    OutputElemFormat, QNaNLeakReport, RocmGuardBuffer, VERIFIED_CANONICAL_KERNELS, VerifyBackend,
    VerifyCaseResult, VerifyConfig, VerifyContract, VerifyInputSuite, VerifyReport,
    VerifySuiteFilter, VerifyTarget, arch_supports_adversarial_pdl, detect_qnan_poison_leak,
    emit_adversarial_pdl_producer_cuda, evaluate_output_contract, fill_qnan_canary,
    pack_with_qnan_canary, poison_output_buffer_qnan, verify_canonical_contracts,
    verify_qnan_canary_intact,
};
#[cfg(feature = "vulkan")]
pub use vulkan::{
    VulkanBuffer, VulkanBufferSlice, VulkanDeviceInfo, VulkanGraph, VulkanGraphBuilder,
    VulkanPipeline, VulkanRuntime, compile_glsl_cached, compile_glsl_to_spirv,
    find_glslang_validator, find_glslc, find_spirv_val, validate_spirv,
};
#[cfg(feature = "wgpu")]
pub use wgpu_rt::{WgpuPipeline, WgpuRuntime};
