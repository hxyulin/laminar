//! **laminar-runtime** — In-process GPU/CPU execution runtime, persistent kernel disk cache,
//! pluggable allocators, zero-copy DLPack interop, CUDA Graph capture/replay, Apple Silicon
//! Metal execution, and distributed collective backends (`InProcessRingComm` + `NcclLoader`).

pub mod allocator;
pub mod audit;
pub mod autotune;
pub mod cache;
pub mod comm;
pub mod cpu;
pub mod cuda;
pub mod dlpack;
pub mod dynlib;
pub mod ffi;
pub mod metal;
pub mod metal_tools;
pub mod parity;

pub use allocator::{BufferHandle, DeviceAllocator, HostBufferAllocator};
pub use audit::{
    AuditConfig, AuditPolicy, AuditStructFieldConfig, AuditViolation, CombinedAuditReport,
    InstructionMix, KernelAuditContract, LocalMemSite, PtxAuditReport, PtxKernelAudit,
    SassAuditReport, SassKernelAudit, SassLoadTrace, StructFieldLayout, ViolationKind,
    audit_compiled_kernel, audit_cubin_file, audit_ptx_source, audit_sass_text,
    audit_sass_text_with_resources, discover_cuda_sources, parse_cuda_kernel_signatures,
};
pub use autotune::{
    AutotuneCandidateResult, AutotuneConfig, AutotuneReport, TacticCandidateResult,
    TacticTuneReport, audit_cuda_candidates, autotune_contract, autotune_cuda_kernel,
    contract_from_program, schedule_override_from_program,
};
pub use cache::KernelCache;
pub use comm::{CommBackend, CommOp, InProcessRingComm, NcclLoader};
pub use cpu::{CompiledCpuKernel, CpuSimdRuntime};
pub use cuda::{
    CapturedCudaGraph, CompiledCudaArtifacts, CuDevicePtr, CuEvent, CuFunction, CuGraph,
    CuGraphExec, CuModule, CuStream, CudaRuntime, PtxCompilerKind, PtxasStats,
    compile_cubin_cached, compile_cubin_with_stats, compile_cubin_with_stats_and_flags,
    compile_cuda_jit_pipeline, compile_cuda_jit_pipeline_with_flags, compile_ptx_cached,
    compile_ptx_cached_with_flags, compile_ptx_nvrtc, compile_ptx_nvrtc_with_flags,
    compile_ptx_to_cubin_with_stats, find_cuda_include_dirs, find_cuobjdump, find_nvcc, find_ptxas,
    parse_ptxas_stats, preprocess_cuda_source,
};
pub use dlpack::{
    DLDataType, DLDevice, DLDeviceType, DLManagedTensor, DLTensor, consume_dlpack_cpu,
    into_dlpack_cpu,
};
pub use metal::{MetalBuffer, MetalLibrary, MetalPipeline, MetalPipelineStats, MetalRuntime};
pub use metal_tools::{
    APPLE_GPU_MAX_TG_MEM_BYTES, MetalAuditReport, audit_metal_candidates, audit_metal_program,
    autotune_metal_contract, autotune_metal_kernel,
};
pub use parity::{
    BlockSample, BufferParityMetrics, CustomBlockQuant, CustomNumberFormat, Hint4XlBlockQuant,
    NumberFormat, ParityReport, ParityTolerance, QuantRole, ScaleTransform, TensorFormat,
    TestInputSuite, compare_buffers, synthesize_buffer, synthesize_buffer_for_role,
};
