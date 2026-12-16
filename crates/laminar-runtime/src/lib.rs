//! **laminar-runtime** — In-process GPU/CPU execution runtime, persistent kernel disk cache,
//! pluggable allocators, zero-copy DLPack interop, CUDA Graph capture/replay, Apple Silicon
//! Metal execution, and distributed collective backends (`InProcessRingComm` + `NcclLoader`).

pub mod allocator;
pub mod autotune;
pub mod cache;
pub mod comm;
pub mod cpu;
pub mod cuda;
pub mod dlpack;
pub mod dynlib;
pub mod ffi;
pub mod metal;

pub use allocator::{BufferHandle, DeviceAllocator, HostBufferAllocator};
pub use autotune::{
    AutotuneCandidateResult, AutotuneConfig, AutotuneReport, audit_cuda_candidates,
    autotune_cuda_kernel, schedule_override_from_program,
};
pub use cache::KernelCache;
pub use comm::{CommBackend, CommOp, InProcessRingComm, NcclLoader};
pub use cpu::{CompiledCpuKernel, CpuSimdRuntime};
pub use cuda::{
    CapturedCudaGraph, CuDevicePtr, CuEvent, CuFunction, CuGraph, CuGraphExec, CuModule, CuStream,
    CudaRuntime, PtxasStats, compile_cubin_cached, compile_cubin_with_stats, find_nvcc,
    parse_ptxas_stats,
};
pub use dlpack::{
    DLDataType, DLDevice, DLDeviceType, DLManagedTensor, DLTensor, consume_dlpack_cpu,
    into_dlpack_cpu,
};
pub use metal::{MetalPipeline, MetalRuntime};
