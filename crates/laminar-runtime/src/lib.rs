//! **laminar-runtime** — In-process GPU/CPU execution runtime, persistent kernel disk cache,
//! pluggable allocators, zero-copy DLPack interop, CUDA Graph capture/replay, Apple Silicon
//! Metal execution, and distributed collective backends (`InProcessRingComm` + `NcclLoader`).

pub mod allocator;
pub mod cache;
pub mod comm;
pub mod cpu;
pub mod cuda;
pub mod dlpack;
pub mod dynlib;
pub mod ffi;
pub mod metal;

pub use allocator::{BufferHandle, DeviceAllocator, HostBufferAllocator};
pub use cache::KernelCache;
pub use comm::{CommBackend, CommOp, InProcessRingComm, NcclLoader};
pub use cpu::{CompiledCpuKernel, CpuSimdRuntime};
pub use cuda::{
    CapturedCudaGraph, CuDevicePtr, CuFunction, CuGraph, CuGraphExec, CuModule, CuStream,
    CudaRuntime, compile_cubin_cached, find_nvcc,
};
pub use dlpack::{
    DLDataType, DLDevice, DLDeviceType, DLManagedTensor, DLTensor, consume_dlpack_cpu,
    into_dlpack_cpu,
};
pub use metal::{MetalPipeline, MetalRuntime};
