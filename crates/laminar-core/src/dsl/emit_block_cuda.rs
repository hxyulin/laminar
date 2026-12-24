//! Thin CUDA C++ backend entrypoint delegating to [`crate::dsl::emit_block_gpu_cpp`].

use crate::dsl::{
    block_ir::BlockKernel,
    emit_block_gpu_cpp::{GpuCppDialect, emit_block_kernel_gpu_cpp},
};

/// Emits a verified [`BlockKernel`] as an `extern "C" __global__` CUDA C++ kernel into `out`.
///
/// Returns `kernel.launch.default_grid`.
pub fn emit_block_kernel_cuda(
    out: &mut String,
    kernel: &BlockKernel,
    is_sm89: bool,
    pdl_enabled: bool,
) -> [u32; 3] {
    emit_block_kernel_gpu_cpp(
        out,
        kernel,
        GpuCppDialect::Cuda {
            is_sm89,
            pdl_enabled,
        },
    )
}
