//! CUDA C++ lowering stub for [`crate::dsl::dflash_ir::DflashSpec`].
//!
//! All five `DflashOp` variants (`ConvApply`, `TopkVocab`, `SelectorScore`, `PackTaps`,
//! `SampleTopkpVerify`) are now 100% lowered via universal `BlockIr` -> `emit_block_cuda.rs`.

use crate::dsl::{dflash_ir::DflashSpec, spec::KernelProgram};

/// Unreachable fallback — all `DflashSpec` ops are lowered via universal `BlockIr`.
pub fn emit_dflash_desc_cuda(
    _out: &mut String,
    _sym: &str,
    spec: &DflashSpec,
    _program: &KernelProgram,
    _is_sm89: bool,
    _pdl_enabled: bool,
) -> [u32; 3] {
    unreachable!(
        "DflashOp::{:?} is lowered via universal BlockIr (try_lower_to_block_ir)",
        spec.op
    )
}
