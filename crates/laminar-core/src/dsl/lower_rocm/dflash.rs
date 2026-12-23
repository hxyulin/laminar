//! AMD ROCm / HIP (`gfx1201`) lowering stub for [`crate::dsl::dflash_ir::DflashSpec`].
//!
//! All five `DflashOp` variants (`ConvApply`, `TopkVocab`, `SelectorScore`, `PackTaps`,
//! `SampleTopkpVerify`) are now 100% lowered via universal `BlockIr` -> `emit_block_rocm.rs`.

use crate::dsl::{dflash_ir::DflashSpec, spec::KernelProgram};

/// Unreachable fallback — all `DflashSpec` ops are lowered via universal `BlockIr`.
pub(crate) fn emit_dflash_desc_rocm(
    _out: &mut String,
    _sym: &str,
    spec: &DflashSpec,
    _program: &KernelProgram,
) -> ([u32; 3], [u32; 3]) {
    unreachable!(
        "DflashOp::{:?} is lowered via universal BlockIr (try_lower_to_block_ir)",
        spec.op
    )
}
