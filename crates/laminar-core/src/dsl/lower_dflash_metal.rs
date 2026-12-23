//! Apple Silicon Metal (MSL 3.1/4.0) lowering stub for [`crate::dsl::dflash_ir::DflashSpec`].
//!
//! All five `DflashOp` variants (`ConvApply`, `TopkVocab`, `SelectorScore`, `PackTaps`,
//! `SampleTopkpVerify`) are now 100% lowered via universal `BlockIr` -> `emit_block_metal.rs`.

use crate::dsl::dflash_ir::DflashSpec;

/// No-op: `DflashDesc` kernels now use universal `BlockIr` and `laminar_metal::` helpers.
pub fn emit_dflash_metal_prelude(_out: &mut String) {}

/// Unreachable fallback — all `DflashSpec` ops are lowered via universal `BlockIr`.
pub fn emit_dflash_desc_metal(_out: &mut String, _sym: &str, spec: &DflashSpec) -> [u32; 3] {
    unreachable!(
        "DflashOp::{:?} is lowered via universal BlockIr (try_lower_to_block_ir)",
        spec.op
    )
}
