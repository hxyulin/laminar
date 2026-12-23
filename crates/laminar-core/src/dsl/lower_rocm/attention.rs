//! AMD ROCm / HIP (`gfx1201`) lowering for [`crate::dsl::attention_ir::AttentionSpec`].
//!
//! All canonical attention descriptors (`QkNormKvAppend`, `GqaAttn`, `GqaSplitk`, `SplitkReduce`,
//! `DflashQkNormKvAppend`, `DflashBlockAttn`, `DsaKvAppend`, `DsaIdxKNormAppend`, `GqaAttnSink`,
//! `RopeInterleavedPartial`, `SparseKvAttnSink`, `IndexerScore`, `DsaIndexerScores`,
//! `DsaIndexerTopk`) are lowered universally via `BlockIr` -> `emit_block_rocm.rs`.

use std::fmt::Write as _;

use crate::dsl::{
    attention_ir::{AttentionOp, AttentionSpec},
    lower_rocm::format_rocm_tile_signature,
    spec::KernelProgram,
};

/// Emits any remaining non-`BlockIr` [`AttentionSpec`] as a HIP `__global__` kernel into `out`.
///
/// Returns `(default_grid, default_block)`.
pub(crate) fn emit_attention_desc_rocm(
    out: &mut String,
    sym: &str,
    spec: &AttentionSpec,
    _program: &KernelProgram,
) -> ([u32; 3], [u32; 3]) {
    let params = spec.full_cuda_params();
    let sig = format_rocm_tile_signature(&params);

    match spec.op {
        AttentionOp::QkNormKvAppend
        | AttentionOp::GqaAttn
        | AttentionOp::GqaSplitk
        | AttentionOp::SplitkReduce
        | AttentionOp::DflashQkNormKvAppend
        | AttentionOp::DflashBlockAttn
        | AttentionOp::DsaKvAppend
        | AttentionOp::DsaIdxKNormAppend
        | AttentionOp::GqaAttnSink
        | AttentionOp::RopeInterleavedPartial
        | AttentionOp::SparseKvAttnSink
        | AttentionOp::IndexerScore
        | AttentionOp::DsaIndexerScores
        | AttentionOp::DsaIndexerTopk => {
            unreachable!("AttentionOp::{:?} is lowered by BlockIr", spec.op)
        }
        other @ AttentionOp::MqaAttn => {
            let _ = writeln!(
                out,
                "\n// Placeholder ROCm kernel for AttentionOp::{other:?}\n\
                 extern \"C\" __global__ __launch_bounds__(128) void {sym}(\n    {sig}\n) {{}}"
            );
            ([1, 1, 1], [128, 1, 1])
        }
    }
}
