//! AMD ROCm / HIP (`gfx1201`) lowering for [`crate::dsl::moe_ir::MoeSpec`].
//!
//! All canonical MoE routers (`SigmoidBias`, `Softmax`, `GroupTopk`), CSR grouping
//! (`ExpertCsrGroup`, `ExpertGroup`), and dense `Bf16` / `Nvfp4` / `Nvfp4Pe` / `Mxfp4` expert
//! ops (`ExpertW1Act`, `ExpertGateUp`, `ExpertDownCombine`) are lowered universally via `BlockIr`
//! -> `emit_block_rocm.rs`. This module retains only the specialized `Softmax256` router and
//! fallback stubs for unpromoted CSR / AbsVQ / QTIP / T16 encodings.

use std::fmt::Write as _;

use crate::dsl::{
    lower_rocm::format_rocm_tile_signature,
    moe_ir::{MoeBatchMode, MoeOp, MoeRouterMode, MoeSpec, MoeWeightEnc},
    spec::KernelProgram,
};

/// Emits a [`MoeSpec`] as a HIP `__global__` kernel into `out`.
///
/// Returns `(default_grid, default_block)`.
pub(crate) fn emit_moe_desc_rocm(
    out: &mut String,
    sym: &str,
    spec: &MoeSpec,
    _program: &KernelProgram,
) -> ([u32; 3], [u32; 3]) {
    let params = spec.full_cuda_params();
    let sig = format_rocm_tile_signature(&params);

    match spec.op {
        MoeOp::RouterTopK => emit_router_rocm(out, sym, spec, &sig),
        MoeOp::ExpertW1Act
            if spec.params.is_empty()
                && spec.batch_mode == MoeBatchMode::TokenParallel
                && matches!(
                    spec.weight_enc,
                    MoeWeightEnc::Bf16 | MoeWeightEnc::Nvfp4 | MoeWeightEnc::Mxfp4
                ) =>
        {
            unreachable!(
                "Dense ExpertW1Act ({:?}) is lowered by BlockIr Horizon 3",
                spec.weight_enc
            )
        }
        MoeOp::ExpertGateUp
            if spec.params.is_empty()
                && spec.batch_mode == MoeBatchMode::TokenParallel
                && matches!(
                    spec.weight_enc,
                    MoeWeightEnc::Bf16
                        | MoeWeightEnc::Nvfp4
                        | MoeWeightEnc::Nvfp4Pe
                        | MoeWeightEnc::Mxfp4
                ) =>
        {
            unreachable!(
                "Dense ExpertGateUp ({:?}) is lowered by BlockIr Horizon 2/3",
                spec.weight_enc
            )
        }
        MoeOp::ExpertDownCombine
            if spec.params.is_empty()
                && spec.batch_mode == MoeBatchMode::TokenParallel
                && matches!(
                    spec.weight_enc,
                    MoeWeightEnc::Bf16
                        | MoeWeightEnc::Nvfp4
                        | MoeWeightEnc::Nvfp4Pe
                        | MoeWeightEnc::Mxfp4
                ) =>
        {
            unreachable!(
                "Dense ExpertDownCombine ({:?}) is lowered by BlockIr Horizon 2/3",
                spec.weight_enc
            )
        }
        MoeOp::ExpertW1Act | MoeOp::ExpertGateUp | MoeOp::ExpertDownCombine => {
            let _ = writeln!(
                out,
                "\n// Placeholder ROCm MoE kernel ({:?}, {:?}, {:?})\n\
                 extern \"C\" __global__ __launch_bounds__(128) void {sym}(\n    {sig}\n) {{}}",
                spec.op, spec.weight_enc, spec.batch_mode
            );
            ([1, 1, 1], [128, 1, 1])
        }
        MoeOp::ExpertGroup | MoeOp::ExpertCsrGroup => {
            unreachable!("MoeOp::{:?} is lowered via universal BlockIr", spec.op)
        }
    }
}

fn emit_router_rocm(
    out: &mut String,
    sym: &str,
    spec: &MoeSpec,
    sig: &str,
) -> ([u32; 3], [u32; 3]) {
    match spec.router_mode {
        MoeRouterMode::SigmoidBias | MoeRouterMode::Softmax | MoeRouterMode::GroupTopk => {
            unreachable!(
                "MoeRouterMode::{:?} is lowered by BlockIr",
                spec.router_mode
            )
        }
        MoeRouterMode::Softmax256 => {
            let _ = writeln!(
                out,
                "\n// ROCm MoE Softmax256 TopK Router\n\
                 extern \"C\" __global__ __launch_bounds__(128) void {sym}(\n    {sig}\n) {{\n\
                     const int tok = static_cast<int>(blockIdx.x);\n\
                     if (tok >= rows || threadIdx.x != 0u) return;\n\
                     const int ne = 256;\n\
                     const uint16_t* row = logits + static_cast<uint64_t>(tok) * static_cast<uint64_t>(ne);\n\
                     int* out_ids = topk_ids + static_cast<uint64_t>(tok) * static_cast<uint64_t>(top_k);\n\
                     float* out_w = topk_weights + static_cast<uint64_t>(tok) * static_cast<uint64_t>(top_k);\n\
                     float max_v = -3.402823466e38f;\n\
                     for (int e = 0; e < ne; ++e) max_v = fmaxf(max_v, laminar_rocm::bf16_to_f32(row[e]));\n\
                     float sum_exp = 0.0f;\n\
                     for (int e = 0; e < ne; ++e) sum_exp += expf(laminar_rocm::bf16_to_f32(row[e]) - max_v);\n\
                     float inv_exp = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;\n\
                     float sel_p[32]; int sel_id[32];\n\
                     int kc = min(top_k, 32);\n\
                     for (int i = 0; i < kc; ++i) {{ sel_p[i] = -1.0f; sel_id[i] = 0; }}\n\
                     for (int e = 0; e < ne; ++e) {{\n\
                         float p = expf(laminar_rocm::bf16_to_f32(row[e]) - max_v) * inv_exp;\n\
                         if (p > sel_p[kc - 1]) {{\n\
                             int pos = kc - 1;\n\
                             while (pos > 0 && p > sel_p[pos - 1]) {{ sel_p[pos] = sel_p[pos - 1]; sel_id[pos] = sel_id[pos - 1]; --pos; }}\n\
                             sel_p[pos] = p; sel_id[pos] = e;\n\
                         }}\n\
                     }}\n\
                     float renorm = 1.0f;\n\
                     if (norm_topk != 0) {{ float s = 0.0f; for (int i = 0; i < kc; ++i) s += sel_p[i]; if (s > 0.0f) renorm = 1.0f / s; }}\n\
                     for (int i = 0; i < kc; ++i) {{ out_ids[i] = sel_id[i]; out_w[i] = sel_p[i] * renorm; }}\n\
                 }}"
            );
            ([1, 1, 1], [128, 1, 1])
        }
    }
}
