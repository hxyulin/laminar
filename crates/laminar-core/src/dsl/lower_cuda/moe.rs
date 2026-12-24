//! MoE grouped expert decode, combine, router, and argmax CUDA codegen.

use std::fmt::Write as _;

use crate::dsl::{
    schedule::TargetArch,
    spec::{KernelProgram, QuantEncoding},
};

use super::cuda_store_fn;

/// Emits a 100% standalone, drop-in ABI-compatible Qwen 4 `B=1` routed expert NVFP4 gate+up+SwiGLU
/// decode kernel (`qwen4_experts_gate_up_nvfp4_decode`) driven by `TileSchedule`:
/// - Exact 12-parameter ABI (`x`, `topk_ids` without `__restrict__`; read-only weights/scales with `__restrict__`)
/// - Zero SMEM, barrier-free direct-L1 `x` reads
/// - Schedule-driven `LoadPolicy` (`EvictFirstL2` -> `L2::evict_first` + `L2::256B`) and `PdlPolicy`
/// - Bit-exact 4-way ILP `dot16_e2m1_bf16` + BF16-rounded `siluf(g_bf) * u_bf` epilogue.
#[expect(
    clippy::too_many_arguments,
    reason = "Delegates Qwen 4 NVFP4 grouped expert gate+up+SwiGLU decode directly through ContractSpec."
)]
pub(super) fn emit_qwen4_experts_gate_up_nvfp4_decode(
    out: &mut String,
    sym: &str,
    default_top_k: usize,
    default_hidden: usize,
    default_inter: usize,
    program: &KernelProgram,
    arch: TargetArch,
    is_sm89: bool,
    pdl_enabled: bool,
) -> [u32; 3] {
    let spec = crate::dsl::contract_ir::ContractSpec::qwen4_experts_gate_up_nvfp4_decode(
        default_hidden,
        default_inter,
        default_top_k,
    );
    crate::dsl::lower_contract_cuda::emit_contract_cuda(
        out,
        sym,
        &spec,
        program,
        arch,
        is_sm89,
        pdl_enabled,
    )
}

#[expect(
    clippy::too_many_arguments,
    clippy::if_not_else,
    reason = "Direct CUDA codegen for declarative Hint4XlMoe (gate_up first, then down_combine)."
)]
pub(super) fn emit_hint4xl_moe_cuda(
    out: &mut String,
    sym: &str,
    hidden: usize,
    intermediate: usize,
    top_k: usize,
    is_down: bool,
    out_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let warps = (threads / 32).max(1);
    let out_ty = out_enc.cuda_storage_type();
    let store = cuda_store_fn(out_enc);
    if !is_down {
        let grid_x = (intermediate as u32).div_ceil(warps).max(1);
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ void {sym}(\n\
                 const int8_t* __restrict__ x_i8, const float* __restrict__ x_scales,\n\
                 const int* __restrict__ topk_ids, const uint8_t* __restrict__ w_gu,\n\
                 const uint8_t* __restrict__ sel_gu, const float* __restrict__ sc_gu,\n\
                 const int8_t* __restrict__ lut_table, {out_ty}* __restrict__ mid_out,\n\
                 int hidden, int inter\n\
             ) {{\n\
                 (void){hidden}; int slot = blockIdx.y; int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);\n\
                 if (row >= inter) return; int lane = threadIdx.x & 31; int eid = topk_ids[slot];\n\
                 size_t g_row = static_cast<size_t>(eid) * 2 * inter + row; size_t u_row = g_row + inter;\n\
                 float ag = 0.0f, au = 0.0f;\n\
                 for (int blk = lane; blk < (hidden >> 4); blk += 32) {{\n\
                     int og = int(sel_gu[g_row * (hidden >> 4) + blk]) << 4;\n\
                     int ou = int(sel_gu[u_row * (hidden >> 4) + blk]) << 4;\n\
                     int dg = 0, du = 0;\n\
                     for (int j = 0; j < 8; ++j) {{\n\
                         uint8_t bg = w_gu[g_row * (hidden >> 1) + blk * 8 + j];\n\
                         uint8_t bu = w_gu[u_row * (hidden >> 1) + blk * 8 + j];\n\
                         int x0 = int(x_i8[blk * 16 + j * 2]), x1 = int(x_i8[blk * 16 + j * 2 + 1]);\n\
                         dg += x0 * int(lut_table[og | (bg & 15)]) + x1 * int(lut_table[og | (bg >> 4)]);\n\
                         du += x0 * int(lut_table[ou | (bu & 15)]) + x1 * int(lut_table[ou | (bu >> 4)]);\n\
                     }}\n\
                     float xs = x_scales[blk >> 4]; ag += float(dg) * xs; au += float(du) * xs;\n\
                 }}\n\
                 for (int off = 16; off > 0; off >>= 1) {{ ag += __shfl_xor_sync(0xffffffffu, ag, off); au += __shfl_xor_sync(0xffffffffu, au, off); }}\n\
                 if (lane == 0) {{ float g = ag * sc_gu[g_row]; mid_out[static_cast<size_t>(slot) * inter + row] = {store}((g / (1.0f + expf(-g))) * (au * sc_gu[u_row])); }}\n\
             }}"
        );
        [grid_x, top_k as u32, 1]
    } else {
        let grid_x = (hidden as u32).div_ceil(warps).max(1);
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ void {sym}(\n\
                 const int8_t* __restrict__ mid_i8, const float* __restrict__ mid_scales,\n\
                 const int* __restrict__ topk_ids, const float* __restrict__ topk_weights,\n\
                 const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ sel_down,\n\
                 const float* __restrict__ sc_down, const int8_t* __restrict__ lut_table,\n\
                 {out_ty}* __restrict__ out_buf, int hidden, int inter, int top_k\n\
             ) {{\n\
                 (void){intermediate}; (void){top_k}; int col = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);\n\
                 if (col >= hidden) return; int lane = threadIdx.x & 31; float total = 0.0f;\n\
                 int num_hblks = inter >> 8;\n\
                 for (int slot = 0; slot < top_k; ++slot) {{\n\
                     int eid = topk_ids[slot]; size_t wr = static_cast<size_t>(eid) * hidden + col;\n\
                     float acc = 0.0f;\n\
                     for (int blk = lane; blk < (inter >> 4); blk += 32) {{\n\
                         int o = int(sel_down[wr * (inter >> 4) + blk]) << 4; int d = 0;\n\
                         for (int j = 0; j < 8; ++j) {{\n\
                             uint8_t b = w_down[wr * (inter >> 1) + blk * 8 + j];\n\
                             d += int(mid_i8[static_cast<size_t>(slot) * inter + blk * 16 + j * 2]) * int(lut_table[o | (b & 15)]);\n\
                             d += int(mid_i8[static_cast<size_t>(slot) * inter + blk * 16 + j * 2 + 1]) * int(lut_table[o | (b >> 4)]);\n\
                         }}\n\
                         acc += float(d) * mid_scales[slot * num_hblks + (blk >> 4)];\n\
                     }}\n\
                     total += acc * topk_weights[slot] * sc_down[wr];\n\
                 }}\n\
                 for (int off = 16; off > 0; off >>= 1) total += __shfl_xor_sync(0xffffffffu, total, off);\n\
                 if (lane == 0) out_buf[col] = {store}(total);\n\
             }}"
        );
        [grid_x, 1, 1]
    }
}
