//! Fused SwiGLU and MoE combine Metal MSL codegen.

use std::fmt::Write as _;

use crate::dsl::{
    epilogue::EpilogueContext, epilogue::EpilogueRequirements, epilogue::emit_metal_epilogue,
    spec::KernelProgram, spec::QuantEncoding,
};

use super::gemm::{MslDotStream, emit_msl_dot_k_loop, emit_msl_load_x_f4, emit_msl_x_ptrs};

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Passes unpacked KernelBody::SwiGluFused fields directly for vectorized MSL codegen."
)]
pub(super) fn emit_swiglu_fused(
    out: &mut String,
    sym: &str,
    hidden: usize,
    intermediate: usize,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    out_enc: QuantEncoding,
    grouped_experts: Option<usize>,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let sg_count = (sched.block_threads / 32).max(1);
    let rps = sched.rows_per_warp.max(1);
    let grid_x = (intermediate as u32).div_ceil(sg_count * rps);
    let grid_y = grouped_experts.unwrap_or(1) as u32;
    let w_ty = weight_enc.metal_storage_type();
    let act_ty = act_enc.metal_storage_type();
    let effective_out = req.quantize_out.unwrap_or(out_enc);
    let out_ty = effective_out.metal_storage_type();
    let x_ptrs = emit_msl_x_ptrs(act_enc);

    let topk_arg = if grouped_experts.is_some() {
        "    device const int* topk_ids [[buffer(8)]],\n    constant "
    } else {
        "    constant "
    };
    let p_buf_idx = if grouped_experts.is_some() { 9 } else { 8 };
    let tgid_decl = if grouped_experts.is_some() {
        "uint2 tgid [[threadgroup_position_in_grid]]"
    } else {
        "uint tgid [[threadgroup_position_in_grid]]"
    };
    let tgid_x = if grouped_experts.is_some() {
        "tgid.x"
    } else {
        "tgid"
    };

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint intermediate;\n\
             uint hidden;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {w_ty}* w_gate [[buffer(0)]],\n\
             device const uchar* gate_scales [[buffer(1)]],\n\
             device const float* gate_outer [[buffer(2)]],\n\
             device const {w_ty}* w_up [[buffer(3)]],\n\
             device const uchar* up_scales [[buffer(4)]],\n\
             device const float* up_outer [[buffer(5)]],\n\
             device const {act_ty}* x [[buffer(6)]],\n\
             device {out_ty}* out [[buffer(7)]],\n\
         {topk_arg}{sym}_params& p [[buffer({p_buf_idx})]],\n\
             {tgid_decl},\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kRowsPerSg = {rps}u;\n\
             constexpr uint kDefaultHidden = {hidden}u;\n\
             constexpr uint kDefaultInter = {intermediate}u;\n\
             (void)kDefaultHidden; (void)kDefaultInter;\n\
             uint row0 = ({tgid_x} * {sg_count}u + sg) * kRowsPerSg;\n\
             if (row0 >= p.intermediate) return;\n\
         {x_ptrs}"
    );
    if grouped_experts.is_some() {
        let _ = writeln!(
            out,
            "    uint slot = tgid.y;\n\
             size_t expert_row_off = size_t(topk_ids[slot]) * size_t(p.intermediate);\n\
             size_t out_slot_off = size_t(slot) * size_t(p.intermediate);"
        );
    } else {
        let _ = writeln!(
            out,
            "    size_t expert_row_off = 0ul;\n\
             size_t out_slot_off = 0ul;\n\
             (void)expert_row_off; (void)out_slot_off;"
        );
    }
    for r in 0..rps {
        let _ = writeln!(
            out,
            "    bool live_{r} = (row0 + {r}u) < p.intermediate;\n\
             float acc_g_{r} = 0.0f;\n\
             float acc_u_{r} = 0.0f;\n\
             size_t rr_{r} = expert_row_off + size_t(live_{r} ? (row0 + {r}u) : row0);"
        );
    }

    if weight_enc == QuantEncoding::Nvfp4 {
        let load_xl = emit_msl_load_x_f4("xl", "pr * 2u", 4, act_enc, "            ");
        let load_xh = emit_msl_load_x_f4("xh", "pr * 2u + 1u", 4, act_enc, "            ");
        let load_xt = emit_msl_load_x_f4("xt", "u2_tail", 4, act_enc, "            ");
        let _ = writeln!(
            out,
            "    // Zero-spill fused gate+up NVFP4: 128-bit uint4 = 32 nibbles (2 x 16-elem blocks), ushort scales, half-reg x reuse.\n\
                 uint u4_per_row = p.hidden >> 5;\n\
                 device const uint4* wg_u4 = (device const uint4*)w_gate;\n\
                 device const uint4* wu_u4 = (device const uint4*)w_up;\n\
                 device const ushort* sg_u16 = (device const ushort*)gate_scales;\n\
                 device const ushort* su_u16 = (device const ushort*)up_scales;"
        );
        for r in 0..rps {
            let _ = writeln!(
                out,
                "    device const uint4* wgr_{r} = wg_u4 + rr_{r} * size_t(u4_per_row);\n\
                     device const uint4* wur_{r} = wu_u4 + rr_{r} * size_t(u4_per_row);\n\
                     device const ushort* sgr_{r} = sg_u16 + rr_{r} * size_t(u4_per_row);\n\
                     device const ushort* sur_{r} = su_u16 + rr_{r} * size_t(u4_per_row);"
            );
        }
        let _ = writeln!(
            out,
            "    for (uint pr = lane; pr < u4_per_row; pr += 32u) {{"
        );
        for r in 0..rps {
            let _ = writeln!(
                out,
                "        uint4 pg_{r} = wgr_{r}[pr], pu_{r} = wur_{r}[pr];\n\
                     ushort scg_{r} = sgr_{r}[pr], scu_{r} = sur_{r}[pr];"
            );
        }
        let _ = writeln!(out, "        {{\n{load_xl}");
        for r in 0..rps {
            let _ = writeln!(
                out,
                "            acc_g_{r} = fma(e2m1_u32_dot(pg_{r}.x, xl0, xl1) + e2m1_u32_dot(pg_{r}.y, xl2, xl3), e4m3_to_f32(uchar(scg_{r} & 0xffu)), acc_g_{r});\n\
                     acc_u_{r} = fma(e2m1_u32_dot(pu_{r}.x, xl0, xl1) + e2m1_u32_dot(pu_{r}.y, xl2, xl3), e4m3_to_f32(uchar(scu_{r} & 0xffu)), acc_u_{r});"
            );
        }
        let _ = writeln!(out, "        }}\n        {{\n{load_xh}");
        for r in 0..rps {
            let _ = writeln!(
                out,
                "            acc_g_{r} = fma(e2m1_u32_dot(pg_{r}.z, xh0, xh1) + e2m1_u32_dot(pg_{r}.w, xh2, xh3), e4m3_to_f32(uchar(scg_{r} >> 8)), acc_g_{r});\n\
                     acc_u_{r} = fma(e2m1_u32_dot(pu_{r}.z, xh0, xh1) + e2m1_u32_dot(pu_{r}.w, xh2, xh3), e4m3_to_f32(uchar(scu_{r} >> 8)), acc_u_{r});"
            );
        }
        let _ = writeln!(
            out,
            "        }}\n\
                 }}\n\
                 if ((p.hidden & 16u) != 0u && lane == 0u) {{\n\
                     uint u2_per_row = p.hidden >> 4;\n\
                     uint u2_tail = u2_per_row - 1u;\n\
                     device const uint2* wg_u2 = (device const uint2*)w_gate;\n\
                     device const uint2* wu_u2 = (device const uint2*)w_up;\n\
                     {{\n{load_xt}"
        );
        for r in 0..rps {
            let _ = writeln!(
                out,
                "            uint2 wgt_{r} = wg_u2[rr_{r} * size_t(u2_per_row) + u2_tail];\n\
                     uint2 wut_{r} = wu_u2[rr_{r} * size_t(u2_per_row) + u2_tail];\n\
                     acc_g_{r} = fma(e2m1_u32_dot(wgt_{r}.x, xt0, xt1) + e2m1_u32_dot(wgt_{r}.y, xt2, xt3), e4m3_to_f32(gate_scales[rr_{r} * size_t(u2_per_row) + u2_tail]), acc_g_{r});\n\
                     acc_u_{r} = fma(e2m1_u32_dot(wut_{r}.x, xt0, xt1) + e2m1_u32_dot(wut_{r}.y, xt2, xt3), e4m3_to_f32(up_scales[rr_{r} * size_t(u2_per_row) + u2_tail]), acc_u_{r});"
            );
        }
        let _ = writeln!(out, "        }}\n    }}");
    } else {
        let streams = [
            MslDotStream {
                w_sym: "w_gate",
                scales_sym: "gate_scales",
                wr_prefix: "wgr",
                sr_prefix: "sgr",
                acc_prefix: "acc_g",
            },
            MslDotStream {
                w_sym: "w_up",
                scales_sym: "up_scales",
                wr_prefix: "wur",
                sr_prefix: "sur",
                acc_prefix: "acc_u",
            },
        ];
        emit_msl_dot_k_loop(
            out, weight_enc, act_enc, rps, &streams, "p.hidden", "rr", false, "    ",
        );
    }

    let gate_outer_expr = if weight_enc.has_outer_scale() || req.needs_outer_scale {
        "gate_outer[grow]"
    } else {
        "1.0f"
    };
    let up_outer_expr = if weight_enc.has_outer_scale() || req.needs_outer_scale {
        "up_outer[grow]"
    } else {
        "1.0f"
    };
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "gate_val",
        outer_scale: "outer_scale",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "out_idx",
        default_out_enc: effective_out,
        indent: "            ",
    };
    let epilogue_src = emit_metal_epilogue(&program.epilogue, &epilogue_ctx);
    for r in 0..rps {
        let _ = writeln!(
            out,
            "    if (live_{r}) {{\n\
                 uint row = row0 + {r}u;\n\
                 size_t grow = rr_{r};\n\
                 size_t out_idx = out_slot_off + size_t(row);\n\
                 (void)grow;\n\
                 float gate_val = simd_sum(acc_g_{r}) * {gate_outer_expr};\n\
                 float val = simd_sum(acc_u_{r});\n\
                 float outer_scale = {up_outer_expr};\n\
                 if (lane == 0u) {{"
        );
        out.push_str(&epilogue_src);
        let _ = writeln!(out, "        }}\n    }}");
    }
    let _ = writeln!(out, "}}");
    [grid_x, grid_y, 1]
}
