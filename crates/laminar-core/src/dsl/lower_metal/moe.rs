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

#[expect(
    clippy::too_many_lines,
    reason = "Emits vectorized 128-bit NVFP4/FP8/INT8 MoE down+combine in both fused deterministic and atomic scatter-add modes."
)]
pub(super) fn emit_moe_combine(
    out: &mut String,
    sym: &str,
    hidden: usize,
    top_k: usize,
    weight_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let sg_count = (sched.block_threads / 32).max(1);
    let rps = sched.rows_per_warp.max(1);
    let grid_x = (hidden as u32).div_ceil(sg_count * rps);
    let w_ty = weight_enc.metal_storage_type();
    let effective_out = req.quantize_out.unwrap_or(QuantEncoding::F32);
    let out_ty = if req.weighted_scatter_add {
        "float"
    } else {
        effective_out.metal_storage_type()
    };

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint hidden;\n\
             uint intermediate;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {w_ty}* w_down [[buffer(0)]],\n\
             device const uchar* w_scales [[buffer(1)]],\n\
             device const float* w_outer [[buffer(2)]],\n\
             device const bfloat* expert_in [[buffer(3)]],\n\
             device const uint* expert_ids [[buffer(4)]],\n\
             device const float* expert_weights [[buffer(5)]],\n\
             device {out_ty}* out [[buffer(6)]],\n\
             constant {sym}_params& p [[buffer(7)]],\n\
             uint2 tgid [[threadgroup_position_in_grid]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kRowsPerSg = {rps}u;\n\
             constexpr uint kDefaultHidden = {hidden}u;\n\
             constexpr uint kTopK = {top_k}u;\n\
             (void)kDefaultHidden; (void)kTopK;"
    );

    if !req.weighted_scatter_add && weight_enc == QuantEncoding::Nvfp4 && rps.is_multiple_of(2) {
        // Deterministic fused top-k NVFP4 combine (zero atomics):
        // 16-lane half-warp + 128-bit uint4 loads + ushort scales + hoisted 4-step simd_shuffle_xor!
        let rows_per_hw = rps / 2;
        let _ = writeln!(
            out,
            "    uint half_id = lane >> 4;\n\
             uint sub_lane = lane & 15u;\n\
             uint row_base = (tgid.x * {sg_count}u + sg) * kRowsPerSg;\n\
             uint num_pairs = p.intermediate >> 5;\n\
             size_t row_bytes = size_t(p.intermediate >> 1);\n\
             size_t sc_bytes = size_t(p.intermediate >> 4);"
        );
        for hw_r in 0..rows_per_hw {
            let off = hw_r * 2;
            let _ = writeln!(
                out,
                "    uint col_{hw_r} = row_base + {off}u + half_id;\n\
                 bool live_{hw_r} = col_{hw_r} < p.hidden;\n\
                 float total_{hw_r} = 0.0f;"
            );
        }
        let _ = writeln!(
            out,
            "    for (uint slot = 0u; slot < kTopK; ++slot) {{\n\
                 uint eid = expert_ids[slot];\n\
                 float rw = expert_weights[slot];\n\
                 device const uint4* x_u4 = (device const uint4*)(expert_in + size_t(slot) * size_t(p.intermediate));"
        );
        for hw_r in 0..rows_per_hw {
            let _ = writeln!(
                out,
                "        size_t grow_{hw_r} = size_t(eid) * size_t(p.hidden) + size_t(live_{hw_r} ? col_{hw_r} : 0u);\n\
                 device const uint4* wd_{hw_r} = (device const uint4*)((device const uchar*)w_down + grow_{hw_r} * row_bytes);\n\
                 device const ushort* sd_{hw_r} = (device const ushort*)(w_scales + grow_{hw_r} * sc_bytes);\n\
                 float s_slot_{hw_r} = rw * w_outer[grow_{hw_r}];\n\
                 float acc_{hw_r} = 0.0f;"
            );
        }
        let _ = writeln!(
            out,
            "        for (uint pr = sub_lane; pr < num_pairs; pr += 16u) {{"
        );
        for hw_r in 0..rows_per_hw {
            let _ = writeln!(
                out,
                "            uint4 pk_{hw_r} = wd_{hw_r}[pr];\n\
                 ushort sc_{hw_r} = sd_{hw_r}[pr];"
            );
        }
        let _ = writeln!(
            out,
            "            {{\n\
                 uint4 xu0 = x_u4[pr * 4u + 0u];\n\
                 uint4 xu1 = x_u4[pr * 4u + 1u];\n\
                 float4 x0 = bf16x4_to_f4(xu0.xy);\n\
                 float4 x1 = bf16x4_to_f4(xu0.zw);\n\
                 float4 x2 = bf16x4_to_f4(xu1.xy);\n\
                 float4 x3 = bf16x4_to_f4(xu1.zw);"
        );
        for hw_r in 0..rows_per_hw {
            let _ = writeln!(
                out,
                "                acc_{hw_r} = fma(e2m1_u32_dot(pk_{hw_r}.x, x0, x1) + e2m1_u32_dot(pk_{hw_r}.y, x2, x3), e4m3_to_f32(uchar(sc_{hw_r} & 0xffu)), acc_{hw_r});"
            );
        }
        let _ = writeln!(
            out,
            "            }}\n\
             {{\n\
                 uint4 xu2 = x_u4[pr * 4u + 2u];\n\
                 uint4 xu3 = x_u4[pr * 4u + 3u];\n\
                 float4 x0 = bf16x4_to_f4(xu2.xy);\n\
                 float4 x1 = bf16x4_to_f4(xu2.zw);\n\
                 float4 x2 = bf16x4_to_f4(xu3.xy);\n\
                 float4 x3 = bf16x4_to_f4(xu3.zw);"
        );
        for hw_r in 0..rows_per_hw {
            let _ = writeln!(
                out,
                "                acc_{hw_r} = fma(e2m1_u32_dot(pk_{hw_r}.z, x0, x1) + e2m1_u32_dot(pk_{hw_r}.w, x2, x3), e4m3_to_f32(uchar(sc_{hw_r} >> 8)), acc_{hw_r});"
            );
        }
        let _ = writeln!(out, "            }}\n        }}");
        let _ = writeln!(
            out,
            "        if ((p.intermediate & 16u) != 0u && sub_lane == 0u) {{\n\
                 uint u2_tail = (p.intermediate >> 4) - 1u;\n\
                 uint4 xu0 = x_u4[u2_tail * 2u + 0u];\n\
                 uint4 xu1 = x_u4[u2_tail * 2u + 1u];\n\
                 float4 x0 = bf16x4_to_f4(xu0.xy), x1 = bf16x4_to_f4(xu0.zw);\n\
                 float4 x2 = bf16x4_to_f4(xu1.xy), x3 = bf16x4_to_f4(xu1.zw);"
        );
        for hw_r in 0..rows_per_hw {
            let _ = writeln!(
                out,
                "            uint2 wt_{hw_r} = ((device const uint2*)((device const uchar*)w_down + grow_{hw_r} * row_bytes))[u2_tail];\n\
                 acc_{hw_r} = fma(e2m1_u32_dot(wt_{hw_r}.x, x0, x1) + e2m1_u32_dot(wt_{hw_r}.y, x2, x3), e4m3_to_f32(w_scales[grow_{hw_r} * sc_bytes + u2_tail]), acc_{hw_r});"
            );
        }
        let _ = writeln!(out, "        }}");
        for hw_r in 0..rows_per_hw {
            let _ = writeln!(
                out,
                "        total_{hw_r} = fma(acc_{hw_r}, s_slot_{hw_r}, total_{hw_r});"
            );
        }
        let _ = writeln!(out, "    }}");
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out",
            out_scale_buf: "nullptr",
            out_idx: "row",
            default_out_enc: effective_out,
            indent: "        ",
        };
        let epilogue_src = emit_metal_epilogue(&program.epilogue, &epilogue_ctx);
        for hw_r in 0..rows_per_hw {
            let _ = writeln!(
                out,
                "    total_{hw_r} += simd_shuffle_xor(total_{hw_r}, 1);\n\
                 total_{hw_r} += simd_shuffle_xor(total_{hw_r}, 2);\n\
                 total_{hw_r} += simd_shuffle_xor(total_{hw_r}, 4);\n\
                 total_{hw_r} += simd_shuffle_xor(total_{hw_r}, 8);\n\
                 if (sub_lane == 0u && live_{hw_r}) {{\n\
                     uint row = col_{hw_r};\n\
                     float val = total_{hw_r};"
            );
            out.push_str(&epilogue_src);
            let _ = writeln!(out, "    }}");
        }
        let _ = writeln!(out, "}}");
        return [grid_x, 1, 1];
    }

    if !req.weighted_scatter_add && weight_enc == QuantEncoding::Nvfp4 {
        // Deterministic fused top-k NVFP4 combine for odd rows_per_warp (e.g. rps=1):
        // 32-lane 128-bit uint4 loads + ushort scales + hoisted simd_sum across all kTopK slots.
        let _ = writeln!(
            out,
            "    uint row0 = (tgid.x * {sg_count}u + sg) * kRowsPerSg;\n\
             uint num_pairs = p.intermediate >> 5;\n\
             size_t row_bytes = size_t(p.intermediate >> 1);\n\
             size_t sc_bytes = size_t(p.intermediate >> 4);"
        );
        for r in 0..rps {
            let _ = writeln!(
                out,
                "    uint col_{r} = row0 + {r}u;\n\
                 bool live_{r} = col_{r} < p.hidden;\n\
                 float total_{r} = 0.0f;"
            );
        }
        let _ = writeln!(
            out,
            "    for (uint slot = 0u; slot < kTopK; ++slot) {{\n\
                 uint eid = expert_ids[slot];\n\
                 float rw = expert_weights[slot];\n\
                 device const uint4* x_u4 = (device const uint4*)(expert_in + size_t(slot) * size_t(p.intermediate));"
        );
        for r in 0..rps {
            let _ = writeln!(
                out,
                "        size_t grow_{r} = size_t(eid) * size_t(p.hidden) + size_t(live_{r} ? col_{r} : 0u);\n\
                 device const uint4* wd_{r} = (device const uint4*)((device const uchar*)w_down + grow_{r} * row_bytes);\n\
                 device const ushort* sd_{r} = (device const ushort*)(w_scales + grow_{r} * sc_bytes);\n\
                 float s_slot_{r} = rw * w_outer[grow_{r}];\n\
                 float acc_{r} = 0.0f;"
            );
        }
        let _ = writeln!(
            out,
            "        for (uint pr = lane; pr < num_pairs; pr += 32u) {{"
        );
        for r in 0..rps {
            let _ = writeln!(
                out,
                "            uint4 pk_{r} = wd_{r}[pr];\n\
                 ushort sc_{r} = sd_{r}[pr];"
            );
        }
        let _ = writeln!(
            out,
            "            {{\n\
                 uint4 xu0 = x_u4[pr * 4u + 0u];\n\
                 uint4 xu1 = x_u4[pr * 4u + 1u];\n\
                 float4 x0 = bf16x4_to_f4(xu0.xy), x1 = bf16x4_to_f4(xu0.zw);\n\
                 float4 x2 = bf16x4_to_f4(xu1.xy), x3 = bf16x4_to_f4(xu1.zw);"
        );
        for r in 0..rps {
            let _ = writeln!(
                out,
                "                acc_{r} = fma(e2m1_u32_dot(pk_{r}.x, x0, x1) + e2m1_u32_dot(pk_{r}.y, x2, x3), e4m3_to_f32(uchar(sc_{r} & 0xffu)), acc_{r});"
            );
        }
        let _ = writeln!(
            out,
            "            }}\n\
             {{\n\
                 uint4 xu2 = x_u4[pr * 4u + 2u];\n\
                 uint4 xu3 = x_u4[pr * 4u + 3u];\n\
                 float4 x0 = bf16x4_to_f4(xu2.xy), x1 = bf16x4_to_f4(xu2.zw);\n\
                 float4 x2 = bf16x4_to_f4(xu3.xy), x3 = bf16x4_to_f4(xu3.zw);"
        );
        for r in 0..rps {
            let _ = writeln!(
                out,
                "                acc_{r} = fma(e2m1_u32_dot(pk_{r}.z, x0, x1) + e2m1_u32_dot(pk_{r}.w, x2, x3), e4m3_to_f32(uchar(sc_{r} >> 8)), acc_{r});"
            );
        }
        let _ = writeln!(out, "            }}\n        }}");
        let _ = writeln!(
            out,
            "        if ((p.intermediate & 16u) != 0u && lane == 0u) {{\n\
                 uint u2_tail = (p.intermediate >> 4) - 1u;\n\
                 uint4 xu0 = x_u4[u2_tail * 2u + 0u];\n\
                 uint4 xu1 = x_u4[u2_tail * 2u + 1u];\n\
                 float4 x0 = bf16x4_to_f4(xu0.xy), x1 = bf16x4_to_f4(xu0.zw);\n\
                 float4 x2 = bf16x4_to_f4(xu1.xy), x3 = bf16x4_to_f4(xu1.zw);"
        );
        for r in 0..rps {
            let _ = writeln!(
                out,
                "            uint2 wt_{r} = ((device const uint2*)((device const uchar*)w_down + grow_{r} * row_bytes))[u2_tail];\n\
                 acc_{r} = fma(e2m1_u32_dot(wt_{r}.x, x0, x1) + e2m1_u32_dot(wt_{r}.y, x2, x3), e4m3_to_f32(w_scales[grow_{r} * sc_bytes + u2_tail]), acc_{r});"
            );
        }
        let _ = writeln!(out, "        }}");
        for r in 0..rps {
            let _ = writeln!(
                out,
                "        total_{r} = fma(acc_{r}, s_slot_{r}, total_{r});"
            );
        }
        let _ = writeln!(out, "    }}");
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out",
            out_scale_buf: "nullptr",
            out_idx: "row",
            default_out_enc: effective_out,
            indent: "        ",
        };
        let epilogue_src = emit_metal_epilogue(&program.epilogue, &epilogue_ctx);
        for r in 0..rps {
            let _ = writeln!(
                out,
                "    total_{r} = simd_sum(total_{r});\n\
                 if (lane == 0u && live_{r}) {{\n\
                     uint row = col_{r};\n\
                     float val = total_{r};"
            );
            out.push_str(&epilogue_src);
            let _ = writeln!(out, "    }}");
        }
        let _ = writeln!(out, "}}");
        return [grid_x, 1, 1];
    }

    if !req.weighted_scatter_add {
        // Generic deterministic zero-atomic fused top-k combine for all non-NVFP4 weight encodings
        // (Int4G64, Int4G32, Fp8E4m3, Mxfp8, Int8, Bf16, F16, F32).
        let use_outer = weight_enc.has_outer_scale() || req.needs_outer_scale;
        let _ = writeln!(
            out,
            "    uint row0 = (tgid.x * {sg_count}u + sg) * kRowsPerSg;"
        );
        if !weight_enc.has_block_scales() {
            let _ = writeln!(out, "    (void)w_scales;");
        }
        if !use_outer {
            let _ = writeln!(out, "    (void)w_outer;");
        }
        for r in 0..rps {
            let _ = writeln!(
                out,
                "    uint col_{r} = row0 + {r}u;\n\
                 bool live_{r} = col_{r} < p.hidden;\n\
                 float total_{r} = 0.0f;"
            );
        }
        let _ = writeln!(
            out,
            "    for (uint slot = 0u; slot < kTopK; ++slot) {{\n\
                 uint eid = expert_ids[slot];\n\
                 float rw = expert_weights[slot];\n\
                 device const bfloat* x_slot = expert_in + size_t(slot) * size_t(p.intermediate);\n\
                 device const uint4* x_u4 = (device const uint4*)x_slot;\n\
                 device const uint2* x_u2 = (device const uint2*)x_slot;\n\
                 (void)x_u4; (void)x_u2;"
        );
        for r in 0..rps {
            let outer_mul = if use_outer {
                format!("rw * w_outer[grow_{r}]")
            } else {
                "rw".to_owned()
            };
            let _ = writeln!(
                out,
                "        size_t grow_{r} = size_t(eid) * size_t(p.hidden) + size_t(live_{r} ? col_{r} : 0u);\n\
                 float s_slot_{r} = {outer_mul};\n\
                 float acc_{r} = 0.0f;"
            );
        }
        emit_moe_combine_generic_k_loop(out, weight_enc, rps, "        ");
        for r in 0..rps {
            let _ = writeln!(
                out,
                "        total_{r} = fma(acc_{r}, s_slot_{r}, total_{r});"
            );
        }
        let _ = writeln!(out, "    }}");
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out",
            out_scale_buf: "nullptr",
            out_idx: "row",
            default_out_enc: effective_out,
            indent: "        ",
        };
        let epilogue_src = emit_metal_epilogue(&program.epilogue, &epilogue_ctx);
        for r in 0..rps {
            let _ = writeln!(
                out,
                "    total_{r} = simd_sum(total_{r});\n\
                 if (lane == 0u && live_{r}) {{\n\
                     uint row = col_{r};\n\
                     float val = total_{r};"
            );
            out.push_str(&epilogue_src);
            let _ = writeln!(out, "    }}");
        }
        let _ = writeln!(out, "}}");
        return [grid_x, 1, 1];
    }

    // Vectorized atomic scatter-add combine across grid.y = slot (supports all weight encodings).
    let use_outer = weight_enc.has_outer_scale() || req.needs_outer_scale;
    if !weight_enc.has_block_scales() {
        let _ = writeln!(out, "    (void)w_scales;");
    }
    if !use_outer {
        let _ = writeln!(out, "    (void)w_outer;");
    }
    let _ = writeln!(
        out,
        "    uint row0 = (tgid.x * {sg_count}u + sg) * kRowsPerSg;\n\
         uint slot = tgid.y;\n\
         uint expert_id = expert_ids[slot];\n\
         float expert_weight = expert_weights[slot];\n\
         device const bfloat* x_slot = expert_in + size_t(slot) * size_t(p.intermediate);\n\
         device const uint4* x_u4 = (device const uint4*)x_slot;\n\
         (void)x_u4;\n\
         for (uint r = 0u; r < kRowsPerSg; ++r) {{\n\
             uint row = row0 + r;\n\
             if (row >= p.hidden) continue;\n\
             size_t grow_0 = size_t(expert_id) * size_t(p.hidden) + size_t(row);\n\
             float acc_0 = 0.0f;"
    );
    if weight_enc == QuantEncoding::Nvfp4 {
        let _ = writeln!(
            out,
            "        uint u4_per_row = p.intermediate >> 5;\n\
             uint scale_stride = p.intermediate >> 4;\n\
             device const uint4* w_u4 = (device const uint4*)((device const uchar*)w_down + grow_0 * size_t(p.intermediate >> 1));\n\
             device const ushort* s_u16 = (device const ushort*)(w_scales + grow_0 * size_t(scale_stride));\n\
             for (uint pr = lane; pr < u4_per_row; pr += 32u) {{\n\
                 uint4 pk = w_u4[pr];\n\
                 ushort sc = s_u16[pr];\n\
                 {{\n\
                     uint4 xu0 = x_u4[pr * 4u + 0u];\n\
                     uint4 xu1 = x_u4[pr * 4u + 1u];\n\
                     float4 x0 = bf16x4_to_f4(xu0.xy), x1 = bf16x4_to_f4(xu0.zw);\n\
                     float4 x2 = bf16x4_to_f4(xu1.xy), x3 = bf16x4_to_f4(xu1.zw);\n\
                     acc_0 = fma(e2m1_u32_dot(pk.x, x0, x1) + e2m1_u32_dot(pk.y, x2, x3), e4m3_to_f32(uchar(sc & 0xffu)), acc_0);\n\
                 }}\n\
                 {{\n\
                     uint4 xu2 = x_u4[pr * 4u + 2u];\n\
                     uint4 xu3 = x_u4[pr * 4u + 3u];\n\
                     float4 x0 = bf16x4_to_f4(xu2.xy), x1 = bf16x4_to_f4(xu2.zw);\n\
                     float4 x2 = bf16x4_to_f4(xu3.xy), x3 = bf16x4_to_f4(xu3.zw);\n\
                     acc_0 = fma(e2m1_u32_dot(pk.z, x0, x1) + e2m1_u32_dot(pk.w, x2, x3), e4m3_to_f32(uchar(sc >> 8)), acc_0);\n\
                 }}\n\
             }}\n\
             if ((p.intermediate & 16u) != 0u && lane == 0u) {{\n\
                 uint u2_tail = scale_stride - 1u;\n\
                 uint2 wt = ((device const uint2*)((device const uchar*)w_down + grow_0 * size_t(p.intermediate >> 1)))[u2_tail];\n\
                 uint4 xu0 = x_u4[u2_tail * 2u + 0u];\n\
                 uint4 xu1 = x_u4[u2_tail * 2u + 1u];\n\
                 acc_0 = fma(e2m1_u32_dot(wt.x, bf16x4_to_f4(xu0.xy), bf16x4_to_f4(xu0.zw)) + e2m1_u32_dot(wt.y, bf16x4_to_f4(xu1.xy), bf16x4_to_f4(xu1.zw)), e4m3_to_f32(w_scales[grow_0 * size_t(scale_stride) + u2_tail]), acc_0);\n\
             }}"
        );
    } else {
        emit_moe_combine_generic_k_loop(out, weight_enc, 1, "        ");
    }
    let outer_expr = if use_outer { "w_outer[grow_0]" } else { "1.0f" };
    let _ = writeln!(
        out,
        "        float val = simd_sum(acc_0);\n\
         float outer_scale = {outer_expr};\n\
         if (lane == 0u) {{"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "outer_scale",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "expert_weight",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "row",
        default_out_enc: effective_out,
        indent: "            ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "        }}\n    }}\n}}");
    [grid_x, top_k as u32, 1]
}

fn emit_moe_combine_generic_k_loop(
    out: &mut String,
    weight_enc: QuantEncoding,
    rps: u32,
    ind: &str,
) {
    let stream = [MslDotStream {
        w_sym: "w_down",
        scales_sym: "w_scales",
        wr_prefix: "wr",
        sr_prefix: "sr",
        acc_prefix: "acc",
    }];
    emit_msl_dot_k_loop(
        out,
        weight_enc,
        QuantEncoding::Bf16,
        rps,
        &stream,
        "p.intermediate",
        "grow",
        false,
        ind,
    );
}
