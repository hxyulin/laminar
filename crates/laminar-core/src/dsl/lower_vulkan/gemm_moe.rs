//! GEMV, tiled GEMM, fused SwiGLU, and MoE combine Vulkan GLSL codegen.

use std::fmt::Write as _;

use crate::dsl::{
    epilogue::EpilogueContext, epilogue::EpilogueRequirements, epilogue::emit_vulkan_epilogue,
    schedule::MmaInst, spec::KernelProgram, spec::QuantEncoding,
};

use super::{emit_common_preamble, emit_quant_helpers};

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::QuantGemv fields directly for GLSL codegen."
)]
pub(super) fn emit_quant_gemv(
    out: &mut String,
    m: usize,
    k: usize,
    weight_enc: QuantEncoding,
    out_enc: QuantEncoding,
    grouped_experts: Option<usize>,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let rps = sched.rows_per_warp.max(1);
    let sg_per_wg = (sched.block_threads / 32).max(1);
    let grid_x = (m as u32).div_ceil(sg_per_wg * rps);
    let grid_y = grouped_experts.unwrap_or(1) as u32;

    emit_common_preamble(out, program, &[]);
    // Note: OutY omits `writeonly` when SplitKAtomicAdd or WeightedScatterAdd reads it back.
    let out_qual = if req.split_k_atomic_add || req.weighted_scatter_add {
        "buffer"
    } else {
        "writeonly buffer"
    };
    let effective_out = req.quantize_out.unwrap_or(out_enc);
    let out_elem = if matches!(
        effective_out,
        QuantEncoding::Fp8E4m3
            | QuantEncoding::Int8
            | QuantEncoding::Mxfp8
            | QuantEncoding::Nvfp4
            | QuantEncoding::Int4G32
            | QuantEncoding::Int4G64
            | QuantEncoding::U8
            | QuantEncoding::U16
            | QuantEncoding::U32
            | QuantEncoding::I64
            | QuantEncoding::U64
    ) {
        "uint"
    } else {
        "float"
    };

    let _ = writeln!(
        out,
        "layout(std430, binding = 0) readonly buffer Weight {{ uvec4 w_packed[]; }};\n\
         layout(std430, binding = 1) readonly buffer WeightScales {{ uint w_scales[]; }};\n\
         layout(std430, binding = 2) readonly buffer WeightOuter {{ float w_outer[]; }};\n\
         layout(std430, binding = 3) readonly buffer InX {{ vec4 x_v4[]; }};\n\
         layout(std430, binding = 4) readonly buffer Residual {{ float residual[]; }};\n\
         layout(std430, binding = 5) readonly buffer Bias {{ float bias[]; }};\n\
         layout(std430, binding = 6) {out_qual} OutY {{ {out_elem} out_y[]; }};\n\
         layout(std430, binding = 7) writeonly buffer OutScales {{ uint out_scales[]; }};\n\
         \n\
         layout(push_constant) uniform Params {{\n\
             uint M;\n\
             uint K;\n\
         }} pc;\n"
    );
    emit_quant_helpers(out);

    let _ = writeln!(
        out,
        "void main() {{\n\
             const uint kDefaultM = {m}u;\n\
             const uint kDefaultK = {k}u;\n\
             const uint kRowsPerSg = {rps}u;\n\
             uint sg_global = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;\n\
             uint row0 = sg_global * kRowsPerSg;\n\
             if (row0 >= pc.M) return;\n\
             uint lane = gl_SubgroupInvocationID;\n\
             uint sg_size = gl_WorkGroupSize.x / gl_NumSubgroups;\n\
             uint k_split_id = gl_WorkGroupID.z;\n\
             uint k_splits = max(gl_NumWorkGroups.z, 1u);\n\
             bool live[kRowsPerSg];\n\
             float acc[kRowsPerSg];\n\
             for (uint r = 0u; r < kRowsPerSg; ++r) {{\n\
                 live[r] = (row0 + r) < pc.M;\n\
                 acc[r] = 0.0;\n\
             }}"
    );

    match weight_enc {
        QuantEncoding::Nvfp4 => {
            let _ = writeln!(
                out,
                "    // Vectorized NVFP4: 1 uvec4 = 32 nibbles = 2 groups of 16, shared x across kRowsPerSg rows.\n\
                 uint u4_per_row = pc.K >> 5u;\n\
                 uint v_begin = (u4_per_row * k_split_id) / k_splits;\n\
                 uint v_end = (u4_per_row * (k_split_id + 1u)) / k_splits;\n\
                 uint sc_stride = pc.K >> 4u;\n\
                 for (uint v = v_begin + lane; v < v_end; v += sg_size) {{\n\
                     uint xb = v * 8u;\n\
                     vec4 x0 = x_v4[xb + 0u], x1 = x_v4[xb + 1u], x2 = x_v4[xb + 2u], x3 = x_v4[xb + 3u];\n\
                     vec4 x4 = x_v4[xb + 4u], x5 = x_v4[xb + 5u], x6 = x_v4[xb + 6u], x7 = x_v4[xb + 7u];\n\
                     for (uint r = 0u; r < kRowsPerSg; ++r) {{\n\
                         uint row = live[r] ? (row0 + r) : row0;\n\
                         uvec4 wv = w_packed[row * u4_per_row + v];\n\
                         uint sb0 = row * sc_stride + v * 2u;\n\
                         uint sb1 = sb0 + 1u;\n\
                         float sc0 = e4m3_to_f32((w_scales[sb0 >> 2u] >> ((sb0 & 3u) * 8u)) & 255u);\n\
                         float sc1 = e4m3_to_f32((w_scales[sb1 >> 2u] >> ((sb1 & 3u) * 8u)) & 255u);\n\
                         float g0 = e2m1_u32_dot(wv.x, x0, x1) + e2m1_u32_dot(wv.y, x2, x3);\n\
                         float g1 = e2m1_u32_dot(wv.z, x4, x5) + e2m1_u32_dot(wv.w, x6, x7);\n\
                         acc[r] = fma(sc0, g0, fma(sc1, g1, acc[r]));\n\
                     }}\n\
                 }}"
            );
        }
        QuantEncoding::Int4G64 => {
            let _ = writeln!(
                out,
                "    // Vectorized affine Q4G64: unpackHalf2x16(scale, bias) per 64 weights, shared x & xsum.\n\
                 uint u4_per_row = pc.K >> 5u;\n\
                 uint groups_per_row = pc.K >> 6u;\n\
                 uint v_begin = (u4_per_row * k_split_id) / k_splits;\n\
                 uint v_end = (u4_per_row * (k_split_id + 1u)) / k_splits;\n\
                 for (uint v = v_begin + lane; v < v_end; v += sg_size) {{\n\
                     uint xb = v * 8u;\n\
                     vec4 x0 = x_v4[xb + 0u], x1 = x_v4[xb + 1u], x2 = x_v4[xb + 2u], x3 = x_v4[xb + 3u];\n\
                     vec4 x4 = x_v4[xb + 4u], x5 = x_v4[xb + 5u], x6 = x_v4[xb + 6u], x7 = x_v4[xb + 7u];\n\
                     vec4 xs = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));\n\
                     float xsum = (xs.x + xs.y) + (xs.z + xs.w);\n\
                     uint g = v >> 1u;\n\
                     for (uint r = 0u; r < kRowsPerSg; ++r) {{\n\
                         uint row = live[r] ? (row0 + r) : row0;\n\
                         uvec4 wv = w_packed[row * u4_per_row + v];\n\
                         vec2 sb = unpackHalf2x16(w_scales[row * groups_per_row + g]);\n\
                         float d = (q4_u32_dot(wv.x, x0, x1) + q4_u32_dot(wv.y, x2, x3)) +\n\
                                   (q4_u32_dot(wv.z, x4, x5) + q4_u32_dot(wv.w, x6, x7));\n\
                         acc[r] = fma(d, sb.x, fma(xsum, sb.y, acc[r]));\n\
                     }}\n\
                 }}"
            );
        }
        QuantEncoding::Int4G32 => {
            let _ = writeln!(
                out,
                "    // Vectorized symmetric Q4G32: 1 uvec4 = 32 nibbles = 1 group of 32; -8 * xsum fold.\n\
                 uint u4_per_row = pc.K >> 5u;\n\
                 uint v_begin = (u4_per_row * k_split_id) / k_splits;\n\
                 uint v_end = (u4_per_row * (k_split_id + 1u)) / k_splits;\n\
                 for (uint v = v_begin + lane; v < v_end; v += sg_size) {{\n\
                     uint xb = v * 8u;\n\
                     vec4 x0 = x_v4[xb + 0u], x1 = x_v4[xb + 1u], x2 = x_v4[xb + 2u], x3 = x_v4[xb + 3u];\n\
                     vec4 x4 = x_v4[xb + 4u], x5 = x_v4[xb + 5u], x6 = x_v4[xb + 6u], x7 = x_v4[xb + 7u];\n\
                     vec4 xs = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));\n\
                     float xsum = (xs.x + xs.y) + (xs.z + xs.w);\n\
                     for (uint r = 0u; r < kRowsPerSg; ++r) {{\n\
                         uint row = live[r] ? (row0 + r) : row0;\n\
                         uvec4 wv = w_packed[row * u4_per_row + v];\n\
                         uint si = row * u4_per_row + v;\n\
                         vec2 sc2 = unpackHalf2x16(w_scales[si >> 1u]);\n\
                         float sc = ((si & 1u) == 0u) ? sc2.x : sc2.y;\n\
                         float d = (q4_u32_dot(wv.x, x0, x1) + q4_u32_dot(wv.y, x2, x3)) +\n\
                                   (q4_u32_dot(wv.z, x4, x5) + q4_u32_dot(wv.w, x6, x7));\n\
                         acc[r] = fma(sc, fma(-8.0, xsum, d), acc[r]);\n\
                     }}\n\
                 }}"
            );
        }
        QuantEncoding::Mxfp8 | QuantEncoding::Fp8E4m3 | QuantEncoding::Int8 => {
            let dot_fn = if weight_enc == QuantEncoding::Int8 {
                "i8_u32_dot"
            } else {
                "fp8_u32_dot"
            };
            let sc_apply = if weight_enc == QuantEncoding::Mxfp8 {
                "uint sb = row * (pc.K >> 5u) + (v >> 1u);\n\
                 float sc = ue8m0_to_f32((w_scales[sb >> 2u] >> ((sb & 3u) * 8u)) & 255u);\n\
                 acc[r] = fma(sc, d, acc[r]);"
            } else {
                "acc[r] += d;"
            };
            let _ = writeln!(
                out,
                "    // Vectorized 8-bit (FP8/MXFP8/INT8): 1 uvec4 = 16 weights, shared x across kRowsPerSg rows.\n\
                 uint u4_per_row = pc.K >> 4u;\n\
                 uint v_begin = (u4_per_row * k_split_id) / k_splits;\n\
                 uint v_end = (u4_per_row * (k_split_id + 1u)) / k_splits;\n\
                 for (uint v = v_begin + lane; v < v_end; v += sg_size) {{\n\
                     uint xb = v * 4u;\n\
                     vec4 x0 = x_v4[xb + 0u], x1 = x_v4[xb + 1u], x2 = x_v4[xb + 2u], x3 = x_v4[xb + 3u];\n\
                     for (uint r = 0u; r < kRowsPerSg; ++r) {{\n\
                         uint row = live[r] ? (row0 + r) : row0;\n\
                         uvec4 wv = w_packed[row * u4_per_row + v];\n\
                         float d = ({dot_fn}(wv.x, x0) + {dot_fn}(wv.y, x1)) +\n\
                                   ({dot_fn}(wv.z, x2) + {dot_fn}(wv.w, x3));\n\
                         {sc_apply}\n\
                     }}\n\
                 }}"
            );
        }
        QuantEncoding::Bf16 | QuantEncoding::F16 => {
            let dec = if weight_enc == QuantEncoding::Bf16 {
                "decode_bf16x2"
            } else {
                "unpackHalf2x16"
            };
            let _ = writeln!(
                out,
                "    uint u4_per_row = pc.K >> 3u;\n\
                 uint v_begin = (u4_per_row * k_split_id) / k_splits;\n\
                 uint v_end = (u4_per_row * (k_split_id + 1u)) / k_splits;\n\
                 for (uint v = v_begin + lane; v < v_end; v += sg_size) {{\n\
                     vec4 x0 = x_v4[v * 2u], x1 = x_v4[v * 2u + 1u];\n\
                     for (uint r = 0u; r < kRowsPerSg; ++r) {{\n\
                         uint row = live[r] ? (row0 + r) : row0;\n\
                         uvec4 wv = w_packed[row * u4_per_row + v];\n\
                         vec4 w0 = vec4({dec}(wv.x), {dec}(wv.y));\n\
                         vec4 w1 = vec4({dec}(wv.z), {dec}(wv.w));\n\
                         acc[r] += dot(w0, x0) + dot(w1, x1);\n\
                     }}\n\
                 }}"
            );
        }
        _ => {
            let _ = writeln!(
                out,
                "    uint u4_per_row = pc.K >> 2u;\n\
                 uint v_begin = (u4_per_row * k_split_id) / k_splits;\n\
                 uint v_end = (u4_per_row * (k_split_id + 1u)) / k_splits;\n\
                 for (uint v = v_begin + lane; v < v_end; v += sg_size) {{\n\
                     vec4 x0 = x_v4[v];\n\
                     for (uint r = 0u; r < kRowsPerSg; ++r) {{\n\
                         uint row = live[r] ? (row0 + r) : row0;\n\
                         uvec4 wv = w_packed[row * u4_per_row + v];\n\
                         acc[r] += dot(uintBitsToFloat(wv), x0);\n\
                     }}\n\
                 }}"
            );
        }
    }

    let outer_expr = if weight_enc.has_outer_scale() || req.needs_outer_scale {
        "w_outer[row]"
    } else {
        "1.0"
    };
    let _ = writeln!(
        out,
        "    for (uint r = 0u; r < kRowsPerSg; ++r) {{\n\
             if (!live[r]) continue;\n\
             uint row = row0 + r;\n\
             float val = subgroupAdd(acc[r]);\n\
             float outer_scale = {outer_expr};\n\
             if (subgroupElect()) {{"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "outer_scale",
        residual_expr: "residual[row]",
        bias_expr: "bias[row]",
        scatter_weight: "1.0",
        out_buf: "out_y",
        out_scale_buf: "out_scales",
        out_idx: "row",
        default_out_enc: effective_out,
        indent: "            ",
    };
    out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "        }}\n    }}\n}}");
    [grid_x, grid_y, sched.split_k]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::TiledGemm fields directly for multi-subgroup GLSL coopmat and general training codegen."
)]
pub(super) fn emit_tiled_gemm(
    out: &mut String,
    m: usize,
    n: usize,
    k: usize,
    weight_enc: QuantEncoding,
    out_enc: QuantEncoding,
    trans_a: bool,
    trans_b: bool,
    accumulate: bool,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    if trans_a || !trans_b || accumulate {
        return emit_tiled_gemm_general(out, m, n, k, trans_a, trans_b, accumulate, program);
    }
    let sched = &program.schedule;
    let use_coopmat = sched.mma == MmaInst::VulkanCoopMat16x16
        && matches!(weight_enc, QuantEncoding::Bf16 | QuantEncoding::F16);
    let use_bf16 = weight_enc == QuantEncoding::Bf16;

    if use_coopmat {
        // LDS-staged multi-subgroup cooperative matrix tiling (`C = A @ B^T`) for RDNA3/4 & Vulkan GPUs.
        // Each subgroup computes a `sub_m x sub_n` grid of 16x16 coopmat tiles from bank-padded LDS,
        // cutting global memory bandwidth by 2-4x compared to unbuffered global coopMatLoad.
        let sg_count = (sched.block_threads / 32).max(1);
        let (sg_m, sg_n) = match sg_count {
            8.. => (4u32, 2u32),
            4..=7 => (2u32, 2u32),
            2..=3 => (2u32, 1u32),
            _ => (1u32, 1u32),
        };
        let sub_m: u32 = if sched.tile_m >= sg_m * 32 { 2 } else { 1 };
        let sub_n: u32 = if sched.tile_n >= sg_n * 32 { 2 } else { 1 };
        let tm = sg_m * sub_m * 16;
        let tn = sg_n * sub_n * 16;
        let tk: u32 = if sched.tile_k >= 32 { 32 } else { 16 };
        let lds_stride = tk + 8;
        let grid_x = (n as u32).div_ceil(tn);
        let grid_y = (m as u32).div_ceil(tm);

        let elem_ext = if use_bf16 {
            "GL_EXT_bfloat16"
        } else {
            "GL_EXT_shader_explicit_arithmetic_types_float16"
        };
        let elem_ty = if use_bf16 { "bfloat16_t" } else { "float16_t" };
        emit_common_preamble(
            out,
            program,
            &[
                "GL_KHR_memory_scope_semantics",
                "GL_KHR_cooperative_matrix",
                elem_ext,
            ],
        );
        // Never mark MatC `writeonly` if residual/epilogue reads back.
        let c_qual = if req.needs_residual || req.split_k_atomic_add {
            "buffer"
        } else {
            "writeonly buffer"
        };
        let _ = writeln!(
            out,
            "layout(std430, binding = 0) readonly buffer MatA {{ {elem_ty} a[]; }};\n\
             layout(std430, binding = 1) readonly buffer MatB {{ {elem_ty} b[]; }};\n\
             layout(std430, binding = 2) readonly buffer Residual {{ float residual[]; }};\n\
             layout(std430, binding = 3) {c_qual} MatC {{ float out_c[]; }};\n\
             \n\
             layout(push_constant) uniform Params {{\n\
                 uint M;\n\
                 uint N;\n\
                 uint K;\n\
             }} pc;\n\
             \n\
             shared {elem_ty} a_lds[{tm}u * {lds_stride}u];\n\
             shared {elem_ty} b_lds[{tn}u * {lds_stride}u];\n\
             \n\
             void main() {{\n\
                 const uint kDefaultM = {m}u;\n\
                 const uint kDefaultN = {n}u;\n\
                 const uint kDefaultK = {k}u;\n\
                 const uint kTileM = {tm}u;\n\
                 const uint kTileN = {tn}u;\n\
                 const uint kTileK = {tk}u;\n\
                 const uint kLdsStride = {lds_stride}u;\n\
                 const uint kSgM = {sg_m}u;\n\
                 const uint kSgN = {sg_n}u;\n\
                 const uint tid = gl_LocalInvocationID.x;\n\
                 const uint sg = gl_SubgroupID;\n\
                 const uint wg_m = gl_WorkGroupID.y * kTileM;\n\
                 const uint wg_n = gl_WorkGroupID.x * kTileN;\n\
                 const uint sg_m0 = (sg / kSgN) * ({sub_m}u * 16u);\n\
                 const uint sg_n0 = (sg % kSgN) * ({sub_n}u * 16u);"
        );
        for mi in 0..sub_m {
            for ni in 0..sub_n {
                let _ = writeln!(
                    out,
                    "    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc_{mi}_{ni} =\n\
                         coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);"
                );
            }
        }
        let _ = writeln!(
            out,
            "    for (uint k0 = 0u; k0 < pc.K; k0 += kTileK) {{\n\
                 for (uint idx = tid; idx < kTileM * kTileK; idx += {}u) {{\n\
                     uint r = idx / kTileK;\n\
                     uint c = idx - r * kTileK;\n\
                     uint gr = wg_m + r;\n\
                     a_lds[r * kLdsStride + c] = (gr < pc.M && k0 + c < pc.K) ? a[gr * pc.K + k0 + c] : {elem_ty}(0.0);\n\
                 }}\n\
                 for (uint idx = tid; idx < kTileN * kTileK; idx += {}u) {{\n\
                     uint r = idx / kTileK;\n\
                     uint c = idx - r * kTileK;\n\
                     uint gn = wg_n + r;\n\
                     b_lds[r * kLdsStride + c] = (gn < pc.N && k0 + c < pc.K) ? b[gn * pc.K + k0 + c] : {elem_ty}(0.0);\n\
                 }}\n\
                 memoryBarrierShared();\n\
                 barrier();\n\
                 if (sg < kSgM * kSgN) {{\n\
                     for (uint kk = 0u; kk < kTileK; kk += 16u) {{",
            sched.block_threads, sched.block_threads
        );
        for mi in 0..sub_m {
            let mo = mi * 16;
            let _ = writeln!(
                out,
                "            coopmat<{elem_ty}, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> matA_{mi};\n\
                     coopMatLoad(matA_{mi}, a_lds, (sg_m0 + {mo}u) * kLdsStride + kk, kLdsStride, gl_CooperativeMatrixLayoutRowMajor);"
            );
        }
        for ni in 0..sub_n {
            let no = ni * 16;
            let _ = writeln!(
                out,
                "            coopmat<{elem_ty}, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> matB_{ni};\n\
                     coopMatLoad(matB_{ni}, b_lds, (sg_n0 + {no}u) * kLdsStride + kk, kLdsStride, gl_CooperativeMatrixLayoutColumnMajor);"
            );
        }
        for mi in 0..sub_m {
            for ni in 0..sub_n {
                let _ = writeln!(
                    out,
                    "            acc_{mi}_{ni} = coopMatMulAdd(matA_{mi}, matB_{ni}, acc_{mi}_{ni});"
                );
            }
        }
        let _ = writeln!(
            out,
            "        }}\n\
                 }}\n\
                 barrier();\n\
             }}\n\
             if (sg < kSgM * kSgN) {{"
        );
        for mi in 0..sub_m {
            let mo = mi * 16;
            for ni in 0..sub_n {
                let no = ni * 16;
                let _ = writeln!(
                    out,
                    "        if (wg_m + sg_m0 + {mo}u < pc.M && wg_n + sg_n0 + {no}u < pc.N) {{\n\
                         coopMatStore(acc_{mi}_{ni}, out_c, (wg_m + sg_m0 + {mo}u) * pc.N + (wg_n + sg_n0 + {no}u), pc.N, gl_CooperativeMatrixLayoutRowMajor);\n\
                     }}"
                );
            }
        }
        let _ = writeln!(out, "    }}");
        if req.needs_residual {
            let _ = writeln!(
                out,
                "    memoryBarrierBuffer();\n\
                 barrier();\n\
                 for (uint i = tid; i < kTileM * kTileN; i += {}u) {{\n\
                     uint r = wg_m + i / kTileN;\n\
                     uint c = wg_n + i % kTileN;\n\
                     if (r < pc.M && c < pc.N) {{\n\
                         uint out_idx = r * pc.N + c;\n\
                         out_c[out_idx] = out_c[out_idx] + residual[out_idx];\n\
                     }}\n\
                 }}",
                sched.block_threads
            );
        }
        let _ = writeln!(out, "}}");
        [grid_x, grid_y, 1]
    } else {
        let tm = sched.tile_m.clamp(8, 16);
        let tn = sched.tile_n.clamp(8, 16);
        let grid_x = (n as u32).div_ceil(tn);
        let grid_y = (m as u32).div_ceil(tm);
        emit_common_preamble(out, program, &[]);
        let _ = writeln!(
            out,
            "layout(std430, binding = 0) readonly buffer MatA {{ float a[]; }};\n\
             layout(std430, binding = 1) readonly buffer MatB {{ float b[]; }};\n\
             layout(std430, binding = 2) readonly buffer Residual {{ float residual[]; }};\n\
             layout(std430, binding = 3) buffer MatC {{ float out_c[]; }};\n\
             layout(push_constant) uniform Params {{ uint M; uint N; uint K; }} pc;\n\
             shared float a_smem[{tm} * 16];\n\
             shared float b_smem[{tn} * 16];\n"
        );
        emit_quant_helpers(out);
        let _ = writeln!(
            out,
            "void main() {{\n\
                 uint tid = gl_LocalInvocationID.x;\n\
                 uint lr = tid / {tn}u;\n\
                 uint lc = tid % {tn}u;\n\
                 uint r = gl_WorkGroupID.y * {tm}u + lr;\n\
                 uint c = gl_WorkGroupID.x * {tn}u + lc;\n\
                 float val = 0.0;\n\
                 for (uint k0 = 0u; k0 < pc.K; k0 += 16u) {{\n\
                     for (uint idx = tid; idx < {tm}u * 16u; idx += {}u) {{\n\
                         uint rr = idx / 16u;\n\
                         uint kk = idx & 15u;\n\
                         uint gr = gl_WorkGroupID.y * {tm}u + rr;\n\
                         a_smem[idx] = (gr < pc.M && k0 + kk < pc.K) ? a[gr * pc.K + k0 + kk] : 0.0;\n\
                     }}\n\
                     for (uint idx = tid; idx < {tn}u * 16u; idx += {}u) {{\n\
                         uint cc = idx / 16u;\n\
                         uint kk = idx & 15u;\n\
                         uint gc = gl_WorkGroupID.x * {tn}u + cc;\n\
                         b_smem[idx] = (gc < pc.N && k0 + kk < pc.K) ? b[gc * pc.K + k0 + kk] : 0.0;\n\
                     }}\n\
                     barrier();\n\
                     if (lr < {tm}u && lc < {tn}u) {{\n\
                         for (uint kk = 0u; kk < 16u; ++kk) {{\n\
                             val = fma(a_smem[lr * 16u + kk], b_smem[lc * 16u + kk], val);\n\
                         }}\n\
                     }}\n\
                     barrier();\n\
                 }}\n\
                 if (lr >= {tm}u || r >= pc.M || c >= pc.N) return;\n\
                 uint out_idx = r * pc.N + c;",
            sched.block_threads, sched.block_threads
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0",
            residual_expr: "residual[out_idx]",
            bias_expr: "0.0",
            scatter_weight: "1.0",
            out_buf: "out_c",
            out_scale_buf: "out_c",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(out_enc),
            indent: "    ",
        };
        out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(out, "}}");
        [grid_x, grid_y, 1]
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits vectorized multi-row fused gate+up GLSL compute shaders for all QuantEncodings."
)]
pub(super) fn emit_swiglu_fused(
    out: &mut String,
    hidden: usize,
    intermediate: usize,
    weight_enc: QuantEncoding,
    out_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let rps = sched.rows_per_warp.max(1);
    let sg_per_wg = (sched.block_threads / 32).max(1);
    let grid_x = (intermediate as u32).div_ceil(sg_per_wg * rps);

    emit_common_preamble(out, program, &[]);
    let _ = writeln!(
        out,
        "layout(std430, binding = 0) readonly buffer WGate {{ uvec4 w_gate[]; }};\n\
         layout(std430, binding = 1) readonly buffer GateScales {{ uint gate_scales[]; }};\n\
         layout(std430, binding = 2) readonly buffer GateOuter {{ float gate_outer[]; }};\n\
         layout(std430, binding = 3) readonly buffer WUp {{ uvec4 w_up[]; }};\n\
         layout(std430, binding = 4) readonly buffer UpScales {{ uint up_scales[]; }};\n\
         layout(std430, binding = 5) readonly buffer UpOuter {{ float up_outer[]; }};\n\
         layout(std430, binding = 6) readonly buffer InX {{ vec4 x_v4[]; }};\n\
         layout(std430, binding = 7) writeonly buffer OutY {{ float out_y[]; }};\n\
         layout(push_constant) uniform Params {{ uint intermediate; uint hidden; }} pc;\n"
    );
    emit_quant_helpers(out);

    let _ = writeln!(
        out,
        "void main() {{\n\
             const uint kDefaultHidden = {hidden}u;\n\
             const uint kDefaultInter = {intermediate}u;\n\
             const uint kRowsPerSg = {rps}u;\n\
             uint sg_global = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;\n\
             uint row0 = sg_global * kRowsPerSg;\n\
             if (row0 >= pc.intermediate) return;\n\
             uint lane = gl_SubgroupInvocationID;\n\
             uint sg_size = gl_WorkGroupSize.x / gl_NumSubgroups;\n\
             bool live[kRowsPerSg];\n\
             float acc_g[kRowsPerSg];\n\
             float acc_u[kRowsPerSg];\n\
             for (uint r = 0u; r < kRowsPerSg; ++r) {{\n\
                 live[r] = (row0 + r) < pc.intermediate;\n\
                 acc_g[r] = 0.0;\n\
                 acc_u[r] = 0.0;\n\
             }}"
    );

    match weight_enc {
        QuantEncoding::Nvfp4 => {
            let _ = writeln!(
                out,
                "    uint u4_per_row = pc.hidden >> 5u;\n\
                 uint sc_stride = pc.hidden >> 4u;\n\
                 for (uint v = lane; v < u4_per_row; v += sg_size) {{\n\
                     uint xb = v * 8u;\n\
                     vec4 x0 = x_v4[xb + 0u], x1 = x_v4[xb + 1u], x2 = x_v4[xb + 2u], x3 = x_v4[xb + 3u];\n\
                     vec4 x4 = x_v4[xb + 4u], x5 = x_v4[xb + 5u], x6 = x_v4[xb + 6u], x7 = x_v4[xb + 7u];\n\
                     for (uint r = 0u; r < kRowsPerSg; ++r) {{\n\
                         uint row = live[r] ? (row0 + r) : row0;\n\
                         uvec4 wg = w_gate[row * u4_per_row + v];\n\
                         uvec4 wu = w_up[row * u4_per_row + v];\n\
                         uint sb0 = row * sc_stride + v * 2u;\n\
                         uint sb1 = sb0 + 1u;\n\
                         float sg0 = e4m3_to_f32((gate_scales[sb0 >> 2u] >> ((sb0 & 3u) * 8u)) & 255u);\n\
                         float sg1 = e4m3_to_f32((gate_scales[sb1 >> 2u] >> ((sb1 & 3u) * 8u)) & 255u);\n\
                         float su0 = e4m3_to_f32((up_scales[sb0 >> 2u] >> ((sb0 & 3u) * 8u)) & 255u);\n\
                         float su1 = e4m3_to_f32((up_scales[sb1 >> 2u] >> ((sb1 & 3u) * 8u)) & 255u);\n\
                         float g0 = e2m1_u32_dot(wg.x, x0, x1) + e2m1_u32_dot(wg.y, x2, x3);\n\
                         float g1 = e2m1_u32_dot(wg.z, x4, x5) + e2m1_u32_dot(wg.w, x6, x7);\n\
                         float u0 = e2m1_u32_dot(wu.x, x0, x1) + e2m1_u32_dot(wu.y, x2, x3);\n\
                         float u1 = e2m1_u32_dot(wu.z, x4, x5) + e2m1_u32_dot(wu.w, x6, x7);\n\
                         acc_g[r] = fma(sg0, g0, fma(sg1, g1, acc_g[r]));\n\
                         acc_u[r] = fma(su0, u0, fma(su1, u1, acc_u[r]));\n\
                     }}\n\
                 }}"
            );
        }
        QuantEncoding::Int4G64 => {
            let _ = writeln!(
                out,
                "    uint u4_per_row = pc.hidden >> 5u;\n\
                 uint groups_per_row = pc.hidden >> 6u;\n\
                 for (uint v = lane; v < u4_per_row; v += sg_size) {{\n\
                     uint xb = v * 8u;\n\
                     vec4 x0 = x_v4[xb + 0u], x1 = x_v4[xb + 1u], x2 = x_v4[xb + 2u], x3 = x_v4[xb + 3u];\n\
                     vec4 x4 = x_v4[xb + 4u], x5 = x_v4[xb + 5u], x6 = x_v4[xb + 6u], x7 = x_v4[xb + 7u];\n\
                     vec4 xs = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));\n\
                     float xsum = (xs.x + xs.y) + (xs.z + xs.w);\n\
                     uint g = v >> 1u;\n\
                     for (uint r = 0u; r < kRowsPerSg; ++r) {{\n\
                         uint row = live[r] ? (row0 + r) : row0;\n\
                         uvec4 wg = w_gate[row * u4_per_row + v];\n\
                         uvec4 wu = w_up[row * u4_per_row + v];\n\
                         vec2 sbg = unpackHalf2x16(gate_scales[row * groups_per_row + g]);\n\
                         vec2 sbu = unpackHalf2x16(up_scales[row * groups_per_row + g]);\n\
                         float dg = (q4_u32_dot(wg.x, x0, x1) + q4_u32_dot(wg.y, x2, x3)) +\n\
                                    (q4_u32_dot(wg.z, x4, x5) + q4_u32_dot(wg.w, x6, x7));\n\
                         float du = (q4_u32_dot(wu.x, x0, x1) + q4_u32_dot(wu.y, x2, x3)) +\n\
                                    (q4_u32_dot(wu.z, x4, x5) + q4_u32_dot(wu.w, x6, x7));\n\
                         acc_g[r] = fma(dg, sbg.x, fma(xsum, sbg.y, acc_g[r]));\n\
                         acc_u[r] = fma(du, sbu.x, fma(xsum, sbu.y, acc_u[r]));\n\
                     }}\n\
                 }}"
            );
        }
        QuantEncoding::Int4G32 => {
            let _ = writeln!(
                out,
                "    uint u4_per_row = pc.hidden >> 5u;\n\
                 for (uint v = lane; v < u4_per_row; v += sg_size) {{\n\
                     uint xb = v * 8u;\n\
                     vec4 x0 = x_v4[xb + 0u], x1 = x_v4[xb + 1u], x2 = x_v4[xb + 2u], x3 = x_v4[xb + 3u];\n\
                     vec4 x4 = x_v4[xb + 4u], x5 = x_v4[xb + 5u], x6 = x_v4[xb + 6u], x7 = x_v4[xb + 7u];\n\
                     vec4 xs = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));\n\
                     float xsum = (xs.x + xs.y) + (xs.z + xs.w);\n\
                     for (uint r = 0u; r < kRowsPerSg; ++r) {{\n\
                         uint row = live[r] ? (row0 + r) : row0;\n\
                         uvec4 wg = w_gate[row * u4_per_row + v];\n\
                         uvec4 wu = w_up[row * u4_per_row + v];\n\
                         uint si = row * u4_per_row + v;\n\
                         vec2 sg2 = unpackHalf2x16(gate_scales[si >> 1u]);\n\
                         vec2 su2 = unpackHalf2x16(up_scales[si >> 1u]);\n\
                         float sg = ((si & 1u) == 0u) ? sg2.x : sg2.y;\n\
                         float su = ((si & 1u) == 0u) ? su2.x : su2.y;\n\
                         float dg = (q4_u32_dot(wg.x, x0, x1) + q4_u32_dot(wg.y, x2, x3)) +\n\
                                    (q4_u32_dot(wg.z, x4, x5) + q4_u32_dot(wg.w, x6, x7));\n\
                         float du = (q4_u32_dot(wu.x, x0, x1) + q4_u32_dot(wu.y, x2, x3)) +\n\
                                    (q4_u32_dot(wu.z, x4, x5) + q4_u32_dot(wu.w, x6, x7));\n\
                         acc_g[r] = fma(sg, fma(-8.0, xsum, dg), acc_g[r]);\n\
                         acc_u[r] = fma(su, fma(-8.0, xsum, du), acc_u[r]);\n\
                     }}\n\
                 }}"
            );
        }
        QuantEncoding::Mxfp8 | QuantEncoding::Fp8E4m3 | QuantEncoding::Int8 => {
            let dot_fn = if weight_enc == QuantEncoding::Int8 {
                "i8_u32_dot"
            } else {
                "fp8_u32_dot"
            };
            let sc_apply = if weight_enc == QuantEncoding::Mxfp8 {
                "uint sb = row * (pc.hidden >> 5u) + (v >> 1u);\n\
                 float sg = ue8m0_to_f32((gate_scales[sb >> 2u] >> ((sb & 3u) * 8u)) & 255u);\n\
                 float su = ue8m0_to_f32((up_scales[sb >> 2u] >> ((sb & 3u) * 8u)) & 255u);\n\
                 acc_g[r] = fma(sg, dg, acc_g[r]);\n\
                 acc_u[r] = fma(su, du, acc_u[r]);"
            } else {
                "acc_g[r] += dg;\n\
                 acc_u[r] += du;"
            };
            let _ = writeln!(
                out,
                "    uint u4_per_row = pc.hidden >> 4u;\n\
                 for (uint v = lane; v < u4_per_row; v += sg_size) {{\n\
                     uint xb = v * 4u;\n\
                     vec4 x0 = x_v4[xb + 0u], x1 = x_v4[xb + 1u], x2 = x_v4[xb + 2u], x3 = x_v4[xb + 3u];\n\
                     for (uint r = 0u; r < kRowsPerSg; ++r) {{\n\
                         uint row = live[r] ? (row0 + r) : row0;\n\
                         uvec4 wg = w_gate[row * u4_per_row + v];\n\
                         uvec4 wu = w_up[row * u4_per_row + v];\n\
                         float dg = ({dot_fn}(wg.x, x0) + {dot_fn}(wg.y, x1)) +\n\
                                    ({dot_fn}(wg.z, x2) + {dot_fn}(wg.w, x3));\n\
                         float du = ({dot_fn}(wu.x, x0) + {dot_fn}(wu.y, x1)) +\n\
                                    ({dot_fn}(wu.z, x2) + {dot_fn}(wu.w, x3));\n\
                         {sc_apply}\n\
                     }}\n\
                 }}"
            );
        }
        QuantEncoding::Bf16 | QuantEncoding::F16 => {
            let dec = if weight_enc == QuantEncoding::Bf16 {
                "decode_bf16x2"
            } else {
                "unpackHalf2x16"
            };
            let _ = writeln!(
                out,
                "    uint u4_per_row = pc.hidden >> 3u;\n\
                 for (uint v = lane; v < u4_per_row; v += sg_size) {{\n\
                     vec4 x0 = x_v4[v * 2u], x1 = x_v4[v * 2u + 1u];\n\
                     for (uint r = 0u; r < kRowsPerSg; ++r) {{\n\
                         uint row = live[r] ? (row0 + r) : row0;\n\
                         uvec4 wg = w_gate[row * u4_per_row + v];\n\
                         uvec4 wu = w_up[row * u4_per_row + v];\n\
                         acc_g[r] += dot(vec4({dec}(wg.x), {dec}(wg.y)), x0) + dot(vec4({dec}(wg.z), {dec}(wg.w)), x1);\n\
                         acc_u[r] += dot(vec4({dec}(wu.x), {dec}(wu.y)), x0) + dot(vec4({dec}(wu.z), {dec}(wu.w)), x1);\n\
                     }}\n\
                 }}"
            );
        }
        _ => {
            let _ = writeln!(
                out,
                "    uint u4_per_row = pc.hidden >> 2u;\n\
                 for (uint v = lane; v < u4_per_row; v += sg_size) {{\n\
                     vec4 x0 = x_v4[v];\n\
                     for (uint r = 0u; r < kRowsPerSg; ++r) {{\n\
                         uint row = live[r] ? (row0 + r) : row0;\n\
                         acc_g[r] += dot(uintBitsToFloat(w_gate[row * u4_per_row + v]), x0);\n\
                         acc_u[r] += dot(uintBitsToFloat(w_up[row * u4_per_row + v]), x0);\n\
                     }}\n\
                 }}"
            );
        }
    }

    let gate_outer_expr = if weight_enc.has_outer_scale() || req.needs_outer_scale {
        "gate_outer[row]"
    } else {
        "1.0"
    };
    let up_outer_expr = if weight_enc.has_outer_scale() || req.needs_outer_scale {
        "up_outer[row]"
    } else {
        "1.0"
    };
    let _ = writeln!(
        out,
        "    for (uint r = 0u; r < kRowsPerSg; ++r) {{\n\
             if (!live[r]) continue;\n\
             uint row = row0 + r;\n\
             float gate_val = subgroupAdd(acc_g[r]) * {gate_outer_expr};\n\
             float val = subgroupAdd(acc_u[r]);\n\
             float outer_scale = {up_outer_expr};\n\
             if (subgroupElect()) {{"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "gate_val",
        outer_scale: "outer_scale",
        residual_expr: "0.0",
        bias_expr: "0.0",
        scatter_weight: "1.0",
        out_buf: "out_y",
        out_scale_buf: "out_y",
        out_idx: "row",
        default_out_enc: req.quantize_out.unwrap_or(out_enc),
        indent: "            ",
    };
    out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "        }}\n    }}\n}}");
    [grid_x, 1, 1]
}

#[expect(
    clippy::too_many_lines,
    reason = "Direct Vulkan GLSL codegen for standard and shared-gate MoeCombine."
)]
pub(super) fn emit_moe_combine(
    out: &mut String,
    hidden: usize,
    top_k: usize,
    _weight_enc: QuantEncoding,
    shared_gate: bool,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let rps = sched.rows_per_warp.max(1);
    let sg_per_wg = (sched.block_threads / 32).max(1);
    let grid_x = (hidden as u32).div_ceil(sg_per_wg * rps);

    emit_common_preamble(out, program, &[]);
    if shared_gate {
        let _ = writeln!(
            out,
            "layout(std430, binding = 0) readonly buffer Mid {{ uint mid[]; }};\n\
             layout(std430, binding = 1) readonly buffer TopkIds {{ int topk_ids[]; }};\n\
             layout(std430, binding = 2) readonly buffer TopkWeights {{ float topk_weights[]; }};\n\
             layout(std430, binding = 3) readonly buffer DownW {{ uint down_w[]; }};\n\
             layout(std430, binding = 4) readonly buffer DownS {{ uint down_s[]; }};\n\
             layout(std430, binding = 5) readonly buffer DownS2 {{ float down_s2[]; }};\n\
             layout(std430, binding = 6) readonly buffer SharedOut {{ uint shared_out[]; }};\n\
             layout(std430, binding = 7) readonly buffer SharedGate {{ uint shared_gate[]; }};\n\
             layout(std430, binding = 8) writeonly buffer OutHidden {{ uint out_buf[]; }};\n\
             layout(push_constant) uniform Params {{ int top_k; int inter; int hidden; }} pc;\n"
        );
        emit_quant_helpers(out);
        let _ = writeln!(
            out,
            "void main() {{\n\
                 uint d = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;\n\
                 if (int(d) >= pc.hidden) return;\n\
                 uint lane = gl_SubgroupInvocationID;\n\
                 uint sg_size = gl_SubgroupSize;\n\
                 uint words_per_row = uint(pc.inter) >> 3u;\n\
                 uint groups = uint(pc.inter) >> 4u;\n\
                 float total = 0.0;\n\
                 for (int slot = 0; slot < pc.top_k; ++slot) {{\n\
                     uint e = uint(topk_ids[slot]);\n\
                     uint grow = e * uint(pc.hidden) + d;\n\
                     float acc = 0.0;\n\
                     for (uint wi = lane; wi < words_per_row; wi += sg_size) {{\n\
                         uint wd = down_w[grow * words_per_row + wi];\n\
                         uint g = (wi * 8u) >> 4u;\n\
                         uint sb = grow * groups + g;\n\
                         float sc = e4m3_to_f32((down_s[sb >> 2u] >> ((sb & 3u) * 8u)) & 255u);\n\
                         float ls = 0.0;\n\
                         for (uint ni = 0u; ni < 8u; ++ni) {{\n\
                             uint m_idx = uint(slot * pc.inter) + wi * 8u + ni;\n\
                             ls = fma(e2m1_decode((wd >> (ni * 4u)) & 15u), uintBitsToFloat(mid[m_idx]), ls);\n\
                         }}\n\
                         acc = fma(sc, ls, acc);\n\
                     }}\n\
                     total = fma(subgroupAdd(acc) * down_s2[e], topk_weights[slot], total);\n\
                 }}\n\
                 if (subgroupElect()) {{\n\
                     float sg_v = 1.0 / (1.0 + exp(-uintBitsToFloat(shared_gate[0])));\n\
                     out_buf[d] = floatBitsToUint(fma(sg_v, uintBitsToFloat(shared_out[d]), total));\n\
                 }}\n\
             }}"
        );
        return [grid_x, 1, 1];
    }
    // Note: OutHidden is read-modify-write (WeightedScatterAdd) -> NEVER `writeonly`!
    let _ = writeln!(
        out,
        "layout(std430, binding = 0) readonly buffer WDown {{ uint w_down[]; }};\n\
         layout(std430, binding = 1) readonly buffer WScales {{ uint w_scales[]; }};\n\
         layout(std430, binding = 2) readonly buffer WOuter {{ float w_outer[]; }};\n\
         layout(std430, binding = 3) readonly buffer ExpertIn {{ float expert_in[]; }};\n\
         layout(std430, binding = 4) readonly buffer ExpertIds {{ uint expert_ids[]; }};\n\
         layout(std430, binding = 5) readonly buffer ExpertWeights {{ float expert_weights[]; }};\n\
         layout(std430, binding = 6) buffer OutHidden {{ float out_hidden[]; }};\n\
         layout(push_constant) uniform Params {{ uint hidden; uint intermediate; }} pc;\n"
    );
    emit_quant_helpers(out);

    let _ = writeln!(
        out,
        "void main() {{\n\
             const uint kDefaultHidden = {hidden}u;\n\
             const uint kTopK = {top_k}u;\n\
             uint sg_global = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;\n\
             uint row0 = sg_global * {rps}u;\n\
             uint slot = gl_WorkGroupID.y;\n\
             uint expert_id = expert_ids[slot];\n\
             float expert_weight = expert_weights[slot];\n\
             uint lane = gl_SubgroupInvocationID;\n\
             uint sg_size = gl_WorkGroupSize.x / gl_NumSubgroups;\n\
             uint words_per_row = pc.intermediate >> 3u;\n\
             uint sc_stride = pc.intermediate >> 4u;\n\
             for (uint r = 0u; r < {rps}u; ++r) {{\n\
                 uint row = row0 + r;\n\
                 if (row >= pc.hidden) continue;\n\
                 uint grow = expert_id * pc.hidden + row;\n\
                 float acc = 0.0;\n\
                 for (uint wi = lane; wi < words_per_row; wi += sg_size) {{\n\
                     uint wd = w_down[grow * words_per_row + wi];\n\
                     uint col0 = wi * 8u;\n\
                     uint sb = grow * sc_stride + (col0 >> 4u);\n\
                     float sc = e4m3_to_f32((w_scales[sb >> 2u] >> ((sb & 3u) * 8u)) & 255u);\n\
                     float ls = 0.0;\n\
                     for (uint ni = 0u; ni < 8u; ++ni) {{\n\
                         ls = fma(e2m1_decode((wd >> (ni * 4u)) & 15u), expert_in[slot * pc.intermediate + col0 + ni], ls);\n\
                     }}\n\
                     acc = fma(sc, ls, acc);\n\
                 }}\n\
                 float val = subgroupAdd(acc);\n\
                 float outer_scale = w_outer[grow];\n\
                 if (subgroupElect()) {{"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "outer_scale",
        residual_expr: "0.0",
        bias_expr: "0.0",
        scatter_weight: "expert_weight",
        out_buf: "out_hidden",
        out_scale_buf: "out_hidden",
        out_idx: "row",
        default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
        indent: "            ",
    };
    out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "        }}\n    }}\n}}");
    [grid_x, top_k as u32, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "General transposed/accumulating Vulkan 1.3 GLSL tiled GEMM for training dX and dW."
)]
pub(super) fn emit_tiled_gemm_general(
    out: &mut String,
    m: usize,
    n: usize,
    _k: usize,
    trans_a: bool,
    trans_b: bool,
    accumulate: bool,
    program: &KernelProgram,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let tm = 16u32;
    let tn = 16u32;
    let tk = 16u32;
    let grid_x = (n as u32).div_ceil(tn).max(1);
    let grid_y = (m as u32).div_ceil(tm).max(1);
    let ta_lit = if trans_a { "true" } else { "false" };
    let tb_lit = if trans_b { "true" } else { "false" };
    let acc_lit = if accumulate { "true" } else { "false" };
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer AData {{ float a[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer BData {{ float b[]; }};\n\
         layout(std430, set = 0, binding = 2) buffer CData {{ float out_buf[]; }};\n\
         layout(push_constant) uniform Push {{\n\
             uint M;\n\
             uint N;\n\
             uint K;\n\
         }} pc;\n\
         shared float sa[16][17];\n\
         shared float sb[16][17];\n\
         void main() {{\n\
             const bool kTransA = {ta_lit};\n\
             const bool kTransB = {tb_lit};\n\
             const bool kAccum = {acc_lit};\n\
             uint tid = gl_LocalInvocationID.x;\n\
             uint wg = gl_WorkGroupSize.x;\n\
             uint m0 = gl_WorkGroupID.y * {tm}u;\n\
             uint n0 = gl_WorkGroupID.x * {tn}u;\n\
             for (uint idx = tid; idx < 256u; idx += wg) {{\n\
                 uint lr = idx / 16u;\n\
                 uint lc = idx % 16u;\n\
                 uint gm = m0 + lr;\n\
                 uint gn = n0 + lc;\n\
                 if (gm < pc.M && gn < pc.N && !kAccum) {{\n\
                     out_buf[gm * pc.N + gn] = 0.0;\n\
                 }}\n\
             }}\n\
             barrier();\n\
             for (uint k0 = 0u; k0 < pc.K; k0 += {tk}u) {{\n\
                 for (uint idx = tid; idx < 256u; idx += wg) {{\n\
                     uint lr = idx / 16u;\n\
                     uint lc = idx % 16u;\n\
                     uint gm = m0 + lr;\n\
                     uint gk_a = k0 + lc;\n\
                     float av = 0.0;\n\
                     if (gm < pc.M && gk_a < pc.K) {{\n\
                         av = kTransA ? a[gk_a * pc.M + gm] : a[gm * pc.K + gk_a];\n\
                     }}\n\
                     sa[lr][lc] = av;\n\
                     uint gn = n0 + lc;\n\
                     uint gk_b = k0 + lr;\n\
                     float bv = 0.0;\n\
                     if (gn < pc.N && gk_b < pc.K) {{\n\
                         bv = kTransB ? b[gn * pc.K + gk_b] : b[gk_b * pc.N + gn];\n\
                     }}\n\
                     sb[lc][lr] = bv;\n\
                 }}\n\
                 barrier();\n\
                 for (uint idx = tid; idx < 256u; idx += wg) {{\n\
                     uint lr = idx / 16u;\n\
                     uint lc = idx % 16u;\n\
                     uint gm = m0 + lr;\n\
                     uint gn = n0 + lc;\n\
                     if (gm < pc.M && gn < pc.N) {{\n\
                         float acc = 0.0;\n\
                         for (uint kk = 0u; kk < {tk}u; ++kk) acc += sa[lr][kk] * sb[lc][kk];\n\
                         out_buf[gm * pc.N + gn] += acc;\n\
                     }}\n\
                 }}\n\
                 barrier();\n\
             }}\n\
         }}"
    );
    [grid_x, grid_y, 1]
}
