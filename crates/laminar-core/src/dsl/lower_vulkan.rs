//! Vulkan GLSL 4.60 compute shader lowerer.
//!
//! Emits valid GLSL 4.60 shaders using `GL_KHR_shader_subgroup_arithmetic` and
//! `GL_KHR_cooperative_matrix` (Intel Arc/Battlemage XMX, AMD RDNA3/4 WMMA, NVIDIA),
//! strictly avoiding `writeonly` qualifiers on read-modify-write buffers and lowering
//! composable epilogues inline.

use std::fmt::Write as _;

use crate::dsl::{
    EmittedKernelSource,
    epilogue::{EpilogueContext, EpilogueRequirements, emit_vulkan_epilogue},
    ext::{CustomKernelOp, InlineTarget},
    schedule::{MmaInst, TargetArch},
    spec::{ArgRole, KernelBody, KernelProgram, QuantEncoding},
};

/// Lowers `program` into a Vulkan GLSL 4.60 compute shader.
#[expect(
    clippy::too_many_lines,
    reason = "Dispatches all 7 KernelBody variants into GLSL codegen."
)]
pub fn emit_vulkan(program: &KernelProgram) -> anyhow::Result<EmittedKernelSource> {
    let sched = &program.schedule;
    let req = EpilogueRequirements::analyze(&program.epilogue);
    let smem_bytes = sched.estimate_smem_bytes(&program.body);
    let entry_symbol = "main".to_owned();

    let mut src = String::with_capacity(6144);
    let launch_grid = match &program.body {
        KernelBody::QuantGemv {
            m,
            k,
            weight_enc,
            out_enc,
            grouped_experts,
            ..
        } => emit_quant_gemv(
            &mut src,
            *m,
            *k,
            *weight_enc,
            *out_enc,
            *grouped_experts,
            program,
            req,
        ),
        KernelBody::TiledGemm {
            m,
            n,
            k,
            weight_enc,
            out_enc,
            ..
        } => emit_tiled_gemm(&mut src, *m, *n, *k, *weight_enc, *out_enc, program, req),
        KernelBody::RmsNorm {
            hidden,
            eps,
            one_plus_weight,
            residual_add,
        } => emit_rms_norm(
            &mut src,
            *hidden,
            *eps,
            *one_plus_weight,
            *residual_add,
            program,
            req,
        ),
        KernelBody::SwiGluFused {
            hidden,
            intermediate,
            weight_enc,
            out_enc,
            ..
        } => emit_swiglu_fused(
            &mut src,
            *hidden,
            *intermediate,
            *weight_enc,
            *out_enc,
            program,
            req,
        ),
        KernelBody::MoeCombine {
            hidden,
            top_k,
            weight_enc,
        } => emit_moe_combine(&mut src, *hidden, *top_k, *weight_enc, program, req),
        KernelBody::AttentionDecode {
            head_dim,
            num_q_heads,
            num_kv_heads,
            kv_enc,
            split_kv,
            sliding_window,
            sink_tokens,
            logit_softcap,
            gqa_group_shared,
            output_gate,
            paged_block_size,
        } => emit_attention_decode(
            &mut src,
            *head_dim,
            *num_q_heads,
            *num_kv_heads,
            *kv_enc,
            *split_kv,
            *sliding_window,
            *sink_tokens,
            *logit_softcap,
            *gqa_group_shared,
            *output_gate,
            *paged_block_size,
            program,
            req,
        ),
        KernelBody::AttentionSplitReduce {
            head_dim,
            num_q_heads,
            split_kv,
            out_enc,
        } => emit_attention_split_reduce(
            &mut src,
            *head_dim,
            *num_q_heads,
            *split_kv,
            *out_enc,
            program,
            req,
        ),
        KernelBody::AttentionPrefill {
            head_dim,
            num_q_heads,
            num_kv_heads,
            sliding_window,
            logit_softcap,
            causal,
        } => emit_attention_prefill(
            &mut src,
            *head_dim,
            *num_q_heads,
            *num_kv_heads,
            *sliding_window,
            *logit_softcap,
            *causal,
            program,
            req,
        ),
        KernelBody::MlaDecode {
            kv_lora_rank,
            qk_rope_head_dim,
            v_head_dim,
            num_q_heads,
            kv_enc,
            split_kv,
        } => emit_mla_decode(
            &mut src,
            *kv_lora_rank,
            *qk_rope_head_dim,
            *v_head_dim,
            *num_q_heads,
            *kv_enc,
            *split_kv,
            program,
            req,
        ),
        KernelBody::RecurrentGdnStep {
            head_dim,
            num_heads,
            num_k_heads,
            l2_norm_qk,
            gated_rmsnorm,
            ..
        } => emit_recurrent_gdn(
            &mut src,
            *head_dim,
            *num_heads,
            *num_k_heads,
            *l2_norm_qk,
            *gated_rmsnorm,
            program,
            req,
        ),
        KernelBody::CausalConv1dStep {
            channels,
            kernel_size,
            silu,
            act_enc,
        } => emit_causal_conv1d(
            &mut src,
            *channels,
            *kernel_size,
            *silu,
            *act_enc,
            program,
            req,
        ),
        KernelBody::RecurrentSsmStep {
            num_heads,
            head_dim,
            d_state,
            ..
        } => emit_recurrent_ssm(&mut src, *num_heads, *head_dim, *d_state, program, req),
        KernelBody::RopeQkNormKvWrite {
            head_dim,
            num_q_heads,
            num_kv_heads,
            rot_dim,
            rope_theta,
            one_plus_weight,
            qk_norm,
            kv_enc,
        } => emit_rope_qknorm_kv_write(
            &mut src,
            *head_dim,
            *num_q_heads,
            *num_kv_heads,
            *rot_dim,
            *rope_theta,
            *one_plus_weight,
            *qk_norm,
            *kv_enc,
            program,
            req,
        ),
        KernelBody::Custom(custom) => emit_custom_vulkan(&mut src, custom, program, req)?,
    };

    Ok(EmittedKernelSource {
        program_name: program.name.clone(),
        arch: TargetArch::VulkanCoopMat,
        file_ext: TargetArch::VulkanCoopMat.file_ext().to_owned(),
        entry_symbol,
        source: src,
        compile_flags: vec![
            "--target-env=vulkan1.3".to_owned(),
            "-S".to_owned(),
            "comp".to_owned(),
        ],
        launch_grid,
        launch_block: [sched.block_threads, 1, 1],
        dynamic_smem_bytes: smem_bytes,
        pdl_safe: true,
    })
}

fn emit_common_preamble(out: &mut String, program: &KernelProgram, extra_exts: &[&str]) {
    let _ = writeln!(out, "#version 460");
    let _ = writeln!(out, "#extension GL_KHR_shader_subgroup_basic : require");
    let _ = writeln!(
        out,
        "#extension GL_KHR_shader_subgroup_arithmetic : require"
    );
    for ext in extra_exts {
        let _ = writeln!(out, "#extension {ext} : require");
    }
    let _ = writeln!(
        out,
        "// Auto-generated by Siphon Tile-Schedule Kernel DSL (Vulkan GLSL 4.60)\n\
         // Program: {} ({})\n\
         // Description: {}\n\
         \n\
         layout(local_size_x = {}, local_size_y = 1, local_size_z = 1) in;\n",
        program.name,
        program.body.kind_name(),
        program.description,
        program.schedule.block_threads
    );
}

fn emit_quant_helpers(out: &mut String) {
    let _ = writeln!(
        out,
        "const float kE2m1Lut[16] = float[16](\n\
             0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,\n\
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0\n\
         );\n\
         \n\
         float e2m1_decode(uint nibble) {{\n\
             return kE2m1Lut[nibble & 15u];\n\
         }}\n\
         \n\
         float e4m3_to_f32(uint bits) {{\n\
             uint sign = (bits & 0x80u) << 24u;\n\
             uint em = bits & 0x7fu;\n\
             float norm = uintBitsToFloat(sign | ((em + 960u) << 20u));\n\
             float sub = uintBitsToFloat(sign | floatBitsToUint(float(em) * 0.001953125));\n\
             return (em == 127u) ? 0.0 : ((em < 8u) ? sub : norm);\n\
         }}\n\
         \n\
         vec4 decode_e4m3x4(uint w) {{\n\
             return vec4(\n\
                 e4m3_to_f32(w & 255u),\n\
                 e4m3_to_f32((w >> 8u) & 255u),\n\
                 e4m3_to_f32((w >> 16u) & 255u),\n\
                 e4m3_to_f32(w >> 24u)\n\
             );\n\
         }}\n\
         \n\
         float ue8m0_to_f32(uint bits) {{\n\
             return uintBitsToFloat(bits == 0u ? 0x00400000u : (bits << 23u));\n\
         }}\n\
         \n\
         uint amax_to_ue8m0(float amax) {{\n\
             float scaled = max(amax / 448.0, 1.17549435e-38);\n\
             uint bits = floatBitsToUint(scaled);\n\
             uint exp_u = (bits >> 23u) & 255u;\n\
             if ((bits & 0x7fffffu) != 0u && exp_u < 254u) {{\n\
                 exp_u += 1u;\n\
             }}\n\
             return exp_u;\n\
         }}\n\
         \n\
         uint f32_to_fp8_e4m3_bits(float v) {{\n\
             uint sign = (v < 0.0) ? 0x80u : 0u;\n\
             float a = clamp(abs(v), 0.0, 448.0);\n\
             if (a < 0.015625) {{\n\
                 int sm = int(roundEven(a * 512.0));\n\
                 if (sm <= 0) return sign;\n\
                 if (sm >= 8) return sign | (1u << 3u);\n\
                 return sign | uint(sm);\n\
             }}\n\
             int e;\n\
             float m = frexp(a, e);\n\
             int exp_biased = e + 6;\n\
             int mant = int(roundEven((m * 2.0 - 1.0) * 8.0));\n\
             if (mant >= 8) {{ mant = 0; exp_biased += 1; }}\n\
             if (exp_biased >= 15) {{ exp_biased = 15; if (mant > 6) mant = 6; }}\n\
             return sign | (uint(exp_biased) << 3u) | uint(mant);\n\
         }}\n\
         \n\
         uint f32_to_e2m1_nibble(float v) {{\n\
             uint sign = (v < 0.0) ? 8u : 0u;\n\
             float a = min(abs(v), 6.0);\n\
             uint code = (a < 0.25) ? 0u : (a < 0.75) ? 1u : (a < 1.25) ? 2u :\n\
                         (a < 1.75) ? 3u : (a < 2.50) ? 4u : (a < 3.50) ? 5u :\n\
                         (a < 5.00) ? 6u : 7u;\n\
             return sign | code;\n\
         }}\n\
         \n\
         float sigmoid_f32(float x) {{ return 1.0 / (1.0 + exp(-x)); }}\n\
         float silu_f32(float x) {{ return x * sigmoid_f32(x); }}\n\
         float softplus_f32(float x) {{ return (x > 20.0) ? x : log(1.0 + exp(x)); }}\n"
    );
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::QuantGemv fields directly for GLSL codegen."
)]
fn emit_quant_gemv(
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
            | QuantEncoding::Mxfp8
            | QuantEncoding::Nvfp4
            | QuantEncoding::Int4G32
            | QuantEncoding::Int4G64
            | QuantEncoding::U32
            | QuantEncoding::U64
    ) {
        "uint"
    } else {
        "float"
    };

    let _ = writeln!(
        out,
        "layout(std430, binding = 0) readonly buffer Weight {{ uint w_packed[]; }};\n\
         layout(std430, binding = 1) readonly buffer WeightScales {{ uint w_scales[]; }};\n\
         layout(std430, binding = 2) readonly buffer WeightOuter {{ float w_outer[]; }};\n\
         layout(std430, binding = 3) readonly buffer InX {{ float x[]; }};\n\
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
             uint sg_global = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;\n\
             uint row0 = sg_global * {rps}u;\n\
             uint lane = gl_SubgroupInvocationID;\n\
             uint sg_size = gl_SubgroupSize;\n\
             for (uint r = 0u; r < {rps}u; ++r) {{\n\
                 uint row = row0 + r;\n\
                 if (row >= pc.M) continue;\n\
                 float acc = 0.0;"
    );

    match weight_enc {
        QuantEncoding::Nvfp4 => {
            let _ = writeln!(
                out,
                "        uint words_per_row = pc.K >> 3u;\n\
                 uint w_base = row * words_per_row;\n\
                 uint sc_stride = pc.K >> 4u;\n\
                 for (uint wi = lane; wi < words_per_row; wi += sg_size) {{\n\
                     uint wd = w_packed[w_base + wi];\n\
                     uint col0 = wi * 8u;\n\
                     uint g = col0 >> 4u;\n\
                     uint sb = (row * sc_stride + g);\n\
                     uint sc_byte = (w_scales[sb >> 2u] >> ((sb & 3u) * 8u)) & 255u;\n\
                     float sc = e4m3_to_f32(sc_byte);\n\
                     float local_s = 0.0;\n\
                     for (uint ni = 0u; ni < 8u; ++ni) {{\n\
                         local_s = fma(e2m1_decode((wd >> (ni * 4u)) & 15u), x[col0 + ni], local_s);\n\
                     }}\n\
                     acc = fma(sc, local_s, acc);\n\
                 }}"
            );
        }
        QuantEncoding::Int4G32 => {
            let _ = writeln!(
                out,
                "        uint words_per_row = pc.K >> 3u;\n\
                 uint w_base = row * words_per_row;\n\
                 for (uint wi = lane; wi < words_per_row; wi += sg_size) {{\n\
                     uint wd = w_packed[w_base + wi];\n\
                     uint col0 = wi * 8u;\n\
                     float local_s = 0.0;\n\
                     for (uint ni = 0u; ni < 8u; ++ni) {{\n\
                         float q = float(int((wd >> (ni * 4u)) & 15u) - 8);\n\
                         local_s = fma(q, x[col0 + ni], local_s);\n\
                     }}\n\
                     acc += local_s;\n\
                 }}"
            );
        }
        _ => {
            let _ = writeln!(
                out,
                "        uint w_base = row * pc.K;\n\
                 for (uint c = lane; c < pc.K; c += sg_size) {{\n\
                     acc = fma(uintBitsToFloat(w_packed[w_base + c]), x[c], acc);\n\
                 }}"
            );
        }
    }

    let _ = writeln!(
        out,
        "        float val = subgroupAdd(acc);\n\
         float outer_scale = w_outer[row];\n\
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
    reason = "Passes unpacked KernelBody::TiledGemm fields directly for GLSL coopmat codegen."
)]
fn emit_tiled_gemm(
    out: &mut String,
    m: usize,
    n: usize,
    k: usize,
    weight_enc: QuantEncoding,
    out_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let tm = sched.tile_m.clamp(8, 16);
    let tn = sched.tile_n.clamp(8, 16);
    let tk = sched.tile_k.clamp(8, 16);
    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);
    let use_coopmat = sched.mma == MmaInst::VulkanCoopMat16x16;
    let use_bf16 = weight_enc == QuantEncoding::Bf16;

    if use_coopmat {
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
             void main() {{\n\
                 const uint kDefaultM = {m}u;\n\
                 const uint kDefaultN = {n}u;\n\
                 const uint kDefaultK = {k}u;\n\
                 uint tile_m = gl_WorkGroupID.y * {tm}u;\n\
                 uint tile_n = gl_WorkGroupID.x * {tn}u;\n\
                 if (tile_m >= pc.M || tile_n >= pc.N) return;\n\
                 coopmat<float, gl_ScopeSubgroup, {tm}, {tn}, gl_MatrixUseAccumulator> acc =\n\
                     coopmat<float, gl_ScopeSubgroup, {tm}, {tn}, gl_MatrixUseAccumulator>(0.0);\n\
                 for (uint kk = 0u; kk < pc.K; kk += {tk}u) {{\n\
                     coopmat<{elem_ty}, gl_ScopeSubgroup, {tm}, {tk}, gl_MatrixUseA> matA;\n\
                     coopmat<{elem_ty}, gl_ScopeSubgroup, {tk}, {tn}, gl_MatrixUseB> matB;\n\
                     coopMatLoad(matA, a, tile_m * pc.K + kk, pc.K, gl_CooperativeMatrixLayoutRowMajor);\n\
                     coopMatLoad(matB, b, kk * pc.N + tile_n, pc.N, gl_CooperativeMatrixLayoutRowMajor);\n\
                     acc = coopMatMulAdd(matA, matB, acc);\n\
                 }}\n\
                 coopMatStore(acc, out_c, tile_m * pc.N + tile_n, pc.N, gl_CooperativeMatrixLayoutRowMajor);"
        );
        if req.needs_residual {
            let _ = writeln!(
                out,
                "    memoryBarrierBuffer();\n\
                 barrier();\n\
                 uint tid = gl_LocalInvocationID.x;\n\
                 for (uint i = tid; i < {tm}u * {tn}u; i += {}u) {{\n\
                     uint r = tile_m + i / {tn}u;\n\
                     uint c = tile_n + i % {tn}u;\n\
                     if (r < pc.M && c < pc.N) {{\n\
                         uint out_idx = r * pc.N + c;\n\
                         out_c[out_idx] = out_c[out_idx] + residual[out_idx];\n\
                     }}\n\
                 }}",
                sched.block_threads
            );
        }
        let _ = writeln!(out, "}}");
    } else {
        emit_common_preamble(out, program, &[]);
        let _ = writeln!(
            out,
            "layout(std430, binding = 0) readonly buffer MatA {{ float a[]; }};\n\
             layout(std430, binding = 1) readonly buffer MatB {{ float b[]; }};\n\
             layout(std430, binding = 2) readonly buffer Residual {{ float residual[]; }};\n\
             layout(std430, binding = 3) buffer MatC {{ float out_c[]; }};\n\
             layout(push_constant) uniform Params {{ uint M; uint N; uint K; }} pc;\n"
        );
        emit_quant_helpers(out);
        let _ = writeln!(
            out,
            "void main() {{\n\
                 uint r = gl_WorkGroupID.y * {tm}u + gl_LocalInvocationID.x / {tn}u;\n\
                 uint c = gl_WorkGroupID.x * {tn}u + gl_LocalInvocationID.x % {tn}u;\n\
                 if (r >= pc.M || c >= pc.N) return;\n\
                 float val = 0.0;\n\
                 for (uint kk = 0u; kk < pc.K; ++kk) {{\n\
                     val = fma(a[r * pc.K + kk], b[c * pc.K + kk], val);\n\
                 }}\n\
                 uint out_idx = r * pc.N + c;"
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
    }

    [grid_x, grid_y, 1]
}

fn emit_rms_norm(
    out: &mut String,
    hidden: usize,
    eps: f32,
    one_plus_weight: bool,
    residual_add: bool,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let effective_out = req.quantize_out.unwrap_or(QuantEncoding::F32);
    let out_ty = if matches!(effective_out, QuantEncoding::Mxfp8 | QuantEncoding::Fp8E4m3) {
        "uint"
    } else {
        "float"
    };
    let x_qual = if residual_add {
        "buffer"
    } else {
        "readonly buffer"
    };
    let weight_expr = if one_plus_weight {
        "1.0 + weight[c]"
    } else {
        "weight[c]"
    };

    let _ = writeln!(
        out,
        "layout(std430, binding = 0) {x_qual} InX {{ float x[]; }};\n\
         layout(std430, binding = 1) readonly buffer Weight {{ float weight[]; }};\n\
         layout(std430, binding = 2) readonly buffer Residual {{ float residual[]; }};\n\
         layout(std430, binding = 3) writeonly buffer OutY {{ {out_ty} out_y[]; }};\n\
         layout(std430, binding = 4) writeonly buffer OutScales {{ uint out_scales[]; }};\n\
         layout(push_constant) uniform Params {{ uint rows; uint hidden; }} pc;\n\
         shared float sg_sums[32];\n"
    );
    emit_quant_helpers(out);

    let _ = writeln!(
        out,
        "void main() {{\n\
             const uint kDefaultHidden = {hidden}u;\n\
             const float kEps = {eps:.8e};\n\
             uint row = gl_WorkGroupID.x;\n\
             if (row >= pc.rows) return;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             uint base = row * pc.hidden;\n\
             float sum_sq = 0.0;\n\
             for (uint c = tid; c < pc.hidden; c += {}u) {{\n\
                 float xv = x[base + c];",
        program.schedule.block_threads
    );
    if residual_add {
        let _ = writeln!(
            out,
            "        xv += residual[base + c];\n\
             x[base + c] = xv;"
        );
    }
    let _ = writeln!(
        out,
        "        sum_sq = fma(xv, xv, sum_sq);\n\
         }}\n\
         float ss = subgroupAdd(sum_sq);\n\
         if (subgroupElect()) sg_sums[gl_SubgroupID] = ss;\n\
         barrier();\n\
         float total_sq = (gl_SubgroupInvocationID < gl_NumSubgroups) ? sg_sums[gl_SubgroupInvocationID] : 0.0;\n\
         total_sq = subgroupAdd(total_sq);\n\
         float inv_rms = inversesqrt(total_sq / float(pc.hidden) + kEps);\n\
         for (uint c = tid; c < pc.hidden; c += {}u) {{\n\
             uint out_idx = base + c;\n\
             float val = x[out_idx] * inv_rms * ({weight_expr});",
        program.schedule.block_threads
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0",
        residual_expr: "0.0",
        bias_expr: "0.0",
        scatter_weight: "1.0",
        out_buf: "out_y",
        out_scale_buf: "out_scales",
        out_idx: "out_idx",
        default_out_enc: effective_out,
        indent: "        ",
    };
    out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [1, 1, 1]
}

fn emit_swiglu_fused(
    out: &mut String,
    hidden: usize,
    intermediate: usize,
    _weight_enc: QuantEncoding,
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
        "layout(std430, binding = 0) readonly buffer WGate {{ uint w_gate[]; }};\n\
         layout(std430, binding = 1) readonly buffer GateScales {{ uint gate_scales[]; }};\n\
         layout(std430, binding = 2) readonly buffer GateOuter {{ float gate_outer[]; }};\n\
         layout(std430, binding = 3) readonly buffer WUp {{ uint w_up[]; }};\n\
         layout(std430, binding = 4) readonly buffer UpScales {{ uint up_scales[]; }};\n\
         layout(std430, binding = 5) readonly buffer UpOuter {{ float up_outer[]; }};\n\
         layout(std430, binding = 6) readonly buffer InX {{ float x[]; }};\n\
         layout(std430, binding = 7) writeonly buffer OutY {{ float out_y[]; }};\n\
         layout(push_constant) uniform Params {{ uint intermediate; uint hidden; }} pc;\n"
    );
    emit_quant_helpers(out);

    let _ = writeln!(
        out,
        "void main() {{\n\
             const uint kDefaultHidden = {hidden}u;\n\
             const uint kDefaultInter = {intermediate}u;\n\
             uint sg_global = gl_WorkGroupID.x * gl_NumSubgroups + gl_SubgroupID;\n\
             uint row0 = sg_global * {rps}u;\n\
             uint lane = gl_SubgroupInvocationID;\n\
             uint sg_size = gl_SubgroupSize;\n\
             uint words_per_row = pc.hidden >> 3u;\n\
             uint sc_stride = pc.hidden >> 4u;\n\
             for (uint r = 0u; r < {rps}u; ++r) {{\n\
                 uint row = row0 + r;\n\
                 if (row >= pc.intermediate) continue;\n\
                 float acc_g = 0.0;\n\
                 float acc_u = 0.0;\n\
                 for (uint wi = lane; wi < words_per_row; wi += sg_size) {{\n\
                     uint wg = w_gate[row * words_per_row + wi];\n\
                     uint wu = w_up[row * words_per_row + wi];\n\
                     uint col0 = wi * 8u;\n\
                     uint sb = row * sc_stride + (col0 >> 4u);\n\
                     float sg_v = e4m3_to_f32((gate_scales[sb >> 2u] >> ((sb & 3u) * 8u)) & 255u);\n\
                     float su_v = e4m3_to_f32((up_scales[sb >> 2u] >> ((sb & 3u) * 8u)) & 255u);\n\
                     float gg = 0.0;\n\
                     float uu = 0.0;\n\
                     for (uint ni = 0u; ni < 8u; ++ni) {{\n\
                         float xv = x[col0 + ni];\n\
                         gg = fma(e2m1_decode((wg >> (ni * 4u)) & 15u), xv, gg);\n\
                         uu = fma(e2m1_decode((wu >> (ni * 4u)) & 15u), xv, uu);\n\
                     }}\n\
                     acc_g = fma(sg_v, gg, acc_g);\n\
                     acc_u = fma(su_v, uu, acc_u);\n\
                 }}\n\
                 float gate_val = subgroupAdd(acc_g) * gate_outer[row];\n\
                 float val = subgroupAdd(acc_u);\n\
                 float outer_scale = up_outer[row];\n\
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

fn emit_moe_combine(
    out: &mut String,
    hidden: usize,
    top_k: usize,
    _weight_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let rps = sched.rows_per_warp.max(1);
    let sg_per_wg = (sched.block_threads / 32).max(1);
    let grid_x = (hidden as u32).div_ceil(sg_per_wg * rps);

    emit_common_preamble(out, program, &[]);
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
             uint sg_size = gl_SubgroupSize;\n\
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

fn glsl_out_elem(enc: QuantEncoding) -> &'static str {
    if matches!(
        enc,
        QuantEncoding::Fp8E4m3
            | QuantEncoding::Mxfp8
            | QuantEncoding::Nvfp4
            | QuantEncoding::Int4G32
            | QuantEncoding::Int4G64
            | QuantEncoding::U32
            | QuantEncoding::U64
    ) {
        "uint"
    } else {
        "float"
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::AttentionDecode fields directly for GLSL codegen."
)]
fn emit_attention_decode(
    out: &mut String,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    kv_enc: QuantEncoding,
    split_kv: usize,
    sliding_window: Option<usize>,
    sink_tokens: usize,
    logit_softcap: Option<f32>,
    gqa_group_shared: bool,
    output_gate: bool,
    paged_block_size: Option<usize>,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let is_fp8 = matches!(kv_enc, QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8);
    let kv_ty = if is_fp8 { "uint" } else { "float" };
    let threads = program.schedule.block_threads;
    let threads_usize = threads as usize;
    let max_warps = (threads_usize / 32).max(1);
    let gqa_ratio = (num_q_heads / num_kv_heads.max(1)).max(1);
    let elems_per_lane = head_dim / 32;
    let vec4_per_lane = elems_per_lane / 4;
    let fast_vec = head_dim.is_multiple_of(128)
        && matches!(elems_per_lane, 4 | 8 | 16)
        && threads_usize >= 32
        && threads_usize.is_multiple_of(32)
        && (!gqa_group_shared || gqa_ratio * elems_per_lane <= 64);

    let _ = writeln!(
        out,
        "layout(std430, binding = 0) readonly buffer InQ {{ float q[]; }};\n\
         layout(std430, binding = 1) readonly buffer KCache {{ {kv_ty} k_cache[]; }};\n\
         layout(std430, binding = 2) readonly buffer VCache {{ {kv_ty} v_cache[]; }};\n\
         layout(std430, binding = 3) readonly buffer KvScales {{ float kv_scales[]; }};\n\
         layout(std430, binding = 4) writeonly buffer OutPartial {{ float out_partial[]; }};\n\
         layout(std430, binding = 5) writeonly buffer LsePartial {{ float lse_partial[]; }};"
    );
    let mut next_binding = 6usize;
    if output_gate {
        let _ = writeln!(
            out,
            "layout(std430, binding = {next_binding}) readonly buffer InGate {{ float gate_in[]; }};"
        );
        next_binding += 1;
    }
    if paged_block_size.is_some() {
        let _ = writeln!(
            out,
            "layout(std430, binding = {next_binding}) readonly buffer BlockTable {{ int block_table[]; }};"
        );
    }
    let _ = writeln!(
        out,
        "layout(push_constant) uniform Params {{ uint seq_len; float inv_sqrt_d; }} pc;"
    );
    if fast_vec {
        let o_smem_len = max_warps * head_dim;
        if gqa_group_shared {
            let q_smem_len = gqa_ratio * head_dim;
            let _ = writeln!(out, "shared float q_smem[{q_smem_len}];");
        }
        let _ = writeln!(
            out,
            "shared float o_smem[{o_smem_len}];\n\
             shared float m_smem[{max_warps}];\n\
             shared float l_smem[{max_warps}];\n"
        );
    } else if gqa_group_shared {
        let q_smem_len = gqa_ratio * head_dim;
        let _ = writeln!(
            out,
            "shared float q_smem[{q_smem_len}];\n\
             shared float o_smem[{q_smem_len}];\n\
             shared float k_smem[{head_dim}];\n\
             shared float v_smem[{head_dim}];\n\
             shared float m_smem[{gqa_ratio}];\n\
             shared float l_smem[{gqa_ratio}];\n"
        );
    } else {
        let _ = writeln!(
            out,
            "shared float q_smem[{head_dim}];\n\
             shared float o_smem[{head_dim}];\n"
        );
    }
    emit_quant_helpers(out);

    let k_read = if is_fp8 {
        "e4m3_to_f32((k_cache[(kv_base + d) >> 2u] >> (((kv_base + d) & 3u) * 8u)) & 255u)"
    } else {
        "k_cache[kv_base + d]"
    };
    let v_read = if is_fp8 {
        "e4m3_to_f32((v_cache[(kv_base + d) >> 2u] >> (((kv_base + d) & 3u) * 8u)) & 255u)"
    } else {
        "v_cache[kv_base + d]"
    };

    let _ = writeln!(
        out,
        "void main() {{\n\
             const uint kHeadDim = {head_dim}u;\n\
             const uint kNumQHeads = {num_q_heads}u;\n\
             const uint kNumKvHeads = {num_kv_heads}u;\n\
             const uint kGqaRatio = {gqa_ratio}u;\n\
             const uint kSplitKv = {split_kv}u;\n\
             uint num_splits = (gl_NumWorkGroups.z > 0u) ? gl_NumWorkGroups.z : kSplitKv;\n\
             uint split_id = gl_WorkGroupID.z;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             uint lane = gl_SubgroupInvocationID;\n\
             uint sg_size = gl_SubgroupSize;\n\
             uint sg_id = gl_SubgroupID;\n\
             uint num_sg = gl_NumSubgroups;"
    );

    if let Some(win) = sliding_window {
        let _ = writeln!(
            out,
            "    uint win_start = (pc.seq_len > {win}u) ? (pc.seq_len - {win}u) : 0u;\n\
             uint sinks = ({sink_tokens}u < win_start) ? {sink_tokens}u : win_start;\n\
             uint active_len = sinks + (pc.seq_len - win_start);\n\
             uint i_begin = (active_len * split_id) / num_splits;\n\
             uint i_end = (active_len * (split_id + 1u)) / num_splits;"
        );
    } else {
        let _ = writeln!(
            out,
            "    uint active_len = pc.seq_len;\n\
             uint i_begin = (active_len * split_id) / num_splits;\n\
             uint i_end = (active_len * (split_id + 1u)) / num_splits;"
        );
    }

    let logical_t_expr = if sliding_window.is_some() {
        "((i < sinks) ? i : (win_start + (i - sinks)))"
    } else {
        "i"
    };
    let phys_t_stmt = if let Some(bs) = paged_block_size {
        format!(
            "uint logical_t = {logical_t_expr};\n\
             uint phys_t = uint(block_table[logical_t / {bs}u]) * {bs}u + (logical_t % {bs}u);"
        )
    } else {
        format!("uint phys_t = {logical_t_expr};")
    };
    let softcap_stmt = if let Some(cap) = logit_softcap {
        format!("qk = {cap:?} * tanh(qk / {cap:?});")
    } else {
        String::new()
    };

    if fast_vec && gqa_group_shared {
        let kv_load_k = if is_fp8 {
            let mut s = String::new();
            let _ = writeln!(
                s,
                "uint k_word_base = (kv_base >> 2u) + lane * {vec4_per_lane}u;"
            );
            for v in 0..vec4_per_lane {
                let _ = writeln!(
                    s,
                    "vec4 kv_v{v} = (lane < 32u) ? decode_e4m3x4(k_cache[k_word_base + {v}u]) : vec4(0.0);"
                );
            }
            s
        } else {
            let mut s = String::new();
            let _ = writeln!(s, "uint k_elem_base = kv_base + lane * {elems_per_lane}u;");
            for v in 0..vec4_per_lane {
                let o = v * 4;
                let _ = writeln!(
                    s,
                    "vec4 kv_v{v} = (lane < 32u) ? vec4(k_cache[k_elem_base + {o}u], k_cache[k_elem_base + {}u], k_cache[k_elem_base + {}u], k_cache[k_elem_base + {}u]) : vec4(0.0);",
                    o + 1,
                    o + 2,
                    o + 3
                );
            }
            s
        };
        let kv_load_v = if is_fp8 {
            let mut s = String::new();
            let _ = writeln!(
                s,
                "uint v_word_base = (kv_base >> 2u) + lane * {vec4_per_lane}u;"
            );
            for v in 0..vec4_per_lane {
                let _ = writeln!(
                    s,
                    "kv_v{v} = (lane < 32u) ? decode_e4m3x4(v_cache[v_word_base + {v}u]) : vec4(0.0);"
                );
            }
            s
        } else {
            let mut s = String::new();
            let _ = writeln!(s, "uint v_elem_base = kv_base + lane * {elems_per_lane}u;");
            for v in 0..vec4_per_lane {
                let o = v * 4;
                let _ = writeln!(
                    s,
                    "kv_v{v} = (lane < 32u) ? vec4(v_cache[v_elem_base + {o}u], v_cache[v_elem_base + {}u], v_cache[v_elem_base + {}u], v_cache[v_elem_base + {}u]) : vec4(0.0);",
                    o + 1,
                    o + 2,
                    o + 3
                );
            }
            s
        };
        let mut dot_terms = String::new();
        for v in 0..vec4_per_lane {
            let o = v * 4;
            let _ = writeln!(
                dot_terms,
                "if (lane < 32u) {{ uint qb = g * kHeadDim + lane * {elems_per_lane}u + {o}u; qk += dot(vec4(q_smem[qb], q_smem[qb + 1u], q_smem[qb + 2u], q_smem[qb + 3u]), kv_v{v}); }}"
            );
        }
        let mut acc_updates = String::new();
        for v in 0..vec4_per_lane {
            let _ = writeln!(
                acc_updates,
                "o_acc[g * {vec4_per_lane}u + {v}u] = fma(vec4(pv_sc), kv_v{v}, o_acc[g * {vec4_per_lane}u + {v}u] * alpha);"
            );
        }
        let mut store_smem = String::new();
        for v in 0..vec4_per_lane {
            let o = v * 4;
            let _ = writeln!(
                store_smem,
                "if (lane < 32u) {{ vec4 _ov = o_acc[g * {vec4_per_lane}u + {v}u]; uint ob = sg_id * kHeadDim + lane * {elems_per_lane}u + {o}u; o_smem[ob] = _ov.x; o_smem[ob + 1u] = _ov.y; o_smem[ob + 2u] = _ov.z; o_smem[ob + 3u] = _ov.w; }}"
            );
        }
        let o_acc_len = gqa_ratio * vec4_per_lane;

        let _ = writeln!(
            out,
            "    uint kv_head = gl_WorkGroupID.x;\n\
             if (kv_head >= kNumKvHeads) return;\n\
             uint q_head_base = kv_head * kGqaRatio;\n\
             for (uint idx = tid; idx < kGqaRatio * kHeadDim; idx += {threads}u) {{\n\
                 uint g = idx / kHeadDim;\n\
                 uint d = idx - g * kHeadDim;\n\
                 q_smem[idx] = q[(q_head_base + g) * kHeadDim + d];\n\
             }}\n\
             barrier();\n\
             vec4 o_acc[{o_acc_len}];\n\
             float m_w[kGqaRatio];\n\
             float l_w[kGqaRatio];\n\
             for (uint idx = 0u; idx < {o_acc_len}u; ++idx) o_acc[idx] = vec4(0.0);\n\
             for (uint g = 0u; g < kGqaRatio; ++g) {{ m_w[g] = -1.0e30; l_w[g] = 0.0; }}\n\
             for (uint i = i_begin + sg_id; i < i_end; i += num_sg) {{\n\
                 {phys_t_stmt}\n\
                 uint kv_slot = phys_t * kNumKvHeads + kv_head;\n\
                 uint kv_base = kv_slot * kHeadDim;\n\
                 float k_sc = kv_scales[kv_slot];\n\
                 float qk_scale = k_sc * pc.inv_sqrt_d;\n\
                 {kv_load_k}\n\
                 float qk_arr[kGqaRatio];\n\
                 for (uint g = 0u; g < kGqaRatio; ++g) {{\n\
                     float qk = 0.0;\n\
                     {dot_terms}\n\
                     qk = subgroupAdd(qk) * qk_scale;\n\
                     {softcap_stmt}\n\
                     qk_arr[g] = qk;\n\
                 }}\n\
                 {kv_load_v}\n\
                 for (uint g = 0u; g < kGqaRatio; ++g) {{\n\
                     float qk = qk_arr[g];\n\
                     float m_old = m_w[g];\n\
                     float m_new = max(m_old, qk);\n\
                     float alpha = exp(m_old - m_new);\n\
                     float pv = exp(qk - m_new);\n\
                     m_w[g] = m_new;\n\
                     l_w[g] = l_w[g] * alpha + pv;\n\
                     float pv_sc = pv * k_sc;\n\
                     {acc_updates}\n\
                 }}\n\
             }}\n\
             for (uint g = 0u; g < kGqaRatio; ++g) {{\n\
                 if (lane == 0u && sg_id < {max_warps}u) {{\n\
                     m_smem[sg_id] = m_w[g];\n\
                     l_smem[sg_id] = l_w[g];\n\
                 }}\n\
                 if (sg_id < {max_warps}u) {{\n\
                     {store_smem}\n\
                 }}\n\
                 barrier();\n\
                 uint eff_sg = min(num_sg, {max_warps}u);\n\
                 float m_global = -1.0e30;\n\
                 for (uint w = 0u; w < eff_sg; ++w) {{\n\
                     if (l_smem[w] > 0.0) m_global = max(m_global, m_smem[w]);\n\
                 }}\n\
                 float l_global = 0.0;\n\
                 float sc_w[{max_warps}];\n\
                 for (uint w = 0u; w < eff_sg; ++w) {{\n\
                     sc_w[w] = (l_smem[w] > 0.0) ? exp(m_smem[w] - m_global) : 0.0;\n\
                     l_global += l_smem[w] * sc_w[w];\n\
                 }}\n\
                 float inv_l = (l_global > 0.0) ? (1.0 / l_global) : 0.0;\n\
                 uint q_head = q_head_base + g;\n\
                 for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                     float acc = 0.0;\n\
                     for (uint w = 0u; w < eff_sg; ++w) {{\n\
                         acc = fma(o_smem[w * kHeadDim + d], sc_w[w], acc);\n\
                     }}\n\
                     float val = acc * inv_l;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= sigmoid_f32(gate_in[q_head * kHeadDim + d]);"
            );
        }
        let _ = writeln!(
            out,
            "        uint out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0",
            residual_expr: "0.0",
            bias_expr: "0.0",
            scatter_weight: "1.0",
            out_buf: "out_partial",
            out_scale_buf: "out_partial",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0u) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_global + log(max(l_global, 1.0e-30));\n\
             }}\n\
             barrier();\n\
             }}\n\
             }}"
        );
        [num_kv_heads as u32, 1, split_kv as u32]
    } else if fast_vec {
        let mut q_load = String::new();
        for v in 0..vec4_per_lane {
            let o = v * 4;
            let _ = writeln!(
                q_load,
                "vec4 q_v{v} = (lane < 32u) ? vec4(q[q_base + {o}u], q[q_base + {}u], q[q_base + {}u], q[q_base + {}u]) : vec4(0.0);",
                o + 1,
                o + 2,
                o + 3
            );
        }
        let kv_load_k = if is_fp8 {
            let mut s = String::new();
            let _ = writeln!(
                s,
                "uint k_word_base = (kv_base >> 2u) + lane * {vec4_per_lane}u;"
            );
            for v in 0..vec4_per_lane {
                let _ = writeln!(
                    s,
                    "vec4 kv_v{v} = (lane < 32u) ? decode_e4m3x4(k_cache[k_word_base + {v}u]) : vec4(0.0);"
                );
            }
            s
        } else {
            let mut s = String::new();
            let _ = writeln!(s, "uint k_elem_base = kv_base + lane * {elems_per_lane}u;");
            for v in 0..vec4_per_lane {
                let o = v * 4;
                let _ = writeln!(
                    s,
                    "vec4 kv_v{v} = (lane < 32u) ? vec4(k_cache[k_elem_base + {o}u], k_cache[k_elem_base + {}u], k_cache[k_elem_base + {}u], k_cache[k_elem_base + {}u]) : vec4(0.0);",
                    o + 1,
                    o + 2,
                    o + 3
                );
            }
            s
        };
        let kv_load_v = if is_fp8 {
            let mut s = String::new();
            let _ = writeln!(
                s,
                "uint v_word_base = (kv_base >> 2u) + lane * {vec4_per_lane}u;"
            );
            for v in 0..vec4_per_lane {
                let _ = writeln!(
                    s,
                    "kv_v{v} = (lane < 32u) ? decode_e4m3x4(v_cache[v_word_base + {v}u]) : vec4(0.0);"
                );
            }
            s
        } else {
            let mut s = String::new();
            let _ = writeln!(s, "uint v_elem_base = kv_base + lane * {elems_per_lane}u;");
            for v in 0..vec4_per_lane {
                let o = v * 4;
                let _ = writeln!(
                    s,
                    "kv_v{v} = (lane < 32u) ? vec4(v_cache[v_elem_base + {o}u], v_cache[v_elem_base + {}u], v_cache[v_elem_base + {}u], v_cache[v_elem_base + {}u]) : vec4(0.0);",
                    o + 1,
                    o + 2,
                    o + 3
                );
            }
            s
        };
        let mut dot_terms = String::new();
        for v in 0..vec4_per_lane {
            let _ = writeln!(dot_terms, "qk += dot(q_v{v}, kv_v{v});");
        }
        let mut o_decls = String::new();
        let mut o_updates = String::new();
        let mut o_stores = String::new();
        for v in 0..vec4_per_lane {
            let o = v * 4;
            let _ = writeln!(o_decls, "vec4 o_v{v} = vec4(0.0);");
            let _ = writeln!(
                o_updates,
                "o_v{v} = fma(vec4(pv_sc), kv_v{v}, o_v{v} * alpha);"
            );
            let _ = writeln!(
                o_stores,
                "if (lane < 32u) {{ uint ob = sg_id * kHeadDim + lane * {elems_per_lane}u + {o}u; o_smem[ob] = o_v{v}.x; o_smem[ob + 1u] = o_v{v}.y; o_smem[ob + 2u] = o_v{v}.z; o_smem[ob + 3u] = o_v{v}.w; }}"
            );
        }

        let _ = writeln!(
            out,
            "    uint q_head = gl_WorkGroupID.x;\n\
             if (q_head >= kNumQHeads) return;\n\
             uint kv_head = q_head / kGqaRatio;\n\
             uint q_base = q_head * kHeadDim + lane * {elems_per_lane}u;\n\
             {q_load}\n\
             {o_decls}\n\
             float m_w = -1.0e30;\n\
             float l_w = 0.0;\n\
             for (uint i = i_begin + sg_id; i < i_end; i += num_sg) {{\n\
                 {phys_t_stmt}\n\
                 uint kv_slot = phys_t * kNumKvHeads + kv_head;\n\
                 uint kv_base = kv_slot * kHeadDim;\n\
                 float k_sc = kv_scales[kv_slot];\n\
                 {kv_load_k}\n\
                 float qk = 0.0;\n\
                 {dot_terms}\n\
                 qk = subgroupAdd(qk) * (k_sc * pc.inv_sqrt_d);\n\
                 {softcap_stmt}\n\
                 float m_new = max(m_w, qk);\n\
                 float alpha = exp(m_w - m_new);\n\
                 float pv = exp(qk - m_new);\n\
                 m_w = m_new;\n\
                 l_w = l_w * alpha + pv;\n\
                 {kv_load_v}\n\
                 float pv_sc = pv * k_sc;\n\
                 {o_updates}\n\
             }}\n\
             if (lane == 0u && sg_id < {max_warps}u) {{\n\
                 m_smem[sg_id] = m_w;\n\
                 l_smem[sg_id] = l_w;\n\
             }}\n\
             if (sg_id < {max_warps}u) {{\n\
                 {o_stores}\n\
             }}\n\
             barrier();\n\
             uint eff_sg = min(num_sg, {max_warps}u);\n\
             float m_global = -1.0e30;\n\
             for (uint w = 0u; w < eff_sg; ++w) {{\n\
                 if (l_smem[w] > 0.0) m_global = max(m_global, m_smem[w]);\n\
             }}\n\
             float l_global = 0.0;\n\
             float sc_w[{max_warps}];\n\
             for (uint w = 0u; w < eff_sg; ++w) {{\n\
                 sc_w[w] = (l_smem[w] > 0.0) ? exp(m_smem[w] - m_global) : 0.0;\n\
                 l_global += l_smem[w] * sc_w[w];\n\
             }}\n\
             float inv_l = (l_global > 0.0) ? (1.0 / l_global) : 0.0;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 float acc = 0.0;\n\
                 for (uint w = 0u; w < eff_sg; ++w) {{\n\
                     acc = fma(o_smem[w * kHeadDim + d], sc_w[w], acc);\n\
                 }}\n\
                 float val = acc * inv_l;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= sigmoid_f32(gate_in[q_head * kHeadDim + d]);"
            );
        }
        let _ = writeln!(
            out,
            "        uint out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0",
            residual_expr: "0.0",
            bias_expr: "0.0",
            scatter_weight: "1.0",
            out_buf: "out_partial",
            out_scale_buf: "out_partial",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0u) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_global + log(max(l_global, 1.0e-30));\n\
             }}\n\
             }}"
        );
        [num_q_heads as u32, 1, split_kv as u32]
    } else if gqa_group_shared {
        let _ = writeln!(
            out,
            "    uint kv_head = gl_WorkGroupID.x;\n\
             if (kv_head >= kNumKvHeads) return;\n\
             uint q_head_base = kv_head * kGqaRatio;\n\
             for (uint idx = tid; idx < kGqaRatio * kHeadDim; idx += {threads}u) {{\n\
                 uint g = idx / kHeadDim;\n\
                 uint d = idx - g * kHeadDim;\n\
                 q_smem[idx] = q[(q_head_base + g) * kHeadDim + d];\n\
                 o_smem[idx] = 0.0;\n\
             }}\n\
             if (tid < kGqaRatio) {{\n\
                 m_smem[tid] = -1.0e30;\n\
                 l_smem[tid] = 0.0;\n\
             }}\n\
             barrier();\n\
             for (uint i = i_begin; i < i_end; ++i) {{\n\
                 {phys_t_stmt}\n\
                 uint kv_base = (phys_t * kNumKvHeads + kv_head) * kHeadDim;\n\
                 float k_sc = kv_scales[phys_t * kNumKvHeads + kv_head];\n\
                 for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                     k_smem[d] = ({k_read}) * k_sc;\n\
                     v_smem[d] = ({v_read}) * k_sc;\n\
                 }}\n\
                 barrier();\n\
                 for (uint g = sg_id; g < kGqaRatio; g += num_sg) {{\n\
                     float qk = 0.0;\n\
                     for (uint d = lane; d < kHeadDim; d += sg_size) {{\n\
                         qk = fma(q_smem[g * kHeadDim + d], k_smem[d], qk);\n\
                     }}\n\
                     qk = subgroupAdd(qk) * pc.inv_sqrt_d;\n\
                     {softcap_stmt}\n\
                     float m_old = m_smem[g];\n\
                     float l_old = l_smem[g];\n\
                     float m_new = max(m_old, qk);\n\
                     float alpha = exp(m_old - m_new);\n\
                     float pv = exp(qk - m_new);\n\
                     for (uint d = lane; d < kHeadDim; d += sg_size) {{\n\
                         o_smem[g * kHeadDim + d] = fma(pv, v_smem[d], o_smem[g * kHeadDim + d] * alpha);\n\
                     }}\n\
                     if (lane == 0u) {{\n\
                         m_smem[g] = m_new;\n\
                         l_smem[g] = l_old * alpha + pv;\n\
                     }}\n\
                 }}\n\
                 barrier();\n\
             }}\n\
             for (uint idx = tid; idx < kGqaRatio * kHeadDim; idx += {threads}u) {{\n\
                 uint g = idx / kHeadDim;\n\
                 uint d = idx - g * kHeadDim;\n\
                 uint q_head = q_head_base + g;\n\
                 float l_g = l_smem[g];\n\
                 float val = (l_g > 0.0) ? (o_smem[idx] / l_g) : 0.0;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= sigmoid_f32(gate_in[q_head * kHeadDim + d]);"
            );
        }
        let _ = writeln!(
            out,
            "        uint out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0",
            residual_expr: "0.0",
            bias_expr: "0.0",
            scatter_weight: "1.0",
            out_buf: "out_partial",
            out_scale_buf: "out_partial",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid < kGqaRatio) {{\n\
                 uint q_head = q_head_base + tid;\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_smem[tid] + log(max(l_smem[tid], 1.0e-30));\n\
             }}\n\
             }}"
        );
        [num_kv_heads as u32, 1, split_kv as u32]
    } else {
        let _ = writeln!(
            out,
            "    uint q_head = gl_WorkGroupID.x;\n\
             if (q_head >= kNumQHeads) return;\n\
             uint kv_head = q_head / kGqaRatio;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 q_smem[d] = q[q_head * kHeadDim + d];\n\
                 o_smem[d] = 0.0;\n\
             }}\n\
             barrier();\n\
             float m_i = -1.0e30;\n\
             float l_i = 0.0;\n\
             for (uint i = i_begin; i < i_end; ++i) {{\n\
                 {phys_t_stmt}\n\
                 uint kv_base = (phys_t * kNumKvHeads + kv_head) * kHeadDim;\n\
                 float k_sc = kv_scales[phys_t * kNumKvHeads + kv_head];\n\
                 float qk = 0.0;\n\
                 for (uint d = lane; d < kHeadDim; d += sg_size) {{\n\
                     qk = fma(q_smem[d], ({k_read}) * k_sc, qk);\n\
                 }}\n\
                 qk = subgroupAdd(qk) * pc.inv_sqrt_d;\n\
                 {softcap_stmt}\n\
                 float m_new = max(m_i, qk);\n\
                 float alpha = exp(m_i - m_new);\n\
                 float pv = exp(qk - m_new);\n\
                 l_i = l_i * alpha + pv;\n\
                 for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                     o_smem[d] = fma(pv, ({v_read}) * k_sc, o_smem[d] * alpha);\n\
                 }}\n\
                 m_i = m_new;\n\
             }}\n\
             barrier();\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 uint out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;\n\
                 float val = (l_i > 0.0) ? (o_smem[d] / l_i) : 0.0;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= sigmoid_f32(gate_in[q_head * kHeadDim + d]);"
            );
        }
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0",
            residual_expr: "0.0",
            bias_expr: "0.0",
            scatter_weight: "1.0",
            out_buf: "out_partial",
            out_scale_buf: "out_partial",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0u) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_i + log(max(l_i, 1.0e-30));\n\
             }}\n\
             }}"
        );
        [num_q_heads as u32, 1, split_kv as u32]
    }
}

fn emit_attention_split_reduce(
    out: &mut String,
    head_dim: usize,
    num_q_heads: usize,
    split_kv: usize,
    out_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let effective_out = req.quantize_out.unwrap_or(out_enc);
    let out_elem = glsl_out_elem(effective_out);
    let threads = program.schedule.block_threads;
    let _ = writeln!(
        out,
        "layout(std430, binding = 0) readonly buffer OutPartial {{ float out_partial[]; }};\n\
         layout(std430, binding = 1) readonly buffer LsePartial {{ float lse_partial[]; }};\n\
         layout(std430, binding = 2) writeonly buffer OutY {{ {out_elem} out_y[]; }};\n\
         layout(push_constant) uniform Params {{ uint num_splits; }} pc;\n\
         shared float w_smem[64];\n\
         shared float s_inv_sum;\n\
         shared float s_m_max;\n"
    );
    emit_quant_helpers(out);
    let _ = writeln!(
        out,
        "void main() {{\n\
             const uint kHeadDim = {head_dim}u;\n\
             const uint kNumQHeads = {num_q_heads}u;\n\
             const uint kMaxSplits = {split_kv}u;\n\
             uint q_head = gl_WorkGroupID.x;\n\
             if (q_head >= kNumQHeads) return;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             uint splits = (pc.num_splits > 0u) ? pc.num_splits : kMaxSplits;\n\
             if (tid == 0u) {{\n\
                 float m_max = -1.0e30;\n\
                 for (uint s = 0u; s < splits; ++s) {{\n\
                     m_max = max(m_max, lse_partial[s * kNumQHeads + q_head]);\n\
                 }}\n\
                 float sum_exp = 0.0;\n\
                 for (uint s = 0u; s < splits; ++s) {{\n\
                     float w = exp(lse_partial[s * kNumQHeads + q_head] - m_max);\n\
                     if (s < 64u) w_smem[s] = w;\n\
                     sum_exp += w;\n\
                 }}\n\
                 float inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;\n\
                 if (splits <= 64u) {{\n\
                     for (uint s = 0u; s < splits; ++s) w_smem[s] *= inv_sum;\n\
                 }}\n\
                 s_inv_sum = inv_sum;\n\
                 s_m_max = m_max;\n\
             }}\n\
             barrier();\n\
             float inv_sum = s_inv_sum;\n\
             float m_max = s_m_max;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 float val = 0.0;\n\
                 if (splits <= 64u) {{\n\
                     for (uint s = 0u; s < splits; ++s) {{\n\
                         val = fma(w_smem[s], out_partial[(s * kNumQHeads + q_head) * kHeadDim + d], val);\n\
                     }}\n\
                 }} else {{\n\
                     for (uint s = 0u; s < splits; ++s) {{\n\
                         float w = exp(lse_partial[s * kNumQHeads + q_head] - m_max) * inv_sum;\n\
                         val = fma(w, out_partial[(s * kNumQHeads + q_head) * kHeadDim + d], val);\n\
                     }}\n\
                 }}\n\
                 uint out_idx = q_head * kHeadDim + d;"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0",
        residual_expr: "0.0",
        bias_expr: "0.0",
        scatter_weight: "1.0",
        out_buf: "out_y",
        out_scale_buf: "out_y",
        out_idx: "out_idx",
        default_out_enc: effective_out,
        indent: "        ",
    };
    out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [num_q_heads as u32, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::AttentionPrefill fields directly for GLSL codegen."
)]
fn emit_attention_prefill(
    out: &mut String,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
    causal: bool,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let threads = program.schedule.block_threads;
    let gqa_ratio = (num_q_heads / num_kv_heads.max(1)).max(1);
    let _ = writeln!(
        out,
        "layout(std430, binding = 0) readonly buffer InQ {{ float q[]; }};\n\
         layout(std430, binding = 1) readonly buffer InK {{ float k[]; }};\n\
         layout(std430, binding = 2) readonly buffer InV {{ float v[]; }};\n\
         layout(std430, binding = 3) writeonly buffer OutY {{ float out_y[]; }};\n\
         layout(push_constant) uniform Params {{ uint seq_q; uint seq_kv; uint q_offset; float inv_sqrt_d; }} pc;\n\
         shared float q_smem[{head_dim}];\n\
         shared float o_smem[{head_dim}];\n"
    );
    emit_quant_helpers(out);

    let kv_max_expr = if causal {
        "min(pc.seq_kv, pc.q_offset + q_pos + 1u)"
    } else {
        "pc.seq_kv"
    };
    let kv_min_expr = if let Some(win) = sliding_window {
        format!("((kv_max > {win}u) ? (kv_max - {win}u) : 0u)")
    } else {
        "0u".to_owned()
    };
    let softcap_stmt = if let Some(cap) = logit_softcap {
        format!("qk = {cap:?} * tanh(qk / {cap:?});")
    } else {
        String::new()
    };
    let _ = writeln!(
        out,
        "void main() {{\n\
             const uint kHeadDim = {head_dim}u;\n\
             const uint kNumQHeads = {num_q_heads}u;\n\
             const uint kNumKvHeads = {num_kv_heads}u;\n\
             const uint kGqaRatio = {gqa_ratio}u;\n\
             uint q_head = gl_WorkGroupID.x;\n\
             uint q_pos = gl_WorkGroupID.y;\n\
             if (q_head >= kNumQHeads || q_pos >= pc.seq_q) return;\n\
             uint kv_head = q_head / kGqaRatio;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             uint lane = gl_SubgroupInvocationID;\n\
             uint sg_size = gl_SubgroupSize;\n\
             uint q_base = (q_pos * kNumQHeads + q_head) * kHeadDim;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 q_smem[d] = q[q_base + d];\n\
                 o_smem[d] = 0.0;\n\
             }}\n\
             barrier();\n\
             uint kv_max = {kv_max_expr};\n\
             uint kv_min = {kv_min_expr};\n\
             float m_i = -1.0e30;\n\
             float l_i = 0.0;\n\
             for (uint kv_pos = kv_min; kv_pos < kv_max; ++kv_pos) {{\n\
                 uint kv_base = (kv_pos * kNumKvHeads + kv_head) * kHeadDim;\n\
                 float qk = 0.0;\n\
                 for (uint d = lane; d < kHeadDim; d += sg_size) {{\n\
                     qk = fma(q_smem[d], k[kv_base + d], qk);\n\
                 }}\n\
                 qk = subgroupAdd(qk) * pc.inv_sqrt_d;\n\
                 {softcap_stmt}\n\
                 float m_new = max(m_i, qk);\n\
                 float alpha = exp(m_i - m_new);\n\
                 float pv = exp(qk - m_new);\n\
                 l_i = l_i * alpha + pv;\n\
                 for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                     o_smem[d] = fma(pv, v[kv_base + d], o_smem[d] * alpha);\n\
                 }}\n\
                 m_i = m_new;\n\
             }}\n\
             barrier();\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 uint out_idx = q_base + d;\n\
                 float val = (l_i > 0.0) ? (o_smem[d] / l_i) : 0.0;"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0",
        residual_expr: "0.0",
        bias_expr: "0.0",
        scatter_weight: "1.0",
        out_buf: "out_y",
        out_scale_buf: "out_y",
        out_idx: "out_idx",
        default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
        indent: "        ",
    };
    out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [num_q_heads as u32, program.schedule.tile_m, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::MlaDecode fields directly for GLSL codegen."
)]
fn emit_mla_decode(
    out: &mut String,
    kv_lora_rank: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    num_q_heads: usize,
    kv_enc: QuantEncoding,
    split_kv: usize,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let is_fp8 = matches!(kv_enc, QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8);
    let kv_ty = if is_fp8 { "uint" } else { "float" };
    let threads = program.schedule.block_threads;
    let threads_usize = threads as usize;
    let num_warps = (threads_usize / 32).max(1);
    let elems_r = kv_lora_rank / 32;
    let elems_pe = qk_rope_head_dim / 32;
    let fast_shape = kv_lora_rank.is_multiple_of(128)
        && qk_rope_head_dim.is_multiple_of(32)
        && matches!(elems_r, 4 | 8 | 16)
        && matches!(elems_pe, 2 | 4)
        && threads_usize >= 128
        && threads_usize.is_multiple_of(32);
    let q_group = if fast_shape {
        [8usize, 4, 2]
            .into_iter()
            .find(|&g| num_q_heads.is_multiple_of(g) && (g == num_warps || g == 2 * num_warps))
            .unwrap_or(1)
    } else {
        1
    };
    let use_fast_grouped = fast_shape && q_group > 1;
    let tile_t = if is_fp8 { 8usize } else { 2usize };

    let _ = writeln!(
        out,
        "layout(std430, binding = 0) readonly buffer InQNope {{ float q_nope[]; }};\n\
         layout(std430, binding = 1) readonly buffer InQPe {{ float q_pe[]; }};\n\
         layout(std430, binding = 2) readonly buffer LatentCKv {{ {kv_ty} c_kv[]; }};\n\
         layout(std430, binding = 3) readonly buffer KeyPe {{ {kv_ty} k_pe[]; }};\n\
         layout(std430, binding = 4) readonly buffer KvScales {{ float kv_scales[]; }};\n\
         layout(std430, binding = 5) writeonly buffer OutPartial {{ float out_partial[]; }};\n\
         layout(std430, binding = 6) writeonly buffer LsePartial {{ float lse_partial[]; }};\n\
         layout(push_constant) uniform Params {{ uint seq_len; float inv_sqrt_d; }} pc;"
    );

    if use_fast_grouped {
        if is_fp8 {
            let c_words = tile_t * (kv_lora_rank / 4);
            let pe_words = tile_t * (qk_rope_head_dim / 4);
            let _ = writeln!(
                out,
                "shared uint c_smem[{c_words}];\n\
                 shared uint pe_smem[{pe_words}];\n\
                 shared float sc_smem[{tile_t}];\n"
            );
        } else {
            let c_floats = tile_t * kv_lora_rank;
            let pe_floats = tile_t * qk_rope_head_dim;
            let _ = writeln!(
                out,
                "shared float c_smem[{c_floats}];\n\
                 shared float pe_smem[{pe_floats}];\n\
                 shared float sc_smem[{tile_t}];\n"
            );
        }
    } else {
        let _ = writeln!(
            out,
            "shared float q_nope_smem[{kv_lora_rank}];\n\
             shared float q_pe_smem[{qk_rope_head_dim}];\n\
             shared float o_smem[{kv_lora_rank}];\n"
        );
    }
    emit_quant_helpers(out);

    let c_read = if is_fp8 {
        "e4m3_to_f32((c_kv[(c_base + r) >> 2u] >> (((c_base + r) & 3u) * 8u)) & 255u)"
    } else {
        "c_kv[c_base + r]"
    };
    let pe_read = if is_fp8 {
        "e4m3_to_f32((k_pe[(pe_base + d) >> 2u] >> (((pe_base + d) & 3u) * 8u)) & 255u)"
    } else {
        "k_pe[pe_base + d]"
    };

    if use_fast_grouped {
        let q_per_warp = q_group / num_warps;
        let vec4_r = elems_r / 4;
        let c_stride_smem = if is_fp8 {
            kv_lora_rank / 4
        } else {
            kv_lora_rank
        };
        let pe_stride_smem = if is_fp8 {
            qk_rope_head_dim / 4
        } else {
            qk_rope_head_dim
        };
        let mut q_latent_load = String::new();
        for v in 0..vec4_r {
            let o = v * 4;
            let _ = writeln!(
                q_latent_load,
                "q_nope_v[h * {vec4_r}u + {v}u] = (lane < 32u) ? vec4(q_nope[qn_b + {o}u], q_nope[qn_b + {}u], q_nope[qn_b + {}u], q_nope[qn_b + {}u]) : vec4(0.0);",
                o + 1,
                o + 2,
                o + 3
            );
        }
        let q_pos_load = if elems_pe == 2 {
            "q_pe_v[h] = (lane < 32u) ? vec4(q_pe[qp_b], q_pe[qp_b + 1u], 0.0, 0.0) : vec4(0.0);"
                .to_owned()
        } else {
            "q_pe_v[h] = (lane < 32u) ? vec4(q_pe[qp_b], q_pe[qp_b + 1u], q_pe[qp_b + 2u], q_pe[qp_b + 3u]) : vec4(0.0);"
                .to_owned()
        };
        let c_store = if is_fp8 {
            let mut s = String::new();
            let _ = writeln!(s, "uint cw_g = t * {c_stride_smem}u + lane * {vec4_r}u;");
            let _ = writeln!(s, "uint cw_s = k * {c_stride_smem}u + lane * {vec4_r}u;");
            for v in 0..vec4_r {
                let _ = writeln!(
                    s,
                    "if (lane < 32u) c_smem[cw_s + {v}u] = c_kv[cw_g + {v}u];"
                );
            }
            s
        } else {
            let mut s = String::new();
            let _ = writeln!(s, "uint cf_g = t * {c_stride_smem}u + lane * {elems_r}u;");
            let _ = writeln!(s, "uint cf_s = k * {c_stride_smem}u + lane * {elems_r}u;");
            for e in 0..elems_r {
                let _ = writeln!(
                    s,
                    "if (lane < 32u) c_smem[cf_s + {e}u] = c_kv[cf_g + {e}u];"
                );
            }
            s
        };
        let pe_store = if is_fp8 {
            format!(
                "for (uint w = lane; w < {pe_stride_smem}u; w += 32u) {{ pe_smem[k * {pe_stride_smem}u + w] = k_pe[t * {pe_stride_smem}u + w]; }}"
            )
        } else {
            format!(
                "for (uint d = lane; d < {pe_stride_smem}u; d += 32u) {{ pe_smem[k * {pe_stride_smem}u + d] = k_pe[t * {pe_stride_smem}u + d]; }}"
            )
        };
        let c_decode = if is_fp8 {
            let mut s = String::new();
            let _ = writeln!(s, "uint cw_s = k * {c_stride_smem}u + lane * {vec4_r}u;");
            for v in 0..vec4_r {
                let _ = writeln!(
                    s,
                    "vec4 cf_{v} = (lane < 32u) ? decode_e4m3x4(c_smem[cw_s + {v}u]) : vec4(0.0);"
                );
            }
            s
        } else {
            let mut s = String::new();
            let _ = writeln!(s, "uint cf_s = k * {c_stride_smem}u + lane * {elems_r}u;");
            for v in 0..vec4_r {
                let o = v * 4;
                let _ = writeln!(
                    s,
                    "vec4 cf_{v} = (lane < 32u) ? vec4(c_smem[cf_s + {o}u], c_smem[cf_s + {}u], c_smem[cf_s + {}u], c_smem[cf_s + {}u]) : vec4(0.0);",
                    o + 1,
                    o + 2,
                    o + 3
                );
            }
            s
        };
        let pe_decode = if is_fp8 {
            if elems_pe == 2 {
                format!(
                    "uint pe_w = (lane < 32u) ? pe_smem[k * {pe_stride_smem}u + (lane >> 1u)] : 0u;\n\
                     uint pe_sh = (lane & 1u) * 16u;\n\
                     vec4 pe_f = (lane < 32u) ? vec4(e4m3_to_f32((pe_w >> pe_sh) & 255u), e4m3_to_f32((pe_w >> (pe_sh + 8u)) & 255u), 0.0, 0.0) : vec4(0.0);"
                )
            } else {
                format!(
                    "vec4 pe_f = (lane < 32u) ? decode_e4m3x4(pe_smem[k * {pe_stride_smem}u + lane]) : vec4(0.0);"
                )
            }
        } else if elems_pe == 2 {
            format!(
                "uint pe_b = k * {pe_stride_smem}u + lane * 2u;\n\
                 vec4 pe_f = (lane < 32u) ? vec4(pe_smem[pe_b], pe_smem[pe_b + 1u], 0.0, 0.0) : vec4(0.0);"
            )
        } else {
            format!(
                "uint pe_b = k * {pe_stride_smem}u + lane * 4u;\n\
                 vec4 pe_f = (lane < 32u) ? vec4(pe_smem[pe_b], pe_smem[pe_b + 1u], pe_smem[pe_b + 2u], pe_smem[pe_b + 3u]) : vec4(0.0);"
            )
        };
        let mut dot_c = String::new();
        let mut acc_c = String::new();
        for v in 0..vec4_r {
            let _ = writeln!(dot_c, "qk += dot(q_nope_v[h * {vec4_r}u + {v}u], cf_{v});");
            let _ = writeln!(
                acc_c,
                "o_acc[h * {vec4_r}u + {v}u] = fma(vec4(pv_sc), cf_{v}, o_acc[h * {vec4_r}u + {v}u] * alpha);"
            );
        }
        let arr_len = q_per_warp * vec4_r;

        let _ = writeln!(
            out,
            "void main() {{\n\
                 const uint kKvLoraRank = {kv_lora_rank}u;\n\
                 const uint kQkRopeDim = {qk_rope_head_dim}u;\n\
                 const uint kVHeadDim = {v_head_dim}u;\n\
                 const uint kNumQHeads = {num_q_heads}u;\n\
                 const uint kSplitKv = {split_kv}u;\n\
                 const uint kQGroup = {q_group}u;\n\
                 const uint kNumWarps = {num_warps}u;\n\
                 const uint kQPerWarp = {q_per_warp}u;\n\
                 const uint kTileT = {tile_t}u;\n\
                 uint num_splits = (gl_NumWorkGroups.z > 0u) ? gl_NumWorkGroups.z : kSplitKv;\n\
                 uint q_head_base = gl_WorkGroupID.x * kQGroup;\n\
                 uint split_id = gl_WorkGroupID.z;\n\
                 if (q_head_base >= kNumQHeads || kVHeadDim == 0u) return;\n\
                 uint tid = gl_LocalInvocationID.x;\n\
                 uint lane = gl_SubgroupInvocationID;\n\
                 uint warp_id = gl_SubgroupID;\n\
                 vec4 q_nope_v[{arr_len}];\n\
                 vec4 q_pe_v[{q_per_warp}];\n\
                 vec4 o_acc[{arr_len}];\n\
                 float m_w[{q_per_warp}];\n\
                 float l_w[{q_per_warp}];\n\
                 for (uint idx = 0u; idx < {arr_len}u; ++idx) o_acc[idx] = vec4(0.0);\n\
                 for (uint h = 0u; h < kQPerWarp; ++h) {{\n\
                     uint q_head = q_head_base + warp_id * kQPerWarp + h;\n\
                     uint qn_b = q_head * kKvLoraRank + lane * {elems_r}u;\n\
                     uint qp_b = q_head * kQkRopeDim + lane * {elems_pe}u;\n\
                     {q_latent_load}\n\
                     {q_pos_load}\n\
                     m_w[h] = -1.0e30;\n\
                     l_w[h] = 0.0;\n\
                 }}\n\
                 uint tok_begin = (pc.seq_len * split_id) / num_splits;\n\
                 uint tok_end = (pc.seq_len * (split_id + 1u)) / num_splits;\n\
                 for (uint t_base = tok_begin; t_base < tok_end; t_base += kTileT) {{\n\
                     uint tile_len = min(kTileT, tok_end - t_base);\n\
                     for (uint k = warp_id; k < tile_len; k += kNumWarps) {{\n\
                         uint t = t_base + k;\n\
                         {c_store}\n\
                         {pe_store}\n\
                         if (lane == 0u) sc_smem[k] = kv_scales[t];\n\
                     }}\n\
                     barrier();\n\
                     for (uint k = 0u; k < tile_len; ++k) {{\n\
                         {c_decode}\n\
                         {pe_decode}\n\
                         float sc = sc_smem[k];\n\
                         float qk_scale = sc * pc.inv_sqrt_d;\n\
                         for (uint h = 0u; h < kQPerWarp; ++h) {{\n\
                             float qk = dot(q_pe_v[h], pe_f);\n\
                             {dot_c}\n\
                             qk = subgroupAdd(qk) * qk_scale;\n\
                             float m_old = m_w[h];\n\
                             float m_new = max(m_old, qk);\n\
                             float alpha = exp(m_old - m_new);\n\
                             float pv = exp(qk - m_new);\n\
                             m_w[h] = m_new;\n\
                             l_w[h] = l_w[h] * alpha + pv;\n\
                             float pv_sc = pv * sc;\n\
                             {acc_c}\n\
                         }}\n\
                     }}\n\
                     barrier();\n\
                 }}\n\
                 for (uint h = 0u; h < kQPerWarp; ++h) {{\n\
                     uint q_head = q_head_base + warp_id * kQPerWarp + h;\n\
                     float inv_l = (l_w[h] > 0.0) ? (1.0 / l_w[h]) : 0.0;\n\
                     if (lane < 32u) {{\n\
                         for (uint v = 0u; v < {vec4_r}u; ++v) {{\n\
                             vec4 ov = o_acc[h * {vec4_r}u + v] * inv_l;\n\
                             float elems[4] = float[4](ov.x, ov.y, ov.z, ov.w);\n\
                             for (uint j = 0u; j < 4u; ++j) {{\n\
                                 uint r = lane * {elems_r}u + v * 4u + j;\n\
                                 uint out_idx = (split_id * kNumQHeads + q_head) * kKvLoraRank + r;\n\
                                 float val = elems[j];"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0",
            residual_expr: "0.0",
            bias_expr: "0.0",
            scatter_weight: "1.0",
            out_buf: "out_partial",
            out_scale_buf: "out_partial",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "                    ",
        };
        out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "                }}\n\
                         }}\n\
                     }}\n\
                     if (lane == 0u) {{\n\
                         lse_partial[split_id * kNumQHeads + q_head] = m_w[h] + log(max(l_w[h], 1.0e-30));\n\
                     }}\n\
                 }}\n\
             }}"
        );
        [(num_q_heads / q_group) as u32, 1, split_kv as u32]
    } else {
        let _ = writeln!(
            out,
            "void main() {{\n\
                 const uint kKvLoraRank = {kv_lora_rank}u;\n\
                 const uint kQkRopeDim = {qk_rope_head_dim}u;\n\
                 const uint kVHeadDim = {v_head_dim}u;\n\
                 const uint kNumQHeads = {num_q_heads}u;\n\
                 const uint kSplitKv = {split_kv}u;\n\
                 uint num_splits = (gl_NumWorkGroups.z > 0u) ? gl_NumWorkGroups.z : kSplitKv;\n\
                 uint q_head = gl_WorkGroupID.x;\n\
                 uint split_id = gl_WorkGroupID.z;\n\
                 if (q_head >= kNumQHeads || kVHeadDim == 0u) return;\n\
                 uint tid = gl_LocalInvocationID.x;\n\
                 uint lane = gl_SubgroupInvocationID;\n\
                 uint sg_size = gl_SubgroupSize;\n\
                 for (uint r = tid; r < kKvLoraRank; r += {threads}u) {{\n\
                     q_nope_smem[r] = q_nope[q_head * kKvLoraRank + r];\n\
                     o_smem[r] = 0.0;\n\
                 }}\n\
                 for (uint d = tid; d < kQkRopeDim; d += {threads}u) {{\n\
                     q_pe_smem[d] = q_pe[q_head * kQkRopeDim + d];\n\
                 }}\n\
                 barrier();\n\
                 uint tok_begin = (pc.seq_len * split_id) / num_splits;\n\
                 uint tok_end = (pc.seq_len * (split_id + 1u)) / num_splits;\n\
                 float m_i = -1.0e30;\n\
                 float l_i = 0.0;\n\
                 for (uint t = tok_begin; t < tok_end; ++t) {{\n\
                     uint c_base = t * kKvLoraRank;\n\
                     uint pe_base = t * kQkRopeDim;\n\
                     float sc = kv_scales[t];\n\
                     float qk = 0.0;\n\
                     for (uint r = lane; r < kKvLoraRank; r += sg_size) {{\n\
                         qk = fma(q_nope_smem[r], ({c_read}) * sc, qk);\n\
                     }}\n\
                     for (uint d = lane; d < kQkRopeDim; d += sg_size) {{\n\
                         qk = fma(q_pe_smem[d], ({pe_read}) * sc, qk);\n\
                     }}\n\
                     qk = subgroupAdd(qk) * pc.inv_sqrt_d;\n\
                     float m_new = max(m_i, qk);\n\
                     float alpha = exp(m_i - m_new);\n\
                     float pv = exp(qk - m_new);\n\
                     l_i = l_i * alpha + pv;\n\
                     for (uint r = tid; r < kKvLoraRank; r += {threads}u) {{\n\
                         o_smem[r] = fma(pv, ({c_read}) * sc, o_smem[r] * alpha);\n\
                     }}\n\
                     m_i = m_new;\n\
                 }}\n\
                 barrier();\n\
                 for (uint r = tid; r < kKvLoraRank; r += {threads}u) {{\n\
                     uint out_idx = (split_id * kNumQHeads + q_head) * kKvLoraRank + r;\n\
                     float val = (l_i > 0.0) ? (o_smem[r] / l_i) : 0.0;"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0",
            residual_expr: "0.0",
            bias_expr: "0.0",
            scatter_weight: "1.0",
            out_buf: "out_partial",
            out_scale_buf: "out_partial",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0u) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_i + log(max(l_i, 1.0e-30));\n\
             }}\n\
             }}"
        );
        [num_q_heads as u32, 1, split_kv as u32]
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::RecurrentGdnStep fields directly for GLSL codegen."
)]
fn emit_recurrent_gdn(
    out: &mut String,
    head_dim: usize,
    num_heads: usize,
    num_k_heads: usize,
    l2_norm_qk: bool,
    gated_rmsnorm: bool,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let threads = program.schedule.block_threads;
    let eff_k_heads = if num_k_heads == 0 {
        num_heads
    } else {
        num_k_heads
    };
    let head_ratio = (num_heads / eff_k_heads).max(1);

    // State buffer is read-modify-write -> NEVER `writeonly`!
    let _ = writeln!(
        out,
        "layout(std430, binding = 0) readonly buffer InQ {{ float q[]; }};\n\
         layout(std430, binding = 1) readonly buffer InK {{ float k[]; }};\n\
         layout(std430, binding = 2) readonly buffer InV {{ float v[]; }};\n\
         layout(std430, binding = 3) readonly buffer AlphaGate {{ float alpha_gate[]; }};\n\
         layout(std430, binding = 4) readonly buffer BetaGate {{ float beta_gate[]; }};\n\
         layout(std430, binding = 5) buffer RecurrentState {{ float state[]; }};\n\
         layout(std430, binding = 6) writeonly buffer OutY {{ float out_y[]; }};"
    );
    if gated_rmsnorm {
        let _ = writeln!(
            out,
            "layout(std430, binding = 7) readonly buffer ZGate {{ float z_gate[]; }};\n\
             layout(std430, binding = 8) readonly buffer NormWeight {{ float norm_weight[]; }};"
        );
    }
    let _ = writeln!(
        out,
        "shared float k_smem[{head_dim}];\n\
         shared float q_smem[{head_dim}];\n\
         shared float red_smem[64];"
    );
    if gated_rmsnorm {
        let _ = writeln!(out, "shared float o_smem[{head_dim}];");
    }
    out.push('\n');
    emit_quant_helpers(out);

    let _ = writeln!(
        out,
        "float wg_reduce_sum(float v) {{\n\
             uint sg = gl_SubgroupID;\n\
             uint lane = gl_SubgroupInvocationID;\n\
             uint num_sg = gl_NumSubgroups;\n\
             v = subgroupAdd(v);\n\
             if (lane == 0u) red_smem[sg] = v;\n\
             barrier();\n\
             if (sg == 0u) {{\n\
                 float t = (lane < num_sg) ? red_smem[lane] : 0.0;\n\
                 t = subgroupAdd(t);\n\
                 if (lane == 0u) red_smem[0] = t;\n\
             }}\n\
             barrier();\n\
             float res = red_smem[0];\n\
             barrier();\n\
             return res;\n\
         }}\n\
         \n\
         void main() {{\n\
             const uint kHeadDim = {head_dim}u;\n\
             const uint kNumHeads = {num_heads}u;\n\
             const uint kHeadRatio = {head_ratio}u;\n\
             uint h = gl_WorkGroupID.x;\n\
             if (h >= kNumHeads) return;\n\
             uint k_head = h / kHeadRatio;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 k_smem[d] = k[k_head * kHeadDim + d];\n\
                 q_smem[d] = q[k_head * kHeadDim + d];\n\
             }}\n\
             barrier();"
    );

    if l2_norm_qk {
        let _ = writeln!(
            out,
            "    float k_sq = 0.0;\n\
             float q_sq = 0.0;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 k_sq = fma(k_smem[d], k_smem[d], k_sq);\n\
                 q_sq = fma(q_smem[d], q_smem[d], q_sq);\n\
             }}\n\
             float inv_k = inversesqrt(wg_reduce_sum(k_sq) + 1.0e-6);\n\
             float inv_q = inversesqrt(wg_reduce_sum(q_sq) + 1.0e-6);\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 k_smem[d] *= inv_k;\n\
                 q_smem[d] *= inv_q;\n\
             }}\n\
             barrier();"
        );
    }

    let _ = writeln!(
        out,
        "    float alpha = alpha_gate[h];\n\
         float beta = beta_gate[h];\n\
         for (uint row = tid; row < kHeadDim; row += {threads}u) {{\n\
             uint s_base = (h * kHeadDim + row) * kHeadDim;\n\
             float pred = 0.0;\n\
             for (uint col = 0u; col < kHeadDim; ++col) {{\n\
                 pred = fma(alpha * state[s_base + col], k_smem[col], pred);\n\
             }}\n\
             float delta = beta * (v[h * kHeadDim + row] - pred);\n\
             float val = 0.0;\n\
             for (uint col = 0u; col < kHeadDim; ++col) {{\n\
                 float s_new = fma(delta, k_smem[col], alpha * state[s_base + col]);\n\
                 state[s_base + col] = s_new;\n\
                 val = fma(s_new, q_smem[col], val);\n\
             }}"
    );
    if gated_rmsnorm {
        let _ = writeln!(
            out,
            "        o_smem[row] = val;\n\
             }}\n\
             barrier();\n\
             float o_sq = 0.0;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 o_sq = fma(o_smem[d], o_smem[d], o_sq);\n\
             }}\n\
             float inv_rms = inversesqrt(wg_reduce_sum(o_sq) / float(kHeadDim) + 1.0e-6);\n\
             for (uint row = tid; row < kHeadDim; row += {threads}u) {{\n\
                 float z_val = z_gate[h * kHeadDim + row];\n\
                 float val = o_smem[row] * inv_rms * norm_weight[row] * silu_f32(z_val);\n\
                 uint out_idx = h * kHeadDim + row;"
        );
    } else {
        let _ = writeln!(out, "        uint out_idx = h * kHeadDim + row;");
    }

    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0",
        residual_expr: "0.0",
        bias_expr: "0.0",
        scatter_weight: "1.0",
        out_buf: "out_y",
        out_scale_buf: "out_y",
        out_idx: "out_idx",
        default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
        indent: "        ",
    };
    out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [num_heads as u32, 1, 1]
}

fn emit_causal_conv1d(
    out: &mut String,
    channels: usize,
    kernel_size: usize,
    silu: bool,
    act_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let effective_out = req.quantize_out.unwrap_or(act_enc);
    let out_elem = glsl_out_elem(effective_out);
    let grid_x = (channels as u32).div_ceil(program.schedule.block_threads);
    let _ = writeln!(
        out,
        "layout(std430, binding = 0) readonly buffer InX {{ float x[]; }};\n\
         layout(std430, binding = 1) readonly buffer Weight {{ float weight[]; }};\n\
         layout(std430, binding = 2) readonly buffer Bias {{ float bias[]; }};\n\
         layout(std430, binding = 3) buffer ConvState {{ float conv_state[]; }};\n\
         layout(std430, binding = 4) writeonly buffer OutY {{ {out_elem} out_y[]; }};\n"
    );
    emit_quant_helpers(out);
    let _ = writeln!(
        out,
        "void main() {{\n\
             const uint kChannels = {channels}u;\n\
             const uint kKernelSize = {kernel_size}u;\n\
             uint c = gl_GlobalInvocationID.x;\n\
             if (c >= kChannels) return;\n\
             float acc = bias[c];\n\
             uint w_base = c * kKernelSize;"
    );
    if kernel_size > 1 {
        let state_len = kernel_size - 1;
        let _ = writeln!(
            out,
            "    uint st_base = c * {state_len}u;\n\
             for (uint k = 0u; k < {state_len}u; ++k) {{\n\
                 float s_k = conv_state[st_base + k];\n\
                 acc = fma(s_k, weight[w_base + k], acc);\n\
                 if (k + 1u < {state_len}u) {{\n\
                     conv_state[st_base + k] = conv_state[st_base + k + 1u];\n\
                 }}\n\
             }}\n\
             float x_cur = x[c];\n\
             acc = fma(x_cur, weight[w_base + {state_len}u], acc);\n\
             conv_state[st_base + {}u] = x_cur;",
            state_len - 1
        );
    } else {
        let _ = writeln!(
            out,
            "    float x_cur = x[c];\n\
             acc = fma(x_cur, weight[w_base], acc);"
        );
    }
    if silu {
        let _ = writeln!(out, "    acc = silu_f32(acc);");
    }
    let epilogue_ctx = EpilogueContext {
        acc: "acc",
        gate: "acc",
        outer_scale: "1.0",
        residual_expr: "0.0",
        bias_expr: "0.0",
        scatter_weight: "1.0",
        out_buf: "out_y",
        out_scale_buf: "out_y",
        out_idx: "c",
        default_out_enc: effective_out,
        indent: "    ",
    };
    out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "}}");
    [grid_x, 1, 1]
}

fn emit_recurrent_ssm(
    out: &mut String,
    num_heads: usize,
    head_dim: usize,
    d_state: usize,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let threads = program.schedule.block_threads;
    let _ = writeln!(
        out,
        "layout(std430, binding = 0) readonly buffer InX {{ float x[]; }};\n\
         layout(std430, binding = 1) readonly buffer DtIn {{ float dt_in[]; }};\n\
         layout(std430, binding = 2) readonly buffer DtBias {{ float dt_bias[]; }};\n\
         layout(std430, binding = 3) readonly buffer AParam {{ float a_param[]; }};\n\
         layout(std430, binding = 4) readonly buffer BIn {{ float b_in[]; }};\n\
         layout(std430, binding = 5) readonly buffer CIn {{ float c_in[]; }};\n\
         layout(std430, binding = 6) readonly buffer DSkip {{ float d_skip[]; }};\n\
         layout(std430, binding = 7) buffer SsmState {{ float state[]; }};\n\
         layout(std430, binding = 8) writeonly buffer OutY {{ float out_y[]; }};\n\
         shared float b_smem[{d_state}];\n\
         shared float c_smem[{d_state}];\n"
    );
    emit_quant_helpers(out);
    let _ = writeln!(
        out,
        "void main() {{\n\
             const uint kNumHeads = {num_heads}u;\n\
             const uint kHeadDim = {head_dim}u;\n\
             const uint kDState = {d_state}u;\n\
             uint h = gl_WorkGroupID.x;\n\
             if (h >= kNumHeads) return;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             for (uint s = tid; s < kDState; s += {threads}u) {{\n\
                 b_smem[s] = b_in[h * kDState + s];\n\
                 c_smem[s] = c_in[h * kDState + s];\n\
             }}\n\
             barrier();\n\
             float dt = softplus_f32(dt_in[h] + dt_bias[h]);\n\
             float decay = exp(a_param[h] * dt);\n\
             float d_val = d_skip[h];\n\
             for (uint p = tid; p < kHeadDim; p += {threads}u) {{\n\
                 float x_val = x[h * kHeadDim + p];\n\
                 float dt_x = dt * x_val;\n\
                 uint s_base = (h * kHeadDim + p) * kDState;\n\
                 float y = d_val * x_val;\n\
                 for (uint s = 0u; s < kDState; ++s) {{\n\
                     float h_new = fma(dt_x, b_smem[s], decay * state[s_base + s]);\n\
                     state[s_base + s] = h_new;\n\
                     y = fma(c_smem[s], h_new, y);\n\
                 }}\n\
                 uint out_idx = h * kHeadDim + p;"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "y",
        gate: "y",
        outer_scale: "1.0",
        residual_expr: "0.0",
        bias_expr: "0.0",
        scatter_weight: "1.0",
        out_buf: "out_y",
        out_scale_buf: "out_y",
        out_idx: "out_idx",
        default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
        indent: "        ",
    };
    out.push_str(&emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [num_heads as u32, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::RopeQkNormKvWrite fields directly for GLSL codegen."
)]
fn emit_rope_qknorm_kv_write(
    out: &mut String,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    rot_dim: usize,
    rope_theta: f32,
    one_plus_weight: bool,
    qk_norm: bool,
    kv_enc: QuantEncoding,
    program: &KernelProgram,
    _req: EpilogueRequirements,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let is_fp8 = matches!(kv_enc, QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8);
    let kv_ty = if is_fp8 { "uint" } else { "float" };
    let threads = program.schedule.block_threads;

    let _ = writeln!(
        out,
        "layout(std430, binding = 0) buffer InOutQ {{ float q[]; }};\n\
         layout(std430, binding = 1) readonly buffer InK {{ float k[]; }};\n\
         layout(std430, binding = 2) readonly buffer InV {{ float v[]; }};"
    );
    let mut next_binding = 3usize;
    if qk_norm {
        let _ = writeln!(
            out,
            "layout(std430, binding = {next_binding}) readonly buffer QNormW {{ float q_norm_w[]; }};"
        );
        next_binding += 1;
        let _ = writeln!(
            out,
            "layout(std430, binding = {next_binding}) readonly buffer KNormW {{ float k_norm_w[]; }};"
        );
        next_binding += 1;
    }
    let _ = writeln!(
        out,
        "layout(std430, binding = {next_binding}) buffer KCache {{ {kv_ty} k_cache[]; }};\n\
         layout(std430, binding = {}) buffer VCache {{ {kv_ty} v_cache[]; }};\n\
         layout(std430, binding = {}) buffer KvScales {{ float kv_scales[]; }};\n\
         layout(push_constant) uniform Params {{ uint pos; float eps; }} pc;\n\
         shared float vec_smem[{head_dim}];\n\
         shared float v_smem[{head_dim}];\n\
         shared float red_smem[64];\n",
        next_binding + 1,
        next_binding + 2
    );
    emit_quant_helpers(out);

    let _ = writeln!(
        out,
        "float wg_reduce_sum(float val) {{\n\
             uint sg = gl_SubgroupID;\n\
             uint lane = gl_SubgroupInvocationID;\n\
             uint num_sg = gl_NumSubgroups;\n\
             val = subgroupAdd(val);\n\
             if (lane == 0u) red_smem[sg] = val;\n\
             barrier();\n\
             if (sg == 0u) {{\n\
                 float t = (lane < num_sg) ? red_smem[lane] : 0.0;\n\
                 t = subgroupAdd(t);\n\
                 if (lane == 0u) red_smem[0] = t;\n\
             }}\n\
             barrier();\n\
             float res = red_smem[0];\n\
             barrier();\n\
             return res;\n\
         }}\n\
         \n\
         float wg_reduce_max(float val) {{\n\
             uint sg = gl_SubgroupID;\n\
             uint lane = gl_SubgroupInvocationID;\n\
             uint num_sg = gl_NumSubgroups;\n\
             val = subgroupMax(val);\n\
             if (lane == 0u) red_smem[sg] = val;\n\
             barrier();\n\
             if (sg == 0u) {{\n\
                 float t = (lane < num_sg) ? red_smem[lane] : -1.0e30;\n\
                 t = subgroupMax(t);\n\
                 if (lane == 0u) red_smem[0] = t;\n\
             }}\n\
             barrier();\n\
             float res = red_smem[0];\n\
             barrier();\n\
             return res;\n\
         }}\n\
         \n\
         void main() {{\n\
             const uint kHeadDim = {head_dim}u;\n\
             const uint kNumQHeads = {num_q_heads}u;\n\
             const uint kNumKvHeads = {num_kv_heads}u;\n\
             const uint kRotDim = {rot_dim}u;\n\
             const uint kHalfRot = kRotDim / 2u;\n\
             const float kRopeTheta = {rope_theta:?};\n\
             uint head_idx = gl_WorkGroupID.x;\n\
             if (head_idx >= kNumQHeads + kNumKvHeads) return;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             bool is_q = head_idx < kNumQHeads;\n\
             uint local_h = is_q ? head_idx : (head_idx - kNumQHeads);\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 vec_smem[d] = is_q ? q[local_h * kHeadDim + d] : k[local_h * kHeadDim + d];\n\
             }}\n\
             barrier();"
    );

    if qk_norm {
        let q_w = if one_plus_weight {
            "(1.0 + q_norm_w[d])"
        } else {
            "q_norm_w[d]"
        };
        let k_w = if one_plus_weight {
            "(1.0 + k_norm_w[d])"
        } else {
            "k_norm_w[d]"
        };
        let _ = writeln!(
            out,
            "    float sq = 0.0;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 sq = fma(vec_smem[d], vec_smem[d], sq);\n\
             }}\n\
             float inv_rms = inversesqrt(wg_reduce_sum(sq) / float(kHeadDim) + pc.eps);\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 float w = is_q ? {q_w} : {k_w};\n\
                 vec_smem[d] *= inv_rms * w;\n\
             }}\n\
             barrier();"
        );
    }

    if rot_dim > 0 {
        let _ = writeln!(
            out,
            "    for (uint i = tid; i < kHalfRot; i += {threads}u) {{\n\
                 float freq = pow(kRopeTheta, -2.0 * float(i) / float(kRotDim));\n\
                 float angle = float(pc.pos) * freq;\n\
                 float s = sin(angle);\n\
                 float c = cos(angle);\n\
                 float x0 = vec_smem[i];\n\
                 float x1 = vec_smem[i + kHalfRot];\n\
                 vec_smem[i] = fma(x0, c, -x1 * s);\n\
                 vec_smem[i + kHalfRot] = fma(x0, s, x1 * c);\n\
             }}\n\
             barrier();"
        );
    }

    let _ = writeln!(
        out,
        "    if (is_q) {{\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 q[local_h * kHeadDim + d] = vec_smem[d];\n\
             }}\n\
         }} else {{\n\
             uint kv_base = (pc.pos * kNumKvHeads + local_h) * kHeadDim;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 v_smem[d] = v[local_h * kHeadDim + d];\n\
             }}\n\
             barrier();"
    );

    if is_fp8 {
        let _ = writeln!(
            out,
            "        float local_max = 0.0;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 local_max = max(local_max, max(abs(vec_smem[d]), abs(v_smem[d])));\n\
             }}\n\
             float amax = wg_reduce_max(local_max);\n\
             float sc = max(amax / 448.0, 1.0e-6);\n\
             float inv_sc = 1.0 / sc;\n\
             if (tid == 0u) {{\n\
                 kv_scales[pc.pos * kNumKvHeads + local_h] = sc;\n\
             }}\n\
             for (uint d4 = tid * 4u; d4 + 3u < kHeadDim; d4 += {threads}u * 4u) {{\n\
                 uint pk = f32_to_fp8_e4m3_bits(vec_smem[d4] * inv_sc)\n\
                         | (f32_to_fp8_e4m3_bits(vec_smem[d4 + 1u] * inv_sc) << 8u)\n\
                         | (f32_to_fp8_e4m3_bits(vec_smem[d4 + 2u] * inv_sc) << 16u)\n\
                         | (f32_to_fp8_e4m3_bits(vec_smem[d4 + 3u] * inv_sc) << 24u);\n\
                 uint pv = f32_to_fp8_e4m3_bits(v_smem[d4] * inv_sc)\n\
                         | (f32_to_fp8_e4m3_bits(v_smem[d4 + 1u] * inv_sc) << 8u)\n\
                         | (f32_to_fp8_e4m3_bits(v_smem[d4 + 2u] * inv_sc) << 16u)\n\
                         | (f32_to_fp8_e4m3_bits(v_smem[d4 + 3u] * inv_sc) << 24u);\n\
                 k_cache[(kv_base + d4) >> 2u] = pk;\n\
                 v_cache[(kv_base + d4) >> 2u] = pv;\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "        if (tid == 0u) {{\n\
                 kv_scales[pc.pos * kNumKvHeads + local_h] = 1.0;\n\
             }}\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 k_cache[kv_base + d] = vec_smem[d];\n\
                 v_cache[kv_base + d] = v_smem[d];\n\
             }}"
        );
    }
    let _ = writeln!(out, "    }}\n}}");
    [(num_q_heads + num_kv_heads) as u32, 1, 1]
}

fn glsl_scalar_type(ty: &str) -> &str {
    match ty.trim() {
        "int32_t" | "int" => "int",
        "uint32_t" | "uint" | "unsigned int" | "size_t" => "uint",
        "float" => "float",
        other => other,
    }
}

fn emit_custom_vulkan(
    out: &mut String,
    custom: &CustomKernelOp,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> anyhow::Result<[u32; 3]> {
    let Some(InlineTarget::VulkanGlsl {
        extensions,
        helper_code,
        body_code,
    }) = custom.resolve_target(TargetArch::VulkanCoopMat)
    else {
        anyhow::bail!(
            "CustomKernelOp {} missing VulkanGlsl target for vulkan",
            custom.op_name
        );
    };

    let ext_refs: Vec<&str> = extensions.iter().map(String::as_str).collect();
    emit_common_preamble(out, program, &ext_refs);

    if !custom.doc.is_empty() {
        let _ = writeln!(out, "// CustomKernelOp: {}", custom.op_name);
        for line in custom.doc.lines() {
            let _ = writeln!(out, "// {line}");
        }
    }

    for (idx, arg) in custom.args.iter().enumerate() {
        let qual = if arg.read_only {
            "readonly buffer"
        } else {
            // Never mark mutable buffers `writeonly` to avoid invalidating read-modify-write ops.
            "buffer"
        };
        let elem_ty = arg.encoding.glsl_storage_type();
        let ident = sanitize_glsl_ident(&arg.name);
        let block_name = format!("Buf_{idx}_{ident}");
        let _ = writeln!(
            out,
            "layout(std430, binding = {idx}) {qual} {block_name} {{ {elem_ty} {ident}[]; }};"
        );
    }

    if !custom.scalar_params.is_empty() {
        let _ = writeln!(out, "\nlayout(push_constant) uniform Params {{");
        for (ty, name) in &custom.scalar_params {
            let _ = writeln!(out, "    {} {name};", glsl_scalar_type(ty));
        }
        let _ = writeln!(out, "}} pc;\n");
    }

    emit_quant_helpers(out);
    if !helper_code.trim().is_empty() {
        let _ = writeln!(out, "{helper_code}\n");
    }

    let default_out_enc = req
        .quantize_out
        .or_else(|| {
            custom
                .args
                .iter()
                .find(|a| a.role == ArgRole::Output)
                .map(|a| a.encoding)
        })
        .unwrap_or(QuantEncoding::F32);
    let out_buf_name = custom
        .args
        .iter()
        .find(|a| a.role == ArgRole::Output)
        .map_or("out_y", |a| a.name.as_str());

    let _ = writeln!(out, "void main() {{");
    if body_code.contains("// @EPILOGUE") && !program.epilogue.is_empty() {
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "gate_val",
            outer_scale: "outer_scale",
            residual_expr: "residual_val",
            bias_expr: "bias_val",
            scatter_weight: "scatter_weight",
            out_buf: out_buf_name,
            out_scale_buf: out_buf_name,
            out_idx: "out_idx",
            default_out_enc,
            indent: "    ",
        };
        let epilogue_code = emit_vulkan_epilogue(&program.epilogue, &epilogue_ctx);
        let spliced = body_code.replace("// @EPILOGUE", epilogue_code.trim_end());
        let _ = writeln!(out, "{spliced}");
    } else {
        let _ = writeln!(out, "{body_code}");
    }
    let _ = writeln!(out, "}}");
    Ok(custom.grid_expr)
}

/// Escapes GLSL reserved keywords (`out`, `in`, `shared`, `buffer`, `sample`) for SSBO member names.
fn sanitize_glsl_ident(name: &str) -> String {
    match name {
        "out" => "out_buf".to_owned(),
        "in" => "in_buf".to_owned(),
        "shared" => "shared_buf".to_owned(),
        "buffer" => "buf_data".to_owned(),
        "sample" => "sample_buf".to_owned(),
        other => other.to_owned(),
    }
}
