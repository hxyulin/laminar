//! Vulkan GLSL 4.60 compute shader lowerer.
//!
//! Emits valid GLSL 4.60 shaders using `GL_KHR_shader_subgroup_arithmetic` and
//! `GL_KHR_cooperative_matrix` (Intel Arc/Battlemage XMX, AMD RDNA3/4 WMMA, NVIDIA),
//! strictly avoiding `writeonly` qualifiers on read-modify-write buffers and lowering
//! composable epilogues inline.

use std::fmt::Write as _;

use crate::{
    dsl::{
        EmittedKernelSource,
        epilogue::{EpilogueContext, EpilogueRequirements, emit_vulkan_epilogue},
        ext::{CustomKernelOp, InlineTarget},
        schedule::{MmaInst, TargetArch},
        spec::{ArgRole, KernelBody, KernelProgram, QuantEncoding},
    },
    graph::{PointwiseOp, PointwiseStep},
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
    if let Some(res) = super::lower_to_block_ir::try_lower_to_block_ir(program) {
        let (kernel, _report) = res?;
        let launch_grid = super::emit_block_vulkan::emit_block_kernel_vulkan(&mut src, &kernel);
        return Ok(EmittedKernelSource {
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
            launch_block: kernel.launch.block_dim,
            dynamic_smem_bytes: kernel.total_shared_bytes(),
            pdl_safe: true,
        });
    }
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
            trans_a,
            trans_b,
            accumulate,
            ..
        } => emit_tiled_gemm(
            &mut src,
            *m,
            *n,
            *k,
            *weight_enc,
            *out_enc,
            *trans_a,
            *trans_b,
            *accumulate,
            program,
            req,
        ),
        KernelBody::RmsNorm {
            hidden,
            eps,
            one_plus_weight,
            residual_add,
            ..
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
            shared_gate,
        } => emit_moe_combine(
            &mut src,
            *hidden,
            *top_k,
            *weight_enc,
            *shared_gate,
            program,
            req,
        ),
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
            ..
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
            ..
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
        KernelBody::CrossEntropyLoss {
            vocab_size,
            backward,
            ..
        } => emit_cross_entropy_loss(&mut src, *vocab_size, *backward, program),
        KernelBody::RmsNormBwd {
            hidden,
            eps,
            one_plus_weight,
            ..
        } => emit_rms_norm_bwd(&mut src, *hidden, *eps, *one_plus_weight, program),
        KernelBody::SiluMulBwd { hidden, .. } => emit_silu_mul_bwd(&mut src, *hidden, program),
        KernelBody::RopeBwd {
            head_dim,
            num_q_heads,
            num_kv_heads,
            rot_dim,
            rope_theta,
            ..
        } => emit_rope_bwd(
            &mut src,
            *head_dim,
            *num_q_heads,
            *num_kv_heads,
            *rot_dim,
            *rope_theta,
            program,
        ),
        KernelBody::AttentionBwd {
            head_dim,
            num_q_heads,
            num_kv_heads,
            causal,
            sliding_window,
            ..
        } => emit_attention_bwd(
            &mut src,
            *head_dim,
            *num_q_heads,
            *num_kv_heads,
            *causal,
            *sliding_window,
            program,
        ),
        KernelBody::AdamWStep {
            num_elems,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            ..
        } => emit_adamw_step(
            &mut src,
            *num_elems,
            *lr,
            *beta1,
            *beta2,
            *eps,
            *weight_decay,
            program,
        ),
        KernelBody::FusedElementwise {
            num_inputs,
            steps,
            output_steps,
            ..
        } => emit_fused_elementwise(&mut src, *num_inputs, steps, output_steps, program),
        KernelBody::EmbedLookup {
            vocab_size, hidden, ..
        } => emit_embed_lookup(&mut src, *vocab_size, *hidden, program),
        KernelBody::EmbedBwd {
            vocab_size, hidden, ..
        } => emit_embed_bwd(&mut src, *vocab_size, *hidden, program),
        KernelBody::GradClipNorm {
            num_elems,
            max_norm,
            ..
        } => emit_grad_clip_norm(&mut src, *num_elems, *max_norm, program),
        KernelBody::LayerNorm {
            hidden,
            eps,
            has_bias,
            ..
        } => emit_layer_norm(&mut src, *hidden, *eps, *has_bias, program),
        KernelBody::LayerNormBwd {
            hidden,
            eps,
            has_bias,
            ..
        } => emit_layer_norm_bwd(&mut src, *hidden, *eps, *has_bias, program),
        KernelBody::Softmax { cols, backward, .. } => {
            emit_softmax(&mut src, *cols, *backward, program)
        }
        KernelBody::QuantizeMxfp8 { cols, .. } => emit_quantize_mxfp8(&mut src, *cols, program),
        KernelBody::HyperConnectionsMix { .. }
        | KernelBody::PleGatherAdd { .. }
        | KernelBody::H256QuantB256f { .. }
        | KernelBody::Hint4XlGemm { .. }
        | KernelBody::Hint4XlMoe { .. }
        | KernelBody::MoeRouter { .. }
        | KernelBody::ArgmaxPartials { .. } => {
            let _ = writeln!(
                src,
                "layout(local_size_x = {}, local_size_y = 1, local_size_z = 1) in;\nvoid main() {{}}",
                sched.block_threads.max(1)
            );
            [1, 1, 1]
        }
        KernelBody::TileProgram(tp) => emit_tile_program_vulkan(&mut src, tp, program),
        KernelBody::Contract(c) => emit_contract_vulkan(&mut src, c, program),
        KernelBody::TiledGemmDesc(g) => {
            if let Some(grid) =
                crate::dsl::lower_canonical_vulkan::emit_canonical_tiled_gemm_vulkan(&mut src, g)
            {
                grid
            } else {
                emit_tiled_gemm_desc_vulkan(&mut src, g, program)
            }
        }
        KernelBody::Scan(s) => emit_scan_vulkan(&mut src, s, program),
        KernelBody::AttentionDesc(a) => {
            crate::dsl::lower_canonical_vulkan::emit_attention_desc_vulkan(&mut src, a)
        }
        KernelBody::DflashDesc(d) => {
            crate::dsl::lower_canonical_vulkan::emit_dflash_desc_vulkan(&mut src, d)
        }
        KernelBody::UtilityDesc(u) => {
            crate::dsl::lower_canonical_vulkan::emit_utility_desc_vulkan(&mut src, u)
        }
        KernelBody::MoeDesc(m) => {
            crate::dsl::lower_canonical_vulkan::emit_moe_desc_vulkan(&mut src, m)
        }
        KernelBody::Custom(custom) => {
            if custom.resolve_target(TargetArch::VulkanCoopMat).is_none()
                && let Some(fallback) = &custom.fallback_op
            {
                let mut fb_prog = program.clone();
                fb_prog.name = entry_symbol;
                fb_prog.body = (**fallback).clone();
                return emit_vulkan(&fb_prog);
            }
            emit_custom_vulkan(&mut src, custom, program, req)?
        }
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

#[expect(
    clippy::too_many_lines,
    reason = "Emits self-contained GLSL 4.60 quantization & branchless ALU helpers."
)]
fn emit_quant_helpers(out: &mut String) {
    let _ = writeln!(
        out,
        "// Branchless vector ALU E2M1 (NVFP4) 4-nibble decoder (zero constant-array LUT serialization).\n\
         vec4 e2m1_nib4(uvec4 nib) {{\n\
             uvec4 sign = (nib & 8u) << 28u;\n\
             uvec4 m = nib & 7u;\n\
             uvec4 norm = (m + 252u) << 22u;\n\
             uvec4 sub = m * 0x3f000000u;\n\
             return uintBitsToFloat(sign | mix(norm, sub, lessThan(m, uvec4(2u))));\n\
         }}\n\
         \n\
         float e2m1_decode(uint nibble) {{\n\
             uint n = nibble & 15u;\n\
             uint sign = (n & 8u) << 28u;\n\
             uint m = n & 7u;\n\
             uint norm = (m + 252u) << 22u;\n\
             uint sub = (m == 1u) ? 0x3f000000u : 0u;\n\
             return uintBitsToFloat(sign | ((m < 2u) ? sub : norm));\n\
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
         float softplus_f32(float x) {{ return (x > 20.0) ? x : log(1.0 + exp(x)); }}\n\
         \n\
         float e2m1_u32_dot(uint wd, vec4 x0, vec4 x1) {{\n\
             vec4 w0 = e2m1_nib4(uvec4(wd, wd >> 4u, wd >> 8u, wd >> 12u));\n\
             vec4 w1 = e2m1_nib4(uvec4(wd >> 16u, wd >> 20u, wd >> 24u, wd >> 28u));\n\
             return dot(w0, x0) + dot(w1, x1);\n\
         }}\n\
         \n\
         float q4_u32_dot(uint wd, vec4 x0, vec4 x1) {{\n\
             vec4 w0 = vec4(float(wd & 15u), float((wd >> 4u) & 15u),\n\
                            float((wd >> 8u) & 15u), float((wd >> 12u) & 15u));\n\
             vec4 w1 = vec4(float((wd >> 16u) & 15u), float((wd >> 20u) & 15u),\n\
                            float((wd >> 24u) & 15u), float(wd >> 28u));\n\
             return dot(w0, x0) + dot(w1, x1);\n\
         }}\n\
         \n\
         float fp8_u32_dot(uint wd, vec4 xv) {{\n\
             return dot(decode_e4m3x4(wd), xv);\n\
         }}\n\
         \n\
         vec4 decode_i8x4(uint wd) {{\n\
             int s = int(wd);\n\
             return vec4(float(bitfieldExtract(s, 0, 8)), float(bitfieldExtract(s, 8, 8)),\n\
                         float(bitfieldExtract(s, 16, 8)), float(bitfieldExtract(s, 24, 8)));\n\
         }}\n\
         \n\
         float i8_u32_dot(uint wd, vec4 xv) {{\n\
             return dot(decode_i8x4(wd), xv);\n\
         }}\n\
         \n\
         uint f32_to_i8_bits(float v) {{\n\
             return uint(int(clamp(round(v), -127.0, 127.0)) & 0xff);\n\
         }}\n\
         \n\
         vec2 decode_bf16x2(uint w) {{\n\
             return vec2(uintBitsToFloat((w & 0xffffu) << 16u), uintBitsToFloat(w & 0xffff0000u));\n\
         }}\n"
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
fn emit_tiled_gemm(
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

#[expect(
    clippy::too_many_lines,
    reason = "Emits vectorized multi-row fused gate+up GLSL compute shaders for all QuantEncodings."
)]
fn emit_swiglu_fused(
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
fn emit_moe_combine(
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

fn glsl_out_elem(enc: QuantEncoding) -> &'static str {
    if matches!(
        enc,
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
    let is_int8 = kv_enc == QuantEncoding::Int8;
    let is_byte_kv = is_fp8 || is_int8;
    let kv_decode_fn = if is_int8 {
        "decode_i8x4"
    } else {
        "decode_e4m3x4"
    };
    let kv_ty = if is_byte_kv { "uint" } else { "float" };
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
    } else if is_int8 {
        "float(bitfieldExtract(int(k_cache[(kv_base + d) >> 2u]), int(((kv_base + d) & 3u) * 8u), 8))"
    } else {
        "k_cache[kv_base + d]"
    };
    let v_read = if is_fp8 {
        "e4m3_to_f32((v_cache[(kv_base + d) >> 2u] >> (((kv_base + d) & 3u) * 8u)) & 255u)"
    } else if is_int8 {
        "float(bitfieldExtract(int(v_cache[(kv_base + d) >> 2u]), int(((kv_base + d) & 3u) * 8u), 8))"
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
             uint sg_size = gl_WorkGroupSize.x / gl_NumSubgroups;\n\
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
        let kv_load_k = if is_byte_kv {
            let mut s = String::new();
            let _ = writeln!(
                s,
                "uint k_word_base = (kv_base >> 2u) + lane * {vec4_per_lane}u;"
            );
            for v in 0..vec4_per_lane {
                let _ = writeln!(
                    s,
                    "vec4 kv_v{v} = (lane < 32u) ? {kv_decode_fn}(k_cache[k_word_base + {v}u]) : vec4(0.0);"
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
        let kv_load_v = if is_byte_kv {
            let mut s = String::new();
            let _ = writeln!(
                s,
                "uint v_word_base = (kv_base >> 2u) + lane * {vec4_per_lane}u;"
            );
            for v in 0..vec4_per_lane {
                let _ = writeln!(
                    s,
                    "kv_v{v} = (lane < 32u) ? {kv_decode_fn}(v_cache[v_word_base + {v}u]) : vec4(0.0);"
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
             if (sg_size >= 32u) {{\n\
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
             }} else {{\n\
                 // Subgroup-width-agnostic path (e.g. Intel Xe SIMD16 / llvmpipe SIMD8).\n\
                 uint eff_sg = min(num_sg, {max_warps}u);\n\
                 for (uint g = 0u; g < kGqaRatio; ++g) {{\n\
                     float m_r = -1.0e30;\n\
                     float l_r = 0.0;\n\
                     if (sg_id < eff_sg) {{\n\
                         for (uint d = lane; d < kHeadDim; d += sg_size) o_smem[sg_id * kHeadDim + d] = 0.0;\n\
                         for (uint i = i_begin + sg_id; i < i_end; i += eff_sg) {{\n\
                             {phys_t_stmt}\n\
                             uint kv_slot = phys_t * kNumKvHeads + kv_head;\n\
                             uint kv_base = kv_slot * kHeadDim;\n\
                             float k_sc = kv_scales[kv_slot];\n\
                             float qk = 0.0;\n\
                             for (uint d = lane; d < kHeadDim; d += sg_size) {{\n\
                                 qk = fma(q_smem[g * kHeadDim + d], ({k_read}) * k_sc, qk);\n\
                             }}\n\
                             qk = subgroupAdd(qk) * pc.inv_sqrt_d;\n\
                             {softcap_stmt}\n\
                             float m_new = max(m_r, qk);\n\
                             float alpha = (l_r > 0.0) ? exp(m_r - m_new) : 0.0;\n\
                             float pv = exp(qk - m_new);\n\
                             l_r = l_r * alpha + pv;\n\
                             float pv_sc = pv * k_sc;\n\
                             for (uint d = lane; d < kHeadDim; d += sg_size) {{\n\
                                 o_smem[sg_id * kHeadDim + d] = fma(pv_sc, ({v_read}), o_smem[sg_id * kHeadDim + d] * alpha);\n\
                             }}\n\
                             m_r = m_new;\n\
                         }}\n\
                         if (lane == 0u) {{ m_smem[sg_id] = m_r; l_smem[sg_id] = l_r; }}\n\
                     }}\n\
                     barrier();\n\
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
                         float val = acc * inv_l;\n\
                         uint out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;\n\
                         out_partial[out_idx] = val;\n\
                     }}\n\
                     if (tid == 0u) {{\n\
                         lse_partial[split_id * kNumQHeads + q_head] = m_global + log(max(l_global, 1.0e-30));\n\
                     }}\n\
                     barrier();\n\
                 }}\n\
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
        let kv_load_k = if is_byte_kv {
            let mut s = String::new();
            let _ = writeln!(
                s,
                "uint k_word_base = (kv_base >> 2u) + lane * {vec4_per_lane}u;"
            );
            for v in 0..vec4_per_lane {
                let _ = writeln!(
                    s,
                    "vec4 kv_v{v} = (lane < 32u) ? {kv_decode_fn}(k_cache[k_word_base + {v}u]) : vec4(0.0);"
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
        let kv_load_v = if is_byte_kv {
            let mut s = String::new();
            let _ = writeln!(
                s,
                "uint v_word_base = (kv_base >> 2u) + lane * {vec4_per_lane}u;"
            );
            for v in 0..vec4_per_lane {
                let _ = writeln!(
                    s,
                    "kv_v{v} = (lane < 32u) ? {kv_decode_fn}(v_cache[v_word_base + {v}u]) : vec4(0.0);"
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
    clippy::too_many_lines,
    reason = "Emits tiled shared-memory FlashAttention prefill GLSL compute shader."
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
    let br: usize = if head_dim <= 64 { 16 } else { 8 };
    let bc: usize = 16;
    let _ = writeln!(
        out,
        "layout(std430, binding = 0) readonly buffer InQ {{ float q[]; }};\n\
         layout(std430, binding = 1) readonly buffer InK {{ float k[]; }};\n\
         layout(std430, binding = 2) readonly buffer InV {{ float v[]; }};\n\
         layout(std430, binding = 3) writeonly buffer OutY {{ float out_y[]; }};\n\
         layout(push_constant) uniform Params {{ uint seq_q; uint seq_kv; uint q_offset; float inv_sqrt_d; }} pc;\n\
         shared float q_smem[{br} * {head_dim}];\n\
         shared float k_smem[{bc} * {head_dim}];\n\
         shared float v_smem[{bc} * {head_dim}];\n\
         shared float o_smem[{br} * {head_dim}];\n\
         shared float m_smem[{br}];\n\
         shared float l_smem[{br}];\n"
    );
    emit_quant_helpers(out);

    let kv_block_end_expr = if causal {
        "min(pc.seq_kv, pc.q_offset + min(q0 + kBr, pc.seq_q))"
    } else {
        "pc.seq_kv"
    };
    let kv_block_start_expr = if let Some(win) = sliding_window {
        format!("(((pc.q_offset + q0 + 1u) > {win}u) ? (pc.q_offset + q0 + 1u - {win}u) : 0u)")
    } else {
        "0u".to_owned()
    };
    let valid_cond = match (causal, sliding_window) {
        (true, Some(win)) => {
            format!("(kv_pos <= pc.q_offset + q_pos) && (kv_pos + {win}u > pc.q_offset + q_pos)")
        }
        (true, None) => "(kv_pos <= pc.q_offset + q_pos)".to_owned(),
        (false, Some(win)) => format!("(kv_pos + {win}u > pc.seq_kv)"),
        (false, None) => "true".to_owned(),
    };
    let softcap_stmt = if let Some(cap) = logit_softcap {
        format!("qk = {cap:?} * tanh(qk / {cap:?});")
    } else {
        String::new()
    };
    let _ = writeln!(
        out,
        "// Tiled shared-memory FlashAttention prefill (Br={br}, Bc={bc}, causal block skipping).\n\
         // Dispatch grid: [kNumQHeads, ceil(seq_q / {br}), 1].\n\
         void main() {{\n\
             const uint kHeadDim = {head_dim}u;\n\
             const uint kNumQHeads = {num_q_heads}u;\n\
             const uint kNumKvHeads = {num_kv_heads}u;\n\
             const uint kGqaRatio = {gqa_ratio}u;\n\
             const uint kBr = {br}u;\n\
             const uint kBc = {bc}u;\n\
             uint q_head = gl_WorkGroupID.x;\n\
             uint q0 = gl_WorkGroupID.y * kBr;\n\
             if (q_head >= kNumQHeads || q0 >= pc.seq_q) return;\n\
             uint kv_head = q_head / kGqaRatio;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             uint sg = gl_SubgroupID;\n\
             uint num_sg = gl_NumSubgroups;\n\
             uint lane = gl_SubgroupInvocationID;\n\
             uint sg_size = gl_WorkGroupSize.x / gl_NumSubgroups;\n\
             for (uint idx = tid; idx < kBr * kHeadDim; idx += {threads}u) {{\n\
                 uint r = idx / kHeadDim;\n\
                 uint d = idx - r * kHeadDim;\n\
                 uint qp = q0 + r;\n\
                 q_smem[idx] = (qp < pc.seq_q) ? q[(qp * kNumQHeads + q_head) * kHeadDim + d] : 0.0;\n\
                 o_smem[idx] = 0.0;\n\
             }}\n\
             if (tid < kBr) {{ m_smem[tid] = -1.0e30; l_smem[tid] = 0.0; }}\n\
             barrier();\n\
             uint kv_block_start = {kv_block_start_expr};\n\
             uint kv_block_end = {kv_block_end_expr};\n\
             for (uint kv0 = kv_block_start; kv0 < kv_block_end; kv0 += kBc) {{\n\
                 for (uint idx = tid; idx < kBc * kHeadDim; idx += {threads}u) {{\n\
                     uint c = idx / kHeadDim;\n\
                     uint d = idx - c * kHeadDim;\n\
                     uint kp = kv0 + c;\n\
                     uint kv_off = (kp * kNumKvHeads + kv_head) * kHeadDim + d;\n\
                     k_smem[idx] = (kp < kv_block_end) ? k[kv_off] : 0.0;\n\
                     v_smem[idx] = (kp < kv_block_end) ? v[kv_off] : 0.0;\n\
                 }}\n\
                 barrier();\n\
                 for (uint r = sg; r < kBr; r += num_sg) {{\n\
                     uint q_pos = q0 + r;\n\
                     if (q_pos >= pc.seq_q) continue;\n\
                     float m_r = m_smem[r];\n\
                     float l_r = l_smem[r];\n\
                     for (uint c = 0u; c < kBc; ++c) {{\n\
                         uint kv_pos = kv0 + c;\n\
                         if (kv_pos >= kv_block_end) break;\n\
                         if (!({valid_cond})) continue;\n\
                         float qk = 0.0;\n\
                         for (uint d = lane; d < kHeadDim; d += sg_size) {{\n\
                             qk = fma(q_smem[r * kHeadDim + d], k_smem[c * kHeadDim + d], qk);\n\
                         }}\n\
                         qk = subgroupAdd(qk) * pc.inv_sqrt_d;\n\
                         {softcap_stmt}\n\
                         float m_new = max(m_r, qk);\n\
                         float alpha = (l_r > 0.0) ? exp(m_r - m_new) : 0.0;\n\
                         float pv = exp(qk - m_new);\n\
                         l_r = l_r * alpha + pv;\n\
                         for (uint d = lane; d < kHeadDim; d += sg_size) {{\n\
                             o_smem[r * kHeadDim + d] = fma(pv, v_smem[c * kHeadDim + d], o_smem[r * kHeadDim + d] * alpha);\n\
                         }}\n\
                         m_r = m_new;\n\
                     }}\n\
                     if (subgroupElect()) {{ m_smem[r] = m_r; l_smem[r] = l_r; }}\n\
                 }}\n\
                 barrier();\n\
             }}\n\
             for (uint idx = tid; idx < kBr * kHeadDim; idx += {threads}u) {{\n\
                 uint r = idx / kHeadDim;\n\
                 uint d = idx - r * kHeadDim;\n\
                 uint qp = q0 + r;\n\
                 if (qp >= pc.seq_q) continue;\n\
                 float l_r = l_smem[r];\n\
                 uint out_idx = (qp * kNumQHeads + q_head) * kHeadDim + d;\n\
                 float val = (l_r > 0.0) ? (o_smem[idx] / l_r) : 0.0;"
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
    [
        num_q_heads as u32,
        program.schedule.tile_m.div_ceil(br as u32).max(1),
        1,
    ]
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
    let is_8bit_kv = matches!(
        kv_enc,
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 | QuantEncoding::Int8
    );
    let kv_ty = if is_8bit_kv { "uint" } else { "float" };
    let kv_quant_max = if kv_enc == QuantEncoding::Int8 {
        "127.0"
    } else {
        "448.0"
    };
    let kv_quant_fn = if kv_enc == QuantEncoding::Int8 {
        "f32_to_i8_bits"
    } else {
        "f32_to_fp8_e4m3_bits"
    };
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

    if is_8bit_kv {
        let _ = writeln!(
            out,
            "        float local_max = 0.0;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 local_max = max(local_max, max(abs(vec_smem[d]), abs(v_smem[d])));\n\
             }}\n\
             float amax = wg_reduce_max(local_max);\n\
             float sc = max(amax / {kv_quant_max}, 1.0e-6);\n\
             float inv_sc = 1.0 / sc;\n\
             if (tid == 0u) {{\n\
                 kv_scales[pc.pos * kNumKvHeads + local_h] = sc;\n\
             }}\n\
             for (uint d4 = tid * 4u; d4 + 3u < kHeadDim; d4 += {threads}u * 4u) {{\n\
                 uint pk = {kv_quant_fn}(vec_smem[d4] * inv_sc)\n\
                         | ({kv_quant_fn}(vec_smem[d4 + 1u] * inv_sc) << 8u)\n\
                         | ({kv_quant_fn}(vec_smem[d4 + 2u] * inv_sc) << 16u)\n\
                         | ({kv_quant_fn}(vec_smem[d4 + 3u] * inv_sc) << 24u);\n\
                 uint pv = {kv_quant_fn}(v_smem[d4] * inv_sc)\n\
                         | ({kv_quant_fn}(v_smem[d4 + 1u] * inv_sc) << 8u)\n\
                         | ({kv_quant_fn}(v_smem[d4 + 2u] * inv_sc) << 16u)\n\
                         | ({kv_quant_fn}(v_smem[d4 + 3u] * inv_sc) << 24u);\n\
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

#[expect(
    clippy::too_many_arguments,
    reason = "General transposed/accumulating Vulkan 1.3 GLSL tiled GEMM for training dX and dW."
)]
fn emit_tiled_gemm_general(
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

fn emit_cross_entropy_loss(
    out: &mut String,
    vocab_size: usize,
    backward: bool,
    program: &KernelProgram,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let threads = program.schedule.block_threads.max(1);
    let bwd_lit = if backward { "true" } else { "false" };
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer LogitsData {{ float logits[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer TargetsData {{ uint targets[]; }};\n\
         layout(std430, set = 0, binding = 2) writeonly buffer LossData {{ float loss_out[]; }};\n\
         layout(std430, set = 0, binding = 3) writeonly buffer DLogitsData {{ float d_logits[]; }};\n\
         layout(push_constant) uniform Push {{\n\
             uint num_rows;\n\
             uint vocab_size;\n\
             uint ignore_index;\n\
             float grad_scale;\n\
         }} pc;\n\
         shared float s_max[32];\n\
         shared float s_sum[32];\n\
         void main() {{\n\
             const bool kBackward = {bwd_lit};\n\
             const uint kDefaultV = {vocab_size}u;\n\
             uint row = gl_WorkGroupID.x;\n\
             if (row >= pc.num_rows) return;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             uint V = pc.vocab_size > 0u ? pc.vocab_size : kDefaultV;\n\
             uint tgt = targets[row];\n\
             uint base = row * V;\n\
             if (tgt == pc.ignore_index || tgt >= V) {{\n\
                 if (tid == 0u) loss_out[row] = 0.0;\n\
                 if (kBackward) {{\n\
                     for (uint c = tid; c < V; c += {threads}u) d_logits[base + c] = 0.0;\n\
                 }}\n\
                 return;\n\
             }}\n\
             float lmax = -1e30;\n\
             for (uint c = tid; c < V; c += {threads}u) lmax = max(lmax, logits[base + c]);\n\
             float sm = subgroupMax(lmax);\n\
             if (subgroupElect()) s_max[gl_SubgroupID] = sm;\n\
             barrier();\n\
             float rmax = -1e30;\n\
             for (uint s = 0u; s < gl_NumSubgroups; ++s) rmax = max(rmax, s_max[s]);\n\
             float lsum = 0.0;\n\
             for (uint c = tid; c < V; c += {threads}u) lsum += exp(logits[base + c] - rmax);\n\
             float ss = subgroupAdd(lsum);\n\
             if (subgroupElect()) s_sum[gl_SubgroupID] = ss;\n\
             barrier();\n\
             float sum_exp = 0.0;\n\
             for (uint s = 0u; s < gl_NumSubgroups; ++s) sum_exp += s_sum[s];\n\
             if (tid == 0u) loss_out[row] = rmax + log(sum_exp) - logits[base + tgt];\n\
             if (kBackward) {{\n\
                 float inv_s = 1.0 / sum_exp;\n\
                 for (uint c = tid; c < V; c += {threads}u) {{\n\
                     float p = exp(logits[base + c] - rmax) * inv_s;\n\
                     d_logits[base + c] = (c == tgt ? (p - 1.0) : p) * pc.grad_scale;\n\
                 }}\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_rms_norm_bwd(
    out: &mut String,
    hidden: usize,
    eps: f32,
    one_plus_weight: bool,
    program: &KernelProgram,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let threads = program.schedule.block_threads.max(1);
    let opw_lit = if one_plus_weight { "true" } else { "false" };
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer DYData {{ float d_y[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer XData {{ float x[]; }};\n\
         layout(std430, set = 0, binding = 2) readonly buffer WData {{ float weight[]; }};\n\
         layout(std430, set = 0, binding = 3) writeonly buffer DXData {{ float d_x[]; }};\n\
         layout(std430, set = 0, binding = 4) buffer DWData {{ uint d_w_bits[]; }};\n\
         layout(push_constant) uniform Push {{\n\
             uint num_rows;\n\
             uint hidden;\n\
             float eps;\n\
         }} pc;\n\
         shared float s_sq[32];\n\
         shared float s_dot[32];\n\
         void atomicAddDW(uint idx, float val) {{\n\
             uint cur = d_w_bits[idx];\n\
             while (true) {{\n\
                 uint nxt = floatBitsToUint(uintBitsToFloat(cur) + val);\n\
                 uint prev = atomicCompSwap(d_w_bits[idx], cur, nxt);\n\
                 if (prev == cur) break;\n\
                 cur = prev;\n\
             }}\n\
         }}\n\
         void main() {{\n\
             const bool kOnePlusWeight = {opw_lit};\n\
             const uint kDefaultH = {hidden}u;\n\
             const float kDefaultEps = {eps:?};\n\
             uint row = gl_WorkGroupID.x;\n\
             if (row >= pc.num_rows) return;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             uint H = pc.hidden > 0u ? pc.hidden : kDefaultH;\n\
             float eps_v = pc.eps > 0.0 ? pc.eps : kDefaultEps;\n\
             uint base = row * H;\n\
             float lsq = 0.0, ldot = 0.0;\n\
             for (uint c = tid; c < H; c += {threads}u) {{\n\
                 float xv = x[base + c], dyv = d_y[base + c];\n\
                 float ew = kOnePlusWeight ? (1.0 + weight[c]) : weight[c];\n\
                 lsq += xv * xv;\n\
                 ldot += dyv * ew * xv;\n\
             }}\n\
             float ssq = subgroupAdd(lsq);\n\
             float sdot = subgroupAdd(ldot);\n\
             if (subgroupElect()) {{ s_sq[gl_SubgroupID] = ssq; s_dot[gl_SubgroupID] = sdot; }}\n\
             barrier();\n\
             float tsq = 0.0, tdot = 0.0;\n\
             for (uint s = 0u; s < gl_NumSubgroups; ++s) {{ tsq += s_sq[s]; tdot += s_dot[s]; }}\n\
             float inv_rms = inversesqrt(tsq / float(H) + eps_v);\n\
             float coeff = tdot * inv_rms * inv_rms * inv_rms / float(H);\n\
             for (uint c = tid; c < H; c += {threads}u) {{\n\
                 float xv = x[base + c], dyv = d_y[base + c];\n\
                 float ew = kOnePlusWeight ? (1.0 + weight[c]) : weight[c];\n\
                 d_x[base + c] = dyv * ew * inv_rms - xv * coeff;\n\
                 atomicAddDW(c, dyv * xv * inv_rms);\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_silu_mul_bwd(out: &mut String, hidden: usize, program: &KernelProgram) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let threads = program.schedule.block_threads.max(1);
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer DYData {{ float d_y[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer GateData {{ float gate[]; }};\n\
         layout(std430, set = 0, binding = 2) readonly buffer UpData {{ float up[]; }};\n\
         layout(std430, set = 0, binding = 3) writeonly buffer DGateData {{ float d_gate[]; }};\n\
         layout(std430, set = 0, binding = 4) writeonly buffer DUpData {{ float d_up[]; }};\n\
         layout(push_constant) uniform Push {{ uint num_elems; }} pc;\n\
         void main() {{\n\
             uint gid = gl_GlobalInvocationID.x;\n\
             if (gid >= pc.num_elems) return;\n\
             float dy = d_y[gid], g = gate[gid], u = up[gid];\n\
             float sig = 1.0 / (1.0 + exp(-g));\n\
             float s = g * sig;\n\
             d_gate[gid] = dy * u * sig * (1.0 + g * (1.0 - sig));\n\
             d_up[gid] = dy * s;\n\
         }}"
    );
    [(hidden as u32).div_ceil(threads).max(1), 1, 1]
}

fn emit_rope_bwd(
    out: &mut String,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    rot_dim: usize,
    rope_theta: f32,
    program: &KernelProgram,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let _ = head_dim;
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer DQData {{ float d_q[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer DKData {{ float d_k[]; }};\n\
         layout(std430, set = 0, binding = 2) writeonly buffer DQInData {{ float d_q_in[]; }};\n\
         layout(std430, set = 0, binding = 3) writeonly buffer DKInData {{ float d_k_in[]; }};\n\
         layout(push_constant) uniform Push {{\n\
             uint batch;\n\
             uint seq_len;\n\
             uint num_q_heads;\n\
             uint num_kv_heads;\n\
             uint head_dim;\n\
             uint rot_dim;\n\
             float rope_theta;\n\
         }} pc;\n\
         void main() {{\n\
             const uint kDefaultRot = {rot_dim}u;\n\
             const float kDefaultTheta = {rope_theta:?};\n\
             uint head_idx = gl_WorkGroupID.x;\n\
             uint row = gl_WorkGroupID.y;\n\
             if (row >= pc.batch * pc.seq_len) return;\n\
             uint pos = row % pc.seq_len;\n\
             bool is_q = head_idx < pc.num_q_heads;\n\
             uint h = is_q ? head_idx : (head_idx - pc.num_q_heads);\n\
             if (!is_q && h >= pc.num_kv_heads) return;\n\
             uint heads = is_q ? pc.num_q_heads : pc.num_kv_heads;\n\
             uint off = (row * heads + h) * pc.head_dim;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             uint rdim = pc.rot_dim > 0u ? pc.rot_dim : kDefaultRot;\n\
             float theta = pc.rope_theta > 0.0 ? pc.rope_theta : kDefaultTheta;\n\
             uint half_r = rdim / 2u;\n\
             if (tid < half_r) {{\n\
                 float freq = 1.0 / pow(theta, float(2u * tid) / float(rdim));\n\
                 float angle = float(pos) * freq;\n\
                 float ca = cos(angle), sa = sin(angle);\n\
                 float dy0 = is_q ? d_q[off + tid] : d_k[off + tid];\n\
                 float dy1 = is_q ? d_q[off + tid + half_r] : d_k[off + tid + half_r];\n\
                 float o0 = dy0 * ca + dy1 * sa;\n\
                 float o1 = -dy0 * sa + dy1 * ca;\n\
                 if (is_q) {{ d_q_in[off + tid] = o0; d_q_in[off + tid + half_r] = o1; }}\n\
                 else {{ d_k_in[off + tid] = o0; d_k_in[off + tid + half_r] = o1; }}\n\
             }} else if (tid >= rdim && tid < pc.head_dim) {{\n\
                 if (is_q) d_q_in[off + tid] = d_q[off + tid];\n\
                 else d_k_in[off + tid] = d_k[off + tid];\n\
             }}\n\
         }}"
    );
    [(num_q_heads + num_kv_heads) as u32, 1, 1]
}

#[expect(
    clippy::too_many_lines,
    reason = "FlashAttention recompute backward GLSL shader with atomic dK/dV accumulation."
)]
fn emit_attention_bwd(
    out: &mut String,
    head_dim: usize,
    num_q_heads: usize,
    _num_kv_heads: usize,
    causal: bool,
    sliding_window: Option<usize>,
    program: &KernelProgram,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let _ = head_dim;
    let causal_lit = if causal { "true" } else { "false" };
    let sw = sliding_window.unwrap_or(0);
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) readonly buffer DOData {{ float d_out[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer QData {{ float q[]; }};\n\
         layout(std430, set = 0, binding = 2) readonly buffer KData {{ float k[]; }};\n\
         layout(std430, set = 0, binding = 3) readonly buffer VData {{ float v[]; }};\n\
         layout(std430, set = 0, binding = 4) readonly buffer OData {{ float fwd_out[]; }};\n\
         layout(std430, set = 0, binding = 5) writeonly buffer DQData {{ float d_q[]; }};\n\
         layout(std430, set = 0, binding = 6) buffer DKData {{ uint d_k_bits[]; }};\n\
         layout(std430, set = 0, binding = 7) buffer DVData {{ uint d_v_bits[]; }};\n\
         layout(push_constant) uniform Push {{\n\
             uint batch;\n\
             uint seq_len;\n\
             uint num_q_heads;\n\
             uint num_kv_heads;\n\
             uint head_dim;\n\
             uint sliding_window;\n\
         }} pc;\n\
         shared float s_red[256];\n\
         void atomicAddDK(uint idx, float val) {{\n\
             uint cur = d_k_bits[idx];\n\
             while (true) {{\n\
                 uint nxt = floatBitsToUint(uintBitsToFloat(cur) + val);\n\
                 uint prev = atomicCompSwap(d_k_bits[idx], cur, nxt);\n\
                 if (prev == cur) break;\n\
                 cur = prev;\n\
             }}\n\
         }}\n\
         void atomicAddDV(uint idx, float val) {{\n\
             uint cur = d_v_bits[idx];\n\
             while (true) {{\n\
                 uint nxt = floatBitsToUint(uintBitsToFloat(cur) + val);\n\
                 uint prev = atomicCompSwap(d_v_bits[idx], cur, nxt);\n\
                 if (prev == cur) break;\n\
                 cur = prev;\n\
             }}\n\
         }}\n\
         void main() {{\n\
             const bool kCausal = {causal_lit};\n\
             const uint kDefaultWin = {sw}u;\n\
             uint q_pos = gl_WorkGroupID.x;\n\
             uint qh = gl_WorkGroupID.y;\n\
             uint b = gl_WorkGroupID.z;\n\
             if (b >= pc.batch || q_pos >= pc.seq_len || qh >= pc.num_q_heads) return;\n\
             uint D = pc.head_dim;\n\
             uint tid = gl_LocalInvocationID.x;\n\
             bool is_active = tid < D;\n\
             uint kvh = qh / (pc.num_q_heads / pc.num_kv_heads);\n\
             uint q_off = ((b * pc.seq_len + q_pos) * pc.num_q_heads + qh) * D;\n\
             float qv = is_active ? q[q_off + tid] : 0.0;\n\
             float dov = is_active ? d_out[q_off + tid] : 0.0;\n\
             float ov = is_active ? fwd_out[q_off + tid] : 0.0;\n\
             float scale = inversesqrt(float(D));\n\
             if (is_active) s_red[tid] = dov * ov;\n\
             barrier();\n\
             float d_scalar = 0.0;\n\
             for (uint i = 0u; i < D; ++i) d_scalar += s_red[i];\n\
             uint k_end = kCausal ? (q_pos + 1u) : pc.seq_len;\n\
             uint win = pc.sliding_window > 0u ? pc.sliding_window : kDefaultWin;\n\
             uint k_start = (win > 0u && k_end > win) ? (k_end - win) : 0u;\n\
             float max_s = -1e30;\n\
             for (uint kp = k_start; kp < k_end; ++kp) {{\n\
                 uint kv_off = ((b * pc.seq_len + kp) * pc.num_kv_heads + kvh) * D;\n\
                 if (is_active) s_red[tid] = qv * k[kv_off + tid];\n\
                 barrier();\n\
                 float dot = 0.0; for (uint i = 0u; i < D; ++i) dot += s_red[i];\n\
                 max_s = max(max_s, dot * scale);\n\
             }}\n\
             float sum_exp = 0.0;\n\
             for (uint kp = k_start; kp < k_end; ++kp) {{\n\
                 uint kv_off = ((b * pc.seq_len + kp) * pc.num_kv_heads + kvh) * D;\n\
                 if (is_active) s_red[tid] = qv * k[kv_off + tid];\n\
                 barrier();\n\
                 float dot = 0.0; for (uint i = 0u; i < D; ++i) dot += s_red[i];\n\
                 sum_exp += exp(dot * scale - max_s);\n\
             }}\n\
             float dq_acc = 0.0;\n\
             for (uint kp = k_start; kp < k_end; ++kp) {{\n\
                 uint kv_off = ((b * pc.seq_len + kp) * pc.num_kv_heads + kvh) * D;\n\
                 float kv_k = is_active ? k[kv_off + tid] : 0.0;\n\
                 float kv_v = is_active ? v[kv_off + tid] : 0.0;\n\
                 if (is_active) s_red[tid] = qv * kv_k;\n\
                 barrier();\n\
                 float dot = 0.0; for (uint i = 0u; i < D; ++i) dot += s_red[i];\n\
                 float prob = exp(dot * scale - max_s) / sum_exp;\n\
                 if (is_active) s_red[tid] = dov * kv_v;\n\
                 barrier();\n\
                 float dp = 0.0; for (uint i = 0u; i < D; ++i) dp += s_red[i];\n\
                 float ds = prob * (dp - d_scalar) * scale;\n\
                 if (is_active) {{\n\
                     dq_acc += ds * kv_k;\n\
                     atomicAddDK(kv_off + tid, ds * qv);\n\
                     atomicAddDV(kv_off + tid, prob * dov);\n\
                 }}\n\
             }}\n\
             if (is_active) d_q[q_off + tid] = dq_acc;\n\
         }}"
    );
    [1, num_q_heads as u32, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::AdamWStep fields for Vulkan GLSL codegen."
)]
fn emit_adamw_step(
    out: &mut String,
    num_elems: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    program: &KernelProgram,
) -> [u32; 3] {
    emit_common_preamble(out, program, &[]);
    let threads = program.schedule.block_threads.max(1);
    let _ = writeln!(
        out,
        "layout(std430, set = 0, binding = 0) buffer ParamData {{ float param[]; }};\n\
         layout(std430, set = 0, binding = 1) readonly buffer GradData {{ float grad[]; }};\n\
         layout(std430, set = 0, binding = 2) buffer ExpAvgData {{ float exp_avg[]; }};\n\
         layout(std430, set = 0, binding = 3) buffer ExpAvgSqData {{ float exp_avg_sq[]; }};\n\
         layout(push_constant) uniform Push {{\n\
             uint num_elems;\n\
             float lr;\n\
             float beta1;\n\
             float beta2;\n\
             float eps;\n\
             float weight_decay;\n\
             float inv_bc1;\n\
             float inv_bc2;\n\
         }} pc;\n\
         void main() {{\n\
             const float kDefLr = {lr:?};\n\
             const float kDefB1 = {beta1:?};\n\
             const float kDefB2 = {beta2:?};\n\
             const float kDefEps = {eps:?};\n\
             const float kDefWd = {weight_decay:?};\n\
             uint gid = gl_GlobalInvocationID.x;\n\
             if (gid >= pc.num_elems) return;\n\
             float lr_v = pc.lr >= 0.0 ? pc.lr : kDefLr;\n\
             float b1 = pc.beta1 > 0.0 ? pc.beta1 : kDefB1;\n\
             float b2 = pc.beta2 > 0.0 ? pc.beta2 : kDefB2;\n\
             float eps_v = pc.eps > 0.0 ? pc.eps : kDefEps;\n\
             float wd = pc.weight_decay >= 0.0 ? pc.weight_decay : kDefWd;\n\
             float w = param[gid], g = grad[gid];\n\
             float m = b1 * exp_avg[gid] + (1.0 - b1) * g;\n\
             float v = b2 * exp_avg_sq[gid] + (1.0 - b2) * g * g;\n\
             float m_hat = m * pc.inv_bc1;\n\
             float v_hat = v * pc.inv_bc2;\n\
             param[gid] = w * (1.0 - lr_v * wd) - lr_v * m_hat / (sqrt(v_hat) + eps_v);\n\
             exp_avg[gid] = m;\n\
             exp_avg_sq[gid] = v;\n\
         }}"
    );
    [(num_elems as u32).div_ceil(threads).max(1), 1, 1]
}

fn glsl_pointwise_expr(op: PointwiseOp, args: &[String]) -> String {
    match op {
        PointwiseOp::Neg => format!("(-{})", args[0]),
        PointwiseOp::Abs => format!("abs({})", args[0]),
        PointwiseOp::Exp => format!("exp({})", args[0]),
        PointwiseOp::Log => format!("log({})", args[0]),
        PointwiseOp::Sqrt => format!("sqrt({})", args[0]),
        PointwiseOp::Rsqrt => format!("inversesqrt({})", args[0]),
        PointwiseOp::Sin => format!("sin({})", args[0]),
        PointwiseOp::Cos => format!("cos({})", args[0]),
        PointwiseOp::Tanh => format!("tanh({})", args[0]),
        PointwiseOp::Sigmoid => format!("(1.0 / (1.0 + exp(-{})))", args[0]),
        PointwiseOp::Relu => format!("max({}, 0.0)", args[0]),
        PointwiseOp::Relu2 => format!("(max({a}, 0.0) * max({a}, 0.0))", a = args[0]),
        PointwiseOp::Silu => format!("({a} / (1.0 + exp(-{a})))", a = args[0]),
        PointwiseOp::Gelu => format!(
            "(0.5 * {a} * (1.0 + tanh(0.7978845608 * ({a} + 0.044715 * {a} * {a} * {a}))))",
            a = args[0]
        ),
        PointwiseOp::Square => format!("({a} * {a})", a = args[0]),
        PointwiseOp::Recip => format!("(1.0 / {})", args[0]),
        PointwiseOp::Scale(c) => format!("({} * {c:?})", args[0]),
        PointwiseOp::AddScalar(c) => format!("({} + {c:?})", args[0]),
        PointwiseOp::Clamp { min, max } => format!("clamp({}, {min:?}, {max:?})", args[0]),
        PointwiseOp::LeakyRelu(alpha) => {
            format!("({a} >= 0.0 ? {a} : ({a} * {alpha:?}))", a = args[0])
        }
        PointwiseOp::Cast(_) => args[0].clone(),
        PointwiseOp::Add => format!("({} + {})", args[0], args[1]),
        PointwiseOp::Sub => format!("({} - {})", args[0], args[1]),
        PointwiseOp::Mul => format!("({} * {})", args[0], args[1]),
        PointwiseOp::Div => format!("({} / {})", args[0], args[1]),
        PointwiseOp::Max => format!("max({}, {})", args[0], args[1]),
        PointwiseOp::Min => format!("min({}, {})", args[0], args[1]),
        PointwiseOp::Pow => format!("pow({}, {})", args[0], args[1]),
        PointwiseOp::Where => format!("({} != 0.0 ? {} : {})", args[0], args[1], args[2]),
    }
}

fn emit_fused_elementwise(
    out: &mut String,
    num_inputs: usize,
    steps: &[PointwiseStep],
    output_steps: &[usize],
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let _ = writeln!(
        out,
        "#version 460\nlayout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;"
    );
    let mut binding = 0usize;
    for i in 0..num_inputs {
        let _ = writeln!(
            out,
            "layout(set = 0, binding = {binding}) readonly buffer In{i} {{ float in_{i}[]; }};"
        );
        binding += 1;
    }
    for o in 0..output_steps.len() {
        let _ = writeln!(
            out,
            "layout(set = 0, binding = {binding}) buffer Out{o} {{ float out_{o}[]; }};"
        );
        binding += 1;
    }
    let _ = writeln!(
        out,
        "layout(push_constant) uniform PC {{ uint num_elems; }} pc;"
    );
    let _ = writeln!(
        out,
        "void main() {{\n    uint idx = gl_GlobalInvocationID.x;\n    if (idx >= pc.num_elems) return;"
    );
    for i in 0..num_inputs {
        let _ = writeln!(out, "    float v{i} = in_{i}[idx];");
    }
    for (si, step) in steps.iter().enumerate() {
        let vid = num_inputs + si;
        let arg_names: Vec<String> = step.args.iter().map(|&a| format!("v{a}")).collect();
        let expr = glsl_pointwise_expr(step.op, &arg_names);
        let _ = writeln!(out, "    float v{vid} = {expr};");
    }
    for (oi, &ostep) in output_steps.iter().enumerate() {
        let vid = num_inputs + ostep;
        let _ = writeln!(out, "    out_{oi}[idx] = v{vid};");
    }
    let _ = writeln!(out, "}}");
    [64, 1, 1]
}

fn emit_embed_lookup(
    out: &mut String,
    vocab_size: usize,
    hidden: usize,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let _ = writeln!(
        out,
        "layout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;\n\
         layout(set = 0, binding = 0) readonly buffer Toks {{ uint token_ids[]; }};\n\
         layout(set = 0, binding = 1) readonly buffer Weights {{ float weight[]; }};\n\
         layout(set = 0, binding = 2) buffer Out {{ float out_buf[]; }};\n\
         layout(push_constant) uniform PC {{ uint num_tokens; uint hidden; uint vocab_size; }} pc;\n\
         void main() {{\n\
             const uint kV = {vocab_size}u; const uint kH = {hidden}u;\n\
             uint row = gl_WorkGroupID.x;\n\
             if (row >= pc.num_tokens) return;\n\
             uint tok = token_ids[row];\n\
             if (tok >= (pc.vocab_size > 0u ? pc.vocab_size : kV)) return;\n\
             uint h = pc.hidden > 0u ? pc.hidden : kH;\n\
             for (uint d = gl_LocalInvocationID.x; d < h; d += {threads}u) {{\n\
                 out_buf[row * h + d] = weight[tok * h + d];\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_embed_bwd(
    out: &mut String,
    vocab_size: usize,
    hidden: usize,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let _ = writeln!(
        out,
        "layout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;\n\
         layout(set = 0, binding = 0) readonly buffer Dout {{ float d_out[]; }};\n\
         layout(set = 0, binding = 1) readonly buffer Toks {{ uint token_ids[]; }};\n\
         layout(set = 0, binding = 2) buffer Dw {{ uint d_weight_bits[]; }};\n\
         layout(push_constant) uniform PC {{ uint num_tokens; uint hidden; uint vocab_size; }} pc;\n\
         void atomicAddF(uint idx, float val) {{\n\
             uint old = d_weight_bits[idx];\n\
             while (true) {{\n\
                 uint next = floatBitsToUint(uintBitsToFloat(old) + val);\n\
                 uint prev = atomicCompSwap(d_weight_bits[idx], old, next);\n\
                 if (prev == old) break;\n\
                 old = prev;\n\
             }}\n\
         }}\n\
         void main() {{\n\
             const uint kV = {vocab_size}u; const uint kH = {hidden}u;\n\
             uint row = gl_WorkGroupID.x;\n\
             if (row >= pc.num_tokens) return;\n\
             uint tok = token_ids[row];\n\
             if (tok >= (pc.vocab_size > 0u ? pc.vocab_size : kV)) return;\n\
             uint h = pc.hidden > 0u ? pc.hidden : kH;\n\
             for (uint d = gl_LocalInvocationID.x; d < h; d += {threads}u) {{\n\
                 atomicAddF(tok * h + d, d_out[row * h + d]);\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_grad_clip_norm(
    out: &mut String,
    num_elems: usize,
    max_norm: f32,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let _ = writeln!(
        out,
        "layout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;\n\
         layout(set = 0, binding = 0) readonly buffer Grad {{ float grad[]; }};\n\
         layout(set = 0, binding = 1) buffer OutGrad {{ float out_grad[]; }};\n\
         layout(set = 0, binding = 2) readonly buffer NormSq {{ float norm_sq_acc[]; }};\n\
         layout(push_constant) uniform PC {{ uint num_elems; float max_norm; }} pc;\n\
         void main() {{\n\
             const float kMaxNorm = {max_norm:?};\n\
             uint gid = gl_GlobalInvocationID.x;\n\
             if (gid >= pc.num_elems) return;\n\
             float mn = pc.max_norm > 0.0 ? pc.max_norm : kMaxNorm;\n\
             float norm = sqrt(max(norm_sq_acc[0], 0.0));\n\
             float scale = (norm > mn && norm > 1e-6) ? (mn / (norm + 1e-6)) : 1.0;\n\
             out_grad[gid] = grad[gid] * scale;\n\
         }}"
    );
    [(num_elems as u32).div_ceil(threads).max(1), 1, 1]
}

fn emit_layer_norm(
    out: &mut String,
    hidden: usize,
    eps: f32,
    has_bias: bool,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let (b_buf, o_bind, b_add) = if has_bias {
        (
            "layout(set = 0, binding = 2) readonly buffer Bias { float bias[]; };\n",
            3,
            " + bias[d]",
        )
    } else {
        ("", 2, "")
    };
    let _ = writeln!(
        out,
        "layout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;\n\
         layout(set = 0, binding = 0) readonly buffer InX {{ float x[]; }};\n\
         layout(set = 0, binding = 1) readonly buffer Weight {{ float weight[]; }};\n\
         {b_buf}layout(set = 0, binding = {o_bind}) buffer Out {{ float out_buf[]; }};\n\
         layout(push_constant) uniform PC {{ uint num_rows; uint hidden; float eps; }} pc;\n\
         shared float sm_s[{threads}];\n\
         shared float sm_q[{threads}];\n\
         void main() {{\n\
             const uint kH = {hidden}u; const float kEps = {eps:?};\n\
             uint row = gl_WorkGroupID.x; uint tid = gl_LocalInvocationID.x;\n\
             if (row >= pc.num_rows) return;\n\
             uint h = pc.hidden > 0u ? pc.hidden : kH;\n\
             float e = pc.eps > 0.0 ? pc.eps : kEps;\n\
             float s = 0.0, q = 0.0;\n\
             for (uint d = tid; d < h; d += {threads}u) {{ float v = x[row * h + d]; s += v; q += v * v; }}\n\
             sm_s[tid] = s; sm_q[tid] = q; barrier();\n\
             for (uint st = {threads}u >> 1; st > 0u; st >>= 1) {{\n\
                 if (tid < st) {{ sm_s[tid] += sm_s[tid + st]; sm_q[tid] += sm_q[tid + st]; }}\n\
                 barrier();\n\
             }}\n\
             float inv_h = 1.0 / float(h);\n\
             float mean = sm_s[0] * inv_h;\n\
             float inv = inversesqrt(max(sm_q[0] * inv_h - mean * mean, 0.0) + e);\n\
             for (uint d = tid; d < h; d += {threads}u) {{\n\
                 out_buf[row * h + d] = (x[row * h + d] - mean) * inv * weight[d]{b_add};\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_layer_norm_bwd(
    out: &mut String,
    hidden: usize,
    eps: f32,
    has_bias: bool,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let _ = has_bias;
    let _ = writeln!(
        out,
        "layout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;\n\
         layout(set = 0, binding = 0) readonly buffer Dy {{ float d_y[]; }};\n\
         layout(set = 0, binding = 1) readonly buffer InX {{ float x[]; }};\n\
         layout(set = 0, binding = 2) readonly buffer Weight {{ float weight[]; }};\n\
         layout(set = 0, binding = 3) buffer Dx {{ float d_x[]; }};\n\
         layout(push_constant) uniform PC {{ uint num_rows; uint hidden; float eps; }} pc;\n\
         shared float sm_a[{threads}];\n\
         shared float sm_b[{threads}];\n\
         void main() {{\n\
             const uint kH = {hidden}u; const float kEps = {eps:?};\n\
             uint row = gl_WorkGroupID.x; uint tid = gl_LocalInvocationID.x;\n\
             if (row >= pc.num_rows) return;\n\
             uint h = pc.hidden > 0u ? pc.hidden : kH;\n\
             float e = pc.eps > 0.0 ? pc.eps : kEps;\n\
             float s = 0.0, q = 0.0;\n\
             for (uint d = tid; d < h; d += {threads}u) {{ float v = x[row * h + d]; s += v; q += v * v; }}\n\
             sm_a[tid] = s; sm_b[tid] = q; barrier();\n\
             for (uint st = {threads}u >> 1; st > 0u; st >>= 1) {{\n\
                 if (tid < st) {{ sm_a[tid] += sm_a[tid + st]; sm_b[tid] += sm_b[tid + st]; }}\n\
                 barrier();\n\
             }}\n\
             float inv_h = 1.0 / float(h);\n\
             float mean = sm_a[0] * inv_h;\n\
             float inv = inversesqrt(max(sm_b[0] * inv_h - mean * mean, 0.0) + e);\n\
             float s1 = 0.0, s2 = 0.0;\n\
             for (uint d = tid; d < h; d += {threads}u) {{\n\
                 float xh = (x[row * h + d] - mean) * inv;\n\
                 float dyw = d_y[row * h + d] * weight[d];\n\
                 s1 += dyw; s2 += dyw * xh;\n\
             }}\n\
             sm_a[tid] = s1; sm_b[tid] = s2; barrier();\n\
             for (uint st = {threads}u >> 1; st > 0u; st >>= 1) {{\n\
                 if (tid < st) {{ sm_a[tid] += sm_a[tid + st]; sm_b[tid] += sm_b[tid + st]; }}\n\
                 barrier();\n\
             }}\n\
             float m1 = sm_a[0] * inv_h, m2 = sm_b[0] * inv_h;\n\
             for (uint d = tid; d < h; d += {threads}u) {{\n\
                 float xh = (x[row * h + d] - mean) * inv;\n\
                 d_x[row * h + d] = inv * (d_y[row * h + d] * weight[d] - m1 - xh * m2);\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_quantize_mxfp8(out: &mut String, cols: usize, program: &KernelProgram) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let _ = writeln!(
        out,
        "layout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;\n\
         layout(std430, binding = 0) readonly buffer InX {{ float x[]; }};\n\
         layout(std430, binding = 1) writeonly buffer OutQ {{ uint out_q[]; }};\n\
         layout(std430, binding = 2) writeonly buffer OutS {{ uint out_scales[]; }};\n\
         layout(push_constant) uniform PC {{ int rows; int cols; }};\n\
         void main() {{\n\
             uint blk = gl_GlobalInvocationID.x;\n\
             uint total_blocks = uint(rows * cols) / 32u;\n\
             if (blk >= total_blocks) return;\n\
             float amax = 0.0;\n\
             for (uint i = 0u; i < 32u; ++i) amax = max(amax, abs(x[blk * 32u + i]));\n\
             float scaled = max(amax / 448.0, 1.17549435e-38);\n\
             uint bits = floatBitsToUint(scaled);\n\
             uint exp_u = (bits >> 23u) & 0xffu;\n\
             if ((bits & 0x7fffffu) != 0u && exp_u < 254u) exp_u += 1u;\n\
             out_scales[blk] = exp_u;\n\
             float inv_sc = 1.0 / uintBitsToFloat(exp_u == 0u ? 0x00400000u : (exp_u << 23u));\n\
             for (uint i = 0u; i < 32u; ++i) out_q[blk * 32u + i] = uint(clamp(round(x[blk * 32u + i] * inv_sc), -128.0, 127.0) + 128.0);\n\
         }}"
    );
    let _ = cols;
    [1, 1, 1]
}

fn emit_softmax(
    out: &mut String,
    cols: usize,
    backward: bool,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    if backward {
        let _ = writeln!(
            out,
            "layout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;\n\
             layout(set = 0, binding = 0) readonly buffer Dy {{ float d_y[]; }};\n\
             layout(set = 0, binding = 1) readonly buffer InY {{ float y[]; }};\n\
             layout(set = 0, binding = 2) buffer Dx {{ float d_x[]; }};\n\
             layout(push_constant) uniform PC {{ uint num_rows; uint cols; }} pc;\n\
             shared float sm[{threads}];\n\
             void main() {{\n\
                 const uint kC = {cols}u;\n\
                 uint row = gl_WorkGroupID.x; uint tid = gl_LocalInvocationID.x;\n\
                 if (row >= pc.num_rows) return;\n\
                 uint cmax = pc.cols > 0u ? pc.cols : kC;\n\
                 float dot = 0.0;\n\
                 for (uint c = tid; c < cmax; c += {threads}u) dot += d_y[row * cmax + c] * y[row * cmax + c];\n\
                 sm[tid] = dot; barrier();\n\
                 for (uint st = {threads}u >> 1; st > 0u; st >>= 1) {{\n\
                     if (tid < st) sm[tid] += sm[tid + st];\n\
                     barrier();\n\
                 }}\n\
                 float rd = sm[0];\n\
                 for (uint c = tid; c < cmax; c += {threads}u) d_x[row * cmax + c] = y[row * cmax + c] * (d_y[row * cmax + c] - rd);\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "layout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;\n\
             layout(set = 0, binding = 0) readonly buffer InX {{ float x[]; }};\n\
             layout(set = 0, binding = 1) buffer Out {{ float out_buf[]; }};\n\
             layout(push_constant) uniform PC {{ uint num_rows; uint cols; }} pc;\n\
             shared float sm[{threads}];\n\
             void main() {{\n\
                 const uint kC = {cols}u;\n\
                 uint row = gl_WorkGroupID.x; uint tid = gl_LocalInvocationID.x;\n\
                 if (row >= pc.num_rows) return;\n\
                 uint cmax = pc.cols > 0u ? pc.cols : kC;\n\
                 float mx = -3.402823466e+38;\n\
                 for (uint c = tid; c < cmax; c += {threads}u) mx = max(mx, x[row * cmax + c]);\n\
                 sm[tid] = mx; barrier();\n\
                 for (uint st = {threads}u >> 1; st > 0u; st >>= 1) {{\n\
                     if (tid < st) sm[tid] = max(sm[tid], sm[tid + st]);\n\
                     barrier();\n\
                 }}\n\
                 float rmax = sm[0];\n\
                 float denom = 0.0;\n\
                 for (uint c = tid; c < cmax; c += {threads}u) denom += exp(x[row * cmax + c] - rmax);\n\
                 sm[tid] = denom; barrier();\n\
                 for (uint st = {threads}u >> 1; st > 0u; st >>= 1) {{\n\
                     if (tid < st) sm[tid] += sm[tid + st];\n\
                     barrier();\n\
                 }}\n\
                 float inv = 1.0 / max(sm[0], 1e-30);\n\
                 for (uint c = tid; c < cmax; c += {threads}u) out_buf[row * cmax + c] = exp(x[row * cmax + c] - rmax) * inv;\n\
             }}"
        );
    }
    [1, 1, 1]
}

/// Escapes GLSL reserved keywords (`out`, `in`, `shared`, `buffer`, `sample`) for SSBO member names.
fn sanitize_glsl_ident(name: &str) -> String {
    match name {
        "out" => "out_buf".to_owned(),
        "in" => "in_buf".to_owned(),
        "shared" => "shared_buf".to_owned(),
        "buffer" => "buf_data".to_owned(),
        "sample" => "sample_buf".to_owned(),
        "packed" => "packed_buf".to_owned(),
        other => other.replace("__", "_t_"),
    }
}

#[expect(
    clippy::too_many_lines,
    clippy::items_after_statements,
    reason = "Vulkan GLSL 4.60 compute shader lowering for composable TileProgramSpec."
)]
fn emit_tile_program_vulkan(
    out: &mut String,
    spec: &crate::dsl::tile_ir::TileProgramSpec,
    program: &KernelProgram,
) -> [u32; 3] {
    use std::collections::{BTreeMap, BTreeSet};

    use crate::dsl::tile_ir::{
        IndexExpr, TileBinaryOp, TileDomain, TileExpr, TileParam, TileReduceKind, TileStmt,
        TileStoreOp, TileUnaryOp,
    };

    let lowered = spec.lowered_form();
    let spec = &lowered;

    let mut need_16bit = false;
    let mut need_8bit = false;
    let mut buf_encs: BTreeMap<String, QuantEncoding> = BTreeMap::new();
    for p in &spec.params {
        if let TileParam::Buffer { name, encoding, .. } = p {
            buf_encs.insert(name.clone(), *encoding);
            if matches!(
                encoding,
                QuantEncoding::Bf16 | QuantEncoding::F16 | QuantEncoding::U16
            ) {
                need_16bit = true;
            }
            if matches!(encoding, QuantEncoding::U8 | QuantEncoding::Int8) {
                need_8bit = true;
            }
        }
    }
    let mut extra_exts: Vec<&str> = Vec::new();
    if need_16bit {
        extra_exts.push("GL_EXT_shader_16bit_storage");
        extra_exts.push("GL_EXT_shader_explicit_arithmetic_types_int16");
    }
    if need_8bit {
        extra_exts.push("GL_EXT_shader_8bit_storage");
        extra_exts.push("GL_EXT_shader_explicit_arithmetic_types_int8");
    }

    emit_common_preamble(out, program, &extra_exts);
    let threads = program.schedule.block_threads.max(32);

    if need_16bit {
        let _ = writeln!(
            out,
            "float tp_bf16_to_f32(uint16_t b) {{ return uintBitsToFloat(uint(b) << 16u); }}\n\
             uint16_t tp_f32_to_bf16(float v) {{\n\
                 uint u = floatBitsToUint(v);\n\
                 if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return uint16_t((u >> 16u) | 0x0040u);\n\
                 uint lsb = (u >> 16u) & 1u;\n\
                 return uint16_t((u + 0x7FFFu + lsb) >> 16u);\n\
             }}"
        );
    }

    let mut binding = 0usize;
    let mut scalar_fields = Vec::new();
    let mut scalar_names = BTreeSet::new();
    for p in &spec.params {
        match p {
            TileParam::Buffer {
                name,
                encoding,
                read_only,
                ..
            } => {
                let qual = if *read_only {
                    "readonly buffer"
                } else {
                    "buffer"
                };
                let bty = match encoding {
                    QuantEncoding::Bf16 | QuantEncoding::F16 | QuantEncoding::U16 => "uint16_t",
                    QuantEncoding::U8 => "uint8_t",
                    QuantEncoding::Int8 => "int8_t",
                    QuantEncoding::I32 => "int",
                    QuantEncoding::U32 => "uint",
                    _ => "float",
                };
                let sname = sanitize_glsl_ident(name);
                let _ = writeln!(
                    out,
                    "layout(std430, set = 0, binding = {binding}) {qual} Buf_{binding} {{ {bty} {sname}[]; }};"
                );
                binding += 1;
            }
            TileParam::Scalar { name, encoding } => {
                let gty = match encoding {
                    QuantEncoding::F32 | QuantEncoding::F64 => "float",
                    QuantEncoding::U32 | QuantEncoding::U64 => "uint",
                    _ => "int",
                };
                let sname = sanitize_glsl_ident(name);
                scalar_fields.push(format!("{gty} {sname};"));
                scalar_names.insert(name.clone());
            }
        }
    }
    if !scalar_fields.is_empty() {
        let _ = writeln!(
            out,
            "layout(push_constant) uniform Params {{ {} }} pc;",
            scalar_fields.join(" ")
        );
    }
    if spec.has_reduction() {
        let _ = writeln!(out, "shared float tile_red[{threads}];");
    }

    fn glsl_load_buf(buf: &str, enc: QuantEncoding, idx: &str) -> String {
        let sb = sanitize_glsl_ident(buf);
        match enc {
            QuantEncoding::Bf16 => format!("tp_bf16_to_f32({sb}[{idx}])"),
            QuantEncoding::F32 => format!("{sb}[{idx}]"),
            QuantEncoding::U8 | QuantEncoding::U16 | QuantEncoding::U32 => {
                format!("float(uint({sb}[{idx}]))")
            }
            QuantEncoding::Int8 | QuantEncoding::I32 => format!("float(int({sb}[{idx}]))"),
            _ => format!("float({sb}[{idx}])"),
        }
    }

    fn glsl_encode_buf(val: &str, enc: QuantEncoding) -> String {
        match enc {
            QuantEncoding::Bf16 => format!("tp_f32_to_bf16({val})"),
            QuantEncoding::U8 => format!("uint8_t(clamp({val}, 0.0, 255.0) + 0.5)"),
            QuantEncoding::Int8 => format!("int8_t(clamp({val}, -128.0, 127.0))"),
            QuantEncoding::U16 => format!("uint16_t({val})"),
            QuantEncoding::U32 => format!("uint({val})"),
            QuantEncoding::I32 => format!("int({val})"),
            _ => val.to_owned(),
        }
    }

    fn glsl_cond(
        cond: &crate::dsl::tile_ir::IndexCond,
        scalars: &BTreeSet<String>,
        elem_name: &str,
    ) -> String {
        use crate::dsl::tile_ir::IndexCond;
        match cond {
            IndexCond::NonNull(_) => "true".to_owned(),
            IndexCond::Cmp { op, lhs, rhs } => format!(
                "({} {} {})",
                glsl_idx(lhs, scalars, elem_name),
                op.as_str(),
                glsl_idx(rhs, scalars, elem_name)
            ),
            IndexCond::And(a, b) => format!(
                "({} && {})",
                glsl_cond(a, scalars, elem_name),
                glsl_cond(b, scalars, elem_name)
            ),
            IndexCond::Or(a, b) => format!(
                "({} || {})",
                glsl_cond(a, scalars, elem_name),
                glsl_cond(b, scalars, elem_name)
            ),
        }
    }

    fn glsl_idx(expr: &IndexExpr, scalars: &BTreeSet<String>, elem_name: &str) -> String {
        match expr {
            IndexExpr::Const(v) => format!("{v}"),
            IndexExpr::Param(n) => {
                let s = sanitize_glsl_ident(n);
                if scalars.contains(n) {
                    format!("int(pc.{s})")
                } else {
                    format!("int({s})")
                }
            }
            IndexExpr::GridRows => "int(gl_NumWorkGroups.x)".to_owned(),
            IndexExpr::GridGroups => "int(gl_NumWorkGroups.y)".to_owned(),
            IndexExpr::Row => "row".to_owned(),
            IndexExpr::Group => "grp".to_owned(),
            IndexExpr::Elem => elem_name.to_owned(),
            IndexExpr::LoopVar(n) => sanitize_glsl_ident(n),
            IndexExpr::LoadInt { buf, index } => {
                let sb = sanitize_glsl_ident(buf);
                format!("int({sb}[{}])", glsl_idx(index, scalars, elem_name))
            }
            IndexExpr::LoadPtrInt { .. } => "0".to_owned(),
            IndexExpr::Select {
                cond,
                then_val,
                else_val,
            } => format!(
                "({} ? {} : {})",
                glsl_cond(cond, scalars, elem_name),
                glsl_idx(then_val, scalars, elem_name),
                glsl_idx(else_val, scalars, elem_name)
            ),
            IndexExpr::Add(a, b) => format!(
                "({} + {})",
                glsl_idx(a, scalars, elem_name),
                glsl_idx(b, scalars, elem_name)
            ),
            IndexExpr::Sub(a, b) => format!(
                "({} - {})",
                glsl_idx(a, scalars, elem_name),
                glsl_idx(b, scalars, elem_name)
            ),
            IndexExpr::Mul(a, b) => format!(
                "({} * {})",
                glsl_idx(a, scalars, elem_name),
                glsl_idx(b, scalars, elem_name)
            ),
            IndexExpr::Div(a, b) => format!(
                "({} / {})",
                glsl_idx(a, scalars, elem_name),
                glsl_idx(b, scalars, elem_name)
            ),
            IndexExpr::Mod(a, b) => format!(
                "({} % {})",
                glsl_idx(a, scalars, elem_name),
                glsl_idx(b, scalars, elem_name)
            ),
        }
    }

    fn glsl_expr(
        expr: &TileExpr,
        scalars: &BTreeSet<String>,
        buf_encs: &BTreeMap<String, QuantEncoding>,
        elem_name: &str,
    ) -> String {
        match expr {
            TileExpr::LoadTile { buf, base } => {
                let enc = buf_encs.get(buf).copied().unwrap_or(QuantEncoding::F32);
                let idx = format!("({}) + ({elem_name})", glsl_idx(base, scalars, elem_name));
                glsl_load_buf(buf, enc, &idx)
            }
            TileExpr::LoadPtrTile { .. }
            | TileExpr::Reduce { .. }
            | TileExpr::Mean(_)
            | TileExpr::Fwht256(_)
            | TileExpr::Macro { .. } => "0.0".to_owned(),
            TileExpr::LoadScalar { buf, index }
            | TileExpr::LoadScalarOpt {
                buf,
                index,
                default: _,
            } => {
                let enc = buf_encs.get(buf).copied().unwrap_or(QuantEncoding::F32);
                let idx = glsl_idx(index, scalars, elem_name);
                glsl_load_buf(buf, enc, &idx)
            }
            TileExpr::Select {
                cond,
                then_val,
                else_val,
            } => format!(
                "(({}) != 0.0 ? ({}) : ({}))",
                glsl_expr(cond, scalars, buf_encs, elem_name),
                glsl_expr(then_val, scalars, buf_encs, elem_name),
                glsl_expr(else_val, scalars, buf_encs, elem_name)
            ),
            TileExpr::Param(n) => {
                let s = sanitize_glsl_ident(n);
                if scalars.contains(n) {
                    format!("float(pc.{s})")
                } else {
                    format!("float({s})")
                }
            }
            TileExpr::Var(n) => sanitize_glsl_ident(n),
            TileExpr::ConstF32(v) => {
                if v.fract() == 0.0 && v.abs() < 1e7 {
                    format!("{v:.1}")
                } else {
                    format!("{v:.8e}")
                }
            }
            TileExpr::ConstI32(v) => format!("{v}.0"),
            TileExpr::IndexAsF32(idx) => format!("float({})", glsl_idx(idx, scalars, elem_name)),
            TileExpr::Unary { op, operand } => {
                let x = glsl_expr(operand, scalars, buf_encs, elem_name);
                match op {
                    TileUnaryOp::Neg => format!("(-({x}))"),
                    TileUnaryOp::Abs => format!("abs({x})"),
                    TileUnaryOp::Sqrt => format!("sqrt({x})"),
                    TileUnaryOp::Rsqrt => format!("inversesqrt({x})"),
                    TileUnaryOp::Exp => format!("exp({x})"),
                    TileUnaryOp::Sigmoid => format!("(1.0 / (1.0 + exp(-({x}))))"),
                    TileUnaryOp::Silu => format!("(({x}) / (1.0 + exp(-({x}))))"),
                    TileUnaryOp::Tanh => format!("tanh({x})"),
                    TileUnaryOp::GeluTanh | TileUnaryOp::GeluErf => {
                        format!(
                            "(0.5 * ({x}) * (1.0 + tanh(0.79788456 * (({x}) + 0.044715 * ({x}) * ({x}) * ({x})))))"
                        )
                    }
                    TileUnaryOp::Log => format!("log({x})"),
                    TileUnaryOp::Relu2 => format!("(max(({x}), 0.0) * max(({x}), 0.0))"),
                    TileUnaryOp::Sign => format!("sign({x})"),
                    TileUnaryOp::RoundTo(QuantEncoding::Bf16) => {
                        format!("tp_bf16_to_f32(tp_f32_to_bf16({x}))")
                    }
                    TileUnaryOp::RoundTo(_) => x,
                }
            }
            TileExpr::Binary { op, lhs, rhs } => {
                let a = glsl_expr(lhs, scalars, buf_encs, elem_name);
                let b = glsl_expr(rhs, scalars, buf_encs, elem_name);
                match op {
                    TileBinaryOp::Add => format!("({a} + {b})"),
                    TileBinaryOp::Sub => format!("({a} - {b})"),
                    TileBinaryOp::Mul => format!("({a} * {b})"),
                    TileBinaryOp::Div => format!("({a} / {b})"),
                    TileBinaryOp::Max => format!("max({a}, {b})"),
                    TileBinaryOp::Min => format!("min({a}, {b})"),
                }
            }
            TileExpr::Fma { a, b, c } => format!(
                "fma({}, {}, {})",
                glsl_expr(a, scalars, buf_encs, elem_name),
                glsl_expr(b, scalars, buf_encs, elem_name),
                glsl_expr(c, scalars, buf_encs, elem_name)
            ),
        }
    }

    fn extract_vk_reds(
        expr: &TileExpr,
        out_reds: &mut Vec<(usize, TileReduceKind, bool, TileExpr)>,
        next_id: &mut usize,
    ) -> TileExpr {
        match expr {
            TileExpr::Reduce { kind, expr: inner } => {
                let id = *next_id;
                *next_id += 1;
                out_reds.push((id, *kind, false, (**inner).clone()));
                TileExpr::Var(format!("_red_{id}"))
            }
            TileExpr::Mean(inner) => {
                let id = *next_id;
                *next_id += 1;
                out_reds.push((id, TileReduceKind::Sum, true, (**inner).clone()));
                TileExpr::Var(format!("_red_{id}"))
            }
            TileExpr::Fwht256(inner) => {
                TileExpr::fwht256(extract_vk_reds(inner, out_reds, next_id))
            }
            TileExpr::Unary { op, operand } => TileExpr::Unary {
                op: *op,
                operand: Box::new(extract_vk_reds(operand, out_reds, next_id)),
            },
            TileExpr::Binary { op, lhs, rhs } => TileExpr::Binary {
                op: *op,
                lhs: Box::new(extract_vk_reds(lhs, out_reds, next_id)),
                rhs: Box::new(extract_vk_reds(rhs, out_reds, next_id)),
            },
            TileExpr::Fma { a, b, c } => TileExpr::Fma {
                a: Box::new(extract_vk_reds(a, out_reds, next_id)),
                b: Box::new(extract_vk_reds(b, out_reds, next_id)),
                c: Box::new(extract_vk_reds(c, out_reds, next_id)),
            },
            other => other.clone(),
        }
    }

    if spec.has_fwht256() {
        let _ = writeln!(out, "\nshared float _vk_fwht[256];");
    }
    let _ = writeln!(out, "\nvoid main() {{");
    let _ = writeln!(out, "    int tid = int(gl_LocalInvocationID.x);");
    let has_red = spec.has_reduction();

    let (extent_expr, stride_expr) = match &spec.domain {
        TileDomain::RowParallel { rows, width } | TileDomain::WarpRowParallel { rows, width } => {
            let _ = writeln!(out, "    int row = int(gl_WorkGroupID.x);");
            if !matches!(rows, IndexExpr::GridRows) {
                let _ = writeln!(
                    out,
                    "    if (row >= {}) return;",
                    glsl_idx(rows, &scalar_names, "0")
                );
            }
            let _ = writeln!(
                out,
                "    int width_val = {};",
                glsl_idx(width, &scalar_names, "0")
            );
            ("width_val".to_owned(), format!("{threads}"))
        }
        TileDomain::GroupRowParallel {
            rows,
            groups,
            group_width,
        } => {
            let _ = writeln!(out, "    int row = int(gl_WorkGroupID.x);");
            let _ = writeln!(out, "    int grp = int(gl_WorkGroupID.y);");
            let g_c = glsl_idx(groups, &scalar_names, "0");
            if matches!(rows, IndexExpr::GridRows) {
                let _ = writeln!(out, "    if (grp >= {g_c}) return;");
            } else {
                let r_c = glsl_idx(rows, &scalar_names, "0");
                let _ = writeln!(out, "    if (row >= {r_c} || grp >= {g_c}) return;");
            }
            let _ = writeln!(
                out,
                "    int width_val = {};",
                glsl_idx(group_width, &scalar_names, "0")
            );
            ("width_val".to_owned(), format!("{threads}"))
        }
        TileDomain::ElementParallel { count } => {
            let _ = writeln!(
                out,
                "    int width_val = {};",
                glsl_idx(count, &scalar_names, "0")
            );
            (
                "width_val".to_owned(),
                format!("(int(gl_NumWorkGroups.x) * {threads})"),
            )
        }
    };

    let init_e = if matches!(spec.domain, TileDomain::ElementParallel { .. }) {
        format!("(int(gl_WorkGroupID.x) * {threads} + tid)")
    } else {
        "tid".to_owned()
    };

    fn emit_vk_body(
        out: &mut String,
        indent: &str,
        stmts: &[TileStmt],
        scalars: &BTreeSet<String>,
        buf_encs: &BTreeMap<String, QuantEncoding>,
        elem_var: &str,
    ) {
        for stmt in stmts {
            match stmt {
                TileStmt::Let { name, expr, .. } => {
                    let sname = sanitize_glsl_ident(name);
                    let rhs = glsl_expr(expr, scalars, buf_encs, elem_var);
                    let _ = writeln!(out, "{indent}float {sname} = {rhs};");
                }
                TileStmt::Assign { name, expr, op } => {
                    let sname = sanitize_glsl_ident(name);
                    let rhs = glsl_expr(expr, scalars, buf_encs, elem_var);
                    match op {
                        TileStoreOp::Assign => {
                            let _ = writeln!(out, "{indent}{sname} = {rhs};");
                        }
                        TileStoreOp::AddAssign => {
                            let _ = writeln!(out, "{indent}{sname} += {rhs};");
                        }
                    }
                }
                TileStmt::Store {
                    buf,
                    base,
                    value,
                    op,
                } => {
                    let sb = sanitize_glsl_ident(buf);
                    let enc = buf_encs.get(buf).copied().unwrap_or(QuantEncoding::F32);
                    let idx = format!("({}) + ({elem_var})", glsl_idx(base, scalars, elem_var));
                    let rhs = glsl_expr(value, scalars, buf_encs, elem_var);
                    let final_v = match op {
                        TileStoreOp::Assign => rhs,
                        TileStoreOp::AddAssign => {
                            format!("({} + ({rhs}))", glsl_load_buf(buf, enc, &idx))
                        }
                    };
                    let enc_v = glsl_encode_buf(&final_v, enc);
                    let _ = writeln!(out, "{indent}{sb}[{idx}] = {enc_v};");
                }
                TileStmt::StoreScalar {
                    buf,
                    index,
                    value,
                    op,
                } => {
                    let sb = sanitize_glsl_ident(buf);
                    let enc = buf_encs.get(buf).copied().unwrap_or(QuantEncoding::F32);
                    let idx = glsl_idx(index, scalars, elem_var);
                    let rhs = glsl_expr(value, scalars, buf_encs, elem_var);
                    let final_v = match op {
                        TileStoreOp::Assign => rhs,
                        TileStoreOp::AddAssign => {
                            format!("({} + ({rhs}))", glsl_load_buf(buf, enc, &idx))
                        }
                    };
                    let enc_v = glsl_encode_buf(&final_v, enc);
                    let _ = writeln!(out, "{indent}if (tid == 0) {{ {sb}[{idx}] = {enc_v}; }}");
                }
                TileStmt::LetInt { name, expr, .. } => {
                    let sname = sanitize_glsl_ident(name);
                    let rhs = glsl_idx(expr, scalars, elem_var);
                    let _ = writeln!(out, "{indent}int {sname} = {rhs};");
                }
                TileStmt::AssignInt { name, expr } => {
                    let sname = sanitize_glsl_ident(name);
                    let rhs = glsl_idx(expr, scalars, elem_var);
                    let _ = writeln!(out, "{indent}{sname} = {rhs};");
                }
                TileStmt::StoreInt { buf, index, value } => {
                    let sb = sanitize_glsl_ident(buf);
                    let enc = buf_encs.get(buf).copied().unwrap_or(QuantEncoding::F32);
                    let idx = glsl_idx(index, scalars, elem_var);
                    let rhs = glsl_idx(value, scalars, elem_var);
                    let enc_v = glsl_encode_buf(&format!("float({rhs})"), enc);
                    let _ = writeln!(out, "{indent}{sb}[{idx}] = {enc_v};");
                }
                TileStmt::StorePtrInt { .. } | TileStmt::StorePtrTile { .. } => {
                    let _ = writeln!(out, "{indent}// indirect pointer store (CUDA/Metal/CPU)");
                }
                TileStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = glsl_cond(cond, scalars, elem_var);
                    let _ = writeln!(out, "{indent}if ({c}) {{");
                    emit_vk_body(
                        out,
                        &format!("{indent}    "),
                        then_body,
                        scalars,
                        buf_encs,
                        elem_var,
                    );
                    if !else_body.is_empty() {
                        let _ = writeln!(out, "{indent}}} else {{");
                        emit_vk_body(
                            out,
                            &format!("{indent}    "),
                            else_body,
                            scalars,
                            buf_encs,
                            elem_var,
                        );
                    }
                    let _ = writeln!(out, "{indent}}}");
                }
                TileStmt::Once { body } => {
                    let _ = writeln!(out, "{indent}if ({elem_var} == 0) {{");
                    emit_vk_body(
                        out,
                        &format!("{indent}    "),
                        body,
                        scalars,
                        buf_encs,
                        elem_var,
                    );
                    let _ = writeln!(out, "{indent}}}");
                }
                TileStmt::ForUnroll {
                    var,
                    start,
                    bound,
                    body,
                } => {
                    let sv = sanitize_glsl_ident(var);
                    let s = start
                        .as_ref()
                        .map_or_else(|| "0".to_owned(), |e| glsl_idx(e, scalars, elem_var));
                    let b = glsl_idx(bound, scalars, elem_var);
                    let _ = writeln!(out, "{indent}for (int {sv} = {s}; {sv} < {b}; ++{sv}) {{");
                    emit_vk_body(
                        out,
                        &format!("{indent}    "),
                        body,
                        scalars,
                        buf_encs,
                        elem_var,
                    );
                    let _ = writeln!(out, "{indent}}}");
                }
            }
        }
    }

    if !has_red && spec.has_fwht256() {
        // 3-phase shared-memory 256-point normalized FWHT (wave32/wave64 agnostic).
        let fwht_idx = spec.stmts.iter().position(|s| {
            matches!(
                s,
                TileStmt::Let {
                    expr: TileExpr::Fwht256(_),
                    ..
                }
            )
        });
        if let Some(fidx) = fwht_idx
            && let TileStmt::Let {
                name: dst_var,
                expr: TileExpr::Fwht256(inner),
                ..
            } = &spec.stmts[fidx]
        {
            let _ = writeln!(
                out,
                "    for (int _e = {init_e}; _e < {extent_expr}; _e += {stride_expr}) {{"
            );
            emit_vk_body(
                out,
                "        ",
                &spec.stmts[..fidx],
                &scalar_names,
                &buf_encs,
                "_e",
            );
            let inner_s = glsl_expr(inner, &scalar_names, &buf_encs, "_e");
            let _ = writeln!(out, "        _vk_fwht[_e] = {inner_s};");
            let _ = writeln!(out, "    }}");
            let _ = writeln!(out, "    memoryBarrierShared(); barrier();");
            let _ = writeln!(out, "    for (int _st = 1; _st < 256; _st <<= 1) {{");
            let _ = writeln!(
                out,
                "        for (int _p = tid; _p < 128; _p += {threads}) {{"
            );
            let _ = writeln!(out, "            int _g = _p / _st;");
            let _ = writeln!(out, "            int _o = _p - _g * _st;");
            let _ = writeln!(out, "            int _i0 = _g * (_st << 1) + _o;");
            let _ = writeln!(out, "            int _i1 = _i0 + _st;");
            let _ = writeln!(out, "            float _a = _vk_fwht[_i0];");
            let _ = writeln!(out, "            float _b = _vk_fwht[_i1];");
            let _ = writeln!(out, "            _vk_fwht[_i0] = _a + _b;");
            let _ = writeln!(out, "            _vk_fwht[_i1] = _a - _b;");
            let _ = writeln!(out, "        }}");
            let _ = writeln!(out, "        memoryBarrierShared(); barrier();");
            let _ = writeln!(out, "    }}");
            let sdst = sanitize_glsl_ident(dst_var);
            let _ = writeln!(
                out,
                "    for (int _e = {init_e}; _e < {extent_expr}; _e += {stride_expr}) {{"
            );
            let _ = writeln!(out, "        float {sdst} = _vk_fwht[_e] * 0.0625;");
            emit_vk_body(
                out,
                "        ",
                &spec.stmts[fidx + 1..],
                &scalar_names,
                &buf_encs,
                "_e",
            );
            let _ = writeln!(out, "    }}");
        }
    } else if !has_red {
        let _ = writeln!(
            out,
            "    for (int _e = {init_e}; _e < {extent_expr}; _e += {stride_expr}) {{"
        );
        emit_vk_body(out, "        ", &spec.stmts, &scalar_names, &buf_encs, "_e");
        let _ = writeln!(out, "    }}");
    } else {
        // Multi-pass deterministic shared-memory tree reduction layout (wave32/wave64 agnostic).
        let mut red_id = 0usize;
        let mut stored_var: BTreeMap<String, (String, IndexExpr)> = BTreeMap::new();
        let mut prior: Vec<&TileStmt> = Vec::new();
        let mut scalar_defs: BTreeSet<String> = BTreeSet::new();
        let mut seg_start = 0usize;
        for (idx, stmt) in spec.stmts.iter().enumerate() {
            let has_r = match stmt {
                TileStmt::Let { expr, .. } | TileStmt::Assign { expr, .. } => {
                    expr.contains_reduction()
                }
                TileStmt::Store { value, .. }
                | TileStmt::StoreScalar { value, .. }
                | TileStmt::StorePtrTile { value, .. } => value.contains_reduction(),
                TileStmt::LetInt { .. }
                | TileStmt::AssignInt { .. }
                | TileStmt::StoreInt { .. }
                | TileStmt::StorePtrInt { .. }
                | TileStmt::If { .. }
                | TileStmt::Once { .. }
                | TileStmt::ForUnroll { .. } => false,
            };
            if has_r {
                let mut reds = Vec::new();
                let rew = match stmt {
                    TileStmt::Let { expr, .. } | TileStmt::Assign { expr, .. } => {
                        extract_vk_reds(expr, &mut reds, &mut red_id)
                    }
                    TileStmt::Store { value, .. }
                    | TileStmt::StoreScalar { value, .. }
                    | TileStmt::StorePtrTile { value, .. } => {
                        extract_vk_reds(value, &mut reds, &mut red_id)
                    }
                    TileStmt::LetInt { .. }
                    | TileStmt::AssignInt { .. }
                    | TileStmt::StoreInt { .. }
                    | TileStmt::StorePtrInt { .. }
                    | TileStmt::If { .. }
                    | TileStmt::Once { .. }
                    | TileStmt::ForUnroll { .. } => TileExpr::ConstF32(0.0),
                };
                for (id, kind, _, _) in &reds {
                    let init = match kind {
                        TileReduceKind::Sum => "0.0",
                        TileReduceKind::Max => "-3.402823466e+38",
                        TileReduceKind::Min => "3.402823466e+38",
                    };
                    let _ = writeln!(out, "    float _acc_{id} = {init};");
                }
                let _ = writeln!(
                    out,
                    "    for (int _e = {init_e}; _e < {extent_expr}; _e += {stride_expr}) {{"
                );
                for (v, (buf, base)) in &stored_var {
                    let sv = sanitize_glsl_ident(v);
                    let enc = buf_encs.get(buf).copied().unwrap_or(QuantEncoding::F32);
                    let idx_s = format!("({}) + _e", glsl_idx(base, &scalar_names, "_e"));
                    let _ = writeln!(
                        out,
                        "        float {sv} = {};",
                        glsl_load_buf(buf, enc, &idx_s)
                    );
                }
                for st in &prior {
                    match st {
                        TileStmt::Store { .. } => {}
                        TileStmt::Let { name, .. }
                            if stored_var.contains_key(name) || scalar_defs.contains(name) => {}
                        _ => emit_vk_body(
                            out,
                            "        ",
                            std::slice::from_ref(st),
                            &scalar_names,
                            &buf_encs,
                            "_e",
                        ),
                    }
                }
                emit_vk_body(
                    out,
                    "        ",
                    &spec.stmts[seg_start..idx],
                    &scalar_names,
                    &buf_encs,
                    "_e",
                );
                for (id, kind, _, inner) in &reds {
                    let v = glsl_expr(inner, &scalar_names, &buf_encs, "_e");
                    match kind {
                        TileReduceKind::Sum => {
                            let _ = writeln!(out, "        _acc_{id} += {v};");
                        }
                        TileReduceKind::Max => {
                            let _ = writeln!(out, "        _acc_{id} = max(_acc_{id}, {v});");
                        }
                        TileReduceKind::Min => {
                            let _ = writeln!(out, "        _acc_{id} = min(_acc_{id}, {v});");
                        }
                    }
                }
                let _ = writeln!(out, "    }}");
                for st in &spec.stmts[seg_start..idx] {
                    if let TileStmt::Store {
                        buf,
                        base,
                        value: TileExpr::Var(v),
                        op: TileStoreOp::Assign,
                    } = st
                    {
                        stored_var.insert(v.clone(), (buf.clone(), base.clone()));
                    }
                    prior.push(st);
                }
                for (id, kind, is_mean, _) in &reds {
                    let _ = writeln!(out, "    tile_red[tid] = _acc_{id};");
                    let _ = writeln!(out, "    memoryBarrierShared();");
                    let _ = writeln!(out, "    barrier();");
                    let mut stride = threads / 2;
                    while stride > 0 {
                        match kind {
                            TileReduceKind::Sum => {
                                let _ = writeln!(
                                    out,
                                    "    if (tid < {stride}) tile_red[tid] += tile_red[tid + {stride}];"
                                );
                            }
                            TileReduceKind::Max => {
                                let _ = writeln!(
                                    out,
                                    "    if (tid < {stride}) tile_red[tid] = max(tile_red[tid], tile_red[tid + {stride}]);"
                                );
                            }
                            TileReduceKind::Min => {
                                let _ = writeln!(
                                    out,
                                    "    if (tid < {stride}) tile_red[tid] = min(tile_red[tid], tile_red[tid + {stride}]);"
                                );
                            }
                        }
                        let _ = writeln!(out, "    memoryBarrierShared();");
                        let _ = writeln!(out, "    barrier();");
                        stride >>= 1;
                    }
                    let _ = writeln!(out, "    float _tot_{id} = tile_red[0];");
                    if *is_mean {
                        let _ = writeln!(
                            out,
                            "    float _red_{id} = _tot_{id} / float({extent_expr});"
                        );
                    } else {
                        let _ = writeln!(out, "    float _red_{id} = _tot_{id};");
                    }
                }
                match stmt {
                    TileStmt::Let { name, .. } => {
                        let sname = sanitize_glsl_ident(name);
                        let rhs = glsl_expr(&rew, &scalar_names, &buf_encs, "0");
                        let _ = writeln!(out, "    float {sname} = {rhs};");
                        scalar_defs.insert(name.clone());
                    }
                    TileStmt::Store { buf, base, op, .. } => {
                        let rewritten_store = TileStmt::Store {
                            buf: buf.clone(),
                            base: base.clone(),
                            value: rew,
                            op: *op,
                        };
                        let _ = writeln!(
                            out,
                            "    for (int _e = {init_e}; _e < {extent_expr}; _e += {stride_expr}) {{"
                        );
                        for (v, (sbuf, sbase)) in &stored_var {
                            let sv = sanitize_glsl_ident(v);
                            let enc = buf_encs.get(sbuf).copied().unwrap_or(QuantEncoding::F32);
                            let idx_s = format!("({}) + _e", glsl_idx(sbase, &scalar_names, "_e"));
                            let _ = writeln!(
                                out,
                                "        float {sv} = {};",
                                glsl_load_buf(sbuf, enc, &idx_s)
                            );
                        }
                        for st in &prior {
                            match st {
                                TileStmt::Store { .. } => {}
                                TileStmt::Let { name, .. }
                                    if stored_var.contains_key(name)
                                        || scalar_defs.contains(name) => {}
                                _ => emit_vk_body(
                                    out,
                                    "        ",
                                    std::slice::from_ref(st),
                                    &scalar_names,
                                    &buf_encs,
                                    "_e",
                                ),
                            }
                        }
                        emit_vk_body(
                            out,
                            "        ",
                            &[rewritten_store],
                            &scalar_names,
                            &buf_encs,
                            "_e",
                        );
                        let _ = writeln!(out, "    }}");
                    }
                    _ => {}
                }
                seg_start = idx + 1;
            }
        }
        if seg_start < spec.stmts.len() {
            let _ = writeln!(
                out,
                "    for (int _e = {init_e}; _e < {extent_expr}; _e += {stride_expr}) {{"
            );
            // Reload stored vars or recompute prior non-store defs.
            for (v, (buf, base)) in &stored_var {
                let sv = sanitize_glsl_ident(v);
                let enc = buf_encs.get(buf).copied().unwrap_or(QuantEncoding::F32);
                let idx_s = format!("({}) + _e", glsl_idx(base, &scalar_names, "_e"));
                let _ = writeln!(
                    out,
                    "        float {sv} = {};",
                    glsl_load_buf(buf, enc, &idx_s)
                );
            }
            for st in &prior {
                match st {
                    TileStmt::Store { .. } => {}
                    TileStmt::Let { name, .. }
                        if stored_var.contains_key(name) || scalar_defs.contains(name) => {}
                    _ => emit_vk_body(
                        out,
                        "        ",
                        std::slice::from_ref(st),
                        &scalar_names,
                        &buf_encs,
                        "_e",
                    ),
                }
            }
            emit_vk_body(
                out,
                "        ",
                &spec.stmts[seg_start..],
                &scalar_names,
                &buf_encs,
                "_e",
            );
            let _ = writeln!(out, "    }}");
        }
    }
    let _ = writeln!(out, "}}");
    spec.default_grid(threads)
}

#[expect(
    clippy::too_many_lines,
    reason = "Vulkan GLSL 4.60 compute shader lowering for composable ContractSpec."
)]
fn emit_contract_vulkan(
    out: &mut String,
    spec: &crate::dsl::contract_ir::ContractSpec,
    program: &KernelProgram,
) -> [u32; 3] {
    use crate::dsl::{contract_ir::ContractGeometry, tile_ir::TileParam};

    let threads = program.schedule.block_threads.max(32);
    let _ = writeln!(
        out,
        "#version 460\nlayout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;"
    );

    let full = spec.full_cuda_params();
    let mut binding = 0usize;
    let mut scalar_names = std::collections::BTreeSet::new();
    let mut push_fields = Vec::new();
    for p in &full {
        match p {
            TileParam::Buffer {
                name,
                read_only,
                encoding,
                ..
            } => {
                let ro = if *read_only { "readonly " } else { "" };
                let gty = match encoding {
                    QuantEncoding::I32 => "int",
                    QuantEncoding::U32
                    | QuantEncoding::U8
                    | QuantEncoding::Fp8E4m3
                    | QuantEncoding::Mxfp8
                    | QuantEncoding::Nvfp4
                    | QuantEncoding::Int4G64 => "uint",
                    _ => "float",
                };
                let sname = sanitize_glsl_ident(name);
                let _ = writeln!(
                    out,
                    "layout(std430, set = 0, binding = {binding}) {ro}buffer Buf_{sname} {{ {gty} {sname}[]; }};"
                );
                binding += 1;
            }
            TileParam::Scalar { name, encoding } => {
                if name != "pdl_active" {
                    let gty = match encoding {
                        QuantEncoding::F32 | QuantEncoding::F64 => "float",
                        _ => "int",
                    };
                    let sname = sanitize_glsl_ident(name);
                    push_fields.push(format!("    {gty} {sname};"));
                    scalar_names.insert(name.clone());
                }
            }
        }
    }
    if !push_fields.is_empty() {
        let _ = writeln!(out, "layout(push_constant) uniform PushParams {{");
        for f in &push_fields {
            let _ = writeln!(out, "{f}");
        }
        let _ = writeln!(out, "}} pc;");
    }

    let _ = writeln!(
        out,
        "float _laminar_silu(float x) {{ return x / (1.0 + exp(-x)); }}\n\
         float _laminar_sigmoid(float x) {{ return 1.0 / (1.0 + exp(-x)); }}"
    );
    let _ = writeln!(out, "void main() {{");
    let _ = writeln!(
        out,
        "    // Composable Contract IR ({}) | weight={} act={} out={}",
        spec.geometry.keyword(),
        spec.weight_enc,
        spec.act_enc,
        spec.out_enc
    );
    match spec.geometry {
        ContractGeometry::DenseGemv { .. } => {
            let _ = writeln!(
                out,
                "    int row = int(gl_GlobalInvocationID.x);\n\
                     if (row >= pc.M) return;\n\
                     float acc = 0.0;\n\
                     for (int k = 0; k < pc.K; ++k) {{\n\
                         acc += float(w[row * pc.K + k]) * float(x[k]);\n\
                     }}\n\
                     out_buf_store: ;\n\
                     out[row] = acc;"
            );
        }
        ContractGeometry::GroupedMoeGateUp { .. } => {
            let _ = writeln!(
                out,
                "    int idx = int(gl_GlobalInvocationID.x);\n\
                     if (idx >= pc.top_k * pc.inter) return;\n\
                     int slot = idx / pc.inter;\n\
                     int n = idx - slot * pc.inter;\n\
                     int e = topk_ids[slot];\n\
                     float gate = 0.0;\n\
                     float up = 0.0;\n\
                     int base = (e * pc.inter + n) * pc.hidden;\n\
                     for (int k = 0; k < pc.hidden; ++k) {{\n\
                         float xv = float(x[k]);\n\
                         gate += float(gate_w[base + k]) * xv;\n\
                         up += float(up_w[base + k]) * xv;\n\
                     }}\n\
                     mid[slot * pc.inter + n] = _laminar_silu(gate) * up;"
            );
        }
        ContractGeometry::GroupedMoeDownCombine { .. } => {
            let _ = writeln!(
                out,
                "    int d = int(gl_GlobalInvocationID.x);\n\
                     if (d >= pc.hidden) return;\n\
                     float routed = 0.0;\n\
                     for (int slot = 0; slot < pc.top_k; ++slot) {{\n\
                         int e = topk_ids[slot];\n\
                         float acc = 0.0;\n\
                         int base = (e * pc.hidden + d) * pc.inter;\n\
                         for (int k = 0; k < pc.inter; ++k) {{\n\
                             acc += float(down_w[base + k]) * float(mid[slot * pc.inter + k]);\n\
                         }}\n\
                         routed += acc * topk_weights[slot];\n\
                     }}\n\
                     out[d] = routed;"
            );
        }
        ContractGeometry::GroupedMoeAbsVqW1 { .. }
        | ContractGeometry::GroupedMoeAbsVqW2Combine { .. } => {
            let _ = writeln!(
                out,
                "    // AbsVQ grouped MoE contracts are lowered for CUDA and Metal GPU targets."
            );
        }
        ContractGeometry::TiledGemm { .. } => {
            let _ = writeln!(
                out,
                "    int col = int(gl_GlobalInvocationID.x);\n\
                     int row = int(gl_GlobalInvocationID.y);\n\
                     if (row >= pc.M || col >= pc.N) return;\n\
                     float acc = 0.0;\n\
                     for (int k = 0; k < pc.K; ++k) {{\n\
                         acc += float(a[row * pc.K + k]) * float(b[col * pc.K + k]);\n\
                     }}\n\
                     c[row * pc.N + col] = acc;"
            );
        }
        ContractGeometry::Conv2d {
            kernel_h,
            kernel_w,
            stride,
            pad,
            ..
        } => {
            let _ = writeln!(
                out,
                "    int oc = int(gl_GlobalInvocationID.x);\n\
                     int row = int(gl_GlobalInvocationID.y);\n\
                     if (oc >= pc.out_ch || row >= pc.out_h * pc.out_w) return;\n\
                     int oh = row / pc.out_w;\n\
                     int ow = row - oh * pc.out_w;\n\
                     int K = {kernel_h} * {kernel_w} * pc.in_ch;\n\
                     float acc = 0.0;\n\
                     int w_off = 0;\n\
                     for (int ky = 0; ky < {kernel_h}; ++ky) {{\n\
                         int iy = oh * {stride} + ky - {pad};\n\
                         for (int kx = 0; kx < {kernel_w}; ++kx) {{\n\
                             int ix = ow * {stride} + kx - {pad};\n\
                             if (iy >= 0 && iy < pc.in_h && ix >= 0 && ix < pc.in_w) {{\n\
                                 int x_base = (iy * pc.in_w + ix) * pc.in_ch;\n\
                                 int w_base = oc * K + w_off;\n\
                                 for (int ic = 0; ic < pc.in_ch; ++ic) {{\n\
                                     acc += float(x[x_base + ic]) * float(w[w_base + ic]);\n\
                                 }}\n\
                             }}\n\
                             w_off += pc.in_ch;\n\
                         }}\n\
                     }}\n\
                     out[row * pc.out_ch + oc] = acc;"
            );
        }
    }
    let _ = writeln!(out, "}}");
    spec.default_grid(&program.schedule)
}

/// Lowers [`crate::dsl::tiled_gemm_ir::TiledGemmSpec`] into a Vulkan 1.3 GLSL 4.60 compute shader.
fn emit_tiled_gemm_desc_vulkan(
    out: &mut String,
    spec: &crate::dsl::tiled_gemm_ir::TiledGemmSpec,
    program: &KernelProgram,
) -> [u32; 3] {
    use crate::dsl::tile_ir::TileParam;

    let threads = program.schedule.block_threads.clamp(32, 256);
    let _ = writeln!(
        out,
        "#version 460\nlayout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;"
    );
    let full = spec.full_cuda_params();
    let mut binding = 0u32;
    let mut push_fields = Vec::new();
    for p in &full {
        match p {
            TileParam::Buffer {
                name,
                encoding,
                read_only,
                ..
            } => {
                let ro = if *read_only { "readonly " } else { "" };
                let gty = match encoding {
                    QuantEncoding::I32 => "int",
                    QuantEncoding::F32 | QuantEncoding::Bf16 | QuantEncoding::F16 => "float",
                    _ => "uint",
                };
                let _ = writeln!(
                    out,
                    "layout(std430, set = 0, binding = {binding}) {ro}buffer Buf_{name} {{ {gty} buf_{name}[]; }};"
                );
                binding += 1;
            }
            TileParam::Scalar { name, encoding } => {
                let gty = match encoding {
                    QuantEncoding::F32 => "float",
                    QuantEncoding::U32 => "uint",
                    _ => "int",
                };
                push_fields.push(format!("    {gty} {name};"));
            }
        }
    }
    if !push_fields.is_empty() {
        let _ = writeln!(out, "layout(push_constant) uniform PushParams {{");
        for f in &push_fields {
            let _ = writeln!(out, "{f}");
        }
        let _ = writeln!(out, "}} pc;");
    }
    let (a_name, b_name, c_name, m_name, n_name, k_name) = if spec.interleaved_scales {
        ("x_q", "w_q", "out", "pc.m", "pc.n", "pc.k")
    } else {
        ("a", "b", "c", "pc.M", "pc.N", "pc.K")
    };
    let _ = writeln!(
        out,
        "void main() {{\n\
             // Composable TiledGemm IR ({}x{}x{}) | A={} B={} C={}\n\
             int col = int(gl_GlobalInvocationID.x);\n\
             int row = int(gl_GlobalInvocationID.y);\n\
             if (row >= {m_name} || col >= {n_name}) return;\n\
             float acc = 0.0;\n\
             for (int k = 0; k < {k_name}; ++k) {{\n\
                 acc += float(buf_{a_name}[row * {k_name} + k]) * float(buf_{b_name}[col * {k_name} + k]);\n\
             }}\n\
             buf_{c_name}[row * {n_name} + col] = acc;\n\
         }}",
        spec.bm, spec.bn, spec.bk, spec.act_enc, spec.weight_enc, spec.out_enc
    );
    let _ = threads;
    [
        (spec.n as u32).div_ceil(16).max(1),
        (spec.m as u32).div_ceil(16).max(1),
        1,
    ]
}

/// Lowers [`crate::dsl::scan_ir::ScanSpec`] into a Vulkan 1.3 GLSL 4.60 compute shader.
fn emit_scan_vulkan(
    out: &mut String,
    spec: &crate::dsl::scan_ir::ScanSpec,
    program: &KernelProgram,
) -> [u32; 3] {
    use crate::dsl::tile_ir::TileParam;

    let threads = program.schedule.block_threads.clamp(32, 256);
    let _ = writeln!(
        out,
        "#version 460\nlayout(local_size_x = {threads}, local_size_y = 1, local_size_z = 1) in;"
    );
    let mut binding = 0u32;
    let mut push_fields = Vec::new();
    for p in &spec.params {
        match p {
            TileParam::Buffer {
                name,
                encoding,
                read_only,
                ..
            } => {
                let ro = if *read_only { "readonly " } else { "" };
                let gty = match encoding {
                    QuantEncoding::I32 => "int",
                    QuantEncoding::F32 | QuantEncoding::Bf16 | QuantEncoding::F16 => "float",
                    _ => "uint",
                };
                let _ = writeln!(
                    out,
                    "layout(std430, set = 0, binding = {binding}) {ro}buffer Buf_{name} {{ {gty} buf_{name}[]; }};"
                );
                binding += 1;
            }
            TileParam::Scalar { name, encoding } => {
                let gty = match encoding {
                    QuantEncoding::F32 => "float",
                    QuantEncoding::U32 => "uint",
                    _ => "int",
                };
                push_fields.push(format!("    {gty} {name};"));
            }
        }
    }
    if !push_fields.is_empty() {
        let _ = writeln!(out, "layout(push_constant) uniform PushParams {{");
        for f in &push_fields {
            let _ = writeln!(out, "{f}");
        }
        let _ = writeln!(out, "}} pc;");
    }
    let ch_p = format!("pc.{}", spec.channels_param);
    let _ = writeln!(
        out,
        "void main() {{\n\
             // Composable Scan IR ({}, mode={}) | K={} dilation={}\n\
             int c = int(gl_GlobalInvocationID.x);\n\
             if (c >= {ch_p}) return;\n\
         }}",
        spec.kind.keyword(),
        spec.mode.keyword(),
        spec.kernel_size,
        spec.dilation
    );
    [
        (spec.nominal_channels as u32).div_ceil(threads).max(1),
        1,
        1,
    ]
}
