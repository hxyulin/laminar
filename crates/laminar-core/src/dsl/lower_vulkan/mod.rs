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
    schedule::TargetArch,
    spec::{ArgRole, KernelBody, KernelProgram, QuantEncoding},
};

mod attention;
mod gemm_moe;
mod norm_train;
mod recurrent;
mod tile_ir;

use attention::{
    emit_attention_decode, emit_attention_prefill, emit_attention_split_reduce, emit_mla_decode,
};
use gemm_moe::{emit_moe_combine, emit_quant_gemv, emit_swiglu_fused, emit_tiled_gemm};
use norm_train::{
    emit_adamw_step, emit_attention_bwd, emit_cross_entropy_loss, emit_embed_bwd,
    emit_embed_lookup, emit_fused_elementwise, emit_grad_clip_norm, emit_layer_norm,
    emit_layer_norm_bwd, emit_quantize_mxfp8, emit_rms_norm, emit_rms_norm_bwd, emit_rope_bwd,
    emit_silu_mul_bwd, emit_softmax,
};
use recurrent::{
    emit_causal_conv1d, emit_recurrent_gdn, emit_recurrent_ssm, emit_rope_qknorm_kv_write,
};
use tile_ir::{
    emit_contract_vulkan, emit_scan_vulkan, emit_tile_program_vulkan, emit_tiled_gemm_desc_vulkan,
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
        KernelBody::ScalarKernel(_) => {
            unreachable!("ScalarKernel is always lowered via try_lower_to_block_ir")
        }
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

pub(super) fn emit_common_preamble(out: &mut String, program: &KernelProgram, extra_exts: &[&str]) {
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
pub(super) fn emit_quant_helpers(out: &mut String) {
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

pub(super) fn glsl_out_elem(enc: QuantEncoding) -> &'static str {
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

pub(super) fn glsl_scalar_type(ty: &str) -> &str {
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
pub(super) fn sanitize_glsl_ident(name: &str) -> String {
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
