//! Apple Silicon Metal Shading Language (MSL 3.x) lowerer.
//!
//! Emits complete, self-contained MSL 3.x source ready for `MTLDevice::newLibraryWithSource`
//! using `simd_sum`, `float4`/`half4` vectorized loads, E2M1/Int4/FP8 decoders,
//! `simdgroup_float8x8` cooperative matrix multiply-accumulate for `TiledGemm`, and fused
//! epilogues.

use std::fmt::Write as _;

use crate::{
    dsl::{
        EmittedKernelSource,
        epilogue::{EpilogueContext, EpilogueOp, EpilogueRequirements, emit_metal_epilogue},
        ext::{CustomKernelOp, InlineTarget},
        schedule::{MmaInst, TargetArch},
        spec::{ArgRole, KernelBody, KernelProgram, QuantEncoding},
    },
    graph::{PointwiseOp, PointwiseStep},
};

fn metal_entry_symbol(program: &KernelProgram) -> String {
    if let Some(entry) = &program.entry_symbol
        && !entry.trim().is_empty()
    {
        return sanitize_ident(entry);
    }
    match &program.body {
        KernelBody::Custom(custom) if !custom.op_name.trim().is_empty() => {
            sanitize_ident(&custom.op_name)
        }
        _ => sanitize_ident(&program.name),
    }
}

fn emit_needed_metal_preludes(out: &mut String, programs: &[KernelProgram]) {
    if programs.iter().any(|prog| {
        prog.epilogue.iter().any(|op| {
            matches!(
                op,
                EpilogueOp::WeightedScatterAdd | EpilogueOp::SplitKAtomicAdd
            )
        })
    }) {
        emit_metal_atomic_add_f32_helper(out);
    }
    // Emit any `.lam`-defined `prelude metal <name>` blocks referenced via `uses <name>;` once per TU.
    let mut emitted_custom = std::collections::BTreeSet::new();
    for prog in programs {
        if let KernelBody::Custom(custom) = &prog.body {
            for name in &custom.uses_preludes {
                let qualified = format!("metal::{name}");
                let resolved = custom
                    .preludes
                    .get(&qualified)
                    .or_else(|| custom.preludes.get(name));
                if let Some(code) = resolved
                    && emitted_custom.insert(name.clone())
                {
                    let _ = writeln!(out, "\n// --- Laminar Metal prelude: {name} ---\n{code}");
                }
            }
            for (key, code) in &custom.preludes {
                let bare = if let Some(rest) = key.strip_prefix("metal::") {
                    rest
                } else if key.contains("::") {
                    continue;
                } else {
                    key.as_str()
                };
                if emitted_custom.insert(bare.to_owned()) {
                    let _ = writeln!(out, "\n// --- Laminar Metal prelude: {bare} ---\n{code}");
                }
            }
        }
    }
}

/// Lowers `program` into Apple Silicon MSL 3.x / Metal 4 source code.
pub fn emit_metal(program: &KernelProgram) -> anyhow::Result<EmittedKernelSource> {
    let sched = &program.schedule;
    let smem_bytes = sched.estimate_smem_bytes(&program.body);
    let entry_symbol = metal_entry_symbol(program);

    let mut src = String::with_capacity(6144);
    emit_header(&mut src, program);
    emit_needed_metal_preludes(&mut src, std::slice::from_ref(program));
    let launch_grid = emit_metal_body(&mut src, program, &entry_symbol, None)?;

    Ok(EmittedKernelSource {
        program_name: program.name.clone(),
        arch: TargetArch::Metal,
        file_ext: TargetArch::Metal.file_ext().to_owned(),
        entry_symbol,
        source: src,
        compile_flags: vec!["-std=metal3.1".to_owned(), "-ffast-math".to_owned()],
        launch_grid,
        launch_block: [sched.block_threads, 1, 1],
        dynamic_smem_bytes: smem_bytes,
        pdl_safe: true,
    })
}

/// Emits multiple Metal kernels into a single self-contained `.metal` translation unit with one
/// shared MSL header, deduplicated `.lam` `prelude metal` blocks, and per-kernel namespace
/// isolation for custom helper functions while preserving unmangled global `kernel void` symbols.
///
/// # Errors
///
/// Returns an error if `programs` is empty, two programs share an entry symbol, or any program
/// fails validation or Metal lowering.
pub fn emit_metal_bundle(programs: &[KernelProgram]) -> anyhow::Result<String> {
    anyhow::ensure!(
        !programs.is_empty(),
        "emit_metal_bundle requires at least one program"
    );
    let mut adapted = Vec::with_capacity(programs.len());
    let mut seen_symbols = std::collections::BTreeSet::new();
    for raw in programs {
        let p = raw.adapted_for(TargetArch::Metal);
        p.validate(TargetArch::Metal)?;
        let sym = metal_entry_symbol(&p);
        anyhow::ensure!(
            seen_symbols.insert(sym.clone()),
            "emit_metal_bundle: duplicate Metal entry symbol `{sym}`"
        );
        adapted.push(p);
    }

    let mut out = String::with_capacity(adapted.len() * 6144);
    emit_header(&mut out, &adapted[0]);
    emit_needed_metal_preludes(&mut out, &adapted);

    for (idx, prog) in adapted.iter().enumerate() {
        let entry_symbol = metal_entry_symbol(prog);
        emit_metal_body(&mut out, prog, &entry_symbol, Some(idx))?;
    }
    Ok(out)
}

#[expect(
    clippy::too_many_lines,
    reason = "Dispatches all KernelBody variants into MSL codegen."
)]
fn emit_metal_body(
    src: &mut String,
    program: &KernelProgram,
    entry_symbol: &str,
    bundle_idx: Option<usize>,
) -> anyhow::Result<[u32; 3]> {
    let req = EpilogueRequirements::analyze(&program.epilogue);
    let launch_grid = match &program.body {
        KernelBody::QuantGemv {
            m,
            k,
            weight_enc,
            act_enc,
            out_enc,
            grouped_experts,
        } => emit_quant_gemv(
            src,
            entry_symbol,
            *m,
            *k,
            *weight_enc,
            *act_enc,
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
            act_enc,
            out_enc,
            trans_a,
            trans_b,
            accumulate,
        } => emit_tiled_gemm(
            src,
            entry_symbol,
            *m,
            *n,
            *k,
            *weight_enc,
            *act_enc,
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
            act_enc,
            ..
        } => emit_rms_norm(
            src,
            entry_symbol,
            *hidden,
            *eps,
            *one_plus_weight,
            *residual_add,
            act_enc.unwrap_or(QuantEncoding::Bf16),
            program,
            req,
        ),
        KernelBody::SwiGluFused {
            hidden,
            intermediate,
            weight_enc,
            act_enc,
            out_enc,
            grouped_experts,
        } => emit_swiglu_fused(
            src,
            entry_symbol,
            *hidden,
            *intermediate,
            *weight_enc,
            *act_enc,
            *out_enc,
            *grouped_experts,
            program,
            req,
        ),
        KernelBody::MoeCombine {
            hidden,
            top_k,
            weight_enc,
            ..
        } => emit_moe_combine(
            src,
            entry_symbol,
            *hidden,
            *top_k,
            *weight_enc,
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
            src,
            entry_symbol,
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
            output_gate,
        } => emit_attention_split_reduce(
            src,
            entry_symbol,
            *head_dim,
            *num_q_heads,
            *split_kv,
            *out_enc,
            *output_gate,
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
            src,
            entry_symbol,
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
            src,
            entry_symbol,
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
            state_enc,
            num_k_heads,
            l2_norm_qk,
            gated_rmsnorm,
        } => emit_recurrent_gdn(
            src,
            entry_symbol,
            *head_dim,
            *num_heads,
            *state_enc,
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
            src,
            entry_symbol,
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
            state_enc,
        } => emit_recurrent_ssm(
            src,
            entry_symbol,
            *num_heads,
            *head_dim,
            *d_state,
            *state_enc,
            program,
            req,
        ),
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
            src,
            entry_symbol,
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
            act_enc,
            backward,
        } => emit_cross_entropy_loss(src, entry_symbol, *vocab_size, *act_enc, *backward, program),
        KernelBody::RmsNormBwd {
            hidden,
            eps,
            one_plus_weight,
            act_enc,
        } => emit_rms_norm_bwd(
            src,
            entry_symbol,
            *hidden,
            *eps,
            *one_plus_weight,
            *act_enc,
            program,
        ),
        KernelBody::SiluMulBwd { hidden, act_enc } => {
            emit_silu_mul_bwd(src, entry_symbol, *hidden, *act_enc, program)
        }
        KernelBody::RopeBwd {
            head_dim,
            num_q_heads,
            num_kv_heads,
            rot_dim,
            rope_theta,
            act_enc,
        } => emit_rope_bwd(
            src,
            entry_symbol,
            *head_dim,
            *num_q_heads,
            *num_kv_heads,
            *rot_dim,
            *rope_theta,
            *act_enc,
            program,
        ),
        KernelBody::AttentionBwd {
            head_dim,
            num_q_heads,
            num_kv_heads,
            causal,
            sliding_window,
            act_enc,
            ..
        } => emit_attention_bwd(
            src,
            entry_symbol,
            *head_dim,
            *num_q_heads,
            *num_kv_heads,
            *causal,
            *sliding_window,
            *act_enc,
            program,
        ),
        KernelBody::AdamWStep {
            num_elems,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            param_enc,
            state_enc,
        } => emit_adamw_step(
            src,
            entry_symbol,
            *num_elems,
            *lr,
            *beta1,
            *beta2,
            *eps,
            *weight_decay,
            *param_enc,
            *state_enc,
            program,
        ),
        KernelBody::FusedElementwise {
            num_inputs,
            steps,
            output_steps,
            act_enc,
        } => emit_fused_elementwise(
            src,
            entry_symbol,
            *num_inputs,
            steps,
            output_steps,
            *act_enc,
            program,
        ),
        KernelBody::EmbedLookup {
            vocab_size,
            hidden,
            weight_enc,
            out_enc,
        } => emit_embed_lookup(
            src,
            entry_symbol,
            *vocab_size,
            *hidden,
            *weight_enc,
            *out_enc,
            program,
        ),
        KernelBody::EmbedBwd {
            vocab_size,
            hidden,
            act_enc,
        } => emit_embed_bwd(src, entry_symbol, *vocab_size, *hidden, *act_enc, program),
        KernelBody::GradClipNorm {
            num_elems,
            max_norm,
            act_enc,
        } => emit_grad_clip_norm(src, entry_symbol, *num_elems, *max_norm, *act_enc, program),
        KernelBody::LayerNorm {
            hidden,
            eps,
            has_bias,
            act_enc,
        } => emit_layer_norm(
            src,
            entry_symbol,
            *hidden,
            *eps,
            *has_bias,
            *act_enc,
            program,
        ),
        KernelBody::LayerNormBwd {
            hidden,
            eps,
            has_bias,
            act_enc,
        } => emit_layer_norm_bwd(
            src,
            entry_symbol,
            *hidden,
            *eps,
            *has_bias,
            *act_enc,
            program,
        ),
        KernelBody::Softmax {
            cols,
            act_enc,
            backward,
        } => emit_softmax(src, entry_symbol, *cols, *act_enc, *backward, program),
        KernelBody::QuantizeMxfp8 { cols, act_enc } => {
            emit_quantize_mxfp8(src, entry_symbol, *cols, *act_enc, program)
        }
        KernelBody::HyperConnectionsMix {
            hidden,
            streams,
            is_down,
            eps,
            act_enc,
            ..
        } => emit_hyper_connections_mix(
            src,
            entry_symbol,
            *hidden,
            *streams,
            *is_down,
            *eps,
            *act_enc,
            program,
        ),
        KernelBody::PleGatherAdd { hidden, act_enc } => {
            emit_ple_gather_add(src, entry_symbol, *hidden, *act_enc, program)
        }
        KernelBody::MoeRouter {
            num_experts, top_k, ..
        } => {
            let _ = writeln!(
                src,
                "\nkernel void {entry_symbol}(device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]], device int* indices [[buffer(2)]], device float* weights [[buffer(3)]], constant int& rows [[buffer(4)]], constant float& route_scale [[buffer(5)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {{\n\
                     (void)logits; (void)bias; (void)indices; (void)weights; (void)rows; (void)route_scale; (void)row; (void)tid; (void){num_experts}; (void){top_k};\n\
                 }}"
            );
            [1, 1, 1]
        }
        KernelBody::ArgmaxPartials { block_threads } => {
            let _ = writeln!(
                src,
                "\nkernel void {entry_symbol}(device const float* vals [[buffer(0)]], device const int* idxs [[buffer(1)]], device uint* out_ids [[buffer(2)]], constant int& rows [[buffer(3)]], constant int& count [[buffer(4)]], constant int& stride [[buffer(5)]], uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {{\n\
                     (void)vals; (void)idxs; (void)out_ids; (void)rows; (void)count; (void)stride; (void)row; (void)tid; (void){block_threads};\n\
                 }}"
            );
            [1, 1, 1]
        }
        KernelBody::H256QuantB256f { cols, act_enc } => {
            emit_h256_quant_b256f(src, entry_symbol, *cols, *act_enc, program)
        }
        KernelBody::Hint4XlGemm {
            m,
            n,
            k,
            per_row,
            out_enc,
        } => emit_hint4xl_gemm(src, entry_symbol, *m, *n, *k, *per_row, *out_enc, program),
        KernelBody::Hint4XlMoe {
            hidden,
            intermediate,
            top_k,
            is_down,
            out_enc,
        } => emit_hint4xl_moe(
            src,
            entry_symbol,
            *hidden,
            *intermediate,
            *top_k,
            *is_down,
            *out_enc,
            program,
        ),
        KernelBody::TileProgram(tp) => {
            super::lower_tile_metal::emit_tile_program_metal(src, entry_symbol, tp, program)
        }
        KernelBody::Contract(c) => {
            super::lower_contract_metal::emit_contract_metal(src, entry_symbol, c, program)
        }
        KernelBody::Custom(custom) => {
            if custom.resolve_target(TargetArch::Metal).is_none()
                && let Some(fallback) = &custom.fallback_op
            {
                let mut fb_prog = program.clone();
                fb_prog.body = (**fallback).clone();
                emit_metal_body(src, &fb_prog, entry_symbol, bundle_idx)?
            } else {
                emit_custom_metal(src, entry_symbol, custom, program, req, bundle_idx)?
            }
        }
    };
    Ok(launch_grid)
}

fn sanitize_ident(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for (idx, ch) in name.chars().enumerate() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if idx == 0 && ch.is_ascii_digit() {
                out.push('_');
            }
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "siphon_metal_kernel".to_owned()
    } else {
        out
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits self-contained MSL 3.x branchless ALU quant, activation, and threadgroup reduction helpers."
)]
fn emit_header(out: &mut String, program: &KernelProgram) {
    let _ = writeln!(
        out,
        "// Auto-generated by Siphon Tile-Schedule Kernel DSL (Apple Silicon MSL 3.x)\n\
         // Program: {} ({})\n\
         // Description: {}\n\
         \n\
         #include <metal_stdlib>\n\
         #include <metal_simdgroup_matrix>\n\
         #if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)\n\
         #include <metal_tensor>\n\
         #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n\
         #define SIPHON_HAS_METAL4_MPP 1\n\
         #else\n\
         #define SIPHON_HAS_METAL4_MPP 0\n\
         #endif\n\
         using namespace metal;\n\
         \n\
         // Pure 0-select ALU E2M1 (NVFP4) 4-nibble decoder -> half4 (exploits exact IEEE FP16 bit layout * 2^14).
         static inline half4 e2m1_u16_to_h4(ushort4 n) {{\n\
             return as_type<half4>(((n & ushort4(8u)) << 12u) | ((n & ushort4(7u)) << 9u)) * half4(16384.0h);\n\
         }}\n\
         \n\
         static inline float4 e2m1_nib4(uint4 nib) {{\n\
             return float4(e2m1_u16_to_h4(ushort4(nib)));\n\
         }}\n\
         \n\
         static inline float e2m1_decode(uchar nibble) {{\n\
             uint n = uint(nibble) & 0xfu;\n\
             uint sign = (n & 8u) << 28u;\n\
             uint m = n & 7u;\n\
             uint norm = (m + 252u) << 22u;\n\
             uint sub = (m == 1u) ? 0x3f000000u : 0u;\n\
             return as_type<float>(sign | select(norm, sub, m < 2u));\n\
         }}\n\
         \n\
         // Branchless ALU E4M3 (FP8) decoder: zero LUT loads, 100% SIMD ALU.\n\
         static inline float e4m3_to_f32(uchar bits) {{\n\
             uint b = uint(bits);\n\
             uint sign = (b & 0x80u) << 24u;\n\
             uint em = b & 0x7fu;\n\
             float norm = as_type<float>(sign | ((em + 960u) << 20u));\n\
             float sub = as_type<float>(sign | as_type<uint>(float(em) * 0.001953125f));\n\
             return select(select(norm, sub, em < 8u), 0.0f, em == 127u);\n\
         }}\n\
         \n\
         static inline float4 decode_e4m3x4_f4(uint w) {{\n\
             uint4 b = uint4(w & 0xffu, (w >> 8u) & 0xffu, (w >> 16u) & 0xffu, w >> 24u);\n\
             uint4 sign = (b & 0x80u) << 24u;\n\
             uint4 em = b & 0x7fu;\n\
             float4 norm = as_type<float4>(sign | ((em + 960u) << 20u));\n\
             float4 sub = as_type<float4>(sign | as_type<uint4>(float4(em) * 0.001953125f));\n\
             return select(select(norm, sub, em < 8u), float4(0.0f), em == 127u);\n\
         }}\n\
         \n\
         static inline float bf16_lo(uint pair) {{ return as_type<float>((pair & 0xffffu) << 16); }}\n\
         static inline float bf16_hi(uint pair) {{ return as_type<float>(pair & 0xffff0000u); }}\n\
         \n\
         static inline float4 bf16x4_to_f4(uint2 u) {{\n\
             return float4(bf16_lo(u.x), bf16_hi(u.x), bf16_lo(u.y), bf16_hi(u.y));\n\
         }}\n\
         \n\
         static inline float e2m1_u32_dot(uint w, float4 xa, float4 xb) {{\n\
             half4 wa = e2m1_u16_to_h4(ushort4(w & 0xfu, (w >> 4u) & 0xfu, (w >> 8u) & 0xfu, (w >> 12u) & 0xfu));\n\
             half4 wb = e2m1_u16_to_h4(ushort4((w >> 16u) & 0xfu, (w >> 20u) & 0xfu, (w >> 24u) & 0xfu, w >> 28u));\n\
             return dot(xa, float4(wa)) + dot(xb, float4(wb));\n\
         }}\n\
         \n\
         static inline float q4_u32_dot(uint w, float4 xa, float4 xb) {{\n\
             // Magic-bias FP16 nibble unpack (0x6400 + n - 1024.0h) avoids integer-to-float conversions.\n\
             ushort4 ua = ushort4((w & 0xfu) | 0x6400u, ((w >> 4u) & 0xfu) | 0x6400u, ((w >> 8u) & 0xfu) | 0x6400u, ((w >> 12u) & 0xfu) | 0x6400u);\n\
             ushort4 ub = ushort4(((w >> 16u) & 0xfu) | 0x6400u, ((w >> 20u) & 0xfu) | 0x6400u, ((w >> 24u) & 0xfu) | 0x6400u, (w >> 28u) | 0x6400u);\n\
             half4 qa = as_type<half4>(ua) - half4(1024.0h);\n\
             half4 qb = as_type<half4>(ub) - half4(1024.0h);\n\
             return dot(xa, float4(qa)) + dot(xb, float4(qb));\n\
         }}\n\
         \n\
         static inline float fp8_u32_dot(uint w, float4 xv) {{\n\
             return dot(xv, decode_e4m3x4_f4(w));\n\
         }}\n\
         \n\
         static inline float4 decode_i8x4_f4(uint w) {{\n\
             return float4(as_type<char4>(w));\n\
         }}\n\
         \n\
         static inline float i8_u32_dot(uint w, float4 xv) {{\n\
             return dot(xv, decode_i8x4_f4(w));\n\
         }}\n\
         \n\
         static inline void decode_i8x4(uint w, thread float* dst) {{\n\
             float4 v = decode_i8x4_f4(w);\n\
             dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;\n\
         }}\n\
         \n\
         static inline void decode_e4m3x4(uint w, thread float* dst) {{\n\
             float4 v = decode_e4m3x4_f4(w);\n\
             dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;\n\
         }}\n\
         \n\
         static inline void decode_bf16x4(uint2 w, thread float* dst) {{\n\
             dst[0] = bf16_lo(w.x); dst[1] = bf16_hi(w.x);\n\
             dst[2] = bf16_lo(w.y); dst[3] = bf16_hi(w.y);\n\
         }}\n\
         \n\
         static inline void decode_f16x4(uint2 w, thread float* dst) {{\n\
             half2 a = as_type<half2>(w.x);\n\
             half2 b = as_type<half2>(w.y);\n\
             dst[0] = float(a.x); dst[1] = float(a.y);\n\
             dst[2] = float(b.x); dst[3] = float(b.y);\n\
         }}\n\
         \n\
         static inline float ue8m0_to_f32(uchar bits) {{\n\
             return as_type<float>(bits == 0u ? 0x00400000u : (uint(bits) << 23));\n\
         }}\n\
         \n\
         static inline uchar amax_to_ue8m0(float amax) {{\n\
             float scaled = max(amax / 448.0f, 1.17549435e-38f);\n\
             uint bits = as_type<uint>(scaled);\n\
             uint exp_u = (bits >> 23) & 0xffu;\n\
             if ((bits & 0x7fffffu) != 0u && exp_u < 254u) {{\n\
                 exp_u += 1u;\n\
             }}\n\
             return uchar(exp_u);\n\
         }}\n\
         \n\
         static inline uchar f32_to_fp8_e4m3_bits(float v) {{\n\
             uint sign = (v < 0.0f) ? 0x80u : 0u;\n\
             float a = clamp(abs(v), 0.0f, 448.0f);\n\
             if (a < 0.015625f) {{\n\
                 int sm = int(rint(a * 512.0f));\n\
                 if (sm <= 0) return uchar(sign);\n\
                 if (sm >= 8) return uchar(sign | (1u << 3));\n\
                 return uchar(sign | uint(sm));\n\
             }}\n\
             int e;\n\
             float m = frexp(a, e);\n\
             int exp_biased = e + 6;\n\
             int mant = int(rint((m * 2.0f - 1.0f) * 8.0f));\n\
             if (mant >= 8) {{ mant = 0; exp_biased += 1; }}\n\
             if (exp_biased >= 15) {{ exp_biased = 15; if (mant > 6) mant = 6; }}\n\
             return uchar(sign | (uint(exp_biased) << 3) | uint(mant));\n\
         }}\n\
         \n\
         static inline uchar f32_to_e2m1_nibble(float v) {{\n\
             uchar sign = v < 0.0f ? 8u : 0u;\n\
             float a = min(abs(v), 6.0f);\n\
             uchar code = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :\n\
                          (a < 1.75f) ? 3u : (a < 2.50f) ? 4u : (a < 3.50f) ? 5u :\n\
                          (a < 5.00f) ? 6u : 7u;\n\
             return uchar(sign | code);\n\
         }}\n\
         \n\
         static inline float sigmoid_f32(float x) {{ return 1.0f / (1.0f + exp(-x)); }}\n\
         static inline float silu_f32(float x) {{ return x * sigmoid_f32(x); }}\n\
         static inline float gelu_tanh_f32(float x) {{ return 0.5f * x * (1.0f + tanh(0.7978845608028654f * (x + 0.044715f * x * x * x))); }}\n\
         static inline float relu2_f32(float x) {{ const float r = max(x, 0.0f); return r * r; }}\n\
         static inline float sign_f32(float x) {{ return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f); }}\n\
         static inline float softplus_f32(float x) {{ return (x > 20.0f) ? x : log(1.0f + exp(x)); }}\n\
         \n\
         static inline float tg_reduce_sum(float v, uint tid, uint threads, threadgroup float* red_smem) {{\n\
             uint sg = tid >> 5;\n\
             uint lane = tid & 31u;\n\
             uint num_sg = (threads + 31u) >> 5;\n\
             v = simd_sum(v);\n\
             if (lane == 0u) red_smem[sg] = v;\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (sg == 0u) {{\n\
                 float t = (lane < num_sg) ? red_smem[lane] : 0.0f;\n\
                 t = simd_sum(t);\n\
                 if (lane == 0u) red_smem[0] = t;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float res = red_smem[0];\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             return res;\n\
         }}\n\
         \n\
         static inline float tg_reduce_max(float v, uint tid, uint threads, threadgroup float* red_smem) {{\n\
             uint sg = tid >> 5;\n\
             uint lane = tid & 31u;\n\
             uint num_sg = (threads + 31u) >> 5;\n\
             v = simd_max(v);\n\
             if (lane == 0u) red_smem[sg] = v;\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (sg == 0u) {{\n\
                 float t = (lane < num_sg) ? red_smem[lane] : -1.0e30f;\n\
                 t = simd_max(t);\n\
                 if (lane == 0u) red_smem[0] = t;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float res = red_smem[0];\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             return res;\n\
         }}\n",
        program.name,
        program.body.kind_name(),
        program.description,
    );
}

fn emit_msl_load_x_f4(
    var_prefix: &str,
    idx_expr: &str,
    count_f4: usize,
    act_enc: QuantEncoding,
    indent: &str,
) -> String {
    let mut s = String::new();
    match act_enc {
        QuantEncoding::Bf16 => {
            // Load 2 float4s (8 bfloats) per 128-bit uint4 transaction whenever count_f4 is even.
            let mut i = 0usize;
            while i + 1 < count_f4 {
                let u4_off = i / 2;
                let _ = writeln!(
                    s,
                    "{indent}uint4 _{var_prefix}_u{u4_off} = x_u4[({idx_expr}) * {}u + {u4_off}u];\n\
                     {indent}float4 {var_prefix}{i} = bf16x4_to_f4(uint2(_{var_prefix}_u{u4_off}.x, _{var_prefix}_u{u4_off}.y));\n\
                     {indent}float4 {var_prefix}{} = bf16x4_to_f4(uint2(_{var_prefix}_u{u4_off}.z, _{var_prefix}_u{u4_off}.w));",
                    count_f4 / 2,
                    i + 1
                );
                i += 2;
            }
            if i < count_f4 {
                let _ = writeln!(
                    s,
                    "{indent}float4 {var_prefix}{i} = bf16x4_to_f4(x_u2[({idx_expr}) * {count_f4}u + {i}u]);"
                );
            }
        }
        QuantEncoding::F16 => {
            for i in 0..count_f4 {
                let _ = writeln!(
                    s,
                    "{indent}float4 {var_prefix}{i} = float4(x_h4[({idx_expr}) * {count_f4}u + {i}u]);"
                );
            }
        }
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
            for i in 0..count_f4 {
                let _ = writeln!(
                    s,
                    "{indent}uint _{var_prefix}_p{i} = x_u1[({idx_expr}) * {count_f4}u + {i}u];\n\
                     {indent}float4 {var_prefix}{i} = decode_e4m3x4_f4(_{var_prefix}_p{i});"
                );
            }
        }
        QuantEncoding::Int8 => {
            for i in 0..count_f4 {
                let _ = writeln!(
                    s,
                    "{indent}uint _{var_prefix}_p{i} = x_u1[({idx_expr}) * {count_f4}u + {i}u];\n\
                     {indent}float4 {var_prefix}{i} = decode_i8x4_f4(_{var_prefix}_p{i});"
                );
            }
        }
        _ => {
            for i in 0..count_f4 {
                let _ = writeln!(
                    s,
                    "{indent}float4 {var_prefix}{i} = x_f4[({idx_expr}) * {count_f4}u + {i}u];"
                );
            }
        }
    }
    s
}

fn emit_msl_x_ptrs(act_enc: QuantEncoding) -> &'static str {
    match act_enc {
        QuantEncoding::Bf16 => {
            "    device const uint4* x_u4 = (device const uint4*)x;\n\
                 device const uint2* x_u2 = (device const uint2*)x;\n\
                 (void)x_u4; (void)x_u2;"
        }
        QuantEncoding::F16 => "    device const half4* x_h4 = (device const half4*)x;",
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 | QuantEncoding::Int8 => {
            "    device const uint* x_u1 = (device const uint*)x;"
        }
        _ => "    device const float4* x_f4 = (device const float4*)x;",
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Vectorized multi-row uint4 MSL codegen for all QuantEncoding formats."
)]
fn emit_quant_gemv(
    out: &mut String,
    sym: &str,
    m: usize,
    k: usize,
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
    let rows_per_tg = sg_count * rps;
    let grid_x = (m as u32).div_ceil(rows_per_tg);
    let grid_y = grouped_experts.unwrap_or(1) as u32;

    let w_ty = weight_enc.metal_storage_type();
    let act_ty = act_enc.metal_storage_type();
    let effective_out = req.quantize_out.unwrap_or(out_enc);
    let out_ty = if req.split_k_atomic_add || req.weighted_scatter_add {
        "float"
    } else {
        effective_out.metal_storage_type()
    };
    let x_ptrs = emit_msl_x_ptrs(act_enc);

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint M;\n\
             uint K;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {w_ty}* w [[buffer(0)]],\n\
             device const uchar* w_scales [[buffer(1)]],\n\
             device const float* w_outer [[buffer(2)]],\n\
             device const {act_ty}* x [[buffer(3)]],\n\
             device {out_ty}* out [[buffer(4)]],\n\
             device const {act_ty}* residual [[buffer(5)]],\n\
             device const float* bias [[buffer(6)]],\n\
             constant {sym}_params& p [[buffer(7)]],\n\
             uint3 tgid [[threadgroup_position_in_grid]],\n\
             uint3 grid_dims [[threadgroups_per_grid]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kRowsPerSg = {rps}u;\n\
             constexpr uint kSgsPerTg = {sg_count}u;\n\
             constexpr uint kDefaultM = {m}u;\n\
             constexpr uint kDefaultK = {k}u;\n\
             (void)kDefaultM; (void)kDefaultK;\n\
             uint row0 = (tgid.x * kSgsPerTg + sg) * kRowsPerSg;\n\
             if (row0 >= p.M) return;\n\
             uint k_splits = max(grid_dims.z, 1u);\n\
             uint k_split_id = tgid.z;\n\
             size_t expert_row_off = size_t(tgid.y) * size_t(p.M);\n\
         {x_ptrs}"
    );
    // Unrolled scalar row variables (no thread-local pointer arrays -> zero Metal AGX stack spills).
    for r in 0..rps {
        let _ = writeln!(
            out,
            "    bool live_{r} = (row0 + {r}u) < p.M;\n\
             float acc_{r} = 0.0f;\n\
             size_t gr_{r} = expert_row_off + size_t(live_{r} ? (row0 + {r}u) : row0);"
        );
    }

    match weight_enc {
        QuantEncoding::Nvfp4 => {
            // 128-bit uint4 = 32 NVFP4 weights (2 x 16-elem blocks) + ushort (2 E4M3 scales);
            // reuse x0..x3 registers across low/high 16-elem halves (half live register pressure).
            let use_halfwarp = k <= 512
                && k.is_multiple_of(32)
                && rps.is_multiple_of(2)
                && !req.split_k_atomic_add;
            if use_halfwarp {
                let rows_per_hw = rps / 2;
                let load_xl = emit_msl_load_x_f4("xl", "pr * 2u", 4, act_enc, "            ");
                let load_xh = emit_msl_load_x_f4("xh", "pr * 2u + 1u", 4, act_enc, "            ");
                let _ = writeln!(
                    out,
                    "    // 16-lane half-warp NVFP4 (K <= 512): 100% lane utilization + 128-bit uint4 loads.\n\
                     uint half_id = lane >> 4;\n\
                     uint sub_lane = lane & 15u;\n\
                     uint u4_per_row = p.K >> 5;\n\
                     uint p_begin = (u4_per_row * k_split_id) / k_splits;\n\
                     uint p_end = (u4_per_row * (k_split_id + 1u)) / k_splits;\n\
                     device const uint4* w_u4 = (device const uint4*)w;\n\
                     device const ushort* s_u16 = (device const ushort*)w_scales;"
                );
                for hw_r in 0..rows_per_hw {
                    let r_even = hw_r * 2;
                    let r_odd = hw_r * 2 + 1;
                    let _ = writeln!(
                        out,
                        "    size_t hgr_{hw_r} = (half_id == 0u) ? gr_{r_even} : gr_{r_odd};\n\
                         device const uint4* hwr_{hw_r} = w_u4 + hgr_{hw_r} * size_t(u4_per_row);\n\
                         device const ushort* hsr_{hw_r} = s_u16 + hgr_{hw_r} * size_t(u4_per_row);\n\
                         float hacc_{hw_r} = 0.0f;"
                    );
                }
                let _ = writeln!(
                    out,
                    "    for (uint pr = p_begin + sub_lane; pr < p_end; pr += 16u) {{"
                );
                for hw_r in 0..rows_per_hw {
                    let _ = writeln!(
                        out,
                        "        uint4 pw_{hw_r} = hwr_{hw_r}[pr];\n\
                         ushort ps_{hw_r} = hsr_{hw_r}[pr];"
                    );
                }
                let _ = writeln!(out, "        {{\n{load_xl}");
                for hw_r in 0..rows_per_hw {
                    let _ = writeln!(
                        out,
                        "            hacc_{hw_r} = fma(e2m1_u32_dot(pw_{hw_r}.x, xl0, xl1) + e2m1_u32_dot(pw_{hw_r}.y, xl2, xl3), e4m3_to_f32(uchar(ps_{hw_r} & 0xffu)), hacc_{hw_r});"
                    );
                }
                let _ = writeln!(out, "        }}\n        {{\n{load_xh}");
                for hw_r in 0..rows_per_hw {
                    let _ = writeln!(
                        out,
                        "            hacc_{hw_r} = fma(e2m1_u32_dot(pw_{hw_r}.z, xh0, xh1) + e2m1_u32_dot(pw_{hw_r}.w, xh2, xh3), e4m3_to_f32(uchar(ps_{hw_r} >> 8)), hacc_{hw_r});"
                    );
                }
                let _ = writeln!(out, "        }}\n    }}");
                // Reduce each half-warp into lane 0 of each half-warp and route back to acc_{r_even}/acc_{r_odd}
                // so the shared post-loop simd_sum produces the exact sum for every row!
                for hw_r in 0..rows_per_hw {
                    let r_even = hw_r * 2;
                    let r_odd = hw_r * 2 + 1;
                    let _ = writeln!(
                        out,
                        "    acc_{r_even} = (half_id == 0u) ? hacc_{hw_r} : 0.0f;\n\
                         acc_{r_odd} = (half_id == 1u) ? hacc_{hw_r} : 0.0f;"
                    );
                }
            } else {
                let load_xl = emit_msl_load_x_f4("xl", "pr * 2u", 4, act_enc, "            ");
                let load_xh = emit_msl_load_x_f4("xh", "pr * 2u + 1u", 4, act_enc, "            ");
                let load_xt = emit_msl_load_x_f4("xt", "u2_tail", 4, act_enc, "            ");
                let _ = writeln!(
                    out,
                    "    // Zero-spill NVFP4: 128-bit uint4 = 32 nibbles (2 x 16-elem blocks), ushort scales, half-reg x reuse.\n\
                     uint u4_per_row = p.K >> 5;\n\
                     uint p_begin = (u4_per_row * k_split_id) / k_splits;\n\
                     uint p_end = (u4_per_row * (k_split_id + 1u)) / k_splits;\n\
                     device const uint4* w_u4 = (device const uint4*)w;\n\
                     device const ushort* s_u16 = (device const ushort*)w_scales;"
                );
                for r in 0..rps {
                    let _ = writeln!(
                        out,
                        "    device const uint4* wr_{r} = w_u4 + gr_{r} * size_t(u4_per_row);\n\
                         device const ushort* sr_{r} = s_u16 + gr_{r} * size_t(u4_per_row);"
                    );
                }
                let _ = writeln!(
                    out,
                    "    for (uint pr = p_begin + lane; pr < p_end; pr += 32u) {{"
                );
                for r in 0..rps {
                    let _ = writeln!(
                        out,
                        "        uint4 pw_{r} = wr_{r}[pr];\n\
                         ushort ps_{r} = sr_{r}[pr];"
                    );
                }
                let _ = writeln!(out, "        {{\n{load_xl}");
                for r in 0..rps {
                    let _ = writeln!(
                        out,
                        "            acc_{r} = fma(e2m1_u32_dot(pw_{r}.x, xl0, xl1) + e2m1_u32_dot(pw_{r}.y, xl2, xl3), e4m3_to_f32(uchar(ps_{r} & 0xffu)), acc_{r});"
                    );
                }
                let _ = writeln!(out, "        }}\n        {{\n{load_xh}");
                for r in 0..rps {
                    let _ = writeln!(
                        out,
                        "            acc_{r} = fma(e2m1_u32_dot(pw_{r}.z, xh0, xh1) + e2m1_u32_dot(pw_{r}.w, xh2, xh3), e4m3_to_f32(uchar(ps_{r} >> 8)), acc_{r});"
                    );
                }
                let _ = writeln!(
                    out,
                    "        }}\n\
                     }}\n\
                     if ((p.K & 16u) != 0u && k_split_id + 1u == k_splits && lane == 0u) {{\n\
                         uint u2_per_row = p.K >> 4;\n\
                         uint u2_tail = u2_per_row - 1u;\n\
                         device const uint2* w_u2 = (device const uint2*)w;\n\
                         {{\n{load_xt}"
                );
                for r in 0..rps {
                    let _ = writeln!(
                        out,
                        "            uint2 wt_{r} = w_u2[gr_{r} * size_t(u2_per_row) + u2_tail];\n\
                         float st_{r} = e4m3_to_f32(w_scales[gr_{r} * size_t(u2_per_row) + u2_tail]);\n\
                         acc_{r} = fma(e2m1_u32_dot(wt_{r}.x, xt0, xt1) + e2m1_u32_dot(wt_{r}.y, xt2, xt3), st_{r}, acc_{r});"
                    );
                }
                let _ = writeln!(out, "        }}\n    }}");
            }
        }
        QuantEncoding::Int4G64 => {
            // Proven M5 Max peak-BW pattern: 1 uint2 = 16 nibbles, 2x K-unroll, scalar row pointers.
            let load_xa = emit_msl_load_x_f4("xa", "v", 4, act_enc, "        ");
            let load_xb = emit_msl_load_x_f4("xb", "vb", 4, act_enc, "        ");
            let load_xt = emit_msl_load_x_f4("xt", "v", 4, act_enc, "        ");
            let _ = writeln!(
                out,
                "    // Zero-spill affine Q4G64 (1 uint2 = 16 nibbles, half2 split-SOA scales/biases, 2x K-unroll).\n\
                 uint u2_per_row = p.K >> 4;\n\
                 uint groups_per_row = p.K >> 6;\n\
                 uint v_begin = (u2_per_row * k_split_id) / k_splits;\n\
                 uint v_end = (u2_per_row * (k_split_id + 1u)) / k_splits;\n\
                 device const uint2* w_u2 = (device const uint2*)w;\n\
                 device const half2* sb_all = (device const half2*)w_scales;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "    device const uint2* wr_{r} = w_u2 + gr_{r} * size_t(u2_per_row);\n\
                     device const half2* sbr_{r} = sb_all + gr_{r} * size_t(groups_per_row);"
                );
            }
            let _ = writeln!(
                out,
                "    uint v = v_begin + lane;\n\
                 for (; v + 32u < v_end; v += 64u) {{\n\
                     uint vb = v + 32u;\n\
                 {load_xa}\
                 {load_xb}\
                     float4 xsa = (xa0 + xa1) + (xa2 + xa3);\n\
                     float xsum_a = (xsa.x + xsa.y) + (xsa.z + xsa.w);\n\
                     float4 xsb = (xb0 + xb1) + (xb2 + xb3);\n\
                     float xsum_b = (xsb.x + xsb.y) + (xsb.z + xsb.w);\n\
                     uint ga = v >> 2;\n\
                     uint gb = vb >> 2;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "        uint2 wa_{r} = wr_{r}[v];\n\
                     uint2 wb_{r} = wr_{r}[vb];\n\
                     half2 sba_{r} = sbr_{r}[ga];\n\
                     half2 sbb_{r} = sbr_{r}[gb];\n\
                     float da_{r} = q4_u32_dot(wa_{r}.x, xa0, xa1) + q4_u32_dot(wa_{r}.y, xa2, xa3);\n\
                     float db_{r} = q4_u32_dot(wb_{r}.x, xb0, xb1) + q4_u32_dot(wb_{r}.y, xb2, xb3);\n\
                     acc_{r} = fma(da_{r}, float(sba_{r}.x), fma(xsum_a, float(sba_{r}.y), acc_{r}));\n\
                     acc_{r} = fma(db_{r}, float(sbb_{r}.x), fma(xsum_b, float(sbb_{r}.y), acc_{r}));"
                );
            }
            let _ = writeln!(
                out,
                "    }}\n\
                 for (; v < v_end; v += 32u) {{\n\
                 {load_xt}\
                     float4 xst = (xt0 + xt1) + (xt2 + xt3);\n\
                     float xsum = (xst.x + xst.y) + (xst.z + xst.w);\n\
                     uint g = v >> 2;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "        uint2 wt_{r} = wr_{r}[v];\n\
                     half2 sbt_{r} = sbr_{r}[g];\n\
                     float dt_{r} = q4_u32_dot(wt_{r}.x, xt0, xt1) + q4_u32_dot(wt_{r}.y, xt2, xt3);\n\
                     acc_{r} = fma(dt_{r}, float(sbt_{r}.x), fma(xsum, float(sbt_{r}.y), acc_{r}));"
                );
            }
            let _ = writeln!(out, "    }}");
        }
        QuantEncoding::Int4G32 => {
            let load_xa = emit_msl_load_x_f4("xa", "v", 4, act_enc, "        ");
            let load_xb = emit_msl_load_x_f4("xb", "vb", 4, act_enc, "        ");
            let load_xt = emit_msl_load_x_f4("xt", "v", 4, act_enc, "        ");
            let _ = writeln!(
                out,
                "    // Zero-spill symmetric Q4G32: 1 uint2 = 16 nibbles, half scale per 32 weights, -8 * xsum fold.\n\
                 uint u2_per_row = p.K >> 4;\n\
                 uint groups_per_row = p.K >> 5;\n\
                 uint v_begin = (u2_per_row * k_split_id) / k_splits;\n\
                 uint v_end = (u2_per_row * (k_split_id + 1u)) / k_splits;\n\
                 device const uint2* w_u2 = (device const uint2*)w;\n\
                 device const half* s_all = (device const half*)w_scales;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "    device const uint2* wr_{r} = w_u2 + gr_{r} * size_t(u2_per_row);\n\
                     device const half* sr_{r} = s_all + gr_{r} * size_t(groups_per_row);"
                );
            }
            let _ = writeln!(
                out,
                "    uint v = v_begin + lane;\n\
                 for (; v + 32u < v_end; v += 64u) {{\n\
                     uint vb = v + 32u;\n\
                 {load_xa}\
                 {load_xb}\
                     float4 xsa = (xa0 + xa1) + (xa2 + xa3);\n\
                     float xsum_a = (xsa.x + xsa.y) + (xsa.z + xsa.w);\n\
                     float4 xsb = (xb0 + xb1) + (xb2 + xb3);\n\
                     float xsum_b = (xsb.x + xsb.y) + (xsb.z + xsb.w);\n\
                     uint ga = v >> 1;\n\
                     uint gb = vb >> 1;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "        uint2 wa_{r} = wr_{r}[v];\n\
                     uint2 wb_{r} = wr_{r}[vb];\n\
                     float da_{r} = q4_u32_dot(wa_{r}.x, xa0, xa1) + q4_u32_dot(wa_{r}.y, xa2, xa3);\n\
                     float db_{r} = q4_u32_dot(wb_{r}.x, xb0, xb1) + q4_u32_dot(wb_{r}.y, xb2, xb3);\n\
                     acc_{r} = fma(float(sr_{r}[ga]), fma(-8.0f, xsum_a, da_{r}), acc_{r});\n\
                     acc_{r} = fma(float(sr_{r}[gb]), fma(-8.0f, xsum_b, db_{r}), acc_{r});"
                );
            }
            let _ = writeln!(
                out,
                "    }}\n\
                 for (; v < v_end; v += 32u) {{\n\
                 {load_xt}\
                     float4 xst = (xt0 + xt1) + (xt2 + xt3);\n\
                     float xsum = (xst.x + xst.y) + (xst.z + xst.w);\n\
                     uint g = v >> 1;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "        uint2 wt_{r} = wr_{r}[v];\n\
                     float dt_{r} = q4_u32_dot(wt_{r}.x, xt0, xt1) + q4_u32_dot(wt_{r}.y, xt2, xt3);\n\
                     acc_{r} = fma(float(sr_{r}[g]), fma(-8.0f, xsum, dt_{r}), acc_{r});"
                );
            }
            let _ = writeln!(out, "    }}");
        }
        QuantEncoding::Mxfp8 | QuantEncoding::Fp8E4m3 | QuantEncoding::Int8 => {
            let load_xa = emit_msl_load_x_f4("xa", "v", 4, act_enc, "        ");
            let load_xb = emit_msl_load_x_f4("xb", "vb", 4, act_enc, "        ");
            let load_xt = emit_msl_load_x_f4("xt", "v", 4, act_enc, "        ");
            let is_mx = weight_enc == QuantEncoding::Mxfp8;
            let dot_fn = if weight_enc == QuantEncoding::Int8 {
                "i8_u32_dot"
            } else {
                "fp8_u32_dot"
            };
            let _ = writeln!(
                out,
                "    // Zero-spill 8-bit (FP8/MXFP8/INT8): 1 uint4 = 16 weights, branchless vector ALU decode, scalar row pointers.\n\
                 uint u4_per_row = p.K >> 4;\n\
                 uint v_begin = (u4_per_row * k_split_id) / k_splits;\n\
                 uint v_end = (u4_per_row * (k_split_id + 1u)) / k_splits;\n\
                 device const uint4* w_u4 = (device const uint4*)w;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "    device const uint4* wr_{r} = w_u4 + gr_{r} * size_t(u4_per_row);"
                );
                if is_mx {
                    let _ = writeln!(
                        out,
                        "    device const uchar* sr_{r} = w_scales + gr_{r} * size_t(p.K >> 5);"
                    );
                }
            }
            let _ = writeln!(
                out,
                "    uint v = v_begin + lane;\n\
                 for (; v + 32u < v_end; v += 64u) {{\n\
                     uint vb = v + 32u;\n\
                 {load_xa}\
                 {load_xb}"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "        uint4 wa_{r} = wr_{r}[v];\n\
                     uint4 wb_{r} = wr_{r}[vb];\n\
                     float da_{r} = ({dot_fn}(wa_{r}.x, xa0) + {dot_fn}(wa_{r}.y, xa1)) +\n\
                                    ({dot_fn}(wa_{r}.z, xa2) + {dot_fn}(wa_{r}.w, xa3));\n\
                     float db_{r} = ({dot_fn}(wb_{r}.x, xb0) + {dot_fn}(wb_{r}.y, xb1)) +\n\
                                    ({dot_fn}(wb_{r}.z, xb2) + {dot_fn}(wb_{r}.w, xb3));"
                );
                if is_mx {
                    let _ = writeln!(
                        out,
                        "        acc_{r} = fma(ue8m0_to_f32(sr_{r}[v >> 1]), da_{r}, acc_{r});\n\
                         acc_{r} = fma(ue8m0_to_f32(sr_{r}[vb >> 1]), db_{r}, acc_{r});"
                    );
                } else {
                    let _ = writeln!(out, "        acc_{r} += da_{r} + db_{r};");
                }
            }
            let _ = writeln!(
                out,
                "    }}\n\
                 for (; v < v_end; v += 32u) {{\n\
                 {load_xt}"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "        uint4 wt_{r} = wr_{r}[v];\n\
                     float dt_{r} = ({dot_fn}(wt_{r}.x, xt0) + {dot_fn}(wt_{r}.y, xt1)) +\n\
                                    ({dot_fn}(wt_{r}.z, xt2) + {dot_fn}(wt_{r}.w, xt3));"
                );
                if is_mx {
                    let _ = writeln!(
                        out,
                        "        acc_{r} = fma(ue8m0_to_f32(sr_{r}[v >> 1]), dt_{r}, acc_{r});"
                    );
                } else {
                    let _ = writeln!(out, "        acc_{r} += dt_{r};");
                }
            }
            let _ = writeln!(out, "    }}");
        }
        QuantEncoding::Bf16 | QuantEncoding::F16 => {
            let load_xa = emit_msl_load_x_f4("xa", "v", 2, act_enc, "        ");
            let load_xb = emit_msl_load_x_f4("xb", "vb", 2, act_enc, "        ");
            let load_xt = emit_msl_load_x_f4("xt", "v", 2, act_enc, "        ");
            let _ = writeln!(
                out,
                "    uint u4_per_row = p.K >> 3;\n\
                 uint v_begin = (u4_per_row * k_split_id) / k_splits;\n\
                 uint v_end = (u4_per_row * (k_split_id + 1u)) / k_splits;\n\
                 device const uint4* w_u4 = (device const uint4*)w;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "    device const uint4* wr_{r} = w_u4 + gr_{r} * size_t(u4_per_row);"
                );
            }
            let _ = writeln!(
                out,
                "    uint v = v_begin + lane;\n\
                 for (; v + 32u < v_end; v += 64u) {{\n\
                     uint vb = v + 32u;\n\
                 {load_xa}\
                 {load_xb}"
            );
            for r in 0..rps {
                if weight_enc == QuantEncoding::Bf16 {
                    let _ = writeln!(
                        out,
                        "        uint4 wa_{r} = wr_{r}[v];\n\
                         uint4 wb_{r} = wr_{r}[vb];\n\
                         acc_{r} += (dot(bf16x4_to_f4(uint2(wa_{r}.x, wa_{r}.y)), xa0) + dot(bf16x4_to_f4(uint2(wa_{r}.z, wa_{r}.w)), xa1))\n\
                                  + (dot(bf16x4_to_f4(uint2(wb_{r}.x, wb_{r}.y)), xb0) + dot(bf16x4_to_f4(uint2(wb_{r}.z, wb_{r}.w)), xb1));"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "        uint4 wa_{r} = wr_{r}[v];\n\
                         uint4 wb_{r} = wr_{r}[vb];\n\
                         acc_{r} += (dot(float4(as_type<half4>(uint2(wa_{r}.x, wa_{r}.y))), xa0) + dot(float4(as_type<half4>(uint2(wa_{r}.z, wa_{r}.w))), xa1))\n\
                                  + (dot(float4(as_type<half4>(uint2(wb_{r}.x, wb_{r}.y))), xb0) + dot(float4(as_type<half4>(uint2(wb_{r}.z, wb_{r}.w))), xb1));"
                    );
                }
            }
            let _ = writeln!(
                out,
                "    }}\n\
                 for (; v < v_end; v += 32u) {{\n\
                 {load_xt}"
            );
            for r in 0..rps {
                if weight_enc == QuantEncoding::Bf16 {
                    let _ = writeln!(
                        out,
                        "        uint4 wt_{r} = wr_{r}[v];\n\
                         acc_{r} += dot(bf16x4_to_f4(uint2(wt_{r}.x, wt_{r}.y)), xt0) + dot(bf16x4_to_f4(uint2(wt_{r}.z, wt_{r}.w)), xt1);"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "        uint4 wt_{r} = wr_{r}[v];\n\
                         acc_{r} += dot(float4(as_type<half4>(uint2(wt_{r}.x, wt_{r}.y))), xt0) + dot(float4(as_type<half4>(uint2(wt_{r}.z, wt_{r}.w))), xt1);"
                    );
                }
            }
            let _ = writeln!(out, "    }}");
        }
        QuantEncoding::F64
        | QuantEncoding::F32
        | QuantEncoding::U8
        | QuantEncoding::U16
        | QuantEncoding::I32
        | QuantEncoding::U32
        | QuantEncoding::I64
        | QuantEncoding::U64 => {
            let load_xt = emit_msl_load_x_f4("xt", "v", 1, act_enc, "        ");
            let _ = writeln!(
                out,
                "    uint f4_per_row = p.K >> 2;\n\
                 uint v_begin = (f4_per_row * k_split_id) / k_splits;\n\
                 uint v_end = (f4_per_row * (k_split_id + 1u)) / k_splits;\n\
                 device const float4* w_f4 = (device const float4*)w;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "    device const float4* wr_{r} = w_f4 + gr_{r} * size_t(f4_per_row);"
                );
            }
            let _ = writeln!(
                out,
                "    for (uint v = v_begin + lane; v < v_end; v += 32u) {{\n\
                 {load_xt}"
            );
            for r in 0..rps {
                let _ = writeln!(out, "        acc_{r} += dot(wr_{r}[v], xt0);");
            }
            let _ = writeln!(out, "    }}");
        }
    }

    let outer_expr = if weight_enc.has_outer_scale() || req.needs_outer_scale {
        "w_outer[out_idx]"
    } else {
        "1.0f"
    };
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "outer_scale",
        residual_expr: "float(residual[out_idx])",
        bias_expr: "bias[out_idx]",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "w_scales",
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
                 size_t out_idx = expert_row_off + size_t(row);\n\
                 float val = simd_sum(acc_{r});\n\
                 float outer_scale = {outer_expr};\n\
                 if (lane == 0u) {{"
        );
        out.push_str(&epilogue_src);
        let _ = writeln!(out, "        }}\n    }}");
    }
    let _ = writeln!(out, "}}");
    [grid_x, grid_y, sched.split_k]
}

fn pick_msl_sg_grid(row_tiles: u32, col_tiles: u32, sg_count: u32) -> (u32, u32) {
    let mut best = (1u32, 1u32);
    let mut best_prod = 1u32;
    for sm in 1..=row_tiles {
        if !row_tiles.is_multiple_of(sm) {
            continue;
        }
        for sn in 1..=col_tiles {
            if !col_tiles.is_multiple_of(sn) {
                continue;
            }
            let prod = sm * sn;
            if prod <= sg_count
                && (prod > best_prod
                    || (prod == best_prod && sm.abs_diff(sn) < best.0.abs_diff(best.1)))
            {
                best = (sm, sn);
                best_prod = prod;
            }
        }
    }
    best
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Emits Metal 4 MPP DEV-A x TG-B quantized GEMM with in-register cooperative_tensor epilogue."
)]
fn emit_metal4_mpp_quant_gemm(
    out: &mut String,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    effective_out: QuantEncoding,
    block_threads: u32,
    sg_count: u32,
    program: &KernelProgram,
    req: EpilogueRequirements,
) {
    let ab_ty = match act_enc {
        QuantEncoding::Bf16 => "bfloat",
        _ => "half",
    };
    let ab_vec4_ty = match act_enc {
        QuantEncoding::Bf16 => "bfloat4",
        _ => "half4",
    };
    let ab_zero = match act_enc {
        QuantEncoding::Bf16 => "bfloat4(bfloat(0.0f))",
        _ => "half4(0.0h)",
    };
    let cvt_f4 = |expr: &str| match act_enc {
        QuantEncoding::Bf16 => format!("bfloat4({expr})"),
        _ => format!("half4({expr})"),
    };
    let out_ty = effective_out.metal_storage_type();
    let uses_outer = req.needs_outer_scale
        && matches!(
            weight_enc,
            QuantEncoding::Nvfp4 | QuantEncoding::Fp8E4m3 | QuantEncoding::Int8
        );

    let b_dequant_loop = match weight_enc {
        QuantEncoding::Fp8E4m3 => format!(
            "device const uchar* b_u8 = (device const uchar*)b;\n\
             (void)w_scales;\n\
             for (uint i = tid; i < kTileN * (kTileK >> 2); i += {block_threads}u) {{\n\
                 uint r = i / (kTileK >> 2);\n\
                 uint c4 = (i - r * (kTileK >> 2)) << 2;\n\
                 {ab_vec4_ty} v = {ab_zero};\n\
                 if (n0 + r < p.N) {{\n\
                     if (k0 + c4 + 3u < p.K) {{\n\
                         uint raw = *((device const uint*)(b_u8 + size_t(n0 + r) * p.K + k0 + c4));\n\
                         v = {};\n\
                     }} else {{\n\
                         float4 vf = float4(0.0f);\n\
                         if (k0 + c4 + 0u < p.K) vf.x = e4m3_to_f32(b_u8[size_t(n0 + r) * p.K + k0 + c4 + 0u]);\n\
                         if (k0 + c4 + 1u < p.K) vf.y = e4m3_to_f32(b_u8[size_t(n0 + r) * p.K + k0 + c4 + 1u]);\n\
                         if (k0 + c4 + 2u < p.K) vf.z = e4m3_to_f32(b_u8[size_t(n0 + r) * p.K + k0 + c4 + 2u]);\n\
                         if (k0 + c4 + 3u < p.K) vf.w = e4m3_to_f32(b_u8[size_t(n0 + r) * p.K + k0 + c4 + 3u]);\n\
                         v = {};\n\
                     }}\n\
                 }}\n\
                 *((threadgroup {ab_vec4_ty}*)(b_tg + r * kTileK + c4)) = v;\n\
             }}",
            cvt_f4("decode_e4m3x4_f4(raw)"),
            cvt_f4("vf")
        ),
        QuantEncoding::Mxfp8 => format!(
            "device const uchar* b_u8 = (device const uchar*)b;\n\
             for (uint i = tid; i < kTileN * (kTileK >> 2); i += {block_threads}u) {{\n\
                 uint r = i / (kTileK >> 2);\n\
                 uint c4 = (i - r * (kTileK >> 2)) << 2;\n\
                 {ab_vec4_ty} v = {ab_zero};\n\
                 if (n0 + r < p.N && k0 + c4 + 3u < p.K) {{\n\
                     uint raw = *((device const uint*)(b_u8 + size_t(n0 + r) * p.K + k0 + c4));\n\
                     float sc = ue8m0_to_f32(w_scales[size_t(n0 + r) * (p.K >> 5) + ((k0 + c4) >> 5)]);\n\
                     v = {};\n\
                 }}\n\
                 *((threadgroup {ab_vec4_ty}*)(b_tg + r * kTileK + c4)) = v;\n\
             }}",
            cvt_f4("decode_e4m3x4_f4(raw) * sc")
        ),
        QuantEncoding::Nvfp4 => format!(
            "device const uchar* b_u8 = (device const uchar*)b;\n\
             for (uint i = tid; i < kTileN * (kTileK >> 3); i += {block_threads}u) {{\n\
                 uint r = i / (kTileK >> 3);\n\
                 uint c8 = (i - r * (kTileK >> 3)) << 3;\n\
                 {ab_vec4_ty} v0 = {ab_zero};\n\
                 {ab_vec4_ty} v1 = {ab_zero};\n\
                 if (n0 + r < p.N && k0 + c8 + 7u < p.K) {{\n\
                     uint pk = *((device const uint*)(b_u8 + size_t(n0 + r) * (p.K >> 1) + ((k0 + c8) >> 1)));\n\
                     float sc = e4m3_to_f32(w_scales[size_t(n0 + r) * (p.K >> 4) + ((k0 + c8) >> 4)]);\n\
                     v0 = {};\n\
                     v1 = {};\n\
                 }}\n\
                 *((threadgroup {ab_vec4_ty}*)(b_tg + r * kTileK + c8)) = v0;\n\
                 *((threadgroup {ab_vec4_ty}*)(b_tg + r * kTileK + c8 + 4u)) = v1;\n\
             }}",
            cvt_f4("e2m1_nib4(uint4(pk, pk >> 4u, pk >> 8u, pk >> 12u)) * sc"),
            cvt_f4("e2m1_nib4(uint4(pk >> 16u, pk >> 20u, pk >> 24u, pk >> 28u)) * sc")
        ),
        QuantEncoding::Int4G64 => format!(
            "device const uchar* b_u8 = (device const uchar*)b;\n\
             device const half2* sb_ptr = (device const half2*)w_scales;\n\
             for (uint i = tid; i < kTileN * (kTileK >> 3); i += {block_threads}u) {{\n\
                 uint r = i / (kTileK >> 3);\n\
                 uint c8 = (i - r * (kTileK >> 3)) << 3;\n\
                 {ab_vec4_ty} v0 = {ab_zero};\n\
                 {ab_vec4_ty} v1 = {ab_zero};\n\
                 if (n0 + r < p.N && k0 + c8 + 7u < p.K) {{\n\
                     uint pk = *((device const uint*)(b_u8 + size_t(n0 + r) * (p.K >> 1) + ((k0 + c8) >> 1)));\n\
                     half2 sb = sb_ptr[size_t(n0 + r) * (p.K >> 6) + ((k0 + c8) >> 6)];\n\
                     float sc = float(sb.x);\n\
                     float bs = float(sb.y);\n\
                     float4 q0 = float4(float(pk & 0xfu), float((pk >> 4u) & 0xfu), float((pk >> 8u) & 0xfu), float((pk >> 12u) & 0xfu));\n\
                     float4 q1 = float4(float((pk >> 16u) & 0xfu), float((pk >> 20u) & 0xfu), float((pk >> 24u) & 0xfu), float(pk >> 28u));\n\
                     v0 = {};\n\
                     v1 = {};\n\
                 }}\n\
                 *((threadgroup {ab_vec4_ty}*)(b_tg + r * kTileK + c8)) = v0;\n\
                 *((threadgroup {ab_vec4_ty}*)(b_tg + r * kTileK + c8 + 4u)) = v1;\n\
             }}",
            cvt_f4("fma(q0, sc, bs)"),
            cvt_f4("fma(q1, sc, bs)")
        ),
        QuantEncoding::Int4G32 => format!(
            "device const uchar* b_u8 = (device const uchar*)b;\n\
             device const half* sc_ptr = (device const half*)w_scales;\n\
             for (uint i = tid; i < kTileN * (kTileK >> 3); i += {block_threads}u) {{\n\
                 uint r = i / (kTileK >> 3);\n\
                 uint c8 = (i - r * (kTileK >> 3)) << 3;\n\
                 {ab_vec4_ty} v0 = {ab_zero};\n\
                 {ab_vec4_ty} v1 = {ab_zero};\n\
                 if (n0 + r < p.N && k0 + c8 + 7u < p.K) {{\n\
                     uint pk = *((device const uint*)(b_u8 + size_t(n0 + r) * (p.K >> 1) + ((k0 + c8) >> 1)));\n\
                     float sc = float(sc_ptr[size_t(n0 + r) * (p.K >> 5) + ((k0 + c8) >> 5)]);\n\
                     float4 q0 = float4(float(pk & 0xfu), float((pk >> 4u) & 0xfu), float((pk >> 8u) & 0xfu), float((pk >> 12u) & 0xfu)) - 8.0f;\n\
                     float4 q1 = float4(float((pk >> 16u) & 0xfu), float((pk >> 20u) & 0xfu), float((pk >> 24u) & 0xfu), float(pk >> 28u)) - 8.0f;\n\
                     v0 = {};\n\
                     v1 = {};\n\
                 }}\n\
                 *((threadgroup {ab_vec4_ty}*)(b_tg + r * kTileK + c8)) = v0;\n\
                 *((threadgroup {ab_vec4_ty}*)(b_tg + r * kTileK + c8 + 4u)) = v1;\n\
             }}",
            cvt_f4("q0 * sc"),
            cvt_f4("q1 * sc")
        ),
        _ => String::new(),
    };

    let mut epilogue_ops_src = String::new();
    for op in &program.epilogue {
        match *op {
            crate::dsl::epilogue::EpilogueOp::ScaleOuter if uses_outer => {
                let _ = writeln!(
                    epilogue_ops_src,
                    "            if (col < p.N) val *= w_outer[col];"
                );
            }
            crate::dsl::epilogue::EpilogueOp::AddResidual => {
                let _ = writeln!(
                    epilogue_ops_src,
                    "            if (row < p.M && col < p.N) val += float(residual[size_t(row) * p.N + col]);"
                );
            }
            crate::dsl::epilogue::EpilogueOp::Silu => {
                let _ = writeln!(epilogue_ops_src, "            val = silu_f32(val);");
            }
            crate::dsl::epilogue::EpilogueOp::Gelu => {
                let _ = writeln!(epilogue_ops_src, "            val = gelu_f32(val);");
            }
            crate::dsl::epilogue::EpilogueOp::Relu2 => {
                let _ = writeln!(
                    epilogue_ops_src,
                    "            float _r = max(val, 0.0f); val = _r * _r;"
                );
            }
            crate::dsl::epilogue::EpilogueOp::Clamp { min, max } => {
                let _ = writeln!(
                    epilogue_ops_src,
                    "            val = clamp(val, {min:?}f, {max:?}f);"
                );
            }
            _ => {}
        }
    }

    let _ = writeln!(
        out,
        "#if SIPHON_HAS_METAL4_MPP\n\
         (void)sg; (void)kStrideA; (void)kStrideB;"
    );
    if !req.needs_residual {
        let _ = writeln!(out, "    (void)residual;");
    }
    if !uses_outer {
        let _ = writeln!(out, "    (void)w_outer;");
    }
    let _ = writeln!(
        out,
        "    threadgroup {ab_ty} b_tg[kTileN * kTileK];\n\
         tensor<device {ab_ty}, dextents<int32_t, 2>, tensor_inline> tA(const_cast<device {ab_ty}*>((device const {ab_ty}*)a), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));\n\
         tensor<threadgroup {ab_ty}, dextents<int32_t, 2>, tensor_inline> tB(b_tg, dextents<int32_t, 2>(int32_t(kTileK), int32_t(kTileN)));\n\
         tensor<device {out_ty}, dextents<int32_t, 2>, tensor_inline> tC((device {out_ty}*)out, dextents<int32_t, 2>(int32_t(p.N), int32_t(p.M)));\n\
         constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(\n\
             int(kTileM), int(kTileN), int(kTileK),\n\
             false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n\
         mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<{sg_count}>> mm_op;\n\
         auto mA0 = tA.slice(0, int32_t(m0));\n\
         auto cT = mm_op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();\n\
         #pragma clang loop unroll(full)\n\
         for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{\n\
             if (cT.is_valid_element(i)) cT[i] = 0.0f;\n\
         }}\n\
         for (uint k0 = 0u; k0 < p.K; k0 += kTileK) {{\n\
             {b_dequant_loop}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             auto mA = tA.slice(int32_t(k0), int32_t(m0));\n\
             mm_op.run(mA, tB, cT);\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         }}"
    );

    if !epilogue_ops_src.is_empty() {
        let _ = writeln!(
            out,
            "    #pragma clang loop unroll(full)\n\
             for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{\n\
                 if (cT.is_valid_element(i)) {{\n\
                     auto idx = cT.get_multidimensional_index(i);\n\
                     uint col = n0 + uint(idx[0]);\n\
                     uint row = m0 + uint(idx[1]);\n\
                     (void)row; (void)col;\n\
                     float val = cT[i];\n\
                     {epilogue_ops_src}\
                     cT[i] = val;\n\
                 }}\n\
             }}"
        );
    }

    if effective_out == QuantEncoding::F32 {
        let _ = writeln!(
            out,
            "    auto mC = tC.slice(int32_t(n0), int32_t(m0));\n\
             cT.store(mC);"
        );
    } else {
        let _ = writeln!(
            out,
            "    auto cOut = mm_op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), {out_ty}>();\n\
             #pragma clang loop unroll(full)\n\
             for (uint16_t i = 0; i < cT.get_capacity(); ++i) {{\n\
                 if (cT.is_valid_element(i)) cOut[i] = {out_ty}(cT[i]);\n\
             }}\n\
             auto mC = tC.slice(int32_t(n0), int32_t(m0));\n\
             cOut.store(mC);"
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::TiledGemm fields directly for scalar-unrolled vectorized & W4A16/W8A16 MSL simdgroup_matrix codegen."
)]
fn emit_tiled_gemm(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    out_enc: QuantEncoding,
    trans_a: bool,
    trans_b: bool,
    accumulate: bool,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    if trans_a || !trans_b || accumulate {
        return emit_tiled_gemm_general(
            out, sym, m, n, k, weight_enc, act_enc, out_enc, trans_a, trans_b, accumulate, program,
        );
    }
    let sched = &program.schedule;
    let tm = (sched.tile_m.clamp(16, 128) / 8) * 8;
    let tn = (sched.tile_n.clamp(16, 64) / 8) * 8;
    let tk = (sched.tile_k.clamp(16, 32) / 8) * 8;
    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);

    let act_ty = act_enc.metal_storage_type();
    let w_ty = weight_enc.metal_storage_type();
    let effective_out = req.quantize_out.unwrap_or(out_enc);
    let out_ty = effective_out.metal_storage_type();
    let is_quant_weight = matches!(
        weight_enc,
        QuantEncoding::Nvfp4
            | QuantEncoding::Int4G64
            | QuantEncoding::Int4G32
            | QuantEncoding::Fp8E4m3
            | QuantEncoding::Mxfp8
    );
    let use_simdgroup = sched.mma == MmaInst::MetalSimdgroup8x8 || is_quant_weight;
    let sg_count = (sched.block_threads / 32).max(1);
    let (sg_m, sg_n) = pick_msl_sg_grid(tm / 8, tn / 8, sg_count);
    let sub_m = (tm / 8) / sg_m;
    let sub_n = (tn / 8) / sg_n;
    let active_sgs = sg_m * sg_n;

    let a_load_fn = msl_load_fn(act_enc);
    let b_load_fn = msl_load_fn(weight_enc);
    // Both a_tile [kTileM, kTileK] and b_tile [kTileN, kTileK] are stored K-contiguous so
    // global memory loads on BOTH A and B (including quantized W4/W8) are 100% coalesced,
    // while Apple GPU Matrix Units perform the transpose on b_tile for free in simdgroup_load.
    let stride_a = tk + 8;
    let stride_b = tk + 8;
    let use_half_ab = use_simdgroup
        && (!matches!(act_enc, QuantEncoding::F32) || !matches!(weight_enc, QuantEncoding::F32));
    let ab_ty = if use_half_ab { "half" } else { "float" };
    let ab_vec4_ty = if use_half_ab { "half4" } else { "float4" };
    let ab_mat_ty = if use_simdgroup && use_half_ab {
        "simdgroup_half8x8"
    } else {
        "simdgroup_float8x8"
    };

    let quant_extra_args = if is_quant_weight || req.needs_outer_scale {
        ",\n    device const uchar* w_scales [[buffer(5)]],\n    device const float* w_outer [[buffer(6)]]"
    } else {
        ""
    };

    let can_use_mpp_dense = !is_quant_weight
        && !req.needs_residual
        && program.epilogue.is_empty()
        && matches!(
            (act_enc, weight_enc, effective_out),
            (
                QuantEncoding::F16,
                QuantEncoding::F16,
                QuantEncoding::F16 | QuantEncoding::F32
            ) | (
                QuantEncoding::Bf16,
                QuantEncoding::Bf16,
                QuantEncoding::Bf16 | QuantEncoding::F32
            ) | (QuantEncoding::F32, QuantEncoding::F32, QuantEncoding::F32)
                | (
                    QuantEncoding::Int8,
                    QuantEncoding::Int8,
                    QuantEncoding::F32
                        | QuantEncoding::F16
                        | QuantEncoding::Bf16
                        | QuantEncoding::I32
                )
        );
    let can_use_mpp_quant = is_quant_weight
        && use_simdgroup
        && matches!(act_enc, QuantEncoding::F16 | QuantEncoding::Bf16)
        && matches!(
            effective_out,
            QuantEncoding::F16 | QuantEncoding::Bf16 | QuantEncoding::F32
        )
        && !req.needs_bias
        && !req.needs_gate
        && !req.weighted_scatter_add
        && !req.split_k_atomic_add;
    let can_use_mpp = can_use_mpp_dense || can_use_mpp_quant;
    let mpp_elem_ty = match act_enc {
        QuantEncoding::Bf16 => "bfloat",
        QuantEncoding::F32 => "float",
        QuantEncoding::Int8 => "int8_t",
        _ => "half",
    };

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint M;\n\
             uint N;\n\
             uint K;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {act_ty}* a [[buffer(0)]],\n\
             device const {w_ty}* b [[buffer(1)]],\n\
             device {out_ty}* out [[buffer(2)]],\n\
             device const {act_ty}* residual [[buffer(3)]],\n\
             constant {sym}_params& p [[buffer(4)]]{quant_extra_args},\n\
             uint2 tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kTileM = {tm}u;\n\
             constexpr uint kTileN = {tn}u;\n\
             constexpr uint kTileK = {tk}u;\n\
             constexpr uint kStrideA = {stride_a}u;\n\
             constexpr uint kStrideB = {stride_b}u;\n\
             constexpr uint kDefaultM = {m}u;\n\
             constexpr uint kDefaultN = {n}u;\n\
             constexpr uint kDefaultK = {k}u;\n\
             (void)kDefaultM; (void)kDefaultN; (void)kDefaultK; (void)lane;\n\
             uint m0 = tgid.y * kTileM;\n\
             uint n0 = tgid.x * kTileN;"
    );
    if can_use_mpp_dense {
        let int8_float_out = act_enc == QuantEncoding::Int8
            && weight_enc == QuantEncoding::Int8
            && effective_out != QuantEncoding::I32;
        let run_stmt = if int8_float_out {
            format!(
                "auto cInt = mm_op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), int32_t>();\n\
                 mm_op.run(mA, mB, cInt);\n\
                 auto cOut = mm_op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), {out_ty}>();\n\
                 #pragma clang loop unroll(full)\n\
                 for (uint16_t i = 0; i < cInt.get_capacity(); ++i) {{ if (cInt.is_valid_element(i)) cOut[i] = {out_ty}(float(cInt[i])); }}\n\
                 cOut.store(mC);"
            )
        } else {
            "mm_op.run(mA, mB, mC);".to_owned()
        };
        let _ = writeln!(
            out,
            "#if SIPHON_HAS_METAL4_MPP\n\
                 (void)residual; (void)tid; (void)sg; (void)kTileK; (void)kStrideA; (void)kStrideB;\n\
                 tensor<device {mpp_elem_ty}, dextents<int32_t, 2>, tensor_inline> tA(const_cast<device {mpp_elem_ty}*>((device const {mpp_elem_ty}*)a), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));\n\
                 tensor<device {mpp_elem_ty}, dextents<int32_t, 2>, tensor_inline> tB(const_cast<device {mpp_elem_ty}*>((device const {mpp_elem_ty}*)b), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.N)));\n\
                 tensor<device {out_ty}, dextents<int32_t, 2>, tensor_inline> tC((device {out_ty}*)out, dextents<int32_t, 2>(int32_t(p.N), int32_t(p.M)));\n\
                 constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(\n\
                     int(kTileM), int(kTileN), static_cast<int>(metal::dynamic_extent),\n\
                     false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply);\n\
                 mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<{sg_count}>> mm_op;\n\
                 auto mA = tA.slice(0, int32_t(m0));\n\
                 auto mB = tB.slice(0, int32_t(n0));\n\
                 auto mC = tC.slice(int32_t(n0), int32_t(m0));\n\
                 {run_stmt}\n\
             #else\n\
                 threadgroup {ab_ty} a_tile[kTileM * kStrideA];\n\
                 threadgroup {ab_ty} b_tile[kTileN * kStrideB];"
        );
    } else if can_use_mpp_quant {
        emit_metal4_mpp_quant_gemm(
            out,
            weight_enc,
            act_enc,
            effective_out,
            sched.block_threads,
            sg_count,
            program,
            req,
        );
        let _ = writeln!(
            out,
            "#else\n\
                 threadgroup {ab_ty} a_tile[kTileM * kStrideA];\n\
                 threadgroup {ab_ty} b_tile[kTileN * kStrideB];"
        );
    } else {
        let _ = writeln!(
            out,
            "    threadgroup {ab_ty} a_tile[kTileM * kStrideA];\n\
                 threadgroup {ab_ty} b_tile[kTileN * kStrideB];"
        );
    }

    if use_simdgroup {
        let a_vec4_load = match act_enc {
            QuantEncoding::Bf16 => format!(
                "{ab_vec4_ty}(bf16x4_to_f4(*((device const uint2*)(a + size_t(m0 + r) * p.K + k0 + c4))))"
            ),
            QuantEncoding::F16 => format!(
                "{ab_vec4_ty}(*((device const half4*)(a + size_t(m0 + r) * p.K + k0 + c4)))"
            ),
            QuantEncoding::F32 => format!(
                "{ab_vec4_ty}(*((device const float4*)(a + size_t(m0 + r) * p.K + k0 + c4)))"
            ),
            _ => format!(
                "{ab_vec4_ty}({a_load_fn}(a[size_t(m0 + r) * p.K + k0 + c4]), \
                              {a_load_fn}(a[size_t(m0 + r) * p.K + k0 + c4 + 1u]), \
                              {a_load_fn}(a[size_t(m0 + r) * p.K + k0 + c4 + 2u]), \
                              {a_load_fn}(a[size_t(m0 + r) * p.K + k0 + c4 + 3u]))"
            ),
        };
        let b_tile_load = match weight_enc {
            QuantEncoding::Bf16 => format!(
                "if (n0 + kTileN <= p.N && k0 + kTileK <= p.K && (p.K & 3u) == 0u) {{\n\
                     for (uint i = tid; i < kTileN * (kTileK >> 2); i += {}u) {{\n\
                         uint r = i / (kTileK >> 2);\n\
                         uint c4 = (i - r * (kTileK >> 2)) << 2;\n\
                         *((threadgroup {ab_vec4_ty}*)(b_tile + r * kStrideB + c4)) = {ab_vec4_ty}(bf16x4_to_f4(*((device const uint2*)(b + size_t(n0 + r) * p.K + k0 + c4))));\n\
                     }}\n\
                 }} else {{\n\
                     for (uint i = tid; i < kTileN * kTileK; i += {}u) {{\n\
                         uint r = i / kTileK;\n\
                         uint c = i - r * kTileK;\n\
                         float v = (n0 + r < p.N && k0 + c < p.K) ? float(b[size_t(n0 + r) * p.K + k0 + c]) : 0.0f;\n\
                         b_tile[r * kStrideB + c] = {ab_ty}(v);\n\
                     }}\n\
                 }}",
                sched.block_threads, sched.block_threads
            ),
            QuantEncoding::F16 => format!(
                "if (n0 + kTileN <= p.N && k0 + kTileK <= p.K && (p.K & 3u) == 0u) {{\n\
                     for (uint i = tid; i < kTileN * (kTileK >> 2); i += {}u) {{\n\
                         uint r = i / (kTileK >> 2);\n\
                         uint c4 = (i - r * (kTileK >> 2)) << 2;\n\
                         *((threadgroup {ab_vec4_ty}*)(b_tile + r * kStrideB + c4)) = {ab_vec4_ty}(*((device const half4*)(b + size_t(n0 + r) * p.K + k0 + c4)));\n\
                     }}\n\
                 }} else {{\n\
                     for (uint i = tid; i < kTileN * kTileK; i += {}u) {{\n\
                         uint r = i / kTileK;\n\
                         uint c = i - r * kTileK;\n\
                         float v = (n0 + r < p.N && k0 + c < p.K) ? float(b[size_t(n0 + r) * p.K + k0 + c]) : 0.0f;\n\
                         b_tile[r * kStrideB + c] = {ab_ty}(v);\n\
                     }}\n\
                 }}",
                sched.block_threads, sched.block_threads
            ),
            QuantEncoding::F32 => format!(
                "if (n0 + kTileN <= p.N && k0 + kTileK <= p.K && (p.K & 3u) == 0u) {{\n\
                     for (uint i = tid; i < kTileN * (kTileK >> 2); i += {}u) {{\n\
                         uint r = i / (kTileK >> 2);\n\
                         uint c4 = (i - r * (kTileK >> 2)) << 2;\n\
                         *((threadgroup {ab_vec4_ty}*)(b_tile + r * kStrideB + c4)) = {ab_vec4_ty}(*((device const float4*)(b + size_t(n0 + r) * p.K + k0 + c4)));\n\
                     }}\n\
                 }} else {{\n\
                     for (uint i = tid; i < kTileN * kTileK; i += {}u) {{\n\
                         uint r = i / kTileK;\n\
                         uint c = i - r * kTileK;\n\
                         float v = (n0 + r < p.N && k0 + c < p.K) ? b[size_t(n0 + r) * p.K + k0 + c] : 0.0f;\n\
                         b_tile[r * kStrideB + c] = {ab_ty}(v);\n\
                     }}\n\
                 }}",
                sched.block_threads, sched.block_threads
            ),
            QuantEncoding::Fp8E4m3 => format!(
                "device const uchar* b_u8 = (device const uchar*)b;\n\
                 (void)w_scales; (void)w_outer;\n\
                 for (uint i = tid; i < kTileN * (kTileK >> 2); i += {}u) {{\n\
                     uint r = i / (kTileK >> 2);\n\
                     uint c4 = (i - r * (kTileK >> 2)) << 2;\n\
                     {ab_vec4_ty} v = {ab_vec4_ty}(0.0f);\n\
                     if (n0 + r < p.N && k0 + c4 + 3u < p.K) {{\n\
                         uint raw = *((device const uint*)(b_u8 + size_t(n0 + r) * p.K + k0 + c4));\n\
                         v = {ab_vec4_ty}(decode_e4m3x4_f4(raw));\n\
                     }} else if (n0 + r < p.N) {{\n\
                         float4 vf = float4(0.0f);\n\
                         if (k0 + c4 + 0u < p.K) vf.x = e4m3_to_f32(b_u8[size_t(n0 + r) * p.K + k0 + c4 + 0u]);\n\
                         if (k0 + c4 + 1u < p.K) vf.y = e4m3_to_f32(b_u8[size_t(n0 + r) * p.K + k0 + c4 + 1u]);\n\
                         if (k0 + c4 + 2u < p.K) vf.z = e4m3_to_f32(b_u8[size_t(n0 + r) * p.K + k0 + c4 + 2u]);\n\
                         if (k0 + c4 + 3u < p.K) vf.w = e4m3_to_f32(b_u8[size_t(n0 + r) * p.K + k0 + c4 + 3u]);\n\
                         v = {ab_vec4_ty}(vf);\n\
                     }}\n\
                     *((threadgroup {ab_vec4_ty}*)(b_tile + r * kStrideB + c4)) = v;\n\
                 }}",
                sched.block_threads
            ),
            QuantEncoding::Mxfp8 => format!(
                "device const uchar* b_u8 = (device const uchar*)b;\n\
                 (void)w_outer;\n\
                 for (uint i = tid; i < kTileN * (kTileK >> 2); i += {}u) {{\n\
                     uint r = i / (kTileK >> 2);\n\
                     uint c4 = (i - r * (kTileK >> 2)) << 2;\n\
                     {ab_vec4_ty} v = {ab_vec4_ty}(0.0f);\n\
                     if (n0 + r < p.N && k0 + c4 + 3u < p.K) {{\n\
                         uint raw = *((device const uint*)(b_u8 + size_t(n0 + r) * p.K + k0 + c4));\n\
                         float sc = ue8m0_to_f32(w_scales[size_t(n0 + r) * (p.K >> 5) + ((k0 + c4) >> 5)]);\n\
                         v = {ab_vec4_ty}(decode_e4m3x4_f4(raw) * sc);\n\
                     }}\n\
                     *((threadgroup {ab_vec4_ty}*)(b_tile + r * kStrideB + c4)) = v;\n\
                 }}",
                sched.block_threads
            ),
            QuantEncoding::Nvfp4 => format!(
                "device const uchar* b_u8 = (device const uchar*)b;\n\
                 for (uint i = tid; i < kTileN * (kTileK >> 3); i += {}u) {{\n\
                     uint r = i / (kTileK >> 3);\n\
                     uint c8 = (i - r * (kTileK >> 3)) << 3;\n\
                     {ab_vec4_ty} v0 = {ab_vec4_ty}(0.0f);\n\
                     {ab_vec4_ty} v1 = {ab_vec4_ty}(0.0f);\n\
                     if (n0 + r < p.N && k0 + c8 + 7u < p.K) {{\n\
                         uint pk = *((device const uint*)(b_u8 + size_t(n0 + r) * (p.K >> 1) + ((k0 + c8) >> 1)));\n\
                         float sc = e4m3_to_f32(w_scales[size_t(n0 + r) * (p.K >> 4) + ((k0 + c8) >> 4)]);\n\
                         v0 = {ab_vec4_ty}(e2m1_nib4(uint4(pk, pk >> 4u, pk >> 8u, pk >> 12u)) * sc);\n\
                         v1 = {ab_vec4_ty}(e2m1_nib4(uint4(pk >> 16u, pk >> 20u, pk >> 24u, pk >> 28u)) * sc);\n\
                     }}\n\
                     *((threadgroup {ab_vec4_ty}*)(b_tile + r * kStrideB + c8)) = v0;\n\
                     *((threadgroup {ab_vec4_ty}*)(b_tile + r * kStrideB + c8 + 4u)) = v1;\n\
                 }}",
                sched.block_threads
            ),
            QuantEncoding::Int4G64 => format!(
                "device const uchar* b_u8 = (device const uchar*)b;\n\
                 device const half2* sb_ptr = (device const half2*)w_scales;\n\
                 (void)w_outer;\n\
                 for (uint i = tid; i < kTileN * (kTileK >> 3); i += {}u) {{\n\
                     uint r = i / (kTileK >> 3);\n\
                     uint c8 = (i - r * (kTileK >> 3)) << 3;\n\
                     {ab_vec4_ty} v0 = {ab_vec4_ty}(0.0f);\n\
                     {ab_vec4_ty} v1 = {ab_vec4_ty}(0.0f);\n\
                     if (n0 + r < p.N && k0 + c8 + 7u < p.K) {{\n\
                         uint pk = *((device const uint*)(b_u8 + size_t(n0 + r) * (p.K >> 1) + ((k0 + c8) >> 1)));\n\
                         half2 sb = sb_ptr[size_t(n0 + r) * (p.K >> 6) + ((k0 + c8) >> 6)];\n\
                         float sc = float(sb.x);\n\
                         float bs = float(sb.y);\n\
                         float4 q0 = float4(float(pk & 0xfu), float((pk >> 4u) & 0xfu), float((pk >> 8u) & 0xfu), float((pk >> 12u) & 0xfu));\n\
                         float4 q1 = float4(float((pk >> 16u) & 0xfu), float((pk >> 20u) & 0xfu), float((pk >> 24u) & 0xfu), float(pk >> 28u));\n\
                         v0 = {ab_vec4_ty}(fma(q0, sc, bs));\n\
                         v1 = {ab_vec4_ty}(fma(q1, sc, bs));\n\
                     }}\n\
                     *((threadgroup {ab_vec4_ty}*)(b_tile + r * kStrideB + c8)) = v0;\n\
                     *((threadgroup {ab_vec4_ty}*)(b_tile + r * kStrideB + c8 + 4u)) = v1;\n\
                 }}",
                sched.block_threads
            ),
            QuantEncoding::Int4G32 => format!(
                "device const uchar* b_u8 = (device const uchar*)b;\n\
                 device const half* sc_ptr = (device const half*)w_scales;\n\
                 (void)w_outer;\n\
                 for (uint i = tid; i < kTileN * (kTileK >> 3); i += {}u) {{\n\
                     uint r = i / (kTileK >> 3);\n\
                     uint c8 = (i - r * (kTileK >> 3)) << 3;\n\
                     {ab_vec4_ty} v0 = {ab_vec4_ty}(0.0f);\n\
                     {ab_vec4_ty} v1 = {ab_vec4_ty}(0.0f);\n\
                     if (n0 + r < p.N && k0 + c8 + 7u < p.K) {{\n\
                         uint pk = *((device const uint*)(b_u8 + size_t(n0 + r) * (p.K >> 1) + ((k0 + c8) >> 1)));\n\
                         float sc = float(sc_ptr[size_t(n0 + r) * (p.K >> 5) + ((k0 + c8) >> 5)]);\n\
                         float4 q0 = float4(float(pk & 0xfu), float((pk >> 4u) & 0xfu), float((pk >> 8u) & 0xfu), float((pk >> 12u) & 0xfu)) - 8.0f;\n\
                         float4 q1 = float4(float((pk >> 16u) & 0xfu), float((pk >> 20u) & 0xfu), float((pk >> 24u) & 0xfu), float(pk >> 28u)) - 8.0f;\n\
                         v0 = {ab_vec4_ty}(q0 * sc);\n\
                         v1 = {ab_vec4_ty}(q1 * sc);\n\
                     }}\n\
                     *((threadgroup {ab_vec4_ty}*)(b_tile + r * kStrideB + c8)) = v0;\n\
                     *((threadgroup {ab_vec4_ty}*)(b_tile + r * kStrideB + c8 + 4u)) = v1;\n\
                 }}",
                sched.block_threads
            ),
            _ => format!(
                "for (uint i = tid; i < kTileN * kTileK; i += {}u) {{\n\
                     uint r = i / kTileK;\n\
                     uint c = i - r * kTileK;\n\
                     float v = (n0 + r < p.N && k0 + c < p.K) ? {b_load_fn}(b[size_t(n0 + r) * p.K + k0 + c]) : 0.0f;\n\
                     b_tile[r * kStrideB + c] = {ab_ty}(v);\n\
                 }}",
                sched.block_threads
            ),
        };

        let _ = writeln!(
            out,
            "    constexpr uint kSgM = {sg_m}u;\n\
             constexpr uint kSgN = {sg_n}u;\n\
             constexpr uint kSubM = {sub_m}u;\n\
             constexpr uint kSubN = {sub_n}u;\n\
             (void)kSgM; (void)kSubM; (void)kSubN;\n\
             threadgroup float sg_out[{active_sgs}u * 64u];\n\
             uint sg_r0 = (sg / kSgN) * (kSubM * 8u);\n\
             uint sg_c0 = (sg % kSgN) * (kSubN * 8u);"
        );
        // Scalar-unrolled simdgroup accumulators (zero local arrays -> zero Apple AGX register spills).
        for mi in 0..sub_m {
            for ni in 0..sub_n {
                let _ = writeln!(
                    out,
                    "    simdgroup_float8x8 acc_{mi}_{ni} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"
                );
            }
        }
        let _ = writeln!(
            out,
            "    for (uint k0 = 0u; k0 < p.K; k0 += kTileK) {{\n\
                 if (m0 + kTileM <= p.M && k0 + kTileK <= p.K && (p.K & 3u) == 0u) {{\n\
                     for (uint i = tid; i < kTileM * (kTileK >> 2); i += {}u) {{\n\
                         uint r = i / (kTileK >> 2);\n\
                         uint c4 = (i - r * (kTileK >> 2)) << 2;\n\
                         *((threadgroup {ab_vec4_ty}*)(a_tile + r * kStrideA + c4)) = {a_vec4_load};\n\
                     }}\n\
                 }} else {{\n\
                     for (uint i = tid; i < kTileM * kTileK; i += {}u) {{\n\
                         uint r = i / kTileK;\n\
                         uint c = i - r * kTileK;\n\
                         float v = (m0 + r < p.M && k0 + c < p.K) ? {a_load_fn}(a[size_t(m0 + r) * p.K + k0 + c]) : 0.0f;\n\
                         a_tile[r * kStrideA + c] = {ab_ty}(v);\n\
                     }}\n\
                 }}\n\
                 {b_tile_load}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 if (sg < {active_sgs}u) {{\n\
                     for (uint kk = 0u; kk < kTileK; kk += 8u) {{",
            sched.block_threads, sched.block_threads
        );
        for mi in 0..sub_m {
            let mo = mi * 8;
            let _ = writeln!(
                out,
                "                {ab_mat_ty} ma_{mi};\n\
                 simdgroup_load(ma_{mi}, a_tile + (sg_r0 + {mo}u) * kStrideA + kk, kStrideA);"
            );
        }
        for ni in 0..sub_n {
            let no = ni * 8;
            let _ = writeln!(
                out,
                "                {ab_mat_ty} mb_{ni};\n\
                 simdgroup_load(mb_{ni}, b_tile + (sg_c0 + {no}u) * kStrideB + kk, kStrideB, ulong2(0), true);"
            );
        }
        for mi in 0..sub_m {
            for ni in 0..sub_n {
                let _ = writeln!(
                    out,
                    "                simdgroup_multiply_accumulate(acc_{mi}_{ni}, ma_{mi}, mb_{ni}, acc_{mi}_{ni});"
                );
            }
        }
        let _ = writeln!(
            out,
            "            }}\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}"
        );

        let outer_expr = if matches!(
            weight_enc,
            QuantEncoding::Nvfp4 | QuantEncoding::Fp8E4m3 | QuantEncoding::Int8
        ) {
            "w_outer[c]"
        } else {
            "1.0f"
        };
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: outer_expr,
            residual_expr: "float(residual[out_idx])",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: effective_out,
            indent: "                    ",
        };
        let epilogue_src = emit_metal_epilogue(&program.epilogue, &epilogue_ctx);
        let _ = writeln!(
            out,
            "    if (sg < {active_sgs}u) {{\n\
                 threadgroup float* w_out = sg_out + sg * 64u;"
        );
        for mi in 0..sub_m {
            let mo = mi * 8;
            for ni in 0..sub_n {
                let no = ni * 8;
                let _ = writeln!(
                    out,
                    "        {{\n\
                         simdgroup_store(acc_{mi}_{ni}, w_out, 8u);\n\
                         simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                         for (uint e = 0u; e < 2u; ++e) {{\n\
                             uint idx = lane + e * 32u;\n\
                             uint r = m0 + sg_r0 + {mo}u + (idx >> 3);\n\
                             uint c = n0 + sg_c0 + {no}u + (idx & 7u);\n\
                             if (r < p.M && c < p.N) {{\n\
                                 uint out_idx = r * p.N + c;\n\
                                 float val = w_out[idx];"
                );
                out.push_str(&epilogue_src);
                let _ = writeln!(
                    out,
                    "                }}\n\
                         }}\n\
                         simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                     }}"
                );
            }
        }
        if can_use_mpp {
            let _ = writeln!(out, "    }}\n#endif\n}}");
        } else {
            let _ = writeln!(out, "    }}\n}}");
        }
        return [grid_x, grid_y, 1];
    }

    let _ = writeln!(
        out,
        "    threadgroup float c_tile[kTileM * kTileN];\n\
         for (uint i = tid; i < kTileM * kTileN; i += {}u) {{\n\
             uint r = m0 + i / kTileN;\n\
             uint c = n0 + i % kTileN;\n\
             float s = 0.0f;\n\
             if (r < p.M && c < p.N) {{\n\
                 for (uint kk = 0u; kk < p.K; ++kk) {{\n\
                     s = fma({a_load_fn}(a[size_t(r) * p.K + kk]), {b_load_fn}(b[size_t(c) * p.K + kk]), s);\n\
                 }}\n\
             }}\n\
             c_tile[i] = s;\n\
         }}\n\
         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         for (uint i = tid; i < kTileM * kTileN; i += {}u) {{\n\
             uint r = m0 + i / kTileN;\n\
             uint c = n0 + i % kTileN;\n\
             if (r < p.M && c < p.N) {{\n\
                 uint out_idx = r * p.N + c;\n\
                 float val = c_tile[i];",
        sched.block_threads, sched.block_threads
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0f",
        residual_expr: "float(residual[out_idx])",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "out_idx",
        default_out_enc: effective_out,
        indent: "            ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    if can_use_mpp {
        let _ = writeln!(out, "        }}\n    }}\n#endif\n}}");
    } else {
        let _ = writeln!(out, "        }}\n    }}\n}}");
    }
    [grid_x, grid_y, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::RmsNorm fields directly for vectorized MSL codegen."
)]
fn emit_rms_norm(
    out: &mut String,
    sym: &str,
    hidden: usize,
    eps: f32,
    one_plus_weight: bool,
    residual_add: bool,
    act_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let act_ty = act_enc.metal_storage_type();
    let effective_out = req.quantize_out.unwrap_or(act_enc);
    let out_ty = effective_out.metal_storage_type();
    let x_vec4 = match act_enc {
        QuantEncoding::Bf16 => "bf16x4_to_f4(*((device const uint2*)(x + base + c)))",
        QuantEncoding::F16 => "float4(*((device const half4*)(x + base + c)))",
        _ => "*((device const float4*)(x + base + c))",
    };
    let res_vec4 = match act_enc {
        QuantEncoding::Bf16 => "bf16x4_to_f4(*((device const uint2*)(residual + base + c)))",
        QuantEncoding::F16 => "float4(*((device const half4*)(residual + base + c)))",
        _ => "*((device const float4*)(residual + base + c))",
    };
    let wt_vec4 = match act_enc {
        QuantEncoding::Bf16 => "bf16x4_to_f4(*((device const uint2*)(weight + c)))",
        QuantEncoding::F16 => "float4(*((device const half4*)(weight + c)))",
        _ => "*((device const float4*)(weight + c))",
    };
    let weight_expr = if one_plus_weight {
        "1.0f + float(weight[c])"
    } else {
        "float(weight[c])"
    };
    let weight_vec_expr = if one_plus_weight {
        format!("1.0f + {wt_vec4}")
    } else {
        wt_vec4.to_owned()
    };
    let fast_vec_out = (program.epilogue.is_empty()
        || (program.epilogue.len() == 1
            && matches!(program.epilogue[0], crate::dsl::EpilogueOp::QuantizeOut(_))))
        && matches!(
            effective_out,
            QuantEncoding::Bf16 | QuantEncoding::F16 | QuantEncoding::F32
        );
    let store_x4 = match act_enc {
        QuantEncoding::F32 => "*((device float4*)(x + base + c)) = xv;",
        QuantEncoding::F16 => "*((device half4*)(x + base + c)) = half4(xv);",
        _ => "*((device bfloat4*)(x + base + c)) = bfloat4(xv);",
    };
    let store_out4 = match effective_out {
        QuantEncoding::F32 => "*((device float4*)(out + base + c)) = yv;",
        QuantEncoding::F16 => "*((device half4*)(out + base + c)) = half4(yv);",
        _ => "*((device bfloat4*)(out + base + c)) = bfloat4(yv);",
    };

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint rows;\n\
             uint hidden;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device {act_ty}* x [[buffer(0)]],\n\
             device const {act_ty}* weight [[buffer(1)]],\n\
             device {out_ty}* out [[buffer(2)]],\n\
             device const {act_ty}* residual [[buffer(3)]],\n\
             device uchar* out_scales [[buffer(4)]],\n\
             constant {sym}_params& p [[buffer(5)]],\n\
             uint row [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kBlockThreads = {}u;\n\
             constexpr uint kSgs = kBlockThreads / 32u;\n\
             constexpr uint kDefaultHidden = {hidden}u;\n\
             constexpr float kEps = {eps:.8e}f;\n\
             (void)kDefaultHidden;\n\
             if (row >= p.rows) return;\n\
             threadgroup float sg_sum[kSgs];\n\
             uint base = row * p.hidden;\n\
             float sum_sq = 0.0f;\n\
             if ((p.hidden & 3u) == 0u) {{\n\
                 for (uint c = tid << 2; c < p.hidden; c += kBlockThreads << 2) {{\n\
                     float4 xv = {x_vec4};",
        sched.block_threads
    );
    if residual_add {
        let _ = writeln!(
            out,
            "            xv += {res_vec4};\n\
             {store_x4}"
        );
    }
    let _ = writeln!(
        out,
        "            sum_sq += dot(xv, xv);\n\
             }}\n\
         }} else {{\n\
             for (uint c = tid; c < p.hidden; c += kBlockThreads) {{\n\
                 float xv = float(x[base + c]);"
    );
    if residual_add {
        let _ = writeln!(
            out,
            "            xv += float(residual[base + c]);\n\
             x[base + c] = {act_ty}(xv);"
        );
    }
    let _ = writeln!(
        out,
        "            sum_sq = fma(xv, xv, sum_sq);\n\
             }}\n\
         }}\n\
         float ss = simd_sum(sum_sq);\n\
         if (lane == 0u) sg_sum[sg] = ss;\n\
         threadgroup_barrier(mem_flags::mem_threadgroup);\n\
         float total_sq = (lane < kSgs) ? sg_sum[lane] : 0.0f;\n\
         total_sq = simd_sum(total_sq);\n\
         float inv_rms = rsqrt(total_sq / float(p.hidden) + kEps);"
    );
    if fast_vec_out {
        let _ = writeln!(
            out,
            "    if ((p.hidden & 3u) == 0u) {{\n\
                 for (uint c = tid << 2; c < p.hidden; c += kBlockThreads << 2) {{\n\
                     float4 xv = {x_vec4};\n\
                     float4 wv = {weight_vec_expr};\n\
                     float4 yv = xv * inv_rms * wv;\n\
                     {store_out4}\n\
                 }}\n\
                 return;\n\
             }}"
        );
    }
    let _ = writeln!(
        out,
        "    for (uint c = tid; c < p.hidden; c += kBlockThreads) {{\n\
             uint out_idx = base + c;\n\
             float val = float(x[out_idx]) * inv_rms * ({weight_expr});"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0f",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "out_scales",
        out_idx: "out_idx",
        default_out_enc: effective_out,
        indent: "        ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Passes unpacked KernelBody::SwiGluFused fields directly for vectorized MSL codegen."
)]
fn emit_swiglu_fused(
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

    match weight_enc {
        QuantEncoding::Nvfp4 => {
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
        }
        QuantEncoding::Int4G64 => {
            let load_xa = emit_msl_load_x_f4("xa", "v", 4, act_enc, "        ");
            let load_xb = emit_msl_load_x_f4("xb", "vb", 4, act_enc, "        ");
            let load_xt = emit_msl_load_x_f4("xt", "v", 4, act_enc, "        ");
            let _ = writeln!(
                out,
                "    // Zero-spill fused gate+up affine Q4G64: 1 uint2 = 16 nibbles, half2 split-SOA scales/biases.\n\
                 uint u2_per_row = p.hidden >> 4;\n\
                 uint groups_per_row = p.hidden >> 6;\n\
                 device const uint2* wg_u2 = (device const uint2*)w_gate;\n\
                 device const uint2* wu_u2 = (device const uint2*)w_up;\n\
                 device const half2* sg_all = (device const half2*)gate_scales;\n\
                 device const half2* su_all = (device const half2*)up_scales;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "    device const uint2* wgr_{r} = wg_u2 + rr_{r} * size_t(u2_per_row);\n\
                     device const uint2* wur_{r} = wu_u2 + rr_{r} * size_t(u2_per_row);\n\
                     device const half2* sgr_{r} = sg_all + rr_{r} * size_t(groups_per_row);\n\
                     device const half2* sur_{r} = su_all + rr_{r} * size_t(groups_per_row);"
                );
            }
            let _ = writeln!(
                out,
                "    uint v = lane;\n\
                 for (; v + 32u < u2_per_row; v += 64u) {{\n\
                     uint vb = v + 32u;\n\
                 {load_xa}\
                 {load_xb}\
                     float4 xsa = (xa0 + xa1) + (xa2 + xa3);\n\
                     float xsum_a = (xsa.x + xsa.y) + (xsa.z + xsa.w);\n\
                     float4 xsb = (xb0 + xb1) + (xb2 + xb3);\n\
                     float xsum_b = (xsb.x + xsb.y) + (xsb.z + xsb.w);\n\
                     uint ga = v >> 2;\n\
                     uint gb = vb >> 2;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "        uint2 wga_{r} = wgr_{r}[v], wgb_{r} = wgr_{r}[vb];\n\
                     uint2 wua_{r} = wur_{r}[v], wub_{r} = wur_{r}[vb];\n\
                     half2 sbga_{r} = sgr_{r}[ga], sbgb_{r} = sgr_{r}[gb];\n\
                     half2 sbua_{r} = sur_{r}[ga], sbub_{r} = sur_{r}[gb];\n\
                     float dga_{r} = q4_u32_dot(wga_{r}.x, xa0, xa1) + q4_u32_dot(wga_{r}.y, xa2, xa3);\n\
                     float dgb_{r} = q4_u32_dot(wgb_{r}.x, xb0, xb1) + q4_u32_dot(wgb_{r}.y, xb2, xb3);\n\
                     float dua_{r} = q4_u32_dot(wua_{r}.x, xa0, xa1) + q4_u32_dot(wua_{r}.y, xa2, xa3);\n\
                     float dub_{r} = q4_u32_dot(wub_{r}.x, xb0, xb1) + q4_u32_dot(wub_{r}.y, xb2, xb3);\n\
                     acc_g_{r} = fma(dga_{r}, float(sbga_{r}.x), fma(xsum_a, float(sbga_{r}.y), acc_g_{r}));\n\
                     acc_g_{r} = fma(dgb_{r}, float(sbgb_{r}.x), fma(xsum_b, float(sbgb_{r}.y), acc_g_{r}));\n\
                     acc_u_{r} = fma(dua_{r}, float(sbua_{r}.x), fma(xsum_a, float(sbua_{r}.y), acc_u_{r}));\n\
                     acc_u_{r} = fma(dub_{r}, float(sbub_{r}.x), fma(xsum_b, float(sbub_{r}.y), acc_u_{r}));"
                );
            }
            let _ = writeln!(
                out,
                "    }}\n\
                 for (; v < u2_per_row; v += 32u) {{\n\
                 {load_xt}\
                     float4 xst = (xt0 + xt1) + (xt2 + xt3);\n\
                     float xsum = (xst.x + xst.y) + (xst.z + xst.w);\n\
                     uint g = v >> 2;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "        uint2 wgt_{r} = wgr_{r}[v], wut_{r} = wur_{r}[v];\n\
                     half2 sbgt_{r} = sgr_{r}[g], sbut_{r} = sur_{r}[g];\n\
                     float dgt_{r} = q4_u32_dot(wgt_{r}.x, xt0, xt1) + q4_u32_dot(wgt_{r}.y, xt2, xt3);\n\
                     float dut_{r} = q4_u32_dot(wut_{r}.x, xt0, xt1) + q4_u32_dot(wut_{r}.y, xt2, xt3);\n\
                     acc_g_{r} = fma(dgt_{r}, float(sbgt_{r}.x), fma(xsum, float(sbgt_{r}.y), acc_g_{r}));\n\
                     acc_u_{r} = fma(dut_{r}, float(sbut_{r}.x), fma(xsum, float(sbut_{r}.y), acc_u_{r}));"
                );
            }
            let _ = writeln!(out, "    }}");
        }
        QuantEncoding::Int4G32 => {
            let load_xt = emit_msl_load_x_f4("xt", "v", 4, act_enc, "        ");
            let _ = writeln!(
                out,
                "    uint u2_per_row = p.hidden >> 4;\n\
                 uint groups_per_row = p.hidden >> 5;\n\
                 device const uint2* wg_u2 = (device const uint2*)w_gate;\n\
                 device const uint2* wu_u2 = (device const uint2*)w_up;\n\
                 device const half* sg_all = (device const half*)gate_scales;\n\
                 device const half* su_all = (device const half*)up_scales;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "    device const uint2* wgr_{r} = wg_u2 + rr_{r} * size_t(u2_per_row);\n\
                     device const uint2* wur_{r} = wu_u2 + rr_{r} * size_t(u2_per_row);\n\
                     device const half* sgr_{r} = sg_all + rr_{r} * size_t(groups_per_row);\n\
                     device const half* sur_{r} = su_all + rr_{r} * size_t(groups_per_row);"
                );
            }
            let _ = writeln!(
                out,
                "    for (uint v = lane; v < u2_per_row; v += 32u) {{\n\
                 {load_xt}\
                     float4 xst = (xt0 + xt1) + (xt2 + xt3);\n\
                     float xsum = (xst.x + xst.y) + (xst.z + xst.w);\n\
                     uint g = v >> 1;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "        uint2 wgt_{r} = wgr_{r}[v], wut_{r} = wur_{r}[v];\n\
                     float dgt_{r} = q4_u32_dot(wgt_{r}.x, xt0, xt1) + q4_u32_dot(wgt_{r}.y, xt2, xt3);\n\
                     float dut_{r} = q4_u32_dot(wut_{r}.x, xt0, xt1) + q4_u32_dot(wut_{r}.y, xt2, xt3);\n\
                     acc_g_{r} = fma(float(sgr_{r}[g]), fma(-8.0f, xsum, dgt_{r}), acc_g_{r});\n\
                     acc_u_{r} = fma(float(sur_{r}[g]), fma(-8.0f, xsum, dut_{r}), acc_u_{r});"
                );
            }
            let _ = writeln!(out, "    }}");
        }
        QuantEncoding::Mxfp8 | QuantEncoding::Fp8E4m3 | QuantEncoding::Int8 => {
            let load_xt = emit_msl_load_x_f4("xt", "v", 4, act_enc, "        ");
            let is_mx = weight_enc == QuantEncoding::Mxfp8;
            let dot_fn = if weight_enc == QuantEncoding::Int8 {
                "i8_u32_dot"
            } else {
                "fp8_u32_dot"
            };
            let _ = writeln!(
                out,
                "    // Zero-spill fused gate+up 8-bit (FP8/MXFP8/INT8): 1 uint4 = 16 weights, branchless ALU decode, scalar row pointers.\n\
                 uint u4_per_row = p.hidden >> 4;\n\
                 device const uint4* wg_u4 = (device const uint4*)w_gate;\n\
                 device const uint4* wu_u4 = (device const uint4*)w_up;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "    device const uint4* wgr_{r} = wg_u4 + rr_{r} * size_t(u4_per_row);\n\
                     device const uint4* wur_{r} = wu_u4 + rr_{r} * size_t(u4_per_row);"
                );
                if is_mx {
                    let _ = writeln!(
                        out,
                        "    device const uchar* sgr_{r} = gate_scales + rr_{r} * size_t(p.hidden >> 5);\n\
                         device const uchar* sur_{r} = up_scales + rr_{r} * size_t(p.hidden >> 5);"
                    );
                }
            }
            let _ = writeln!(
                out,
                "    for (uint v = lane; v < u4_per_row; v += 32u) {{\n\
                 {load_xt}"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "        uint4 wgt_{r} = wgr_{r}[v], wut_{r} = wur_{r}[v];\n\
                     float dgt_{r} = ({dot_fn}(wgt_{r}.x, xt0) + {dot_fn}(wgt_{r}.y, xt1)) +\n\
                                     ({dot_fn}(wgt_{r}.z, xt2) + {dot_fn}(wgt_{r}.w, xt3));\n\
                     float dut_{r} = ({dot_fn}(wut_{r}.x, xt0) + {dot_fn}(wut_{r}.y, xt1)) +\n\
                                     ({dot_fn}(wut_{r}.z, xt2) + {dot_fn}(wut_{r}.w, xt3));"
                );
                if is_mx {
                    let _ = writeln!(
                        out,
                        "        acc_g_{r} = fma(ue8m0_to_f32(sgr_{r}[v >> 1]), dgt_{r}, acc_g_{r});\n\
                         acc_u_{r} = fma(ue8m0_to_f32(sur_{r}[v >> 1]), dut_{r}, acc_u_{r});"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "        acc_g_{r} += dgt_{r};\n\
                         acc_u_{r} += dut_{r};"
                    );
                }
            }
            let _ = writeln!(out, "    }}");
        }
        QuantEncoding::Bf16 | QuantEncoding::F16 => {
            let load_xa = emit_msl_load_x_f4("xa", "v", 2, act_enc, "        ");
            let load_xb = emit_msl_load_x_f4("xb", "vb", 2, act_enc, "        ");
            let load_xt = emit_msl_load_x_f4("xt", "v", 2, act_enc, "        ");
            let _ = writeln!(
                out,
                "    uint u4_per_row = p.hidden >> 3;\n\
                 device const uint4* wg_u4 = (device const uint4*)w_gate;\n\
                 device const uint4* wu_u4 = (device const uint4*)w_up;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "    device const uint4* wgr_{r} = wg_u4 + rr_{r} * size_t(u4_per_row);\n\
                     device const uint4* wur_{r} = wu_u4 + rr_{r} * size_t(u4_per_row);"
                );
            }
            let _ = writeln!(
                out,
                "    uint v = lane;\n\
                 for (; v + 32u < u4_per_row; v += 64u) {{\n\
                     uint vb = v + 32u;\n\
                 {load_xa}\
                 {load_xb}"
            );
            for r in 0..rps {
                if weight_enc == QuantEncoding::Bf16 {
                    let _ = writeln!(
                        out,
                        "        uint4 wga_{r} = wgr_{r}[v], wua_{r} = wur_{r}[v];\n\
                         uint4 wgb_{r} = wgr_{r}[vb], wub_{r} = wur_{r}[vb];\n\
                         acc_g_{r} += (dot(bf16x4_to_f4(uint2(wga_{r}.x, wga_{r}.y)), xa0) + dot(bf16x4_to_f4(uint2(wga_{r}.z, wga_{r}.w)), xa1))\n\
                                    + (dot(bf16x4_to_f4(uint2(wgb_{r}.x, wgb_{r}.y)), xb0) + dot(bf16x4_to_f4(uint2(wgb_{r}.z, wgb_{r}.w)), xb1));\n\
                         acc_u_{r} += (dot(bf16x4_to_f4(uint2(wua_{r}.x, wua_{r}.y)), xa0) + dot(bf16x4_to_f4(uint2(wua_{r}.z, wua_{r}.w)), xa1))\n\
                                    + (dot(bf16x4_to_f4(uint2(wub_{r}.x, wub_{r}.y)), xb0) + dot(bf16x4_to_f4(uint2(wub_{r}.z, wub_{r}.w)), xb1));"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "        uint4 wga_{r} = wgr_{r}[v], wua_{r} = wur_{r}[v];\n\
                         uint4 wgb_{r} = wgr_{r}[vb], wub_{r} = wur_{r}[vb];\n\
                         acc_g_{r} += (dot(float4(as_type<half4>(uint2(wga_{r}.x, wga_{r}.y))), xa0) + dot(float4(as_type<half4>(uint2(wga_{r}.z, wga_{r}.w))), xa1))\n\
                                    + (dot(float4(as_type<half4>(uint2(wgb_{r}.x, wgb_{r}.y))), xb0) + dot(float4(as_type<half4>(uint2(wgb_{r}.z, wgb_{r}.w))), xb1));\n\
                         acc_u_{r} += (dot(float4(as_type<half4>(uint2(wua_{r}.x, wua_{r}.y))), xa0) + dot(float4(as_type<half4>(uint2(wua_{r}.z, wua_{r}.w))), xa1))\n\
                                    + (dot(float4(as_type<half4>(uint2(wub_{r}.x, wub_{r}.y))), xb0) + dot(float4(as_type<half4>(uint2(wub_{r}.z, wub_{r}.w))), xb1));"
                    );
                }
            }
            let _ = writeln!(
                out,
                "    }}\n\
                 for (; v < u4_per_row; v += 32u) {{\n\
                 {load_xt}"
            );
            for r in 0..rps {
                if weight_enc == QuantEncoding::Bf16 {
                    let _ = writeln!(
                        out,
                        "        uint4 wgt_{r} = wgr_{r}[v], wut_{r} = wur_{r}[v];\n\
                         acc_g_{r} += dot(bf16x4_to_f4(uint2(wgt_{r}.x, wgt_{r}.y)), xt0) + dot(bf16x4_to_f4(uint2(wgt_{r}.z, wgt_{r}.w)), xt1);\n\
                         acc_u_{r} += dot(bf16x4_to_f4(uint2(wut_{r}.x, wut_{r}.y)), xt0) + dot(bf16x4_to_f4(uint2(wut_{r}.z, wut_{r}.w)), xt1);"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "        uint4 wgt_{r} = wgr_{r}[v], wut_{r} = wur_{r}[v];\n\
                         acc_g_{r} += dot(float4(as_type<half4>(uint2(wgt_{r}.x, wgt_{r}.y))), xt0) + dot(float4(as_type<half4>(uint2(wgt_{r}.z, wgt_{r}.w))), xt1);\n\
                         acc_u_{r} += dot(float4(as_type<half4>(uint2(wut_{r}.x, wut_{r}.y))), xt0) + dot(float4(as_type<half4>(uint2(wut_{r}.z, wut_{r}.w))), xt1);"
                    );
                }
            }
            let _ = writeln!(out, "    }}");
        }
        QuantEncoding::F64
        | QuantEncoding::F32
        | QuantEncoding::U8
        | QuantEncoding::U16
        | QuantEncoding::I32
        | QuantEncoding::U32
        | QuantEncoding::I64
        | QuantEncoding::U64 => {
            let load_xt = emit_msl_load_x_f4("xt", "v", 1, act_enc, "        ");
            let _ = writeln!(
                out,
                "    uint f4_per_row = p.hidden >> 2;\n\
                 device const float4* wg_f4 = (device const float4*)w_gate;\n\
                 device const float4* wu_f4 = (device const float4*)w_up;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "    device const float4* wgr_{r} = wg_f4 + rr_{r} * size_t(f4_per_row);\n\
                     device const float4* wur_{r} = wu_f4 + rr_{r} * size_t(f4_per_row);"
                );
            }
            let _ = writeln!(
                out,
                "    for (uint v = lane; v < f4_per_row; v += 32u) {{\n\
                 {load_xt}"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "        acc_g_{r} += dot(wgr_{r}[v], xt0);\n\
                     acc_u_{r} += dot(wur_{r}[v], xt0);"
                );
            }
            let _ = writeln!(out, "    }}");
        }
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
fn emit_moe_combine(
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
                 (void)x_u4;"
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

#[expect(
    clippy::too_many_lines,
    reason = "Dispatches vectorized inner K-loops across Int4G64, Int4G32, FP8/MXFP8/INT8, BF16/F16, and F32 MoE weight formats."
)]
fn emit_moe_combine_generic_k_loop(
    out: &mut String,
    weight_enc: QuantEncoding,
    rps: u32,
    ind: &str,
) {
    match weight_enc {
        QuantEncoding::Int4G64 => {
            let _ = writeln!(
                out,
                "{ind}uint u2_per_row = p.intermediate >> 4;\n\
                 {ind}uint sb_per_row = p.intermediate >> 6;\n\
                 {ind}device const uint2* wd_u2 = (device const uint2*)w_down;\n\
                 {ind}device const half2* sb_h2 = (device const half2*)w_scales;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "{ind}device const uint2* wr_{r} = wd_u2 + grow_{r} * size_t(u2_per_row);\n\
                     {ind}device const half2* sr_{r} = sb_h2 + grow_{r} * size_t(sb_per_row);"
                );
            }
            let _ = writeln!(
                out,
                "{ind}for (uint v = lane; v < u2_per_row; v += 32u) {{\n\
                 {ind}    uint4 xu0 = x_u4[v * 2u + 0u];\n\
                 {ind}    uint4 xu1 = x_u4[v * 2u + 1u];\n\
                 {ind}    float4 xt0 = bf16x4_to_f4(xu0.xy), xt1 = bf16x4_to_f4(xu0.zw);\n\
                 {ind}    float4 xt2 = bf16x4_to_f4(xu1.xy), xt3 = bf16x4_to_f4(xu1.zw);\n\
                 {ind}    float sum_xt = (xt0.x + xt0.y + xt0.z + xt0.w) + (xt1.x + xt1.y + xt1.z + xt1.w)\n\
                 {ind}                 + (xt2.x + xt2.y + xt2.z + xt2.w) + (xt3.x + xt3.y + xt3.z + xt3.w);\n\
                 {ind}    uint grp = v >> 2;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "{ind}    uint2 wt_{r} = wr_{r}[v];\n\
                     {ind}    half2 sbt_{r} = sr_{r}[grp];\n\
                     {ind}    float qd_{r} = q4_u32_dot(wt_{r}.x, xt0, xt1) + q4_u32_dot(wt_{r}.y, xt2, xt3);\n\
                     {ind}    acc_{r} = fma(qd_{r}, float(sbt_{r}.x), fma(sum_xt, float(sbt_{r}.y), acc_{r}));"
                );
            }
            let _ = writeln!(out, "{ind}}}");
        }
        QuantEncoding::Int4G32 => {
            let _ = writeln!(
                out,
                "{ind}uint u4_per_row = p.intermediate >> 5;\n\
                 {ind}device const uint4* wd_u4 = (device const uint4*)w_down;\n\
                 {ind}device const half* sc_h = (device const half*)w_scales;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "{ind}device const uint4* wr_{r} = wd_u4 + grow_{r} * size_t(u4_per_row);\n\
                     {ind}device const half* sr_{r} = sc_h + grow_{r} * size_t(u4_per_row);"
                );
            }
            let _ = writeln!(
                out,
                "{ind}for (uint v = lane; v < u4_per_row; v += 32u) {{\n\
                 {ind}    uint4 xu0 = x_u4[v * 4u + 0u], xu1 = x_u4[v * 4u + 1u];\n\
                 {ind}    uint4 xu2 = x_u4[v * 4u + 2u], xu3 = x_u4[v * 4u + 3u];\n\
                 {ind}    float4 x0 = bf16x4_to_f4(xu0.xy), x1 = bf16x4_to_f4(xu0.zw);\n\
                 {ind}    float4 x2 = bf16x4_to_f4(xu1.xy), x3 = bf16x4_to_f4(xu1.zw);\n\
                 {ind}    float4 x4 = bf16x4_to_f4(xu2.xy), x5 = bf16x4_to_f4(xu2.zw);\n\
                 {ind}    float4 x6 = bf16x4_to_f4(xu3.xy), x7 = bf16x4_to_f4(xu3.zw);"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "{ind}    uint4 wt_{r} = wr_{r}[v];\n\
                     {ind}    float d_{r} = (q4s_u32_dot(wt_{r}.x, x0, x1) + q4s_u32_dot(wt_{r}.y, x2, x3))\n\
                     {ind}                + (q4s_u32_dot(wt_{r}.z, x4, x5) + q4s_u32_dot(wt_{r}.w, x6, x7));\n\
                     {ind}    acc_{r} = fma(d_{r}, float(sr_{r}[v]), acc_{r});"
                );
            }
            let _ = writeln!(out, "{ind}}}");
        }
        QuantEncoding::Mxfp8 | QuantEncoding::Fp8E4m3 | QuantEncoding::Int8 => {
            let is_mx = weight_enc == QuantEncoding::Mxfp8;
            let dot_fn = if weight_enc == QuantEncoding::Int8 {
                "i8_u32_dot"
            } else {
                "fp8_u32_dot"
            };
            let _ = writeln!(
                out,
                "{ind}uint u4_per_row = p.intermediate >> 4;\n\
                 {ind}device const uint4* wd_u4 = (device const uint4*)w_down;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "{ind}device const uint4* wr_{r} = wd_u4 + grow_{r} * size_t(u4_per_row);"
                );
                if is_mx {
                    let _ = writeln!(
                        out,
                        "{ind}device const uchar* sr_{r} = w_scales + grow_{r} * size_t(p.intermediate >> 5);"
                    );
                }
            }
            let _ = writeln!(
                out,
                "{ind}for (uint v = lane; v < u4_per_row; v += 32u) {{\n\
                 {ind}    uint4 xu0 = x_u4[v * 2u + 0u];\n\
                 {ind}    uint4 xu1 = x_u4[v * 2u + 1u];\n\
                 {ind}    float4 xt0 = bf16x4_to_f4(xu0.xy), xt1 = bf16x4_to_f4(xu0.zw);\n\
                 {ind}    float4 xt2 = bf16x4_to_f4(xu1.xy), xt3 = bf16x4_to_f4(xu1.zw);"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "{ind}    uint4 wt_{r} = wr_{r}[v];\n\
                     {ind}    float dt_{r} = ({dot_fn}(wt_{r}.x, xt0) + {dot_fn}(wt_{r}.y, xt1))\n\
                     {ind}                 + ({dot_fn}(wt_{r}.z, xt2) + {dot_fn}(wt_{r}.w, xt3));"
                );
                if is_mx {
                    let _ = writeln!(
                        out,
                        "{ind}    acc_{r} = fma(ue8m0_to_f32(sr_{r}[v >> 1]), dt_{r}, acc_{r});"
                    );
                } else {
                    let _ = writeln!(out, "{ind}    acc_{r} += dt_{r};");
                }
            }
            let _ = writeln!(out, "{ind}}}");
        }
        QuantEncoding::Bf16 | QuantEncoding::F16 => {
            let _ = writeln!(
                out,
                "{ind}uint u4_per_row = p.intermediate >> 3;\n\
                 {ind}device const uint4* wd_u4 = (device const uint4*)w_down;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "{ind}device const uint4* wr_{r} = wd_u4 + grow_{r} * size_t(u4_per_row);"
                );
            }
            let _ = writeln!(
                out,
                "{ind}uint v = lane;\n\
                 {ind}for (; v + 32u < u4_per_row; v += 64u) {{\n\
                 {ind}    uint vb = v + 32u;\n\
                 {ind}    uint4 xua = x_u4[v], xub = x_u4[vb];\n\
                 {ind}    float4 xa0 = bf16x4_to_f4(xua.xy), xa1 = bf16x4_to_f4(xua.zw);\n\
                 {ind}    float4 xb0 = bf16x4_to_f4(xub.xy), xb1 = bf16x4_to_f4(xub.zw);"
            );
            for r in 0..rps {
                if weight_enc == QuantEncoding::Bf16 {
                    let _ = writeln!(
                        out,
                        "{ind}    uint4 wa_{r} = wr_{r}[v], wb_{r} = wr_{r}[vb];\n\
                         {ind}    acc_{r} += (dot(bf16x4_to_f4(wa_{r}.xy), xa0) + dot(bf16x4_to_f4(wa_{r}.zw), xa1))\n\
                         {ind}             + (dot(bf16x4_to_f4(wb_{r}.xy), xb0) + dot(bf16x4_to_f4(wb_{r}.zw), xb1));"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "{ind}    uint4 wa_{r} = wr_{r}[v], wb_{r} = wr_{r}[vb];\n\
                         {ind}    acc_{r} += (dot(float4(as_type<half4>(wa_{r}.xy)), xa0) + dot(float4(as_type<half4>(wa_{r}.zw)), xa1))\n\
                         {ind}             + (dot(float4(as_type<half4>(wb_{r}.xy)), xb0) + dot(float4(as_type<half4>(wb_{r}.zw)), xb1));"
                    );
                }
            }
            let _ = writeln!(
                out,
                "{ind}}}\n\
                 {ind}for (; v < u4_per_row; v += 32u) {{\n\
                 {ind}    uint4 xut = x_u4[v];\n\
                 {ind}    float4 xt0 = bf16x4_to_f4(xut.xy), xt1 = bf16x4_to_f4(xut.zw);"
            );
            for r in 0..rps {
                if weight_enc == QuantEncoding::Bf16 {
                    let _ = writeln!(
                        out,
                        "{ind}    uint4 wt_{r} = wr_{r}[v];\n\
                         {ind}    acc_{r} += dot(bf16x4_to_f4(wt_{r}.xy), xt0) + dot(bf16x4_to_f4(wt_{r}.zw), xt1);"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "{ind}    uint4 wt_{r} = wr_{r}[v];\n\
                         {ind}    acc_{r} += dot(float4(as_type<half4>(wt_{r}.xy)), xt0) + dot(float4(as_type<half4>(wt_{r}.zw)), xt1);"
                    );
                }
            }
            let _ = writeln!(out, "{ind}}}");
        }
        _ => {
            let _ = writeln!(
                out,
                "{ind}uint f4_per_row = p.intermediate >> 2;\n\
                 {ind}device const float4* wd_f4 = (device const float4*)w_down;\n\
                 {ind}device const uint2* x_u2 = (device const uint2*)x_slot;"
            );
            for r in 0..rps {
                let _ = writeln!(
                    out,
                    "{ind}device const float4* wr_{r} = wd_f4 + grow_{r} * size_t(f4_per_row);"
                );
            }
            let _ = writeln!(
                out,
                "{ind}for (uint v = lane; v < f4_per_row; v += 32u) {{\n\
                 {ind}    float4 xt0 = bf16x4_to_f4(x_u2[v]);"
            );
            for r in 0..rps {
                let _ = writeln!(out, "{ind}    acc_{r} += dot(wr_{r}[v], xt0);");
            }
            let _ = writeln!(out, "{ind}}}");
        }
    }
}

fn msl_load_fn(enc: QuantEncoding) -> &'static str {
    if matches!(enc, QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8) {
        "e4m3_to_f32"
    } else {
        "float"
    }
}

fn msl_store_fn(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => "f32_to_fp8_e4m3_bits",
        QuantEncoding::Bf16 => "bfloat",
        QuantEncoding::F16 => "half",
        _ => "float",
    }
}

fn msl_store_expr(enc: QuantEncoding, val: &str) -> String {
    match enc {
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => format!("f32_to_fp8_e4m3_bits({val})"),
        QuantEncoding::Int8 => format!("char(clamp(rint({val}), -127.0f, 127.0f))"),
        QuantEncoding::Bf16 => format!("bfloat({val})"),
        QuantEncoding::F16 => format!("half({val})"),
        _ => val.to_owned(),
    }
}

fn emit_msl_kv_vec_load(var: &str, ptr_expr: &str, kv_enc: QuantEncoding, elems: usize) -> String {
    let elem_bytes = match kv_enc {
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 | QuantEncoding::Int8 => 1usize,
        QuantEncoding::Bf16 | QuantEncoding::F16 => 2usize,
        QuantEncoding::F32 => 4usize,
        _ => 0usize,
    };
    match elem_bytes * elems {
        2 => format!("ushort {var} = *((device const ushort*)({ptr_expr}));"),
        4 => format!("uint {var} = *((device const uint*)({ptr_expr}));"),
        8 => format!("uint2 {var} = *((device const uint2*)({ptr_expr}));"),
        16 => format!("uint4 {var} = *((device const uint4*)({ptr_expr}));"),
        32 => format!(
            "device const uint4* {var}_p = (device const uint4*)({ptr_expr});\n\
             uint4 {var}_0 = {var}_p[0]; uint4 {var}_1 = {var}_p[1];"
        ),
        64 => format!(
            "device const uint4* {var}_p = (device const uint4*)({ptr_expr});\n\
             uint4 {var}_0 = {var}_p[0]; uint4 {var}_1 = {var}_p[1];\n\
             uint4 {var}_2 = {var}_p[2]; uint4 {var}_3 = {var}_p[3];"
        ),
        _ => unreachable!("unsupported MSL vectorized KV load width"),
    }
}

fn emit_msl_kv_vec_decode(var: &str, dst: &str, kv_enc: QuantEncoding, elems: usize) -> String {
    match (kv_enc, elems) {
        (QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8, 2) => format!(
            "{dst}[0] = e4m3_to_f32(uchar({var} & 0xffu)); {dst}[1] = e4m3_to_f32(uchar({var} >> 8));"
        ),
        (QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8, 4) => {
            format!("decode_e4m3x4({var}, {dst});")
        }
        (QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8, 8) => format!(
            "decode_e4m3x4({var}.x, {dst});\n\
             decode_e4m3x4({var}.y, {dst} + 4);"
        ),
        (QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8, 16) => format!(
            "decode_e4m3x4({var}.x, {dst});\n\
             decode_e4m3x4({var}.y, {dst} + 4);\n\
             decode_e4m3x4({var}.z, {dst} + 8);\n\
             decode_e4m3x4({var}.w, {dst} + 12);"
        ),
        (QuantEncoding::Int8, 2) => {
            format!("{dst}[0] = float(char({var} & 0xffu)); {dst}[1] = float(char({var} >> 8));")
        }
        (QuantEncoding::Int8, 4) => {
            format!("decode_i8x4({var}, {dst});")
        }
        (QuantEncoding::Int8, 8) => format!(
            "decode_i8x4({var}.x, {dst});\n\
             decode_i8x4({var}.y, {dst} + 4);"
        ),
        (QuantEncoding::Int8, 16) => format!(
            "decode_i8x4({var}.x, {dst});\n\
             decode_i8x4({var}.y, {dst} + 4);\n\
             decode_i8x4({var}.z, {dst} + 8);\n\
             decode_i8x4({var}.w, {dst} + 12);"
        ),
        (QuantEncoding::Bf16, 2) => {
            format!("{dst}[0] = bf16_lo({var}); {dst}[1] = bf16_hi({var});")
        }
        (QuantEncoding::Bf16, 4) => format!("decode_bf16x4({var}, {dst});"),
        (QuantEncoding::Bf16, 8) => format!(
            "decode_bf16x4(uint2({var}.x, {var}.y), {dst});\n\
             decode_bf16x4(uint2({var}.z, {var}.w), {dst} + 4);"
        ),
        (QuantEncoding::Bf16, 16) => format!(
            "decode_bf16x4(uint2({var}_0.x, {var}_0.y), {dst});\n\
             decode_bf16x4(uint2({var}_0.z, {var}_0.w), {dst} + 4);\n\
             decode_bf16x4(uint2({var}_1.x, {var}_1.y), {dst} + 8);\n\
             decode_bf16x4(uint2({var}_1.z, {var}_1.w), {dst} + 12);"
        ),
        (QuantEncoding::F16, 2) => format!(
            "{{ half2 _h = as_type<half2>({var}); {dst}[0] = float(_h.x); {dst}[1] = float(_h.y); }}"
        ),
        (QuantEncoding::F16, 4) => format!("decode_f16x4({var}, {dst});"),
        (QuantEncoding::F16, 8) => format!(
            "decode_f16x4(uint2({var}.x, {var}.y), {dst});\n\
             decode_f16x4(uint2({var}.z, {var}.w), {dst} + 4);"
        ),
        (QuantEncoding::F16, 16) => format!(
            "decode_f16x4(uint2({var}_0.x, {var}_0.y), {dst});\n\
             decode_f16x4(uint2({var}_0.z, {var}_0.w), {dst} + 4);\n\
             decode_f16x4(uint2({var}_1.x, {var}_1.y), {dst} + 8);\n\
             decode_f16x4(uint2({var}_1.z, {var}_1.w), {dst} + 12);"
        ),
        (QuantEncoding::F32, 2) => {
            format!("{dst}[0] = as_type<float>({var}.x); {dst}[1] = as_type<float>({var}.y);")
        }
        (QuantEncoding::F32, 4) => format!(
            "{dst}[0] = as_type<float>({var}.x); {dst}[1] = as_type<float>({var}.y);\n\
             {dst}[2] = as_type<float>({var}.z); {dst}[3] = as_type<float>({var}.w);"
        ),
        (QuantEncoding::F32, 8) => format!(
            "{dst}[0] = as_type<float>({var}_0.x); {dst}[1] = as_type<float>({var}_0.y);\n\
             {dst}[2] = as_type<float>({var}_0.z); {dst}[3] = as_type<float>({var}_0.w);\n\
             {dst}[4] = as_type<float>({var}_1.x); {dst}[5] = as_type<float>({var}_1.y);\n\
             {dst}[6] = as_type<float>({var}_1.z); {dst}[7] = as_type<float>({var}_1.w);"
        ),
        (QuantEncoding::F32, 16) => format!(
            "{dst}[0] = as_type<float>({var}_0.x); {dst}[1] = as_type<float>({var}_0.y);\n\
             {dst}[2] = as_type<float>({var}_0.z); {dst}[3] = as_type<float>({var}_0.w);\n\
             {dst}[4] = as_type<float>({var}_1.x); {dst}[5] = as_type<float>({var}_1.y);\n\
             {dst}[6] = as_type<float>({var}_1.z); {dst}[7] = as_type<float>({var}_1.w);\n\
             {dst}[8] = as_type<float>({var}_2.x); {dst}[9] = as_type<float>({var}_2.y);\n\
             {dst}[10] = as_type<float>({var}_2.z); {dst}[11] = as_type<float>({var}_2.w);\n\
             {dst}[12] = as_type<float>({var}_3.x); {dst}[13] = as_type<float>({var}_3.y);\n\
             {dst}[14] = as_type<float>({var}_3.z); {dst}[15] = as_type<float>({var}_3.w);"
        ),
        _ => unreachable!("unsupported MSL vectorized KV decode"),
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::AttentionDecode fields directly for MSL codegen."
)]
fn emit_attention_decode(
    out: &mut String,
    sym: &str,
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
    let kv_ty = kv_enc.metal_storage_type();
    let kv_load = msl_load_fn(kv_enc);
    let threads = program.schedule.block_threads;
    let threads_usize = threads as usize;
    let num_warps = (threads_usize / 32).max(1);
    let gqa_ratio = (num_q_heads / num_kv_heads.max(1)).max(1);
    let elems_per_lane = head_dim / 32;
    let supported_kv_vec = matches!(
        kv_enc,
        QuantEncoding::Fp8E4m3
            | QuantEncoding::Mxfp8
            | QuantEncoding::Int8
            | QuantEncoding::Bf16
            | QuantEncoding::F16
            | QuantEncoding::F32
    );
    let base_vec = head_dim.is_multiple_of(32)
        && matches!(elems_per_lane, 2 | 4 | 8 | 16)
        && threads_usize >= 32
        && threads_usize.is_multiple_of(32)
        && supported_kv_vec;
    let one_sg_per_q = base_vec && gqa_group_shared && gqa_ratio > 1 && num_warps == gqa_ratio;
    let fast_vec =
        base_vec && (!gqa_group_shared || one_sg_per_q || gqa_ratio * elems_per_lane <= 64);

    let mut bufs = vec![
        "device const bfloat* q [[buffer(0)]]".to_owned(),
        format!("device const {kv_ty}* k_cache [[buffer(1)]]"),
        format!("device const {kv_ty}* v_cache [[buffer(2)]]"),
        "device const float* kv_scales [[buffer(3)]]".to_owned(),
        "device float* out_partial [[buffer(4)]]".to_owned(),
        "device float* lse_partial [[buffer(5)]]".to_owned(),
    ];
    let mut next_buf = 6usize;
    if output_gate {
        bufs.push(format!("device const bfloat* gate [[buffer({next_buf})]]"));
        next_buf += 1;
    }
    if paged_block_size.is_some() {
        bufs.push(format!(
            "device const int* block_table [[buffer({next_buf})]]"
        ));
        next_buf += 1;
    }
    bufs.push(format!("constant {sym}_params& p [[buffer({next_buf})]]"));

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint seq_len;\n\
             float inv_sqrt_d;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             {},\n\
             uint3 tgid [[threadgroup_position_in_grid]],\n\
             uint3 grid_dims [[threadgroups_per_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kHeadDim = {head_dim}u;\n\
             constexpr uint kNumQHeads = {num_q_heads}u;\n\
             constexpr uint kNumKvHeads = {num_kv_heads}u;\n\
             constexpr uint kGqaRatio = kNumQHeads / kNumKvHeads;\n\
             constexpr uint kSplitKv = {split_kv}u;\n\
             constexpr uint kNumWarps = {num_warps}u;\n\
             uint num_splits = (grid_dims.z > 0u) ? grid_dims.z : kSplitKv;\n\
             uint split_id = tgid.z;\n\
             uint warp_id = tid >> 5;\n\
             uint num_warps = ({threads}u + 31u) >> 5;\n\
             (void)kSplitKv; (void)kNumWarps; (void)warp_id; (void)num_warps;",
        bufs.join(",\n    ")
    );

    if let Some(win) = sliding_window {
        let _ = writeln!(
            out,
            "    uint win_start = (p.seq_len > {win}u) ? (p.seq_len - {win}u) : 0u;\n\
             uint sinks = ({sink_tokens}u < win_start) ? {sink_tokens}u : win_start;\n\
             uint active_len = sinks + (p.seq_len - win_start);\n\
             uint i_begin = (active_len * split_id) / num_splits;\n\
             uint i_end = (active_len * (split_id + 1u)) / num_splits;"
        );
    } else {
        let _ = writeln!(
            out,
            "    uint active_len = p.seq_len;\n\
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
        format!("qk = {cap:?}f * tanh(qk / {cap:?}f);")
    } else {
        String::new()
    };

    if one_sg_per_q {
        // Zero-barrier L1-broadcast GQA-shared Split-KV: each SIMD-group (`warp_id = 0..kGqaRatio-1`)
        // owns 1 Q head in registers while all SGs in the threadgroup share the same GPU core L1 cache
        // for K/V reads (eliminating GQA-ratio redundant DRAM reads and all cross-warp SMEM barriers).
        let q_load = emit_msl_kv_vec_load(
            "q_raw",
            &format!("q + q_head * kHeadDim + lane * {elems_per_lane}u"),
            QuantEncoding::Bf16,
            elems_per_lane,
        );
        let q_decode =
            emit_msl_kv_vec_decode("q_raw", "q_reg", QuantEncoding::Bf16, elems_per_lane);
        let can_unroll4_exp2 =
            sliding_window.is_none() && paged_block_size.is_none() && logit_softcap.is_none();

        let _ = writeln!(
            out,
            "    constexpr uint kElemsPerLane = {elems_per_lane}u;\n\
             uint kv_head = tgid.x;\n\
             if (kv_head >= kNumKvHeads) return;\n\
             uint q_head = kv_head * kGqaRatio + warp_id;\n\
             if (warp_id >= kGqaRatio || q_head >= kNumQHeads) return;\n\
             {q_load}\n\
             float q_reg[kElemsPerLane];\n\
             {q_decode}\n\
             float o_acc[kElemsPerLane];\n\
             for (uint e = 0u; e < kElemsPerLane; ++e) o_acc[e] = 0.0f;\n\
             float m_w = -1.0e30f;\n\
             float l_w = 0.0f;"
        );

        if can_unroll4_exp2 {
            // Pre-scale Q by inv_sqrt_d * log2(e) for single-cycle hardware exp2() + 4x unrolled online softmax.
            let _ = writeln!(
                out,
                "    constexpr float kLog2E = 1.4426950408889634f;\n\
                 constexpr float kLn2 = 0.6931471805599453f;\n\
                 float q_scale = p.inv_sqrt_d * kLog2E;\n\
                 for (uint e = 0u; e < kElemsPerLane; ++e) q_reg[e] *= q_scale;\n\
                 uint i = i_begin;\n\
                 for (; i + 3u < i_end; i += 4u) {{\n\
                     size_t s0_slot = size_t(i + 0u) * kNumKvHeads + size_t(kv_head);\n\
                     size_t s1_slot = size_t(i + 1u) * kNumKvHeads + size_t(kv_head);\n\
                     size_t s2_slot = size_t(i + 2u) * kNumKvHeads + size_t(kv_head);\n\
                     size_t s3_slot = size_t(i + 3u) * kNumKvHeads + size_t(kv_head);\n\
                     float sc0 = kv_scales[s0_slot], sc1 = kv_scales[s1_slot];\n\
                     float sc2 = kv_scales[s2_slot], sc3 = kv_scales[s3_slot];\n\
                     {}\n\
                     {}\n\
                     {}\n\
                     {}\n\
                     float kf[kElemsPerLane];\n\
                     float qk0 = 0.0f, qk1 = 0.0f, qk2 = 0.0f, qk3 = 0.0f;\n\
                     {}\n\
                     for (uint e = 0u; e < kElemsPerLane; ++e) qk0 = fma(q_reg[e], kf[e], qk0);\n\
                     {}\n\
                     for (uint e = 0u; e < kElemsPerLane; ++e) qk1 = fma(q_reg[e], kf[e], qk1);\n\
                     {}\n\
                     for (uint e = 0u; e < kElemsPerLane; ++e) qk2 = fma(q_reg[e], kf[e], qk2);\n\
                     {}\n\
                     for (uint e = 0u; e < kElemsPerLane; ++e) qk3 = fma(q_reg[e], kf[e], qk3);\n\
                     qk0 = simd_sum(qk0) * sc0;\n\
                     qk1 = simd_sum(qk1) * sc1;\n\
                     qk2 = simd_sum(qk2) * sc2;\n\
                     qk3 = simd_sum(qk3) * sc3;\n\
                     float m_new = max(m_w, max(max(qk0, qk1), max(qk2, qk3)));\n\
                     float alpha = (l_w > 0.0f) ? exp2(m_w - m_new) : 0.0f;\n\
                     float w0 = exp2(qk0 - m_new), w1 = exp2(qk1 - m_new);\n\
                     float w2 = exp2(qk2 - m_new), w3 = exp2(qk3 - m_new);\n\
                     {}\n\
                     {}\n\
                     {}\n\
                     {}\n\
                     for (uint e = 0u; e < kElemsPerLane; ++e) o_acc[e] *= alpha;\n\
                     {}\n\
                     float p0 = w0 * sc0; for (uint e = 0u; e < kElemsPerLane; ++e) o_acc[e] = fma(p0, kf[e], o_acc[e]);\n\
                     {}\n\
                     float p1 = w1 * sc1; for (uint e = 0u; e < kElemsPerLane; ++e) o_acc[e] = fma(p1, kf[e], o_acc[e]);\n\
                     {}\n\
                     float p2 = w2 * sc2; for (uint e = 0u; e < kElemsPerLane; ++e) o_acc[e] = fma(p2, kf[e], o_acc[e]);\n\
                     {}\n\
                     float p3 = w3 * sc3; for (uint e = 0u; e < kElemsPerLane; ++e) o_acc[e] = fma(p3, kf[e], o_acc[e]);\n\
                     l_w = l_w * alpha + (w0 + w1 + w2 + w3);\n\
                     m_w = m_new;\n\
                 }}\n\
                 for (; i < i_end; ++i) {{\n\
                     size_t kv_slot = size_t(i) * kNumKvHeads + size_t(kv_head);\n\
                     float k_sc = kv_scales[kv_slot];\n\
                     {}\n\
                     {}\n\
                     float kf[kElemsPerLane];\n\
                     {}\n\
                     float qk = 0.0f;\n\
                     for (uint e = 0u; e < kElemsPerLane; ++e) qk = fma(q_reg[e], kf[e], qk);\n\
                     qk = simd_sum(qk) * k_sc;\n\
                     float m_new = max(m_w, qk);\n\
                     float alpha = (l_w > 0.0f) ? exp2(m_w - m_new) : 0.0f;\n\
                     float w = exp2(qk - m_new);\n\
                     {}\n\
                     float pv_sc = w * k_sc;\n\
                     for (uint e = 0u; e < kElemsPerLane; ++e) o_acc[e] = fma(pv_sc, kf[e], o_acc[e] * alpha);\n\
                     l_w = l_w * alpha + w;\n\
                     m_w = m_new;\n\
                 }}\n\
                 float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;\n\
                 float lse_out = (l_w > 0.0f) ? (m_w * kLn2 + log(l_w)) : -1.0e30f;",
                emit_msl_kv_vec_load(
                    "kr0",
                    &format!("k_cache + s0_slot * kHeadDim + size_t(lane * {elems_per_lane}u)"),
                    kv_enc,
                    elems_per_lane
                ),
                emit_msl_kv_vec_load(
                    "kr1",
                    &format!("k_cache + s1_slot * kHeadDim + size_t(lane * {elems_per_lane}u)"),
                    kv_enc,
                    elems_per_lane
                ),
                emit_msl_kv_vec_load(
                    "kr2",
                    &format!("k_cache + s2_slot * kHeadDim + size_t(lane * {elems_per_lane}u)"),
                    kv_enc,
                    elems_per_lane
                ),
                emit_msl_kv_vec_load(
                    "kr3",
                    &format!("k_cache + s3_slot * kHeadDim + size_t(lane * {elems_per_lane}u)"),
                    kv_enc,
                    elems_per_lane
                ),
                emit_msl_kv_vec_decode("kr0", "kf", kv_enc, elems_per_lane),
                emit_msl_kv_vec_decode("kr1", "kf", kv_enc, elems_per_lane),
                emit_msl_kv_vec_decode("kr2", "kf", kv_enc, elems_per_lane),
                emit_msl_kv_vec_decode("kr3", "kf", kv_enc, elems_per_lane),
                emit_msl_kv_vec_load(
                    "vr0",
                    &format!("v_cache + s0_slot * kHeadDim + size_t(lane * {elems_per_lane}u)"),
                    kv_enc,
                    elems_per_lane
                ),
                emit_msl_kv_vec_load(
                    "vr1",
                    &format!("v_cache + s1_slot * kHeadDim + size_t(lane * {elems_per_lane}u)"),
                    kv_enc,
                    elems_per_lane
                ),
                emit_msl_kv_vec_load(
                    "vr2",
                    &format!("v_cache + s2_slot * kHeadDim + size_t(lane * {elems_per_lane}u)"),
                    kv_enc,
                    elems_per_lane
                ),
                emit_msl_kv_vec_load(
                    "vr3",
                    &format!("v_cache + s3_slot * kHeadDim + size_t(lane * {elems_per_lane}u)"),
                    kv_enc,
                    elems_per_lane
                ),
                emit_msl_kv_vec_decode("vr0", "kf", kv_enc, elems_per_lane),
                emit_msl_kv_vec_decode("vr1", "kf", kv_enc, elems_per_lane),
                emit_msl_kv_vec_decode("vr2", "kf", kv_enc, elems_per_lane),
                emit_msl_kv_vec_decode("vr3", "kf", kv_enc, elems_per_lane),
                emit_msl_kv_vec_load(
                    "kr",
                    &format!("k_cache + kv_slot * kHeadDim + size_t(lane * {elems_per_lane}u)"),
                    kv_enc,
                    elems_per_lane
                ),
                emit_msl_kv_vec_load(
                    "vr",
                    &format!("v_cache + kv_slot * kHeadDim + size_t(lane * {elems_per_lane}u)"),
                    kv_enc,
                    elems_per_lane
                ),
                emit_msl_kv_vec_decode("kr", "kf", kv_enc, elems_per_lane),
                emit_msl_kv_vec_decode("vr", "kf", kv_enc, elems_per_lane),
            );
        } else {
            let key_vec_load = emit_msl_kv_vec_load(
                "k_raw",
                &format!("k_cache + kv_base + size_t(lane * {elems_per_lane}u)"),
                kv_enc,
                elems_per_lane,
            );
            let val_vec_load = emit_msl_kv_vec_load(
                "v_raw",
                &format!("v_cache + kv_base + size_t(lane * {elems_per_lane}u)"),
                kv_enc,
                elems_per_lane,
            );
            let k_decode = emit_msl_kv_vec_decode("k_raw", "kv_f", kv_enc, elems_per_lane);
            let v_decode = emit_msl_kv_vec_decode("v_raw", "kv_f", kv_enc, elems_per_lane);
            let _ = writeln!(
                out,
                "    for (uint i = i_begin; i < i_end; ++i) {{\n\
                     {phys_t_stmt}\n\
                     size_t kv_slot = size_t(phys_t) * kNumKvHeads + size_t(kv_head);\n\
                     size_t kv_base = kv_slot * kHeadDim;\n\
                     float k_sc = kv_scales[kv_slot];\n\
                     {key_vec_load}\n\
                     {val_vec_load}\n\
                     float kv_f[kElemsPerLane];\n\
                     {k_decode}\n\
                     float qk = 0.0f;\n\
                     for (uint e = 0u; e < kElemsPerLane; ++e) qk = fma(q_reg[e], kv_f[e], qk);\n\
                     qk = simd_sum(qk) * (k_sc * p.inv_sqrt_d);\n\
                     {softcap_stmt}\n\
                     float m_new = max(m_w, qk);\n\
                     float alpha = (l_w > 0.0f) ? exp(m_w - m_new) : 0.0f;\n\
                     float pv = exp(qk - m_new);\n\
                     m_w = m_new;\n\
                     l_w = l_w * alpha + pv;\n\
                     {v_decode}\n\
                     float pv_sc = pv * k_sc;\n\
                     for (uint e = 0u; e < kElemsPerLane; ++e) o_acc[e] = fma(pv_sc, kv_f[e], o_acc[e] * alpha);\n\
                 }}\n\
                 float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;\n\
                 float lse_out = (l_w > 0.0f) ? (m_w + log(l_w)) : -1.0e30f;"
            );
        }

        let _ = writeln!(
            out,
            "    for (uint e = 0u; e < kElemsPerLane; ++e) {{\n\
                 uint d = lane * kElemsPerLane + e;\n\
                 float val = o_acc[e] * inv_l;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= sigmoid_f32(float(gate[q_head * kHeadDim + d]));"
            );
        }
        let _ = writeln!(
            out,
            "        uint out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out_partial",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (lane == 0u) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = lse_out;\n\
             }}\n\
             }}"
        );
        [num_kv_heads as u32, 1, split_kv as u32]
    } else if fast_vec && gqa_group_shared {
        let q_pairs = elems_per_lane / 2;
        let q_load_code = match elems_per_lane {
            2 => "q_bf16x2[g][0] = *((device const uint*)(q + (q_head_base + g) * kHeadDim + lane * 2u));".to_owned(),
            4 => "{\n\
                  uint2 _qv = *((device const uint2*)(q + (q_head_base + g) * kHeadDim + lane * 4u));\n\
                  q_bf16x2[g][0] = _qv.x; q_bf16x2[g][1] = _qv.y;\n\
                  }".to_owned(),
            8 => "{\n\
                  uint4 _qv = *((device const uint4*)(q + (q_head_base + g) * kHeadDim + lane * 8u));\n\
                  q_bf16x2[g][0] = _qv.x; q_bf16x2[g][1] = _qv.y; q_bf16x2[g][2] = _qv.z; q_bf16x2[g][3] = _qv.w;\n\
                  }".to_owned(),
            16 => "{\n\
                   device const uint4* _qp = (device const uint4*)(q + (q_head_base + g) * kHeadDim + lane * 16u);\n\
                   uint4 _qv0 = _qp[0]; uint4 _qv1 = _qp[1];\n\
                   q_bf16x2[g][0] = _qv0.x; q_bf16x2[g][1] = _qv0.y; q_bf16x2[g][2] = _qv0.z; q_bf16x2[g][3] = _qv0.w;\n\
                   q_bf16x2[g][4] = _qv1.x; q_bf16x2[g][5] = _qv1.y; q_bf16x2[g][6] = _qv1.z; q_bf16x2[g][7] = _qv1.w;\n\
                   }".to_owned(),
            _ => unreachable!(),
        };
        let key_vec_load = emit_msl_kv_vec_load(
            "k_raw",
            &format!("k_cache + kv_base + size_t(lane * {elems_per_lane}u)"),
            kv_enc,
            elems_per_lane,
        );
        let val_vec_load = emit_msl_kv_vec_load(
            "v_raw",
            &format!("v_cache + kv_base + size_t(lane * {elems_per_lane}u)"),
            kv_enc,
            elems_per_lane,
        );
        let k_decode = emit_msl_kv_vec_decode("k_raw", "kv_f", kv_enc, elems_per_lane);
        let v_decode = emit_msl_kv_vec_decode("v_raw", "kv_f", kv_enc, elems_per_lane);

        let _ = writeln!(
            out,
            "    constexpr uint kElemsPerLane = {elems_per_lane}u;\n\
             constexpr uint kQPairs = {q_pairs}u;\n\
             uint kv_head = tgid.x;\n\
             if (kv_head >= kNumKvHeads) return;\n\
             uint q_head_base = kv_head * kGqaRatio;\n\
             uint q_bf16x2[kGqaRatio][kQPairs];\n\
             float o_acc[kGqaRatio][kElemsPerLane];\n\
             float m_w[kGqaRatio];\n\
             float l_w[kGqaRatio];\n\
             for (uint g = 0u; g < kGqaRatio; ++g) {{\n\
                 {q_load_code}\n\
                 m_w[g] = -1.0e30f;\n\
                 l_w[g] = 0.0f;\n\
                 for (uint e = 0u; e < kElemsPerLane; ++e) o_acc[g][e] = 0.0f;\n\
             }}\n\
             for (uint i = i_begin + warp_id; i < i_end; i += kNumWarps) {{\n\
                 {phys_t_stmt}\n\
                 size_t kv_slot = size_t(phys_t) * kNumKvHeads + size_t(kv_head);\n\
                 size_t kv_base = kv_slot * kHeadDim;\n\
                 float k_sc = kv_scales[kv_slot];\n\
                 float qk_scale = k_sc * p.inv_sqrt_d;\n\
                 {key_vec_load}\n\
                 {val_vec_load}\n\
                 float kv_f[kElemsPerLane];\n\
                 {k_decode}\n\
                 float qk_arr[kGqaRatio];\n\
                 for (uint g = 0u; g < kGqaRatio; ++g) {{\n\
                     float qk = 0.0f;\n\
                     for (uint pp = 0u; pp < kQPairs; ++pp) {{\n\
                         qk = fma(bf16_lo(q_bf16x2[g][pp]), kv_f[pp * 2u], qk);\n\
                         qk = fma(bf16_hi(q_bf16x2[g][pp]), kv_f[pp * 2u + 1u], qk);\n\
                     }}\n\
                     qk = simd_sum(qk) * qk_scale;\n\
                     {softcap_stmt}\n\
                     qk_arr[g] = qk;\n\
                 }}\n\
                 {v_decode}\n\
                 for (uint g = 0u; g < kGqaRatio; ++g) {{\n\
                     float qk = qk_arr[g];\n\
                     float m_old = m_w[g];\n\
                     float m_new = max(m_old, qk);\n\
                     float alpha = exp(m_old - m_new);\n\
                     float pv = exp(qk - m_new);\n\
                     m_w[g] = m_new;\n\
                     l_w[g] = l_w[g] * alpha + pv;\n\
                     float pv_sc = pv * k_sc;\n\
                     for (uint e = 0u; e < kElemsPerLane; ++e) {{\n\
                         o_acc[g][e] = fma(pv_sc, kv_f[e], o_acc[g][e] * alpha);\n\
                     }}\n\
                 }}\n\
             }}\n\
             threadgroup float o_smem[kNumWarps * kHeadDim];\n\
             threadgroup float m_smem[kNumWarps];\n\
             threadgroup float l_smem[kNumWarps];\n\
             for (uint g = 0u; g < kGqaRatio; ++g) {{\n\
                 if (lane == 0u) {{\n\
                     m_smem[warp_id] = m_w[g];\n\
                     l_smem[warp_id] = l_w[g];\n\
                 }}\n\
                 for (uint e = 0u; e < kElemsPerLane; ++e) {{\n\
                     o_smem[warp_id * kHeadDim + lane * kElemsPerLane + e] = o_acc[g][e];\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 float m_global = -1.0e30f;\n\
                 for (uint w = 0u; w < kNumWarps; ++w) {{\n\
                     if (l_smem[w] > 0.0f) m_global = max(m_global, m_smem[w]);\n\
                 }}\n\
                 float sc_w[kNumWarps];\n\
                 float l_global = 0.0f;\n\
                 for (uint w = 0u; w < kNumWarps; ++w) {{\n\
                     sc_w[w] = (l_smem[w] > 0.0f) ? exp(m_smem[w] - m_global) : 0.0f;\n\
                     l_global += l_smem[w] * sc_w[w];\n\
                 }}\n\
                 float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;\n\
                 uint q_head = q_head_base + g;\n\
                 for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                     float acc = 0.0f;\n\
                     for (uint w = 0u; w < kNumWarps; ++w) {{\n\
                         acc = fma(o_smem[w * kHeadDim + d], sc_w[w], acc);\n\
                     }}\n\
                     float val = acc * inv_l;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= sigmoid_f32(float(gate[q_head * kHeadDim + d]));"
            );
        }
        let _ = writeln!(
            out,
            "        uint out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out_partial",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0u) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_global + log(max(l_global, 1.0e-30f));\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}\n\
             }}"
        );
        [num_kv_heads as u32, 1, split_kv as u32]
    } else if fast_vec {
        let q_load = emit_msl_kv_vec_load(
            "q_raw",
            &format!("q + q_head * kHeadDim + lane * {elems_per_lane}u"),
            QuantEncoding::Bf16,
            elems_per_lane,
        );
        let q_decode =
            emit_msl_kv_vec_decode("q_raw", "q_reg", QuantEncoding::Bf16, elems_per_lane);
        let key_vec_load = emit_msl_kv_vec_load(
            "k_raw",
            &format!("k_cache + kv_base + size_t(lane * {elems_per_lane}u)"),
            kv_enc,
            elems_per_lane,
        );
        let val_vec_load = emit_msl_kv_vec_load(
            "v_raw",
            &format!("v_cache + kv_base + size_t(lane * {elems_per_lane}u)"),
            kv_enc,
            elems_per_lane,
        );
        let k_decode = emit_msl_kv_vec_decode("k_raw", "kv_f", kv_enc, elems_per_lane);
        let v_decode = emit_msl_kv_vec_decode("v_raw", "kv_f", kv_enc, elems_per_lane);

        let _ = writeln!(
            out,
            "    constexpr uint kElemsPerLane = {elems_per_lane}u;\n\
             uint q_head = tgid.x;\n\
             if (q_head >= kNumQHeads) return;\n\
             uint kv_head = q_head / kGqaRatio;\n\
             {q_load}\n\
             float q_reg[kElemsPerLane];\n\
             {q_decode}\n\
             float o_acc[kElemsPerLane];\n\
             for (uint e = 0u; e < kElemsPerLane; ++e) o_acc[e] = 0.0f;\n\
             float m_w = -1.0e30f;\n\
             float l_w = 0.0f;\n\
             for (uint i = i_begin + warp_id; i < i_end; i += kNumWarps) {{\n\
                 {phys_t_stmt}\n\
                 size_t kv_slot = size_t(phys_t) * kNumKvHeads + size_t(kv_head);\n\
                 size_t kv_base = kv_slot * kHeadDim;\n\
                 float k_sc = kv_scales[kv_slot];\n\
                 {key_vec_load}\n\
                 {val_vec_load}\n\
                 float kv_f[kElemsPerLane];\n\
                 {k_decode}\n\
                 float qk = 0.0f;\n\
                 for (uint e = 0u; e < kElemsPerLane; ++e) {{\n\
                     qk = fma(q_reg[e], kv_f[e], qk);\n\
                 }}\n\
                 qk = simd_sum(qk) * (k_sc * p.inv_sqrt_d);\n\
                 {softcap_stmt}\n\
                 float m_new = max(m_w, qk);\n\
                 float alpha = exp(m_w - m_new);\n\
                 float pv = exp(qk - m_new);\n\
                 m_w = m_new;\n\
                 l_w = l_w * alpha + pv;\n\
                 {v_decode}\n\
                 float pv_sc = pv * k_sc;\n\
                 for (uint e = 0u; e < kElemsPerLane; ++e) {{\n\
                     o_acc[e] = fma(pv_sc, kv_f[e], o_acc[e] * alpha);\n\
                 }}\n\
             }}\n\
             threadgroup float o_smem[kNumWarps * kHeadDim];\n\
             threadgroup float m_smem[kNumWarps];\n\
             threadgroup float l_smem[kNumWarps];\n\
             if (lane == 0u) {{\n\
                 m_smem[warp_id] = m_w;\n\
                 l_smem[warp_id] = l_w;\n\
             }}\n\
             for (uint e = 0u; e < kElemsPerLane; ++e) {{\n\
                 o_smem[warp_id * kHeadDim + lane * kElemsPerLane + e] = o_acc[e];\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float m_global = -1.0e30f;\n\
             for (uint w = 0u; w < kNumWarps; ++w) {{\n\
                 if (l_smem[w] > 0.0f) m_global = max(m_global, m_smem[w]);\n\
             }}\n\
             float sc_w[kNumWarps];\n\
             float l_global = 0.0f;\n\
             for (uint w = 0u; w < kNumWarps; ++w) {{\n\
                 sc_w[w] = (l_smem[w] > 0.0f) ? exp(m_smem[w] - m_global) : 0.0f;\n\
                 l_global += l_smem[w] * sc_w[w];\n\
             }}\n\
             float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 float acc = 0.0f;\n\
                 for (uint w = 0u; w < kNumWarps; ++w) {{\n\
                     acc = fma(o_smem[w * kHeadDim + d], sc_w[w], acc);\n\
                 }}\n\
                 float val = acc * inv_l;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= sigmoid_f32(float(gate[q_head * kHeadDim + d]));"
            );
        }
        let _ = writeln!(
            out,
            "        uint out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out_partial",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0u) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_global + log(max(l_global, 1.0e-30f));\n\
             }}\n\
             }}"
        );
        [num_q_heads as u32, 1, split_kv as u32]
    } else if gqa_group_shared {
        let _ = writeln!(
            out,
            "    uint kv_head = tgid.x;\n\
             if (kv_head >= kNumKvHeads) return;\n\
             uint q_head_base = kv_head * kGqaRatio;\n\
             threadgroup float q_smem[kGqaRatio * kHeadDim];\n\
             threadgroup float o_smem[kGqaRatio * kHeadDim];\n\
             threadgroup float k_smem[kHeadDim];\n\
             threadgroup float v_smem[kHeadDim];\n\
             threadgroup float m_smem[kGqaRatio];\n\
             threadgroup float l_smem[kGqaRatio];\n\
             for (uint idx = tid; idx < kGqaRatio * kHeadDim; idx += {threads}u) {{\n\
                 uint g = idx / kHeadDim;\n\
                 uint d = idx - g * kHeadDim;\n\
                 q_smem[idx] = float(q[(q_head_base + g) * kHeadDim + d]);\n\
                 o_smem[idx] = 0.0f;\n\
             }}\n\
             if (tid < kGqaRatio) {{\n\
                 m_smem[tid] = -1.0e30f;\n\
                 l_smem[tid] = 0.0f;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             for (uint i = i_begin; i < i_end; ++i) {{\n\
                 {phys_t_stmt}\n\
                 size_t kv_base = (size_t(phys_t) * kNumKvHeads + size_t(kv_head)) * kHeadDim;\n\
                 float k_sc = kv_scales[size_t(phys_t) * kNumKvHeads + size_t(kv_head)];\n\
                 for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                     k_smem[d] = {kv_load}(k_cache[kv_base + d]) * k_sc;\n\
                     v_smem[d] = {kv_load}(v_cache[kv_base + d]) * k_sc;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 for (uint g = warp_id; g < kGqaRatio; g += num_warps) {{\n\
                     float qk = 0.0f;\n\
                     for (uint d = lane; d < kHeadDim; d += 32u) {{\n\
                         qk = fma(q_smem[g * kHeadDim + d], k_smem[d], qk);\n\
                     }}\n\
                     qk = simd_sum(qk) * p.inv_sqrt_d;\n\
                     {softcap_stmt}\n\
                     float m_old = m_smem[g];\n\
                     float l_old = l_smem[g];\n\
                     float m_new = max(m_old, qk);\n\
                     float alpha = exp(m_old - m_new);\n\
                     float pv = exp(qk - m_new);\n\
                     for (uint d = lane; d < kHeadDim; d += 32u) {{\n\
                         o_smem[g * kHeadDim + d] = fma(pv, v_smem[d], o_smem[g * kHeadDim + d] * alpha);\n\
                     }}\n\
                     if (lane == 0u) {{\n\
                         m_smem[g] = m_new;\n\
                         l_smem[g] = l_old * alpha + pv;\n\
                     }}\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}\n\
             for (uint idx = tid; idx < kGqaRatio * kHeadDim; idx += {threads}u) {{\n\
                 uint g = idx / kHeadDim;\n\
                 uint d = idx - g * kHeadDim;\n\
                 uint q_head = q_head_base + g;\n\
                 float l_g = l_smem[g];\n\
                 float val = (l_g > 0.0f) ? (o_smem[idx] / l_g) : 0.0f;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= sigmoid_f32(float(gate[q_head * kHeadDim + d]));"
            );
        }
        let _ = writeln!(
            out,
            "        uint out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out_partial",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid < kGqaRatio) {{\n\
                 uint q_head = q_head_base + tid;\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_smem[tid] + log(max(l_smem[tid], 1.0e-30f));\n\
             }}\n\
             }}"
        );
        [num_kv_heads as u32, 1, split_kv as u32]
    } else {
        let _ = writeln!(
            out,
            "    uint q_head = tgid.x;\n\
             if (q_head >= kNumQHeads) return;\n\
             uint kv_head = q_head / kGqaRatio;\n\
             threadgroup float q_smem[kHeadDim];\n\
             threadgroup float o_smem[kHeadDim];\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 q_smem[d] = float(q[q_head * kHeadDim + d]);\n\
                 o_smem[d] = 0.0f;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float m_i = -1.0e30f;\n\
             float l_i = 0.0f;\n\
             for (uint i = i_begin; i < i_end; ++i) {{\n\
                 {phys_t_stmt}\n\
                 size_t kv_base = (size_t(phys_t) * kNumKvHeads + size_t(kv_head)) * kHeadDim;\n\
                 float k_sc = kv_scales[size_t(phys_t) * kNumKvHeads + size_t(kv_head)];\n\
                 float qk = 0.0f;\n\
                 for (uint d = lane; d < kHeadDim; d += 32u) {{\n\
                     qk = fma(q_smem[d], {kv_load}(k_cache[kv_base + d]) * k_sc, qk);\n\
                 }}\n\
                 qk = simd_sum(qk) * p.inv_sqrt_d;\n\
                 {softcap_stmt}\n\
                 float m_new = max(m_i, qk);\n\
                 float alpha = exp(m_i - m_new);\n\
                 float pv = exp(qk - m_new);\n\
                 l_i = l_i * alpha + pv;\n\
                 for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                     o_smem[d] = fma(pv, {kv_load}(v_cache[kv_base + d]) * k_sc, o_smem[d] * alpha);\n\
                 }}\n\
                 m_i = m_new;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 uint out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;\n\
                 float val = (l_i > 0.0f) ? (o_smem[d] / l_i) : 0.0f;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= sigmoid_f32(float(gate[q_head * kHeadDim + d]));"
            );
        }
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out_partial",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0u) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_i + log(max(l_i, 1.0e-30f));\n\
             }}\n\
             }}"
        );
        [num_q_heads as u32, 1, split_kv as u32]
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::AttentionSplitReduce fields directly for SIMD+float4 MSL codegen."
)]
fn emit_attention_split_reduce(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_q_heads: usize,
    split_kv: usize,
    out_enc: QuantEncoding,
    output_gate: bool,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let out_ty = out_enc.metal_storage_type();
    let threads = program.schedule.block_threads;
    let gate_arg = if output_gate {
        "    device const bfloat* gate [[buffer(3)]],\n    constant "
    } else {
        "    constant "
    };
    let params_buf = if output_gate { 4 } else { 3 };
    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint num_splits;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const float* out_partial [[buffer(0)]],\n\
             device const float* lse_partial [[buffer(1)]],\n\
             device {out_ty}* out [[buffer(2)]],\n\
         {gate_arg}{sym}_params& p [[buffer({params_buf})]],\n\
             uint q_head [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{"
    );
    let _ = writeln!(
        out,
        "    constexpr uint kHeadDim = {head_dim}u;\n\
             constexpr uint kNumQHeads = {num_q_heads}u;\n\
             constexpr uint kMaxSplits = {split_kv}u;\n\
             if (q_head >= kNumQHeads) return;\n\
             uint splits = (p.num_splits > 0u) ? p.num_splits : kMaxSplits;\n\
             threadgroup float w_smem[64];\n\
             threadgroup float s_inv_sum;\n\
             threadgroup float s_m_max;\n\
             if (sg == 0u) {{\n\
                 if (splits <= 64u) {{\n\
                     float l0 = (lane < splits) ? lse_partial[lane * kNumQHeads + q_head] : -1.0e30f;\n\
                     float l1 = (lane + 32u < splits) ? lse_partial[(lane + 32u) * kNumQHeads + q_head] : -1.0e30f;\n\
                     float m_max = simd_max(max(l0, l1));\n\
                     float e0 = (lane < splits && l0 > -1.0e29f) ? exp(l0 - m_max) : 0.0f;\n\
                     float e1 = (lane + 32u < splits && l1 > -1.0e29f) ? exp(l1 - m_max) : 0.0f;\n\
                     float sum_exp = simd_sum(e0 + e1);\n\
                     float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;\n\
                     if (lane < splits) w_smem[lane] = e0 * inv_sum;\n\
                     if (lane + 32u < splits) w_smem[lane + 32u] = e1 * inv_sum;\n\
                     if (lane == 0u) {{ s_inv_sum = inv_sum; s_m_max = m_max; }}\n\
                 }} else if (lane == 0u) {{\n\
                     float m_max = -1.0e30f;\n\
                     for (uint s = 0u; s < splits; ++s) {{\n\
                         m_max = max(m_max, lse_partial[s * kNumQHeads + q_head]);\n\
                     }}\n\
                     float sum_exp = 0.0f;\n\
                     for (uint s = 0u; s < splits; ++s) {{\n\
                         sum_exp += exp(lse_partial[s * kNumQHeads + q_head] - m_max);\n\
                     }}\n\
                     s_inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;\n\
                     s_m_max = m_max;\n\
                 }}\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float inv_sum = s_inv_sum;\n\
             float m_max = s_m_max;"
    );
    let gate_vec4 = if output_gate {
        "        float4 g4 = float4(*((device const bfloat4*)(gate + q_head * kHeadDim + d0)));\n\
                 v4 *= 1.0f / (1.0f + exp(-g4));\n"
    } else {
        ""
    };
    let gate_scalar = if output_gate {
        "        val *= 1.0f / (1.0f + exp(-float(gate[out_idx])));\n"
    } else {
        ""
    };
    if head_dim.is_multiple_of(4) {
        let _ = writeln!(
            out,
            "    uint vec_n = kHeadDim >> 2;\n\
             for (uint vi = tid; vi < vec_n; vi += {threads}u) {{\n\
                 uint d0 = vi << 2;\n\
                 float4 v4 = float4(0.0f);\n\
                 if (splits <= 64u) {{\n\
                     for (uint s = 0u; s < splits; ++s) {{\n\
                         v4 = fma(float4(w_smem[s]), *((device const float4*)(out_partial + (s * kNumQHeads + q_head) * kHeadDim + d0)), v4);\n\
                     }}\n\
                 }} else {{\n\
                     for (uint s = 0u; s < splits; ++s) {{\n\
                         float w = exp(lse_partial[s * kNumQHeads + q_head] - m_max) * inv_sum;\n\
                         v4 = fma(float4(w), *((device const float4*)(out_partial + (s * kNumQHeads + q_head) * kHeadDim + d0)), v4);\n\
                     }}\n\
                 }}\n\
             {gate_vec4}\
                 float vals[4] = {{ v4.x, v4.y, v4.z, v4.w }};\n\
                 for (uint c = 0u; c < 4u; ++c) {{\n\
                     float val = vals[c];\n\
                     uint out_idx = q_head * kHeadDim + d0 + c;"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(out_enc),
            indent: "            ",
        };
        out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(out, "        }}\n    }}\n}}");
    } else {
        let _ = writeln!(
            out,
            "    for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 float val = 0.0f;\n\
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
                 uint out_idx = q_head * kHeadDim + d;\n\
             {gate_scalar}"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(out_enc),
            indent: "        ",
        };
        out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(out, "    }}\n}}");
    }
    [num_q_heads as u32, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Emits FlashAttention-2 simdgroup_matrix tiled prefill and fallback MSL kernels."
)]
fn emit_attention_prefill(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
    causal: bool,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let threads = program.schedule.block_threads;
    let threads_usize = threads as usize;
    let num_sgs = (threads_usize / 32).max(1);
    let use_flash = head_dim.is_multiple_of(8)
        && head_dim <= 256
        && threads_usize >= 128
        && threads_usize.is_multiple_of(32);

    let softcap_stmt = if let Some(cap) = logit_softcap {
        format!("qk = {cap:?}f * tanh(qk / {cap:?}f);")
    } else {
        String::new()
    };

    if use_flash {
        let use_reg_flash = ((head_dim == 64 || head_dim == 128) && threads_usize == 128)
            || (head_dim == 256 && (threads_usize == 128 || threads_usize == 256));
        if use_reg_flash {
            // Register-resident FlashAttention-2 (zero o_smem, coalesced uint2 loads, lazy O-rescale):
            // - D=64/128 @ 128t (4 sgs): Br=16, Bc=32, 2x2 sg grid (8x(D/2) per sg, 4/8 accs, 15.2 KB SMEM)
            // - D=256 @ 256t (8 sgs): Br=16, Bc=32, 2x4 sg grid (8x64 per sg, 8 accs, 27.2 KB SMEM)
            // - D=256 @ 128t (4 sgs): Br=8,  Bc=32, 1x4 sg grid (8x64 per sg, 8 accs, 21.6 KB SMEM)
            let is_d256 = head_dim == 256;
            let br: usize = if is_d256 && threads_usize == 128 {
                8
            } else {
                16
            };
            let bc: usize = 32;
            let sg_d_width = if is_d256 { 64 } else { head_dim / 2 };
            let sg_d_tiles = sg_d_width / 8;
            let d_vec4 = head_dim / 4;
            let q_vec4_total = br * d_vec4;
            let kv_vec4_total = bc * d_vec4;
            let (sg_row_expr, sg_dim_expr, sg_kc_expr) = if is_d256 {
                if threads_usize == 256 {
                    (
                        "(sg >> 2) * 8u",
                        "(sg & 3u) * 64u".to_owned(),
                        "(sg & 3u) * 8u",
                    )
                } else {
                    ("0u", "sg * 64u".to_owned(), "sg * 8u")
                }
            } else {
                (
                    "(sg >> 1) * 8u",
                    format!("(sg & 1u) * {sg_d_width}u"),
                    "(sg & 1u) * 16u",
                )
            };

            let kv_block_end_expr = if causal {
                "min(p.seq_kv, p.q_offset + min(q0 + kBr, p.seq_q))"
            } else {
                "p.seq_kv"
            };
            let kv_block_start_expr = if let Some(win) = sliding_window {
                format!(
                    "(((p.q_offset + q0 + 1u) > {win}u) ? (p.q_offset + q0 + 1u - {win}u) : 0u)"
                )
            } else {
                "0u".to_owned()
            };
            let valid_cond = match (causal, sliding_window) {
                (true, Some(win)) => format!(
                    "(q_pos < p.seq_q) && (kv_pos < p.seq_kv) && (kv_pos <= p.q_offset + q_pos) && (kv_pos + {win}u > p.q_offset + q_pos)"
                ),
                (true, None) => {
                    "(q_pos < p.seq_q) && (kv_pos < p.seq_kv) && (kv_pos <= p.q_offset + q_pos)"
                        .to_owned()
                }
                (false, Some(win)) => format!(
                    "(q_pos < p.seq_q) && (kv_pos < p.seq_kv) && (kv_pos + {win}u > p.seq_kv)"
                ),
                (false, None) => "(q_pos < p.seq_q) && (kv_pos < p.seq_kv)".to_owned(),
            };

            let _ = writeln!(
                out,
                "struct {sym}_params {{\n\
                     uint seq_q;\n\
                     uint seq_kv;\n\
                     uint q_offset;\n\
                     float inv_sqrt_d;\n\
                 }};\n\
                 \n\
                 // Register-resident FlashAttention-2 prefill (Br={br}, Bc={bc}, zero o_smem, uint2 loads).\n\
                 kernel void {sym}(\n\
                     device const bfloat* q [[buffer(0)]],\n\
                     device const bfloat* k [[buffer(1)]],\n\
                     device const bfloat* v [[buffer(2)]],\n\
                     device float* out [[buffer(3)]],\n\
                     constant {sym}_params& p [[buffer(4)]],\n\
                     uint3 tgid [[threadgroup_position_in_grid]],\n\
                     uint tid [[thread_index_in_threadgroup]],\n\
                     uint sg [[simdgroup_index_in_threadgroup]],\n\
                     uint lane [[thread_index_in_simdgroup]]\n\
                 ) {{\n\
                     constexpr uint kHeadDim = {head_dim}u;\n\
                     constexpr uint kDVec4 = {d_vec4}u;\n\
                     constexpr uint kNumQHeads = {num_q_heads}u;\n\
                     constexpr uint kNumKvHeads = {num_kv_heads}u;\n\
                     constexpr uint kGqaRatio = kNumQHeads / kNumKvHeads;\n\
                     constexpr uint kBr = {br}u;\n\
                     constexpr uint kBc = {bc}u;\n\
                     uint q_head = tgid.x;\n\
                     uint q0 = tgid.y * kBr;\n\
                     if (q_head >= kNumQHeads || q0 >= p.seq_q) return;\n\
                     uint kv_head = q_head / kGqaRatio;\n\
                     threadgroup half q_smem[kBr * kHeadDim];\n\
                     threadgroup half kv_smem[kBc * kHeadDim];\n\
                     threadgroup float s_smem[kBr * kBc];\n\
                     threadgroup half p_smem[kBr * kBc];\n\
                     threadgroup float m_smem[kBr];\n\
                     threadgroup float l_smem[kBr];\n\
                     threadgroup float alpha_smem[kBr];\n\
                     threadgroup half4* q_smem4 = (threadgroup half4*)q_smem;\n\
                     threadgroup half4* kv_smem4 = (threadgroup half4*)kv_smem;\n\
                     for (uint idx = tid; idx < {q_vec4_total}u; idx += {threads}u) {{\n\
                         uint r = idx / kDVec4;\n\
                         uint d4 = (idx - r * kDVec4) << 2;\n\
                         uint qp = q0 + r;\n\
                         q_smem4[idx] = (qp < p.seq_q)\n\
                             ? half4(bf16x4_to_f4(*((device const uint2*)(q + (size_t(qp) * kNumQHeads + q_head) * kHeadDim + d4))))\n\
                             : half4(0.0h);\n\
                     }}\n\
                     if (tid < kBr) {{\n\
                         m_smem[tid] = -1.0e30f;\n\
                         l_smem[tid] = 0.0f;\n\
                         alpha_smem[tid] = 1.0f;\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     uint sg_r = {sg_row_expr};\n\
                     uint sg_d = {sg_dim_expr};\n\
                     uint sg_kc = {sg_kc_expr};\n\
                     threadgroup float* w_scratch = s_smem + sg * 64u;"
            );
            for k in 0..sg_d_tiles {
                let _ = writeln!(
                    out,
                    "    simdgroup_float8x8 acc_{k} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"
                );
            }
            let _ = writeln!(
                out,
                "    uint kv_block_start = {kv_block_start_expr};\n\
                 uint kv_block_end = {kv_block_end_expr};\n\
                 for (uint kv0 = kv_block_start; kv0 < kv_block_end; kv0 += kBc) {{\n\
                     // Stage K tile [32, kHeadDim] via coalesced uint2 loads.\n\
                     for (uint idx = tid; idx < {kv_vec4_total}u; idx += {threads}u) {{\n\
                         uint c = idx / kDVec4;\n\
                         uint d4 = (idx - c * kDVec4) << 2;\n\
                         uint kp = kv0 + c;\n\
                         kv_smem4[idx] = (kp < kv_block_end)\n\
                             ? half4(bf16x4_to_f4(*((device const uint2*)(k + (size_t(kp) * kNumKvHeads + kv_head) * kHeadDim + d4))))\n\
                             : half4(0.0h);\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);"
            );
            if is_d256 {
                let _ = writeln!(
                    out,
                    "        // Phase 1: S [kBr, 32] = Q @ K^T (1 8x8 tile per warp across 4 D-splits).\n\
                     simdgroup_float8x8 s_acc_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                     for (uint kk = 0u; kk < kHeadDim; kk += 8u) {{\n\
                         simdgroup_half8x8 mq, mk0;\n\
                         simdgroup_load(mq, q_smem + sg_r * kHeadDim + kk, kHeadDim);\n\
                         simdgroup_load(mk0, kv_smem + sg_kc * kHeadDim + kk, kHeadDim, ulong2(0), true);\n\
                         simdgroup_multiply_accumulate(s_acc_0, mq, mk0, s_acc_0);\n\
                     }}\n\
                     simdgroup_store(s_acc_0, s_smem + sg_r * 32u + sg_kc, 32u);"
                );
            } else {
                let _ = writeln!(
                    out,
                    "        // Phase 1: S [16, 32] = Q @ K^T (2x mq reuse per warp).\n\
                     simdgroup_float8x8 s_acc_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                     simdgroup_float8x8 s_acc_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                     for (uint kk = 0u; kk < kHeadDim; kk += 8u) {{\n\
                         simdgroup_half8x8 mq, mk0, mk1;\n\
                         simdgroup_load(mq, q_smem + sg_r * kHeadDim + kk, kHeadDim);\n\
                         simdgroup_load(mk0, kv_smem + sg_kc * kHeadDim + kk, kHeadDim, ulong2(0), true);\n\
                         simdgroup_load(mk1, kv_smem + (sg_kc + 8u) * kHeadDim + kk, kHeadDim, ulong2(0), true);\n\
                         simdgroup_multiply_accumulate(s_acc_0, mq, mk0, s_acc_0);\n\
                         simdgroup_multiply_accumulate(s_acc_1, mq, mk1, s_acc_1);\n\
                     }}\n\
                     simdgroup_store(s_acc_0, s_smem + sg_r * 32u + sg_kc, 32u);\n\
                     simdgroup_store(s_acc_1, s_smem + sg_r * 32u + sg_kc + 8u, 32u);"
                );
            }
            let _ = writeln!(
                out,
                "        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 // Phase 2: Online softmax (1 warp per row, 32 lanes = 32 KV cols) + overlap V load.\n\
                 for (uint r = sg; r < kBr; r += {num_sgs}u) {{\n\
                     uint q_pos = q0 + r;\n\
                     uint kv_pos = kv0 + lane;\n\
                     bool valid = {valid_cond};\n\
                     float qk = valid ? (s_smem[r * 32u + lane] * p.inv_sqrt_d) : -1.0e30f;\n\
                     {softcap_stmt}\n\
                     if (!valid) qk = -1.0e30f;\n\
                     float m_tile = simd_max(qk);\n\
                     float m_old = m_smem[r];\n\
                     float l_old = l_smem[r];\n\
                     float alpha = 1.0f;\n\
                     float pv = 0.0f;\n\
                     float m_new = m_old;\n\
                     float l_new = l_old;\n\
                     if (m_tile > -1.0e29f) {{\n\
                         m_new = max(m_old, m_tile);\n\
                         alpha = (l_old > 0.0f) ? exp(m_old - m_new) : 0.0f;\n\
                         pv = valid ? exp(qk - m_new) : 0.0f;\n\
                         l_new = l_old * alpha + simd_sum(pv);\n\
                     }}\n\
                     p_smem[r * 32u + lane] = half(pv);\n\
                     if (lane == 0u) {{\n\
                         m_smem[r] = m_new;\n\
                         l_smem[r] = l_new;\n\
                         alpha_smem[r] = alpha;\n\
                     }}\n\
                 }}\n\
                 for (uint idx = tid; idx < {kv_vec4_total}u; idx += {threads}u) {{\n\
                     uint c = idx / kDVec4;\n\
                     uint d4 = (idx - c * kDVec4) << 2;\n\
                     uint kp = kv0 + c;\n\
                     kv_smem4[idx] = (kp < kv_block_end)\n\
                         ? half4(bf16x4_to_f4(*((device const uint2*)(v + (size_t(kp) * kNumKvHeads + kv_head) * kHeadDim + d4))))\n\
                         : half4(0.0h);\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 // Phase 3: Lazy O-rescale via aliased s_smem + O += P @ V.\n\
                 bool need_rescale = (kv0 > kv_block_start) && (\n\
                     alpha_smem[sg_r + 0u] < 0.999999f || alpha_smem[sg_r + 1u] < 0.999999f ||\n\
                     alpha_smem[sg_r + 2u] < 0.999999f || alpha_smem[sg_r + 3u] < 0.999999f ||\n\
                     alpha_smem[sg_r + 4u] < 0.999999f || alpha_smem[sg_r + 5u] < 0.999999f ||\n\
                     alpha_smem[sg_r + 6u] < 0.999999f || alpha_smem[sg_r + 7u] < 0.999999f);\n\
                 if (need_rescale) {{\n\
                     uint r0 = lane >> 3;\n\
                     uint c0 = lane & 7u;\n\
                     float a0 = alpha_smem[sg_r + r0];\n\
                     float a1 = alpha_smem[sg_r + r0 + 4u];"
            );
            for k in 0..sg_d_tiles {
                let _ = writeln!(
                    out,
                    "            simdgroup_store(acc_{k}, w_scratch, 8u);\n\
                     simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                     w_scratch[r0 * 8u + c0] *= a0;\n\
                     w_scratch[(r0 + 4u) * 8u + c0] *= a1;\n\
                     simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                     simdgroup_load(acc_{k}, w_scratch, 8u);"
                );
            }
            let _ = writeln!(
                out,
                "        }}\n\
                 for (uint kk = 0u; kk < 32u; kk += 8u) {{\n\
                     simdgroup_half8x8 mp, mv;\n\
                     simdgroup_load(mp, p_smem + sg_r * 32u + kk, 32u);"
            );
            for k in 0..sg_d_tiles {
                let off = k * 8;
                let _ = writeln!(
                    out,
                    "            simdgroup_load(mv, kv_smem + kk * kHeadDim + sg_d + {off}u, kHeadDim);\n\
                     simdgroup_multiply_accumulate(acc_{k}, mp, mv, acc_{k});"
                );
            }
            let _ = writeln!(
                out,
                "        }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}"
            );

            let epilogue_ctx = EpilogueContext {
                acc: "val",
                gate: "val",
                outer_scale: "1.0f",
                residual_expr: "0.0f",
                bias_expr: "0.0f",
                scatter_weight: "1.0f",
                out_buf: "out",
                out_scale_buf: "nullptr",
                out_idx: "out_idx",
                default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
                indent: "                ",
            };
            let epilogue_src = emit_metal_epilogue(&program.epilogue, &epilogue_ctx);
            for k in 0..sg_d_tiles {
                let off = k * 8;
                let _ = writeln!(
                    out,
                    "    {{\n\
                     simdgroup_store(acc_{k}, w_scratch, 8u);\n\
                     simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                     for (uint e = 0u; e < 2u; ++e) {{\n\
                         uint idx = lane + e * 32u;\n\
                         uint r = sg_r + (idx >> 3);\n\
                         uint d = sg_d + {off}u + (idx & 7u);\n\
                         uint qp = q0 + r;\n\
                         if (qp < p.seq_q) {{\n\
                             float l_r = l_smem[r];\n\
                             float val = (l_r > 0.0f) ? (w_scratch[idx] / l_r) : 0.0f;\n\
                             size_t out_idx = (size_t(qp) * kNumQHeads + q_head) * kHeadDim + d;"
                );
                out.push_str(&epilogue_src);
                let _ = writeln!(
                    out,
                    "            }}\n\
                     }}\n\
                     simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                     }}"
                );
            }
            let _ = writeln!(out, "}}");
            return [
                num_q_heads as u32,
                program.schedule.tile_m.div_ceil(br as u32).max(1),
                1,
            ];
        }

        // Choose (Br, Bc) to stay safely under Apple GPU's 32 KB threadgroup memory budget.
        let (br, bc): (usize, usize) = if head_dim <= 128 { (16, 32) } else { (8, 16) };
        let pad_d = head_dim + 8;
        let q_tiles = br / 8;
        let kv_tiles = bc / 8;
        let d_tiles = head_dim / 8;
        let score_tiles = q_tiles * kv_tiles;
        let out_tiles = q_tiles * d_tiles;

        let kv_block_end_expr = if causal {
            "min(p.seq_kv, p.q_offset + min(q0 + kBr, p.seq_q))"
        } else {
            "p.seq_kv"
        };
        let kv_block_start_expr = if let Some(win) = sliding_window {
            format!("(((p.q_offset + q0 + 1u) > {win}u) ? (p.q_offset + q0 + 1u - {win}u) : 0u)")
        } else {
            "0u".to_owned()
        };
        let valid_cond = match (causal, sliding_window) {
            (true, Some(win)) => format!(
                "(lane < kBc) && (q_pos < p.seq_q) && (kv_pos < p.seq_kv) && (kv_pos <= p.q_offset + q_pos) && (kv_pos + {win}u > p.q_offset + q_pos)"
            ),
            (true, None) => {
                "(lane < kBc) && (q_pos < p.seq_q) && (kv_pos < p.seq_kv) && (kv_pos <= p.q_offset + q_pos)".to_owned()
            }
            (false, Some(win)) => format!(
                "(lane < kBc) && (q_pos < p.seq_q) && (kv_pos < p.seq_kv) && (kv_pos + {win}u > p.seq_kv)"
            ),
            (false, None) => "(lane < kBc) && (q_pos < p.seq_q) && (kv_pos < p.seq_kv)".to_owned(),
        };

        let _ = writeln!(
            out,
            "struct {sym}_params {{\n\
                 uint seq_q;\n\
                 uint seq_kv;\n\
                 uint q_offset;\n\
                 float inv_sqrt_d;\n\
             }};\n\
             \n\
             // FlashAttention-2 tiled prefill using simdgroup_half8x8 -> simdgroup_float8x8 MMA.\n\
             // Dispatch grid: [kNumQHeads, ceil(seq_q / {br}), 1].\n\
             kernel void {sym}(\n\
                 device const bfloat* q [[buffer(0)]],\n\
                 device const bfloat* k [[buffer(1)]],\n\
                 device const bfloat* v [[buffer(2)]],\n\
                 device float* out [[buffer(3)]],\n\
                 constant {sym}_params& p [[buffer(4)]],\n\
                 uint3 tgid [[threadgroup_position_in_grid]],\n\
                 uint tid [[thread_index_in_threadgroup]],\n\
                 uint sg [[simdgroup_index_in_threadgroup]],\n\
                 uint lane [[thread_index_in_simdgroup]]\n\
             ) {{\n\
                 constexpr uint kHeadDim = {head_dim}u;\n\
                 constexpr uint kPadD = {pad_d}u;\n\
                 constexpr uint kNumQHeads = {num_q_heads}u;\n\
                 constexpr uint kNumKvHeads = {num_kv_heads}u;\n\
                 constexpr uint kGqaRatio = kNumQHeads / kNumKvHeads;\n\
                 constexpr uint kBr = {br}u;\n\
                 constexpr uint kBc = {bc}u;\n\
                 constexpr uint kNumSgs = {num_sgs}u;\n\
                 constexpr uint kBcTiles = {kv_tiles}u;\n\
                 constexpr uint kDTiles = {d_tiles}u;\n\
                 constexpr uint kQkTiles = {score_tiles}u;\n\
                 constexpr uint kPvTiles = {out_tiles}u;\n\
                 uint q_head = tgid.x;\n\
                 uint q0 = tgid.y * kBr;\n\
                 if (q_head >= kNumQHeads || q0 >= p.seq_q) return;\n\
                 uint kv_head = q_head / kGqaRatio;\n\
                 threadgroup half q_smem[kBr * kPadD];\n\
                 threadgroup half kv_smem[kBc * kPadD];\n\
                 threadgroup float s_smem[kBr * kBc];\n\
                 threadgroup half p_smem[kBr * kBc];\n\
                 threadgroup float o_smem[kBr * kHeadDim];\n\
                 threadgroup float m_smem[kBr];\n\
                 threadgroup float l_smem[kBr];\n\
                 threadgroup float alpha_smem[kBr];\n\
                 for (uint idx = tid; idx < kBr * kHeadDim; idx += {threads}u) {{\n\
                     uint r = idx / kHeadDim;\n\
                     uint d = idx - r * kHeadDim;\n\
                     uint qp = q0 + r;\n\
                     float qv = (qp < p.seq_q) ? float(q[(size_t(qp) * kNumQHeads + q_head) * kHeadDim + d]) : 0.0f;\n\
                     q_smem[r * kPadD + d] = half(qv);\n\
                     o_smem[idx] = 0.0f;\n\
                 }}\n\
                 if (tid < kBr) {{\n\
                     m_smem[tid] = -1.0e30f;\n\
                     l_smem[tid] = 0.0f;\n\
                     alpha_smem[tid] = 1.0f;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 uint kv_block_start = {kv_block_start_expr};\n\
                 uint kv_block_end = {kv_block_end_expr};\n\
                 for (uint kv0 = kv_block_start; kv0 < kv_block_end; kv0 += kBc) {{\n\
                     // Stage K tile [kBc, kHeadDim] into kv_smem.\n\
                     for (uint idx = tid; idx < kBc * kHeadDim; idx += {threads}u) {{\n\
                         uint c = idx / kHeadDim;\n\
                         uint d = idx - c * kHeadDim;\n\
                         uint kp = kv0 + c;\n\
                         float kv = (kp < kv_block_end) ? float(k[(size_t(kp) * kNumKvHeads + kv_head) * kHeadDim + d]) : 0.0f;\n\
                         kv_smem[c * kPadD + d] = half(kv);\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     // Compute S = Q @ K^T via simdgroup_half8x8 -> simdgroup_float8x8 (hardware transpose on K).\n\
                     for (uint tile_i = sg; tile_i < kQkTiles; tile_i += kNumSgs) {{\n\
                         uint tr = (tile_i / kBcTiles) * 8u;\n\
                         uint tc = (tile_i % kBcTiles) * 8u;\n\
                         simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                         for (uint kk = 0u; kk < kHeadDim; kk += 8u) {{\n\
                             simdgroup_half8x8 mq;\n\
                             simdgroup_half8x8 mk;\n\
                             simdgroup_load(mq, q_smem + tr * kPadD + kk, kPadD);\n\
                             simdgroup_load(mk, kv_smem + tc * kPadD + kk, kPadD, ulong2(0), true);\n\
                             simdgroup_multiply_accumulate(acc, mq, mk, acc);\n\
                         }}\n\
                         simdgroup_store(acc, s_smem + tr * kBc + tc, kBc);\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     // Online softmax across Bc columns (1 simdgroup per row, 1 lane per column).\n\
                     for (uint r = sg; r < kBr; r += kNumSgs) {{\n\
                         uint q_pos = q0 + r;\n\
                         uint kv_pos = kv0 + lane;\n\
                         bool valid = {valid_cond};\n\
                         float qk = valid ? (s_smem[r * kBc + lane] * p.inv_sqrt_d) : -1.0e30f;\n\
                         {softcap_stmt}\n\
                         if (!valid) qk = -1.0e30f;\n\
                         float m_tile = simd_max(qk);\n\
                         float m_old = m_smem[r];\n\
                         float l_old = l_smem[r];\n\
                         float alpha = 1.0f;\n\
                         float pv = 0.0f;\n\
                         float m_new = m_old;\n\
                         float l_new = l_old;\n\
                         if (m_tile > -1.0e29f) {{\n\
                             m_new = max(m_old, m_tile);\n\
                             alpha = (l_old > 0.0f) ? exp(m_old - m_new) : 0.0f;\n\
                             pv = valid ? exp(qk - m_new) : 0.0f;\n\
                             l_new = l_old * alpha + simd_sum(pv);\n\
                         }}\n\
                         if (lane < kBc) p_smem[r * kBc + lane] = half(pv);\n\
                         if (lane == 0u) {{\n\
                             m_smem[r] = m_new;\n\
                             l_smem[r] = l_new;\n\
                             alpha_smem[r] = alpha;\n\
                         }}\n\
                     }}\n\
                     // Stage V tile into kv_smem (independent of s_smem/p_smem after K MMA barrier).\n\
                     for (uint idx = tid; idx < kBc * kHeadDim; idx += {threads}u) {{\n\
                         uint c = idx / kHeadDim;\n\
                         uint d = idx - c * kHeadDim;\n\
                         uint kp = kv0 + c;\n\
                         float vv = (kp < kv_block_end) ? float(v[(size_t(kp) * kNumKvHeads + kv_head) * kHeadDim + d]) : 0.0f;\n\
                         kv_smem[c * kPadD + d] = half(vv);\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     // Rescale O in-place by alpha before P @ V accumulation.\n\
                     for (uint idx = tid; idx < kBr * kHeadDim; idx += {threads}u) {{\n\
                         uint r = idx / kHeadDim;\n\
                         o_smem[idx] *= alpha_smem[r];\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     // Compute O += P @ V via simdgroup_half8x8 -> simdgroup_float8x8.\n\
                     for (uint tile_i = sg; tile_i < kPvTiles; tile_i += kNumSgs) {{\n\
                         uint tr = (tile_i / kDTiles) * 8u;\n\
                         uint td = (tile_i % kDTiles) * 8u;\n\
                         simdgroup_float8x8 acc;\n\
                         simdgroup_load(acc, o_smem + tr * kHeadDim + td, kHeadDim);\n\
                         for (uint kk = 0u; kk < kBc; kk += 8u) {{\n\
                             simdgroup_half8x8 mp;\n\
                             simdgroup_half8x8 mv;\n\
                             simdgroup_load(mp, p_smem + tr * kBc + kk, kBc);\n\
                             simdgroup_load(mv, kv_smem + kk * kPadD + td, kPadD);\n\
                             simdgroup_multiply_accumulate(acc, mp, mv, acc);\n\
                         }}\n\
                         simdgroup_store(acc, o_smem + tr * kHeadDim + td, kHeadDim);\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 }}\n\
                 for (uint idx = tid; idx < kBr * kHeadDim; idx += {threads}u) {{\n\
                     uint r = idx / kHeadDim;\n\
                     uint d = idx - r * kHeadDim;\n\
                     uint qp = q0 + r;\n\
                     if (qp >= p.seq_q) continue;\n\
                     float l_r = l_smem[r];\n\
                     float val = (l_r > 0.0f) ? (o_smem[idx] / l_r) : 0.0f;\n\
                     size_t out_idx = (size_t(qp) * kNumQHeads + q_head) * kHeadDim + d;"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(out, "    }}\n}}");
        return [
            num_q_heads as u32,
            program.schedule.tile_m.div_ceil(br as u32).max(1),
            1,
        ];
    }

    let kv_max_expr = if causal {
        "min(p.seq_kv, p.q_offset + q_pos + 1u)"
    } else {
        "p.seq_kv"
    };
    let kv_min_expr = if let Some(win) = sliding_window {
        format!("((kv_max > {win}u) ? (kv_max - {win}u) : 0u)")
    } else {
        "0u".to_owned()
    };
    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint seq_q;\n\
             uint seq_kv;\n\
             uint q_offset;\n\
             float inv_sqrt_d;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const bfloat* q [[buffer(0)]],\n\
             device const bfloat* k [[buffer(1)]],\n\
             device const bfloat* v [[buffer(2)]],\n\
             device float* out [[buffer(3)]],\n\
             constant {sym}_params& p [[buffer(4)]],\n\
             uint3 tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kHeadDim = {head_dim}u;\n\
             constexpr uint kNumQHeads = {num_q_heads}u;\n\
             constexpr uint kNumKvHeads = {num_kv_heads}u;\n\
             constexpr uint kGqaRatio = kNumQHeads / kNumKvHeads;\n\
             uint q_head = tgid.x;\n\
             uint q_pos = tgid.y;\n\
             if (q_head >= kNumQHeads || q_pos >= p.seq_q) return;\n\
             uint kv_head = q_head / kGqaRatio;\n\
             threadgroup float q_smem[kHeadDim];\n\
             threadgroup float o_smem[kHeadDim];\n\
             size_t q_base = (size_t(q_pos) * kNumQHeads + size_t(q_head)) * kHeadDim;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 q_smem[d] = float(q[q_base + d]);\n\
                 o_smem[d] = 0.0f;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             uint kv_max = {kv_max_expr};\n\
             uint kv_min = {kv_min_expr};\n\
             float m_i = -1.0e30f;\n\
             float l_i = 0.0f;\n\
             for (uint kv_pos = kv_min; kv_pos < kv_max; ++kv_pos) {{\n\
                 size_t kv_base = (size_t(kv_pos) * kNumKvHeads + size_t(kv_head)) * kHeadDim;\n\
                 float qk = 0.0f;\n\
                 for (uint d = lane; d < kHeadDim; d += 32u) {{\n\
                     qk = fma(q_smem[d], float(k[kv_base + d]), qk);\n\
                 }}\n\
                 qk = simd_sum(qk) * p.inv_sqrt_d;\n\
                 {softcap_stmt}\n\
                 float m_new = max(m_i, qk);\n\
                 float alpha = exp(m_i - m_new);\n\
                 float pv = exp(qk - m_new);\n\
                 l_i = l_i * alpha + pv;\n\
                 for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                     o_smem[d] = fma(pv, float(v[kv_base + d]), o_smem[d] * alpha);\n\
                 }}\n\
                 m_i = m_new;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 size_t out_idx = q_base + d;\n\
                 float val = (l_i > 0.0f) ? (o_smem[d] / l_i) : 0.0f;"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0f",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "out_idx",
        default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
        indent: "        ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [num_q_heads as u32, program.schedule.tile_m, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::MlaDecode fields directly for MSL codegen."
)]
fn emit_mla_decode(
    out: &mut String,
    sym: &str,
    kv_lora_rank: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    num_q_heads: usize,
    kv_enc: QuantEncoding,
    split_kv: usize,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let kv_ty = kv_enc.metal_storage_type();
    let kv_load = msl_load_fn(kv_enc);
    let threads = program.schedule.block_threads;
    let threads_usize = threads as usize;
    let num_warps = (threads_usize / 32).max(1);
    let elems_r = kv_lora_rank / 32;
    let elems_pe = qk_rope_head_dim / 32;
    let elem_bytes = match kv_enc {
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => 1usize,
        QuantEncoding::Bf16 | QuantEncoding::F16 => 2usize,
        QuantEncoding::F32 => 4usize,
        _ => 0usize,
    };
    let fast_shape = kv_lora_rank.is_multiple_of(256)
        && qk_rope_head_dim.is_multiple_of(32)
        && matches!(elems_r, 8 | 16)
        && matches!(elems_pe, 2 | 4)
        && threads_usize >= 128
        && threads_usize.is_multiple_of(32)
        && elem_bytes > 0;
    let q_group = if fast_shape {
        // 1 Q head per simdgroup (q_group == num_warps) keeps RF at ~36 regs/thread -> 0 spills & max occupancy.
        if num_q_heads.is_multiple_of(num_warps) {
            num_warps
        } else {
            [4usize, 2]
                .into_iter()
                .find(|&g| num_q_heads.is_multiple_of(g) && g <= num_warps)
                .unwrap_or(1)
        }
    } else {
        1
    };
    let use_fast_grouped = fast_shape && q_group > 1 && q_group == num_warps;

    let use_flash_mla = kv_lora_rank == 512
        && qk_rope_head_dim == 64
        && num_q_heads.is_multiple_of(8)
        && threads_usize == 128
        && matches!(
            kv_enc,
            QuantEncoding::Fp8E4m3
                | QuantEncoding::Mxfp8
                | QuantEncoding::Bf16
                | QuantEncoding::F16
                | QuantEncoding::F32
        );

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint seq_len;\n\
             float inv_sqrt_d;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const bfloat* q_nope [[buffer(0)]],\n\
             device const bfloat* q_pe [[buffer(1)]],\n\
             device const {kv_ty}* c_kv [[buffer(2)]],\n\
             device const {kv_ty}* k_pe [[buffer(3)]],\n\
             device const float* kv_scales [[buffer(4)]],\n\
             device float* out_partial [[buffer(5)]],\n\
             device float* lse_partial [[buffer(6)]],\n\
             constant {sym}_params& p [[buffer(7)]],\n\
             uint3 tgid [[threadgroup_position_in_grid]],\n\
             uint3 grid_dims [[threadgroups_per_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kKvLoraRank = {kv_lora_rank}u;\n\
             constexpr uint kQkRopeDim = {qk_rope_head_dim}u;\n\
             constexpr uint kVHeadDim = {v_head_dim}u;\n\
             constexpr uint kNumQHeads = {num_q_heads}u;\n\
             constexpr uint kSplitKv = {split_kv}u;\n\
             (void)kVHeadDim;\n\
             uint num_splits = (grid_dims.z > 0u) ? grid_dims.z : kSplitKv;\n\
             uint split_id = tgid.z;\n\
             uint warp_id = tid >> 5;\n\
             (void)warp_id;"
    );

    if use_flash_mla {
        // Zero-reload, register-resident FlashMLA using Apple GPU Matrix Units
        // (simdgroup_half8x8 -> simdgroup_float8x8):
        // - Br = 8 Q heads, Bc = 16 KV tokens, 4 warps (128 threads), 21.4 KB SMEM (< 32 KB).
        // - Q_nope [8, 512], Q_pe [8, 64], and O [8, 512] stay resident in unrolled scalar
        //   simdgroup matrix registers (zero spills; each warp owns 128 cols of R and 16 of PE).
        // - c_kv [16, 512] is loaded ONCE per tile via coalesced uint4 loads into c_smem and
        //   reused for both Q@K^T (2x mq reuse across Bc=16) and P@V with lazy O-rescaling.
        let c_load_loop = match kv_enc {
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
                "for (uint i = tid; i < 512u; i += 128u) {\n\
                     uint c = i >> 5;\n\
                     uint d16 = (i & 31u) << 4;\n\
                     if (c < tlen) {\n\
                         uint4 raw = *((device const uint4*)(c_kv + size_t(t0 + c) * 512u + d16));\n\
                         c_smem4[(i << 2) + 0u] = half4(decode_e4m3x4_f4(raw.x));\n\
                         c_smem4[(i << 2) + 1u] = half4(decode_e4m3x4_f4(raw.y));\n\
                         c_smem4[(i << 2) + 2u] = half4(decode_e4m3x4_f4(raw.z));\n\
                         c_smem4[(i << 2) + 3u] = half4(decode_e4m3x4_f4(raw.w));\n\
                     } else {\n\
                         c_smem4[(i << 2) + 0u] = half4(0.0h);\n\
                         c_smem4[(i << 2) + 1u] = half4(0.0h);\n\
                         c_smem4[(i << 2) + 2u] = half4(0.0h);\n\
                         c_smem4[(i << 2) + 3u] = half4(0.0h);\n\
                     }\n\
                 }"
                    .to_owned()
            }
            QuantEncoding::Bf16 => {
                "for (uint i = tid; i < 2048u; i += 128u) {\n\
                     uint c = i >> 7;\n\
                     uint d4 = (i & 127u) << 2;\n\
                     c_smem4[i] = (c < tlen) ? half4(bf16x4_to_f4(*((device const uint2*)(c_kv + size_t(t0 + c) * 512u + d4)))) : half4(0.0h);\n\
                 }"
                    .to_owned()
            }
            QuantEncoding::F16 => {
                "for (uint i = tid; i < 2048u; i += 128u) {\n\
                     uint c = i >> 7;\n\
                     uint d4 = (i & 127u) << 2;\n\
                     c_smem4[i] = (c < tlen) ? *((device const half4*)(c_kv + size_t(t0 + c) * 512u + d4)) : half4(0.0h);\n\
                 }"
                    .to_owned()
            }
            _ => {
                "for (uint i = tid; i < 2048u; i += 128u) {\n\
                     uint c = i >> 7;\n\
                     uint d4 = (i & 127u) << 2;\n\
                     c_smem4[i] = (c < tlen) ? half4(*((device const float4*)(c_kv + size_t(t0 + c) * 512u + d4))) : half4(0.0h);\n\
                 }"
                    .to_owned()
            }
        };
        let pe_load_expr = match kv_enc {
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
                "half4(decode_e4m3x4_f4(*((device const uint*)(k_pe + size_t(t0 + c) * 64u + d4))))"
            }
            QuantEncoding::Bf16 => {
                "half4(bf16x4_to_f4(*((device const uint2*)(k_pe + size_t(t0 + c) * 64u + d4))))"
            }
            QuantEncoding::F16 => "*((device const half4*)(k_pe + size_t(t0 + c) * 64u + d4))",
            _ => "half4(*((device const float4*)(k_pe + size_t(t0 + c) * 64u + d4)))",
        };
        let _ = writeln!(
            out,
            "    uint q_head_base = tgid.x * 8u;\n\
             if (q_head_base >= kNumQHeads) return;\n\
             threadgroup half c_smem[16u * 512u];\n\
             threadgroup half pe_smem[16u * 64u];\n\
             threadgroup float s_part[4u * 128u];\n\
             threadgroup half p_smem[128u];\n\
             threadgroup float o_scratch[4u * 64u];\n\
             threadgroup float m_smem[8u];\n\
             threadgroup float l_smem[8u];\n\
             threadgroup float alpha_smem[8u];\n\
             threadgroup float sc_smem[16u];\n\
             threadgroup half4* c_smem4 = (threadgroup half4*)c_smem;\n\
             threadgroup half4* pe_smem4 = (threadgroup half4*)pe_smem;\n\
             // Stage Q_nope [8, 512] and Q_pe [8, 64] through c_smem/pe_smem into registers.\n\
             for (uint i = tid; i < 1024u; i += 128u) {{\n\
                 uint r = i >> 7;\n\
                 uint d4 = (i & 127u) << 2;\n\
                 uint2 raw = *((device const uint2*)(q_nope + size_t(q_head_base + r) * 512u + d4));\n\
                 c_smem4[i] = half4(bf16x4_to_f4(raw));\n\
             }}\n\
             {{\n\
                 uint r = tid >> 4;\n\
                 uint d4 = (tid & 15u) << 2;\n\
                 uint2 raw = *((device const uint2*)(q_pe + size_t(q_head_base + r) * 64u + d4));\n\
                 pe_smem4[tid] = half4(bf16x4_to_f4(raw));\n\
             }}\n\
             if (tid < 8u) {{ m_smem[tid] = -1.0e30f; l_smem[tid] = 0.0f; alpha_smem[tid] = 1.0f; }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             uint c_off = warp_id * 128u;\n\
             uint pe_off = warp_id * 16u;"
        );
        // Declare scalar (non-array) simdgroup matrix registers so Apple AGX never spills them.
        for k in 0..16usize {
            let off = k * 8;
            let _ = writeln!(
                out,
                "    simdgroup_half8x8 mq_{k};\n\
                 simdgroup_load(mq_{k}, c_smem + c_off + {off}u, 512u);\n\
                 simdgroup_float8x8 acc_{k} = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);"
            );
        }
        let _ = writeln!(
            out,
            "    simdgroup_half8x8 mq_pe_0, mq_pe_1;\n\
             simdgroup_load(mq_pe_0, pe_smem + pe_off, 64u);\n\
             simdgroup_load(mq_pe_1, pe_smem + pe_off + 8u, 64u);\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             uint tok_begin = (p.seq_len * split_id) / num_splits;\n\
             uint tok_end = (p.seq_len * (split_id + 1u)) / num_splits;\n\
             threadgroup float* w_scratch = o_scratch + warp_id * 64u;\n\
             for (uint t0 = tok_begin; t0 < tok_end; t0 += 16u) {{\n\
                 uint tlen = min(16u, tok_end - t0);\n\
                 if (tid < 16u) sc_smem[tid] = (tid < tlen) ? kv_scales[t0 + tid] : 0.0f;\n\
                 {c_load_loop}\n\
                 for (uint i = tid; i < 256u; i += 128u) {{\n\
                     uint c = i >> 4;\n\
                     uint d4 = (i & 15u) << 2;\n\
                     pe_smem4[i] = (c < tlen) ? ({pe_load_expr}) : half4(0.0h);\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 // Phase 1: Partial S_w [8, 16] = Q_w @ C_w^T + Q_pe_w @ K_pe_w^T (2x mq reuse).\n\
                 simdgroup_float8x8 s_acc_0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                 simdgroup_float8x8 s_acc_1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                 simdgroup_half8x8 mc_tmp;"
        );
        for k in 0..16usize {
            let off = k * 8;
            let _ = writeln!(
                out,
                "        simdgroup_load(mc_tmp, c_smem + c_off + {off}u, 512u, ulong2(0), true);\n\
                 simdgroup_multiply_accumulate(s_acc_0, mq_{k}, mc_tmp, s_acc_0);\n\
                 simdgroup_load(mc_tmp, c_smem + 8u * 512u + c_off + {off}u, 512u, ulong2(0), true);\n\
                 simdgroup_multiply_accumulate(s_acc_1, mq_{k}, mc_tmp, s_acc_1);"
            );
        }
        let _ = writeln!(
            out,
            "        simdgroup_load(mc_tmp, pe_smem + pe_off, 64u, ulong2(0), true);\n\
                 simdgroup_multiply_accumulate(s_acc_0, mq_pe_0, mc_tmp, s_acc_0);\n\
                 simdgroup_load(mc_tmp, pe_smem + 8u * 64u + pe_off, 64u, ulong2(0), true);\n\
                 simdgroup_multiply_accumulate(s_acc_1, mq_pe_0, mc_tmp, s_acc_1);\n\
                 simdgroup_load(mc_tmp, pe_smem + pe_off + 8u, 64u, ulong2(0), true);\n\
                 simdgroup_multiply_accumulate(s_acc_0, mq_pe_1, mc_tmp, s_acc_0);\n\
                 simdgroup_load(mc_tmp, pe_smem + 8u * 64u + pe_off + 8u, 64u, ulong2(0), true);\n\
                 simdgroup_multiply_accumulate(s_acc_1, mq_pe_1, mc_tmp, s_acc_1);\n\
                 simdgroup_store(s_acc_0, s_part + warp_id * 128u, 16u);\n\
                 simdgroup_store(s_acc_1, s_part + warp_id * 128u + 8u, 16u);\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 // Phase 2: Reduce 4 warps' S_part + online softmax over Bc=16 tokens.\n\
                 for (uint r = warp_id; r < 8u; r += 4u) {{\n\
                     bool valid = lane < tlen;\n\
                     float sc_l = (lane < 16u) ? sc_smem[lane] : 0.0f;\n\
                     float s_tot = valid ? (s_part[r * 16u + lane]\n\
                                          + s_part[128u + r * 16u + lane]\n\
                                          + s_part[256u + r * 16u + lane]\n\
                                          + s_part[384u + r * 16u + lane]) : 0.0f;\n\
                     float qk = valid ? (s_tot * sc_l * p.inv_sqrt_d) : -1.0e30f;\n\
                     float m_tile = simd_max(qk);\n\
                     float m_old = m_smem[r];\n\
                     float l_old = l_smem[r];\n\
                     float m_new = max(m_old, m_tile);\n\
                     float alpha = (l_old > 0.0f) ? exp(m_old - m_new) : 0.0f;\n\
                     float pv = valid ? exp(qk - m_new) : 0.0f;\n\
                     float l_new = l_old * alpha + simd_sum(pv);\n\
                     if (lane < 16u) {{\n\
                         p_smem[r * 16u + lane] = half(pv * sc_l);\n\
                     }}\n\
                     if (lane == 0u) {{\n\
                         m_smem[r] = m_new;\n\
                         l_smem[r] = l_new;\n\
                         alpha_smem[r] = alpha;\n\
                     }}\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 // Phase 3: Lazy O-rescale + O += P_scaled [8, 16] @ C_kv [16, 128].\n\
                 bool need_rescale = (t0 > tok_begin) && (\n\
                     alpha_smem[0] < 0.999999f || alpha_smem[1] < 0.999999f ||\n\
                     alpha_smem[2] < 0.999999f || alpha_smem[3] < 0.999999f ||\n\
                     alpha_smem[4] < 0.999999f || alpha_smem[5] < 0.999999f ||\n\
                     alpha_smem[6] < 0.999999f || alpha_smem[7] < 0.999999f);\n\
                 if (need_rescale) {{\n\
                     uint r0 = lane >> 3;\n\
                     uint c0 = lane & 7u;\n\
                     float a0 = alpha_smem[r0];\n\
                     float a1 = alpha_smem[r0 + 4u];"
        );
        for k in 0..16usize {
            let _ = writeln!(
                out,
                "            simdgroup_store(acc_{k}, w_scratch, 8u);\n\
                 simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                 w_scratch[r0 * 8u + c0] *= a0;\n\
                 w_scratch[(r0 + 4u) * 8u + c0] *= a1;\n\
                 simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                 simdgroup_load(acc_{k}, w_scratch, 8u);"
            );
        }
        let _ = writeln!(
            out,
            "        }}\n\
                 simdgroup_half8x8 mp_0, mp_1;\n\
                 simdgroup_load(mp_0, p_smem, 16u);\n\
                 simdgroup_load(mp_1, p_smem + 8u, 16u);"
        );
        for k in 0..16usize {
            let off = k * 8;
            let _ = writeln!(
                out,
                "        simdgroup_load(mc_tmp, c_smem + c_off + {off}u, 512u);\n\
                 simdgroup_multiply_accumulate(acc_{k}, mp_0, mc_tmp, acc_{k});\n\
                 simdgroup_load(mc_tmp, c_smem + 8u * 512u + c_off + {off}u, 512u);\n\
                 simdgroup_multiply_accumulate(acc_{k}, mp_1, mc_tmp, acc_{k});"
            );
        }
        let _ = writeln!(
            out,
            "        threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}"
        );
        // Final writeback from unrolled scalar acc_0..15 through warp-private o_scratch.
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out_partial",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "            ",
        };
        let epilogue_src = emit_metal_epilogue(&program.epilogue, &epilogue_ctx);
        for k in 0..16usize {
            let off = k * 8;
            let _ = writeln!(
                out,
                "    {{\n\
                 simdgroup_store(acc_{k}, w_scratch, 8u);\n\
                 simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                 for (uint e = 0u; e < 2u; ++e) {{\n\
                     uint idx = lane + e * 32u;\n\
                     uint r = idx >> 3;\n\
                     uint c = idx & 7u;\n\
                     uint q_head = q_head_base + r;\n\
                     uint d = c_off + {off}u + c;\n\
                     float l_r = l_smem[r];\n\
                     float val = (l_r > 0.0f) ? (w_scratch[idx] / l_r) : 0.0f;\n\
                     uint out_idx = (split_id * kNumQHeads + q_head) * kKvLoraRank + d;"
            );
            out.push_str(&epilogue_src);
            let _ = writeln!(
                out,
                "        }}\n\
                 simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                 }}"
            );
        }
        let _ = writeln!(
            out,
            "    if (tid < 8u) {{\n\
                 uint q_head = q_head_base + tid;\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_smem[tid] + log(max(l_smem[tid], 1.0e-30f));\n\
             }}\n\
             }}"
        );
        return [(num_q_heads / 8) as u32, 1, split_kv as u32];
    }

    if use_fast_grouped {
        // Zero-spill, zero-SMEM, barrier-free, branchless-ALU MLA decode:
        // - 1 Q head per simdgroup (kQPerWarp = 1), scalar half4 q_h0..3 & float4 o0..3 (NO indexable local arrays!).
        // - Direct coalesced uint4 loads of c_kv + vectorized loads of k_pe shared in core L1 across warps.
        let vec4_per_lane = elems_r / 4;
        let c_load = emit_msl_kv_vec_load(
            "_cv_raw",
            &format!("c_kv + size_t(t) * kKvLoraRank + size_t(lane * {elems_r}u)"),
            kv_enc,
            elems_r,
        );
        let pe_load = emit_msl_kv_vec_load(
            "_pe_raw",
            &format!("k_pe + size_t(t) * kQkRopeDim + size_t(lane * {elems_pe}u)"),
            kv_enc,
            elems_pe,
        );
        let pe_decode = emit_msl_kv_vec_decode("_pe_raw", "_pef", kv_enc, elems_pe);
        let rope_q_load = emit_msl_kv_vec_load(
            "_qp_raw",
            &format!("q_pe + size_t(q_head) * kQkRopeDim + size_t(lane * {elems_pe}u)"),
            QuantEncoding::Bf16,
            elems_pe,
        );
        let rope_q_decode =
            emit_msl_kv_vec_decode("_qp_raw", "q_pe_reg", QuantEncoding::Bf16, elems_pe);
        let latent_q_load = emit_msl_kv_vec_load(
            "_qn_raw",
            &format!("q_nope + size_t(q_head) * kKvLoraRank + size_t(lane * {elems_r}u)"),
            QuantEncoding::Bf16,
            elems_r,
        );
        let latent_q_decode =
            emit_msl_kv_vec_decode("_qn_raw", "_qnf", QuantEncoding::Bf16, elems_r);

        // Emit direct scalar float4 decode for c_kv (avoiding float _cf[16] stack array!).
        let c_to_vec4 = match (kv_enc, vec4_per_lane) {
            (QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8, 4) => {
                "float4 cv_0 = decode_e4m3x4_f4(_cv_raw.x);\n\
                 float4 cv_1 = decode_e4m3x4_f4(_cv_raw.y);\n\
                 float4 cv_2 = decode_e4m3x4_f4(_cv_raw.z);\n\
                 float4 cv_3 = decode_e4m3x4_f4(_cv_raw.w);"
                    .to_owned()
            }
            (QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8, 2) => {
                "float4 cv_0 = decode_e4m3x4_f4(_cv_raw.x);\n\
                 float4 cv_1 = decode_e4m3x4_f4(_cv_raw.y);"
                    .to_owned()
            }
            (QuantEncoding::Bf16, 4) => {
                "float4 cv_0 = bf16x4_to_f4(uint2(_cv_raw_0.x, _cv_raw_0.y));\n\
                 float4 cv_1 = bf16x4_to_f4(uint2(_cv_raw_0.z, _cv_raw_0.w));\n\
                 float4 cv_2 = bf16x4_to_f4(uint2(_cv_raw_1.x, _cv_raw_1.y));\n\
                 float4 cv_3 = bf16x4_to_f4(uint2(_cv_raw_1.z, _cv_raw_1.w));"
                    .to_owned()
            }
            (QuantEncoding::Bf16, 2) => {
                "float4 cv_0 = bf16x4_to_f4(uint2(_cv_raw.x, _cv_raw.y));\n\
                 float4 cv_1 = bf16x4_to_f4(uint2(_cv_raw.z, _cv_raw.w));"
                    .to_owned()
            }
            _ => {
                let mut fb = String::new();
                let c_dec = emit_msl_kv_vec_decode("_cv_raw", "_cf", kv_enc, elems_r);
                let _ = writeln!(fb, "float _cf[{elems_r}];\n{c_dec}");
                for v in 0..vec4_per_lane {
                    let b = v * 4;
                    let _ = writeln!(
                        fb,
                        "float4 cv_{v} = float4(_cf[{b}], _cf[{}], _cf[{}], _cf[{}]);",
                        b + 1,
                        b + 2,
                        b + 3
                    );
                }
                fb
            }
        };

        let _ = writeln!(
            out,
            "    constexpr uint kQGroup = {q_group}u;\n\
             constexpr uint kElemsR = {elems_r}u;\n\
             constexpr uint kElemsPe = {elems_pe}u;\n\
             uint q_head = tgid.x * kQGroup + warp_id;\n\
             if (q_head >= kNumQHeads) return;\n\
             {latent_q_load}\n\
             float _qnf[kElemsR];\n\
             {latent_q_decode}\n\
             {rope_q_load}\n\
             float q_pe_reg[kElemsPe];\n\
             {rope_q_decode}"
        );
        for v in 0..vec4_per_lane {
            let b = v * 4;
            let _ = writeln!(
                out,
                "    half4 qh_{v} = half4(_qnf[{b}], _qnf[{}], _qnf[{}], _qnf[{}]);\n\
                 float4 o_{v} = float4(0.0f);",
                b + 1,
                b + 2,
                b + 3
            );
        }
        let _ = writeln!(
            out,
            "    float m_w = -1.0e30f;\n\
             float l_w = 0.0f;\n\
             uint tok_begin = (p.seq_len * split_id) / num_splits;\n\
             uint tok_end = (p.seq_len * (split_id + 1u)) / num_splits;\n\
             for (uint t = tok_begin; t < tok_end; ++t) {{\n\
                 float sc = kv_scales[t];\n\
                 float qk_scale = sc * p.inv_sqrt_d;\n\
                 {c_load}\n\
                 {pe_load}\n\
                 {c_to_vec4}\n\
                 float _pef[kElemsPe];\n\
                 {pe_decode}\n\
                 float qk = 0.0f;"
        );
        for v in 0..vec4_per_lane {
            let _ = writeln!(out, "        qk += dot(float4(qh_{v}), cv_{v});");
        }
        for e in 0..elems_pe {
            let _ = writeln!(out, "        qk = fma(q_pe_reg[{e}], _pef[{e}], qk);");
        }
        let _ = writeln!(
            out,
            "        qk = simd_sum(qk) * qk_scale;\n\
                 float m_old = m_w;\n\
                 float m_new = max(m_old, qk);\n\
                 float alpha = exp(m_old - m_new);\n\
                 float pv = exp(qk - m_new);\n\
                 m_w = m_new;\n\
                 l_w = l_w * alpha + pv;\n\
                 float4 pv_v = float4(pv * sc);\n\
                 float4 al_v = float4(alpha);"
        );
        for v in 0..vec4_per_lane {
            let _ = writeln!(out, "        o_{v} = fma(pv_v, cv_{v}, o_{v} * al_v);");
        }
        let _ = writeln!(
            out,
            "    }}\n\
             float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out_partial",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        let epilogue_src = emit_metal_epilogue(&program.epilogue, &epilogue_ctx);
        for v in 0..vec4_per_lane {
            let b = v * 4;
            let _ = writeln!(
                out,
                "    {{\n\
                     float4 ov = o_{v} * inv_l;\n\
                     float comps[4] = {{ ov.x, ov.y, ov.z, ov.w }};\n\
                     for (uint e = 0u; e < 4u; ++e) {{\n\
                         uint r = lane * kElemsR + {b}u + e;\n\
                         uint out_idx = (split_id * kNumQHeads + q_head) * kKvLoraRank + r;\n\
                         float val = comps[e];"
            );
            out.push_str(&epilogue_src);
            let _ = writeln!(out, "        }}\n    }}");
        }
        let _ = writeln!(
            out,
            "    if (lane == 0u) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_w + log(max(l_w, 1.0e-30f));\n\
             }}\n\
             }}"
        );
        [(num_q_heads / q_group) as u32, 1, split_kv as u32]
    } else {
        let _ = writeln!(
            out,
            "    uint q_head = tgid.x;\n\
             if (q_head >= kNumQHeads) return;\n\
             threadgroup float q_nope_smem[kKvLoraRank];\n\
             threadgroup float q_pe_smem[kQkRopeDim];\n\
             threadgroup float o_smem[kKvLoraRank];\n\
             for (uint r = tid; r < kKvLoraRank; r += {threads}u) {{\n\
                 q_nope_smem[r] = float(q_nope[q_head * kKvLoraRank + r]);\n\
                 o_smem[r] = 0.0f;\n\
             }}\n\
             for (uint d = tid; d < kQkRopeDim; d += {threads}u) {{\n\
                 q_pe_smem[d] = float(q_pe[q_head * kQkRopeDim + d]);\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             uint tok_begin = (p.seq_len * split_id) / num_splits;\n\
             uint tok_end = (p.seq_len * (split_id + 1u)) / num_splits;\n\
             float m_i = -1.0e30f;\n\
             float l_i = 0.0f;\n\
             for (uint t = tok_begin; t < tok_end; ++t) {{\n\
                 size_t c_base = size_t(t) * kKvLoraRank;\n\
                 size_t pe_base = size_t(t) * kQkRopeDim;\n\
                 float sc = kv_scales[t];\n\
                 float qk = 0.0f;\n\
                 for (uint r = lane; r < kKvLoraRank; r += 32u) {{\n\
                     qk = fma(q_nope_smem[r], {kv_load}(c_kv[c_base + r]) * sc, qk);\n\
                 }}\n\
                 for (uint d = lane; d < kQkRopeDim; d += 32u) {{\n\
                     qk = fma(q_pe_smem[d], {kv_load}(k_pe[pe_base + d]) * sc, qk);\n\
                 }}\n\
                 qk = simd_sum(qk) * p.inv_sqrt_d;\n\
                 float m_new = max(m_i, qk);\n\
                 float alpha = exp(m_i - m_new);\n\
                 float pv = exp(qk - m_new);\n\
                 l_i = l_i * alpha + pv;\n\
                 for (uint r = tid; r < kKvLoraRank; r += {threads}u) {{\n\
                     o_smem[r] = fma(pv, {kv_load}(c_kv[c_base + r]) * sc, o_smem[r] * alpha);\n\
                 }}\n\
                 m_i = m_new;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             for (uint r = tid; r < kKvLoraRank; r += {threads}u) {{\n\
                 uint out_idx = (split_id * kNumQHeads + q_head) * kKvLoraRank + r;\n\
                 float val = (l_i > 0.0f) ? (o_smem[r] / l_i) : 0.0f;"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "1.0f",
            residual_expr: "0.0f",
            bias_expr: "0.0f",
            scatter_weight: "1.0f",
            out_buf: "out_partial",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
            indent: "        ",
        };
        out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0u) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_i + log(max(l_i, 1.0e-30f));\n\
             }}\n\
             }}"
        );
        [num_q_heads as u32, 1, split_kv as u32]
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::RecurrentGdnStep fields directly for MSL codegen."
)]
fn emit_recurrent_gdn(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_heads: usize,
    state_enc: QuantEncoding,
    num_k_heads: usize,
    l2_norm_qk: bool,
    gated_rmsnorm: bool,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let st_ty = state_enc.metal_storage_type();
    let threads = program.schedule.block_threads;
    let eff_k_heads = if num_k_heads == 0 {
        num_heads
    } else {
        num_k_heads
    };
    let head_ratio = (num_heads / eff_k_heads).max(1);

    let mut bufs = vec![
        "device const bfloat* q [[buffer(0)]]".to_owned(),
        "device const bfloat* k [[buffer(1)]]".to_owned(),
        "device const bfloat* v [[buffer(2)]]".to_owned(),
        "device const float* alpha_gate [[buffer(3)]]".to_owned(),
        "device const float* beta_gate [[buffer(4)]]".to_owned(),
        format!("device {st_ty}* state [[buffer(5)]]"),
        "device float* out [[buffer(6)]]".to_owned(),
    ];
    if gated_rmsnorm {
        bufs.push("device const bfloat* z_gate [[buffer(7)]]".to_owned());
        bufs.push("device const bfloat* norm_weight [[buffer(8)]]".to_owned());
    }

    let use_vec_sg = head_dim.is_multiple_of(32) && threads >= 32;
    let elems_per_lane = head_dim / 32;
    let num_sgs = (threads / 32).max(1);
    let _ = writeln!(
        out,
        "kernel void {sym}(\n\
             {},\n\
             uint h [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kHeadDim = {head_dim}u;\n\
             constexpr uint kNumHeads = {num_heads}u;\n\
             constexpr uint kHeadRatio = {head_ratio}u;\n\
             (void)sg; (void)lane;\n\
             if (h >= kNumHeads) return;\n\
             uint k_head = h / kHeadRatio;\n\
             threadgroup float k_smem[kHeadDim];\n\
             threadgroup float q_smem[kHeadDim];\n\
             threadgroup float red_smem[32];\n\
             (void)red_smem;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 k_smem[d] = float(k[k_head * kHeadDim + d]);\n\
                 q_smem[d] = float(q[k_head * kHeadDim + d]);\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);",
        bufs.join(",\n    ")
    );
    if gated_rmsnorm {
        let _ = writeln!(out, "    threadgroup float o_smem[kHeadDim];");
    }
    if l2_norm_qk {
        let _ = writeln!(
            out,
            "    float k_sq = 0.0f, q_sq = 0.0f;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 k_sq = fma(k_smem[d], k_smem[d], k_sq);\n\
                 q_sq = fma(q_smem[d], q_smem[d], q_sq);\n\
             }}\n\
             float inv_k = rsqrt(tg_reduce_sum(k_sq, tid, {threads}u, red_smem) + 1.0e-6f);\n\
             float inv_q = rsqrt(tg_reduce_sum(q_sq, tid, {threads}u, red_smem) + 1.0e-6f);\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 k_smem[d] *= inv_k;\n\
                 q_smem[d] *= inv_q;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);"
        );
    }

    if use_vec_sg
        && head_dim == 128
        && matches!(
            state_enc,
            QuantEncoding::F16 | QuantEncoding::Bf16 | QuantEncoding::F32
        )
    {
        // High-bandwidth 16-lane half-warp GDN state update (2 rows/SG, 128-bit coalesced loads/stores,
        // 4-step simd_shuffle_xor reduction -> ~595 GB/s on Apple M5 Max).
        let (state_load, state_store) = match state_enc {
            QuantEncoding::F16 => (
                "uint4 raw = *((device const uint4*)(state + s_base + col8));\n\
                 float4 s0 = float4(as_type<half4>(raw.xy)) * alpha;\n\
                 float4 s1 = float4(as_type<half4>(raw.zw)) * alpha;",
                "uint2 lo = as_type<uint2>(half4(s0));\n\
                 uint2 hi = as_type<uint2>(half4(s1));\n\
                 *((device uint4*)(state + s_base + col8)) = uint4(lo.x, lo.y, hi.x, hi.y);",
            ),
            QuantEncoding::Bf16 => (
                "uint4 raw = *((device const uint4*)(state + s_base + col8));\n\
                 float4 s0 = bf16x4_to_f4(raw.xy) * alpha;\n\
                 float4 s1 = bf16x4_to_f4(raw.zw) * alpha;",
                "*((device bfloat4*)(state + s_base + col8 + 0u)) = bfloat4(bfloat(s0.x), bfloat(s0.y), bfloat(s0.z), bfloat(s0.w));\n\
                 *((device bfloat4*)(state + s_base + col8 + 4u)) = bfloat4(bfloat(s1.x), bfloat(s1.y), bfloat(s1.z), bfloat(s1.w));",
            ),
            QuantEncoding::F32 => (
                "float4 s0 = *((device const float4*)(state + s_base + col8 + 0u)) * alpha;\n\
                 float4 s1 = *((device const float4*)(state + s_base + col8 + 4u)) * alpha;",
                "*((device float4*)(state + s_base + col8 + 0u)) = s0;\n\
                 *((device float4*)(state + s_base + col8 + 4u)) = s1;",
            ),
            _ => unreachable!(),
        };
        let row_stride = num_sgs * 2;
        let _ = writeln!(
            out,
            "    float alpha = alpha_gate[h];\n\
             float beta = beta_gate[h];\n\
             uint half_id = lane >> 4;\n\
             uint sub_lane = lane & 15u;\n\
             uint col8 = sub_lane << 3;\n\
             float4 k0 = *((threadgroup const float4*)(k_smem + col8 + 0u));\n\
             float4 k1 = *((threadgroup const float4*)(k_smem + col8 + 4u));\n\
             float4 q0 = *((threadgroup const float4*)(q_smem + col8 + 0u));\n\
             float4 q1 = *((threadgroup const float4*)(q_smem + col8 + 4u));\n\
             for (uint row = sg * 2u + half_id; row < kHeadDim; row += {row_stride}u) {{\n\
                 size_t s_base = (size_t(h) * kHeadDim + size_t(row)) * kHeadDim;\n\
                 {state_load}\n\
                 float pred = dot(s0, k0) + dot(s1, k1);\n\
                 pred += simd_shuffle_xor(pred, 1);\n\
                 pred += simd_shuffle_xor(pred, 2);\n\
                 pred += simd_shuffle_xor(pred, 4);\n\
                 pred += simd_shuffle_xor(pred, 8);\n\
                 float delta = beta * (float(v[h * kHeadDim + row]) - pred);\n\
                 s0 = fma(k0, float4(delta), s0);\n\
                 s1 = fma(k1, float4(delta), s1);\n\
                 {state_store}\n\
                 float val = dot(s0, q0) + dot(s1, q1);\n\
                 val += simd_shuffle_xor(val, 1);\n\
                 val += simd_shuffle_xor(val, 2);\n\
                 val += simd_shuffle_xor(val, 4);\n\
                 val += simd_shuffle_xor(val, 8);"
        );
        if gated_rmsnorm {
            let _ = writeln!(
                out,
                "        if (sub_lane == 0u) o_smem[row] = val;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 float o_sq = 0.0f;\n\
                 for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                     o_sq = fma(o_smem[d], o_smem[d], o_sq);\n\
                 }}\n\
                 float inv_rms = rsqrt(tg_reduce_sum(o_sq, tid, {threads}u, red_smem) / float(kHeadDim) + 1.0e-6f);\n\
                 for (uint row = tid; row < kHeadDim; row += {threads}u) {{\n\
                     float z_val = float(z_gate[h * kHeadDim + row]);\n\
                     float val = o_smem[row] * inv_rms * float(norm_weight[row]) * silu_f32(z_val);\n\
                     uint out_idx = h * kHeadDim + row;"
            );
            let epilogue_ctx = EpilogueContext {
                acc: "val",
                gate: "val",
                outer_scale: "1.0f",
                residual_expr: "0.0f",
                bias_expr: "0.0f",
                scatter_weight: "1.0f",
                out_buf: "out",
                out_scale_buf: "nullptr",
                out_idx: "out_idx",
                default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
                indent: "        ",
            };
            out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
            let _ = writeln!(out, "    }}\n}}");
        } else {
            let _ = writeln!(
                out,
                "        if (sub_lane == 0u) {{\n\
                     uint out_idx = h * kHeadDim + row;"
            );
            let epilogue_ctx = EpilogueContext {
                acc: "val",
                gate: "val",
                outer_scale: "1.0f",
                residual_expr: "0.0f",
                bias_expr: "0.0f",
                scatter_weight: "1.0f",
                out_buf: "out",
                out_scale_buf: "nullptr",
                out_idx: "out_idx",
                default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
                indent: "            ",
            };
            out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
            let _ = writeln!(out, "        }}\n    }}\n}}");
        }
        return [num_heads as u32, 1, 1];
    }

    if use_vec_sg && elems_per_lane == 4 {
        // Coalesced 1-simdgroup-per-row vectorized GDN state update:
        // Each lane owns 4 contiguous columns -> single coalesced load & single store per row!
        let (state_load, state_store) = match state_enc {
            QuantEncoding::F32 => (
                "float4 sv = *((device const float4*)(state + s_base + col4));",
                "*((device float4*)(state + s_base + col4)) = sv_new;",
            ),
            QuantEncoding::F16 => (
                "float4 sv = float4(*((device const half4*)(state + s_base + col4)));",
                "*((device half4*)(state + s_base + col4)) = half4(sv_new);",
            ),
            QuantEncoding::Bf16 => (
                "float4 sv = bf16x4_to_f4(*((device const uint2*)(state + s_base + col4)));",
                "state[s_base + col4 + 0u] = bfloat(sv_new.x);\n\
                 state[s_base + col4 + 1u] = bfloat(sv_new.y);\n\
                 state[s_base + col4 + 2u] = bfloat(sv_new.z);\n\
                 state[s_base + col4 + 3u] = bfloat(sv_new.w);",
            ),
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => (
                "float4 sv = decode_e4m3x4_f4(*((device const uint*)(state + s_base + col4)));",
                "uint pk = uint(f32_to_fp8_e4m3_bits(sv_new.x))\n\
                        | (uint(f32_to_fp8_e4m3_bits(sv_new.y)) << 8u)\n\
                        | (uint(f32_to_fp8_e4m3_bits(sv_new.z)) << 16u)\n\
                        | (uint(f32_to_fp8_e4m3_bits(sv_new.w)) << 24u);\n\
                 *((device uint*)(state + s_base + col4)) = pk;",
            ),
            _ => (
                "float4 sv = float4(float(state[s_base + col4 + 0u]), float(state[s_base + col4 + 1u]), float(state[s_base + col4 + 2u]), float(state[s_base + col4 + 3u]));",
                "state[s_base + col4 + 0u] = sv_new.x;\n\
                 state[s_base + col4 + 1u] = sv_new.y;\n\
                 state[s_base + col4 + 2u] = sv_new.z;\n\
                 state[s_base + col4 + 3u] = sv_new.w;",
            ),
        };
        let _ = writeln!(
            out,
            "    float alpha = alpha_gate[h];\n\
             float beta = beta_gate[h];\n\
             uint col4 = lane << 2;\n\
             float4 kv = *((threadgroup const float4*)(k_smem + col4));\n\
             float4 qv = *((threadgroup const float4*)(q_smem + col4));\n\
             for (uint row = sg; row < kHeadDim; row += {num_sgs}u) {{\n\
                 size_t s_base = (size_t(h) * kHeadDim + size_t(row)) * kHeadDim;\n\
                 {state_load}\n\
                 float4 sa = sv * alpha;\n\
                 float pred = simd_sum(dot(sa, kv));\n\
                 float delta = beta * (float(v[h * kHeadDim + row]) - pred);\n\
                 float4 sv_new = fma(float4(delta), kv, sa);\n\
                 {state_store}\n\
                 float val = simd_sum(dot(sv_new, qv));"
        );
        if gated_rmsnorm {
            let _ = writeln!(
                out,
                "        if (lane == 0u) o_smem[row] = val;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 float o_sq = 0.0f;\n\
                 for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                     o_sq = fma(o_smem[d], o_smem[d], o_sq);\n\
                 }}\n\
                 float inv_rms = rsqrt(tg_reduce_sum(o_sq, tid, {threads}u, red_smem) / float(kHeadDim) + 1.0e-6f);\n\
                 for (uint row = tid; row < kHeadDim; row += {threads}u) {{\n\
                     float z_val = float(z_gate[h * kHeadDim + row]);\n\
                     float val = o_smem[row] * inv_rms * float(norm_weight[row]) * silu_f32(z_val);\n\
                     uint out_idx = h * kHeadDim + row;"
            );
            let epilogue_ctx = EpilogueContext {
                acc: "val",
                gate: "val",
                outer_scale: "1.0f",
                residual_expr: "0.0f",
                bias_expr: "0.0f",
                scatter_weight: "1.0f",
                out_buf: "out",
                out_scale_buf: "nullptr",
                out_idx: "out_idx",
                default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
                indent: "        ",
            };
            out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
            let _ = writeln!(out, "    }}\n}}");
        } else {
            let _ = writeln!(
                out,
                "        if (lane == 0u) {{\n\
                     uint out_idx = h * kHeadDim + row;"
            );
            let epilogue_ctx = EpilogueContext {
                acc: "val",
                gate: "val",
                outer_scale: "1.0f",
                residual_expr: "0.0f",
                bias_expr: "0.0f",
                scatter_weight: "1.0f",
                out_buf: "out",
                out_scale_buf: "nullptr",
                out_idx: "out_idx",
                default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
                indent: "            ",
            };
            out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
            let _ = writeln!(out, "        }}\n    }}\n}}");
        }
        return [num_heads as u32, 1, 1];
    }

    let _ = writeln!(
        out,
        "    float alpha = alpha_gate[h];\n\
         float beta = beta_gate[h];\n\
         for (uint row = tid; row < kHeadDim; row += {threads}u) {{\n\
             size_t s_base = (size_t(h) * kHeadDim + size_t(row)) * kHeadDim;\n\
             float pred = 0.0f;\n\
             for (uint col = 0u; col < kHeadDim; ++col) {{\n\
                 pred = fma(alpha * float(state[s_base + col]), k_smem[col], pred);\n\
             }}\n\
             float delta = beta * (float(v[h * kHeadDim + row]) - pred);\n\
             float val = 0.0f;\n\
             for (uint col = 0u; col < kHeadDim; ++col) {{\n\
                 float s_new = fma(delta, k_smem[col], alpha * float(state[s_base + col]));\n\
                 state[s_base + col] = {st_ty}(s_new);\n\
                 val = fma(s_new, q_smem[col], val);\n\
             }}"
    );
    if gated_rmsnorm {
        let _ = writeln!(
            out,
            "        o_smem[row] = val;\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float o_sq = 0.0f;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 o_sq = fma(o_smem[d], o_smem[d], o_sq);\n\
             }}\n\
             float inv_rms = rsqrt(tg_reduce_sum(o_sq, tid, {threads}u, red_smem) / float(kHeadDim) + 1.0e-6f);\n\
             for (uint row = tid; row < kHeadDim; row += {threads}u) {{\n\
                 float z_val = float(z_gate[h * kHeadDim + row]);\n\
                 float val = o_smem[row] * inv_rms * float(norm_weight[row]) * silu_f32(z_val);\n\
                 uint out_idx = h * kHeadDim + row;"
        );
    } else {
        let _ = writeln!(out, "        uint out_idx = h * kHeadDim + row;");
    }

    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "1.0f",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "out_idx",
        default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
        indent: "        ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [num_heads as u32, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::CausalConv1dStep fields directly for MSL codegen."
)]
fn emit_causal_conv1d(
    out: &mut String,
    sym: &str,
    channels: usize,
    kernel_size: usize,
    silu: bool,
    act_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let act_ty = act_enc.metal_storage_type();
    let act_load = msl_load_fn(act_enc);
    let grid_x = (channels as u32).div_ceil(program.schedule.block_threads);
    let _ = writeln!(
        out,
        "kernel void {sym}(\n\
             device const {act_ty}* x [[buffer(0)]],\n\
             device const float* weight [[buffer(1)]],\n\
             device const float* bias [[buffer(2)]],\n\
             device float* conv_state [[buffer(3)]],\n\
             device {act_ty}* out [[buffer(4)]],\n\
             uint c [[thread_position_in_grid]]\n\
         ) {{\n\
             constexpr uint kChannels = {channels}u;\n\
             constexpr uint kKernelSize = {kernel_size}u;\n\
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
             float x_cur = {act_load}(x[c]);\n\
             acc = fma(x_cur, weight[w_base + {state_len}u], acc);\n\
             conv_state[st_base + {}u] = x_cur;",
            state_len - 1
        );
    } else {
        let _ = writeln!(
            out,
            "    (void)conv_state;\n\
             float x_cur = {act_load}(x[c]);\n\
             acc = fma(x_cur, weight[w_base], acc);"
        );
    }
    if silu {
        let _ = writeln!(out, "    acc = silu_f32(acc);");
    }
    let epilogue_ctx = EpilogueContext {
        acc: "acc",
        gate: "acc",
        outer_scale: "1.0f",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "c",
        default_out_enc: req.quantize_out.unwrap_or(act_enc),
        indent: "    ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "}}");
    [grid_x, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::RecurrentSsmStep fields directly for MSL codegen."
)]
fn emit_recurrent_ssm(
    out: &mut String,
    sym: &str,
    num_heads: usize,
    head_dim: usize,
    d_state: usize,
    state_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let st_ty = state_enc.metal_storage_type();
    let threads = program.schedule.block_threads;
    let _ = writeln!(
        out,
        "kernel void {sym}(\n\
             device const bfloat* x [[buffer(0)]],\n\
             device const float* dt_in [[buffer(1)]],\n\
             device const float* dt_bias [[buffer(2)]],\n\
             device const float* a_param [[buffer(3)]],\n\
             device const float* b_in [[buffer(4)]],\n\
             device const float* c_in [[buffer(5)]],\n\
             device const float* d_skip [[buffer(6)]],\n\
             device {st_ty}* state [[buffer(7)]],\n\
             device float* out [[buffer(8)]],\n\
             uint h [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
             constexpr uint kNumHeads = {num_heads}u;\n\
             constexpr uint kHeadDim = {head_dim}u;\n\
             constexpr uint kDState = {d_state}u;\n\
             if (h >= kNumHeads) return;\n\
             threadgroup float b_smem[kDState];\n\
             threadgroup float c_smem[kDState];\n\
             for (uint s = tid; s < kDState; s += {threads}u) {{\n\
                 b_smem[s] = b_in[h * kDState + s];\n\
                 c_smem[s] = c_in[h * kDState + s];\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float dt = softplus_f32(dt_in[h] + dt_bias[h]);\n\
             float decay = exp(a_param[h] * dt);\n\
             float d_val = d_skip[h];\n\
             for (uint p = tid; p < kHeadDim; p += {threads}u) {{\n\
                 float x_val = float(x[h * kHeadDim + p]);\n\
                 float dt_x = dt * x_val;\n\
                 size_t s_base = (size_t(h) * kHeadDim + size_t(p)) * kDState;\n\
                 float y = d_val * x_val;\n\
                 for (uint s = 0u; s < kDState; ++s) {{\n\
                     float h_new = fma(dt_x, b_smem[s], decay * float(state[s_base + s]));\n\
                     state[s_base + s] = {st_ty}(h_new);\n\
                     y = fma(c_smem[s], h_new, y);\n\
                 }}\n\
                 uint out_idx = h * kHeadDim + p;"
    );
    let epilogue_ctx = EpilogueContext {
        acc: "y",
        gate: "y",
        outer_scale: "1.0f",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "out_idx",
        default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
        indent: "        ",
    };
    out.push_str(&emit_metal_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}\n}}");
    [num_heads as u32, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::RopeQkNormKvWrite fields directly for MSL codegen."
)]
fn emit_rope_qknorm_kv_write(
    out: &mut String,
    sym: &str,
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
    let kv_ty = kv_enc.metal_storage_type();
    let is_8bit_kv = matches!(
        kv_enc,
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 | QuantEncoding::Int8
    );
    let kv_quant_max = if kv_enc == QuantEncoding::Int8 {
        "127.0f"
    } else {
        "448.0f"
    };
    let threads = program.schedule.block_threads;

    let mut bufs = vec![
        "device bfloat* q [[buffer(0)]]".to_owned(),
        "device const bfloat* k [[buffer(1)]]".to_owned(),
        "device const bfloat* v [[buffer(2)]]".to_owned(),
    ];
    let mut next_buf = 3usize;
    if qk_norm {
        bufs.push(format!(
            "device const bfloat* q_norm_w [[buffer({next_buf})]]"
        ));
        next_buf += 1;
        bufs.push(format!(
            "device const bfloat* k_norm_w [[buffer({next_buf})]]"
        ));
        next_buf += 1;
    }
    bufs.push(format!("device {kv_ty}* k_cache [[buffer({next_buf})]]"));
    next_buf += 1;
    bufs.push(format!("device {kv_ty}* v_cache [[buffer({next_buf})]]"));
    next_buf += 1;
    bufs.push(format!("device float* kv_scales [[buffer({next_buf})]]"));
    next_buf += 1;
    bufs.push(format!("constant {sym}_params& p [[buffer({next_buf})]]"));

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint pos;\n\
             float eps;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             {},\n\
             uint head_idx [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
             constexpr uint kHeadDim = {head_dim}u;\n\
             constexpr uint kNumQHeads = {num_q_heads}u;\n\
             constexpr uint kNumKvHeads = {num_kv_heads}u;\n\
             constexpr uint kRotDim = {rot_dim}u;\n\
             constexpr uint kHalfRot = kRotDim / 2u;\n\
             constexpr float kRopeTheta = {rope_theta:?}f;\n\
             if (head_idx >= kNumQHeads + kNumKvHeads) return;\n\
             (void)kHalfRot; (void)kRopeTheta;\n\
             threadgroup float vec_smem[kHeadDim];\n\
             threadgroup float v_smem[kHeadDim];\n\
             threadgroup float red_smem[32];\n\
             (void)v_smem; (void)red_smem;\n\
             bool is_q = head_idx < kNumQHeads;\n\
             uint local_h = is_q ? head_idx : (head_idx - kNumQHeads);\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 vec_smem[d] = float(is_q ? q[local_h * kHeadDim + d] : k[local_h * kHeadDim + d]);\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);",
        bufs.join(",\n    ")
    );

    if qk_norm {
        let w_expr = if one_plus_weight {
            "(1.0f + float(norm_w[d]))"
        } else {
            "float(norm_w[d])"
        };
        let _ = writeln!(
            out,
            "    device const bfloat* norm_w = is_q ? q_norm_w : k_norm_w;\n\
             float sq = 0.0f;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 sq = fma(vec_smem[d], vec_smem[d], sq);\n\
             }}\n\
             float inv_rms = rsqrt(tg_reduce_sum(sq, tid, {threads}u, red_smem) / float(kHeadDim) + p.eps);\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 vec_smem[d] *= inv_rms * {w_expr};\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);"
        );
    }

    if rot_dim > 0 {
        let _ = writeln!(
            out,
            "    for (uint i = tid; i < kHalfRot; i += {threads}u) {{\n\
                 float freq = pow(kRopeTheta, -2.0f * float(i) / float(kRotDim));\n\
                 float angle = float(p.pos) * freq;\n\
                 float s = sin(angle);\n\
                 float c = cos(angle);\n\
                 float x0 = vec_smem[i];\n\
                 float x1 = vec_smem[i + kHalfRot];\n\
                 vec_smem[i] = fma(x0, c, -x1 * s);\n\
                 vec_smem[i + kHalfRot] = fma(x0, s, x1 * c);\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);"
        );
    }

    let _ = writeln!(
        out,
        "    if (is_q) {{\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 q[local_h * kHeadDim + d] = bfloat(vec_smem[d]);\n\
             }}\n\
         }} else {{\n\
             size_t kv_base = (size_t(p.pos) * kNumKvHeads + size_t(local_h)) * kHeadDim;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 v_smem[d] = float(v[local_h * kHeadDim + d]);\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);"
    );

    if is_8bit_kv {
        let k_st = msl_store_expr(kv_enc, "vec_smem[d] * inv_sc");
        let v_st = msl_store_expr(kv_enc, "v_smem[d] * inv_sc");
        let _ = writeln!(
            out,
            "        float local_max = 0.0f;\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 local_max = max(local_max, max(abs(vec_smem[d]), abs(v_smem[d])));\n\
             }}\n\
             float amax = tg_reduce_max(local_max, tid, {threads}u, red_smem);\n\
             float sc = max(amax / {kv_quant_max}, 1.0e-6f);\n\
             float inv_sc = 1.0f / sc;\n\
             if (tid == 0u) {{\n\
                 kv_scales[size_t(p.pos) * kNumKvHeads + size_t(local_h)] = sc;\n\
             }}\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 k_cache[kv_base + d] = {k_st};\n\
                 v_cache[kv_base + d] = {v_st};\n\
             }}"
        );
    } else {
        let k_st = msl_store_expr(kv_enc, "vec_smem[d]");
        let v_st = msl_store_expr(kv_enc, "v_smem[d]");
        let _ = writeln!(
            out,
            "        if (tid == 0u) {{\n\
                 kv_scales[size_t(p.pos) * kNumKvHeads + size_t(local_h)] = 1.0f;\n\
             }}\n\
             for (uint d = tid; d < kHeadDim; d += {threads}u) {{\n\
                 k_cache[kv_base + d] = {k_st};\n\
                 v_cache[kv_base + d] = {v_st};\n\
             }}"
        );
    }
    let _ = writeln!(out, "    }}\n}}");
    [(num_q_heads + num_kv_heads) as u32, 1, 1]
}

fn msl_scalar_type(ty: &str) -> &str {
    match ty.trim() {
        "int32_t" | "int" => "int",
        "uint32_t" | "uint" | "unsigned int" => "uint",
        "size_t" | "uint64_t" => "ulong",
        "int64_t" => "long",
        "float" => "float",
        other => other,
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits Metal param struct, namespace-isolated helper code, #line directives, kernel signature, and epilogue splice."
)]
fn emit_custom_metal(
    out: &mut String,
    sym: &str,
    custom: &CustomKernelOp,
    program: &KernelProgram,
    req: EpilogueRequirements,
    bundle_idx: Option<usize>,
) -> anyhow::Result<[u32; 3]> {
    let Some(InlineTarget::MetalMsl {
        helper_code,
        body_code,
        source_loc,
    }) = custom.resolve_target(TargetArch::Metal)
    else {
        anyhow::bail!(
            "CustomKernelOp {} missing MetalMsl target for metal",
            custom.op_name
        );
    };
    let line_file = source_loc
        .file
        .as_deref()
        .map(|f| f.replace('\\', "/").replace('"', "\\\""));

    if !custom.doc.is_empty() {
        let _ = writeln!(out, "\n// CustomKernelOp: {}", custom.op_name);
        for line in custom.doc.lines() {
            let _ = writeln!(out, "// {line}");
        }
    }

    if !custom.scalar_params.is_empty() {
        let _ = writeln!(out, "\nstruct {sym}_params {{");
        for (ty, name) in &custom.scalar_params {
            let _ = writeln!(out, "    {} {name};", msl_scalar_type(ty));
        }
        let _ = writeln!(out, "}};");
    }

    let isolate_helper_ns = bundle_idx
        .filter(|_| !helper_code.trim().is_empty() && !helper_code.contains("kernel void"));
    if !helper_code.trim().is_empty() {
        out.push('\n');
        if let Some(idx) = isolate_helper_ns {
            let _ = writeln!(out, "namespace laminar_k_{idx} {{");
        }
        if let Some(line) = source_loc.helper_line {
            let fname = line_file.as_deref().unwrap_or("<laminar>.lam");
            let _ = writeln!(out, "#line {line} \"{fname}\"");
        }
        let _ = writeln!(out, "{helper_code}");
        if let Some(idx) = isolate_helper_ns {
            let _ = writeln!(out, "}} // namespace laminar_k_{idx}");
        }
    }

    let mut params = Vec::new();
    for (idx, arg) in custom.args.iter().enumerate() {
        let cv = if arg.read_only { "const " } else { "" };
        let ty = arg.encoding.metal_storage_type();
        params.push(format!("device {cv}{ty}* {} [[buffer({idx})]]", arg.name));
    }
    if !custom.scalar_params.is_empty() {
        let buf_idx = custom.args.len();
        params.push(format!("constant {sym}_params& p [[buffer({buf_idx})]]"));
    }
    params.push("uint3 tgid [[threadgroup_position_in_grid]]".to_owned());
    params.push("uint tid [[thread_index_in_threadgroup]]".to_owned());
    params.push("uint sg [[simdgroup_index_in_threadgroup]]".to_owned());
    params.push("uint lane [[thread_index_in_simdgroup]]".to_owned());

    let _ = writeln!(
        out,
        "\nkernel void {sym}(\n    {}\n) {{",
        params.join(",\n    ")
    );
    if let Some(idx) = isolate_helper_ns {
        let _ = writeln!(out, "    using namespace laminar_k_{idx};");
    }
    let _ = writeln!(out, "    (void)tgid; (void)tid; (void)sg; (void)lane;");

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
        .map_or("out", |a| a.name.as_str());

    if let Some(line) = source_loc.body_line {
        let fname = line_file.as_deref().unwrap_or("<laminar>.lam");
        let _ = writeln!(out, "#line {line} \"{fname}\"");
    }
    if body_code.contains("// @EPILOGUE") && !program.epilogue.is_empty() {
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "gate_val",
            outer_scale: "outer_scale",
            residual_expr: "residual_val",
            bias_expr: "bias_val",
            scatter_weight: "scatter_weight",
            out_buf: out_buf_name,
            out_scale_buf: "out_scales",
            out_idx: "out_idx",
            default_out_enc,
            indent: "    ",
        };
        let epilogue_code = emit_metal_epilogue(&program.epilogue, &epilogue_ctx);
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
    clippy::too_many_lines,
    reason = "General transposed / accumulating Metal simdgroup_matrix GEMM for training dX and dW."
)]
fn emit_tiled_gemm_general(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    weight_enc: QuantEncoding,
    act_enc: QuantEncoding,
    out_enc: QuantEncoding,
    trans_a: bool,
    trans_b: bool,
    accumulate: bool,
    program: &KernelProgram,
) -> [u32; 3] {
    let sched = &program.schedule;
    let tm: u32 = 32;
    let tn: u32 = 32;
    let tk: u32 = 16;
    let stride_a = tk + 8;
    let stride_b = tk + 8;
    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);
    let act_ty = act_enc.metal_storage_type();
    let w_ty = weight_enc.metal_storage_type();
    let out_ty = out_enc.metal_storage_type();
    let a_load = msl_load_fn(act_enc);
    let b_load = msl_load_fn(weight_enc);
    let c_store = msl_store_fn(out_enc);
    let c_load = msl_load_fn(out_enc);
    let ta_lit = if trans_a { "true" } else { "false" };
    let tb_lit = if trans_b { "true" } else { "false" };
    let acc_lit = if accumulate { "true" } else { "false" };
    let is_quant_b = matches!(
        weight_enc,
        QuantEncoding::Nvfp4
            | QuantEncoding::Int4G64
            | QuantEncoding::Int4G32
            | QuantEncoding::Fp8E4m3
            | QuantEncoding::Mxfp8
    );
    let quant_extra = if is_quant_b {
        ",\n    device const uchar* w_scales [[buffer(5)]],\n    device const float* w_outer [[buffer(6)]]"
    } else {
        ""
    };
    let b_elem_expr = if is_quant_b {
        match weight_enc {
            QuantEncoding::Fp8E4m3 => "decode_e4m3(b[b_row * b_cols + b_col])".to_owned(),
            QuantEncoding::Mxfp8 => {
                "decode_e4m3(b[b_row * b_cols + b_col]) * decode_ue8m0(w_scales[b_row * (b_cols / 32u) + (b_col / 32u)])".to_owned()
            }
            QuantEncoding::Nvfp4 => {
                "decode_e2m1((b[b_row * (b_cols / 2u) + (b_col / 2u)] >> ((b_col & 1u) * 4u)) & 0xFu) * decode_e4m3(w_scales[b_row * (b_cols / 16u) + (b_col / 16u)]) * (w_outer ? w_outer[0] : 1.0f)".to_owned()
            }
            QuantEncoding::Int4G64 => {
                "(float((b[b_row * (b_cols / 8u) + (b_col / 8u)] >> ((b_col & 7u) * 4u)) & 0xFu) * float(((device const half*)w_scales)[(b_row * (b_cols / 64u) + (b_col / 64u)) * 2u]) + float(((device const half*)w_scales)[(b_row * (b_cols / 64u) + (b_col / 64u)) * 2u + 1u]))".to_owned()
            }
            QuantEncoding::Int4G32 => {
                "(float(int((b[b_row * (b_cols / 2u) + (b_col / 2u)] >> ((b_col & 1u) * 4u)) & 0xFu) - 8) * float(((device const half*)w_scales)[b_row * (b_cols / 32u) + (b_col / 32u)]))".to_owned()
            }
            _ => format!("{b_load}(b[b_row * b_cols + b_col])"),
        }
    } else {
        format!("{b_load}(b[b_row * b_cols + b_col])")
    };

    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint M;\n\
             uint N;\n\
             uint K;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {act_ty}* a [[buffer(0)]],\n\
             device const {w_ty}* b [[buffer(1)]],\n\
             device {out_ty}* out [[buffer(2)]],\n\
             device const {act_ty}* residual [[buffer(3)]],\n\
             constant {sym}_params& p [[buffer(4)]]{quant_extra},\n\
             uint2 tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kTileM = {tm}u;\n\
             constexpr uint kTileN = {tn}u;\n\
             constexpr uint kTileK = {tk}u;\n\
             constexpr uint kStrideA = {stride_a}u;\n\
             constexpr uint kStrideB = {stride_b}u;\n\
             constexpr bool kTransA = {ta_lit};\n\
             constexpr bool kTransB = {tb_lit};\n\
             constexpr bool kAccum = {acc_lit};\n\
             constexpr uint kDefaultM = {m}u;\n\
             constexpr uint kDefaultN = {n}u;\n\
             constexpr uint kDefaultK = {k}u;\n\
             (void)residual; (void)lane; (void)kDefaultM; (void)kDefaultN; (void)kDefaultK;\n\
             threadgroup float a_tile[kTileM * kStrideA];\n\
             threadgroup float b_tile[kTileN * kStrideB];\n\
             threadgroup float sg_out[4 * 64];\n\
             uint m0 = tgid.y * kTileM;\n\
             uint n0 = tgid.x * kTileN;\n\
             simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
             simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
             simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
             simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
             uint sg_r = (sg / 2u) * 16u;\n\
             uint sg_c = (sg & 1u) * 16u;\n\
             for (uint k0 = 0; k0 < p.K; k0 += kTileK) {{\n\
                 for (uint idx = tid; idx < kTileM * kTileK; idx += {threads}u) {{\n\
                     uint r = idx / kTileK;\n\
                     uint c = idx % kTileK;\n\
                     uint gm = m0 + r;\n\
                     uint gk = k0 + c;\n\
                     float v = 0.0f;\n\
                     if (gm < p.M && gk < p.K) {{\n\
                         v = kTransA ? {a_load}(a[gk * p.M + gm]) : {a_load}(a[gm * p.K + gk]);\n\
                     }}\n\
                     a_tile[r * kStrideA + c] = v;\n\
                 }}\n\
                 for (uint idx = tid; idx < kTileN * kTileK; idx += {threads}u) {{\n\
                     uint r = idx / kTileK;\n\
                     uint c = idx % kTileK;\n\
                     uint gn = n0 + r;\n\
                     uint gk = k0 + c;\n\
                     float v = 0.0f;\n\
                     if (gn < p.N && gk < p.K) {{\n\
                         uint b_row = kTransB ? gn : gk;\n\
                         uint b_col = kTransB ? gk : gn;\n\
                         uint b_cols = kTransB ? p.K : p.N;\n\
                         v = {b_elem_expr};\n\
                     }}\n\
                     b_tile[r * kStrideB + c] = v;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 if (sg < 4u) {{\n\
                     for (uint kk = 0; kk < kTileK; kk += 8u) {{\n\
                         simdgroup_float8x8 ma0, ma1, mb0, mb1;\n\
                         simdgroup_load(ma0, &a_tile[(sg_r + 0u) * kStrideA + kk], kStrideA);\n\
                         simdgroup_load(ma1, &a_tile[(sg_r + 8u) * kStrideA + kk], kStrideA);\n\
                         simdgroup_load(mb0, &b_tile[(sg_c + 0u) * kStrideB + kk], kStrideB, ulong2(0, 0), true);\n\
                         simdgroup_load(mb1, &b_tile[(sg_c + 8u) * kStrideB + kk], kStrideB, ulong2(0, 0), true);\n\
                         simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);\n\
                         simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);\n\
                         simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);\n\
                         simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);\n\
                     }}\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}\n\
             if (sg < 4u) {{\n\
                 threadgroup float* sbuf = &sg_out[sg * 64u];\n\
                 simdgroup_float8x8 mats[4] = {{ acc00, acc01, acc10, acc11 }};\n\
                 for (uint q = 0; q < 4u; ++q) {{\n\
                     uint mr = sg_r + (q / 2u) * 8u;\n\
                     uint nc = sg_c + (q & 1u) * 8u;\n\
                     simdgroup_store(mats[q], sbuf, 8u);\n\
                     simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                     for (uint e = lane; e < 64u; e += 32u) {{\n\
                         uint rr = e / 8u;\n\
                         uint cc = e % 8u;\n\
                         uint gm = m0 + mr + rr;\n\
                         uint gn = n0 + nc + cc;\n\
                         if (gm < p.M && gn < p.N) {{\n\
                             float val = sbuf[e];\n\
                             if (kAccum) val += {c_load}(out[gm * p.N + gn]);\n\
                             out[gm * p.N + gn] = {c_store}(val);\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n\
         }}",
        threads = sched.block_threads.max(128),
    );
    [grid_x.max(1), grid_y.max(1), 1]
}

fn emit_metal_atomic_add_f32_helper(out: &mut String) {
    let _ = writeln!(
        out,
        "#ifndef LAMINAR_METAL_ATOMIC_ADD_F32\n\
         #define LAMINAR_METAL_ATOMIC_ADD_F32\n\
         inline void atomic_add_f32(device atomic_uint* addr, float val) {{\n\
             uint expected = atomic_load_explicit(addr, memory_order_relaxed);\n\
             while (true) {{\n\
                 uint desired = as_type<uint>(as_type<float>(expected) + val);\n\
                 if (atomic_compare_exchange_weak_explicit(\n\
                         addr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {{\n\
                     break;\n\
                 }}\n\
             }}\n\
         }}\n\
         #endif\n"
    );
}

fn emit_cross_entropy_loss(
    out: &mut String,
    sym: &str,
    vocab_size: usize,
    act_enc: QuantEncoding,
    backward: bool,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let num_sg = threads.div_ceil(32);
    let ty = act_enc.metal_storage_type();
    let load_fn = msl_load_fn(act_enc);
    let store_fn = msl_store_fn(act_enc);
    let bwd_lit = if backward { "true" } else { "false" };
    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint num_rows;\n\
             uint vocab_size;\n\
             uint ignore_index;\n\
             float grad_scale;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {ty}* logits [[buffer(0)]],\n\
             device const uint* targets [[buffer(1)]],\n\
             device float* loss_out [[buffer(2)]],\n\
             device {ty}* d_logits [[buffer(3)]],\n\
             constant {sym}_params& p [[buffer(4)]],\n\
             uint tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kDefaultVocab = {vocab_size}u;\n\
             constexpr bool kBackward = {bwd_lit};\n\
             (void)kDefaultVocab;\n\
             uint row = tgid;\n\
             if (row >= p.num_rows) return;\n\
             uint tgt = targets[row];\n\
             uint V = p.vocab_size;\n\
             device const {ty}* lrow = logits + ulong(row) * ulong(V);\n\
             if (tgt == p.ignore_index || tgt >= V) {{\n\
                 if (tid == 0u) loss_out[row] = 0.0f;\n\
                 if (kBackward) {{\n\
                     device {ty}* drow = d_logits + ulong(row) * ulong(V);\n\
                     for (uint c = tid; c < V; c += {threads}u) drow[c] = {store_fn}(0.0f);\n\
                 }}\n\
                 return;\n\
             }}\n\
             threadgroup float smem_max[{num_sg}];\n\
             threadgroup float smem_sum[{num_sg}];\n\
             float local_max = -INFINITY;\n\
             for (uint c = tid; c < V; c += {threads}u) {{\n\
                 local_max = max(local_max, {load_fn}(lrow[c]));\n\
             }}\n\
             local_max = simd_max(local_max);\n\
             if (lane == 0u) smem_max[sg] = local_max;\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float row_max = -INFINITY;\n\
             for (uint s = 0; s < {num_sg}u; ++s) row_max = max(row_max, smem_max[s]);\n\
             float local_sum = 0.0f;\n\
             for (uint c = tid; c < V; c += {threads}u) {{\n\
                 local_sum += exp({load_fn}(lrow[c]) - row_max);\n\
             }}\n\
             local_sum = simd_sum(local_sum);\n\
             if (lane == 0u) smem_sum[sg] = local_sum;\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float sum_exp = 0.0f;\n\
             for (uint s = 0; s < {num_sg}u; ++s) sum_exp += smem_sum[s];\n\
             if (tid == 0u) {{\n\
                 float lse = row_max + log(sum_exp);\n\
                 loss_out[row] = lse - {load_fn}(lrow[tgt]);\n\
             }}\n\
             if (kBackward) {{\n\
                 float inv_sum = 1.0f / sum_exp;\n\
                 float gscale = p.grad_scale;\n\
                 device {ty}* drow = d_logits + ulong(row) * ulong(V);\n\
                 for (uint c = tid; c < V; c += {threads}u) {{\n\
                     float prob = exp({load_fn}(lrow[c]) - row_max) * inv_sum;\n\
                     float g = (c == tgt ? (prob - 1.0f) : prob) * gscale;\n\
                     drow[c] = {store_fn}(g);\n\
                 }}\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_rms_norm_bwd(
    out: &mut String,
    sym: &str,
    hidden: usize,
    eps: f32,
    one_plus_weight: bool,
    act_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    emit_metal_atomic_add_f32_helper(out);
    let threads = program.schedule.block_threads.max(32);
    let num_sg = threads.div_ceil(32);
    let ty = act_enc.metal_storage_type();
    let load_fn = msl_load_fn(act_enc);
    let store_fn = msl_store_fn(act_enc);
    let opw_lit = if one_plus_weight { "true" } else { "false" };
    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint num_rows;\n\
             uint hidden;\n\
             float eps;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {ty}* d_y [[buffer(0)]],\n\
             device const {ty}* x [[buffer(1)]],\n\
             device const {ty}* weight [[buffer(2)]],\n\
             device {ty}* d_x [[buffer(3)]],\n\
             device atomic_uint* d_w [[buffer(4)]],\n\
             constant {sym}_params& p [[buffer(5)]],\n\
             uint tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             constexpr uint kDefaultHidden = {hidden}u;\n\
             constexpr float kDefaultEps = {eps:?}f;\n\
             constexpr bool kOnePlusWeight = {opw_lit};\n\
             (void)kDefaultHidden; (void)kDefaultEps;\n\
             uint row = tgid;\n\
             if (row >= p.num_rows) return;\n\
             uint H = p.hidden;\n\
             device const {ty}* xr = x + ulong(row) * ulong(H);\n\
             device const {ty}* dyr = d_y + ulong(row) * ulong(H);\n\
             device {ty}* dxr = d_x + ulong(row) * ulong(H);\n\
             threadgroup float smem_sq[{num_sg}];\n\
             threadgroup float smem_dot[{num_sg}];\n\
             float sum_sq = 0.0f;\n\
             float sum_dot = 0.0f;\n\
             for (uint c = tid; c < H; c += {threads}u) {{\n\
                 float xv = {load_fn}(xr[c]);\n\
                 float dyv = {load_fn}(dyr[c]);\n\
                 float wv = {load_fn}(weight[c]);\n\
                 float ew = kOnePlusWeight ? (1.0f + wv) : wv;\n\
                 sum_sq += xv * xv;\n\
                 sum_dot += dyv * ew * xv;\n\
             }}\n\
             sum_sq = simd_sum(sum_sq);\n\
             sum_dot = simd_sum(sum_dot);\n\
             if (lane == 0u) {{ smem_sq[sg] = sum_sq; smem_dot[sg] = sum_dot; }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float tot_sq = 0.0f;\n\
             float tot_dot = 0.0f;\n\
             for (uint s = 0; s < {num_sg}u; ++s) {{ tot_sq += smem_sq[s]; tot_dot += smem_dot[s]; }}\n\
             float inv_rms = rsqrt(tot_sq / float(H) + p.eps);\n\
             float coeff = tot_dot * inv_rms * inv_rms * inv_rms / float(H);\n\
             for (uint c = tid; c < H; c += {threads}u) {{\n\
                 float xv = {load_fn}(xr[c]);\n\
                 float dyv = {load_fn}(dyr[c]);\n\
                 float wv = {load_fn}(weight[c]);\n\
                 float ew = kOnePlusWeight ? (1.0f + wv) : wv;\n\
                 dxr[c] = {store_fn}(dyv * ew * inv_rms - xv * coeff);\n\
                 atomic_add_f32(&d_w[c], dyv * xv * inv_rms);\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_silu_mul_bwd(
    out: &mut String,
    sym: &str,
    hidden: usize,
    act_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let ty = act_enc.metal_storage_type();
    let load_fn = msl_load_fn(act_enc);
    let store_fn = msl_store_fn(act_enc);
    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint num_elems;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {ty}* d_y [[buffer(0)]],\n\
             device const {ty}* gate [[buffer(1)]],\n\
             device const {ty}* up [[buffer(2)]],\n\
             device {ty}* d_gate [[buffer(3)]],\n\
             device {ty}* d_up [[buffer(4)]],\n\
             constant {sym}_params& p [[buffer(5)]],\n\
             uint gid [[thread_position_in_grid]]\n\
         ) {{\n\
             constexpr uint kDefaultHidden = {hidden}u;\n\
             (void)kDefaultHidden;\n\
             if (gid >= p.num_elems) return;\n\
             float dy = {load_fn}(d_y[gid]);\n\
             float g = {load_fn}(gate[gid]);\n\
             float u = {load_fn}(up[gid]);\n\
             float sig = 1.0f / (1.0f + exp(-g));\n\
             float s = g * sig;\n\
             float dsilu = sig * (1.0f + g * (1.0f - sig));\n\
             d_gate[gid] = {store_fn}(dy * u * dsilu);\n\
             d_up[gid] = {store_fn}(dy * s);\n\
         }}"
    );
    [(hidden as u32).div_ceil(threads).max(1), 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::RopeBwd fields directly for MSL codegen."
)]
fn emit_rope_bwd(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    rot_dim: usize,
    rope_theta: f32,
    act_enc: QuantEncoding,
    _program: &KernelProgram,
) -> [u32; 3] {
    let ty = act_enc.metal_storage_type();
    let load_fn = msl_load_fn(act_enc);
    let store_fn = msl_store_fn(act_enc);
    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint batch;\n\
             uint seq_len;\n\
             uint num_q_heads;\n\
             uint num_kv_heads;\n\
             uint head_dim;\n\
             uint rot_dim;\n\
             float rope_theta;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {ty}* d_q [[buffer(0)]],\n\
             device const {ty}* d_k [[buffer(1)]],\n\
             device {ty}* d_q_in [[buffer(2)]],\n\
             device {ty}* d_k_in [[buffer(3)]],\n\
             constant {sym}_params& p [[buffer(4)]],\n\
             uint2 tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
             constexpr uint kDefaultHeadDim = {head_dim}u;\n\
             constexpr uint kDefaultRotDim = {rot_dim}u;\n\
             constexpr float kDefaultTheta = {rope_theta:?}f;\n\
             (void)kDefaultHeadDim; (void)kDefaultRotDim; (void)kDefaultTheta;\n\
             uint head_idx = tgid.x;\n\
             uint row = tgid.y;\n\
             uint total_rows = p.batch * p.seq_len;\n\
             if (row >= total_rows) return;\n\
             uint pos = row % p.seq_len;\n\
             bool is_q = head_idx < p.num_q_heads;\n\
             uint h = is_q ? head_idx : (head_idx - p.num_q_heads);\n\
             if (!is_q && h >= p.num_kv_heads) return;\n\
             uint heads = is_q ? p.num_q_heads : p.num_kv_heads;\n\
             device const {ty}* src = (is_q ? d_q : d_k) + (ulong(row) * ulong(heads) + ulong(h)) * ulong(p.head_dim);\n\
             device {ty}* dst = (is_q ? d_q_in : d_k_in) + (ulong(row) * ulong(heads) + ulong(h)) * ulong(p.head_dim);\n\
             uint half_r = p.rot_dim / 2u;\n\
             if (tid < half_r) {{\n\
                 float freq = 1.0f / pow(p.rope_theta, float(2u * tid) / float(p.rot_dim));\n\
                 float angle = float(pos) * freq;\n\
                 float ca = cos(angle);\n\
                 float sa = sin(angle);\n\
                 float dy0 = {load_fn}(src[tid]);\n\
                 float dy1 = {load_fn}(src[tid + half_r]);\n\
                 dst[tid] = {store_fn}(dy0 * ca + dy1 * sa);\n\
                 dst[tid + half_r] = {store_fn}(-dy0 * sa + dy1 * ca);\n\
             }} else if (tid >= p.rot_dim && tid < p.head_dim) {{\n\
                 dst[tid] = src[tid];\n\
             }}\n\
         }}"
    );
    [(num_q_heads + num_kv_heads) as u32, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::AttentionBwd fields directly for MSL codegen."
)]
fn emit_attention_bwd(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_q_heads: usize,
    _num_kv_heads: usize,
    causal: bool,
    sliding_window: Option<usize>,
    act_enc: QuantEncoding,
    _program: &KernelProgram,
) -> [u32; 3] {
    emit_metal_atomic_add_f32_helper(out);
    let ty = act_enc.metal_storage_type();
    let load_fn = msl_load_fn(act_enc);
    let store_fn = msl_store_fn(act_enc);
    let causal_lit = if causal { "true" } else { "false" };
    let sw = sliding_window.unwrap_or(0);
    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint batch;\n\
             uint seq_len;\n\
             uint num_q_heads;\n\
             uint num_kv_heads;\n\
             uint head_dim;\n\
             uint sliding_window;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device const {ty}* d_out [[buffer(0)]],\n\
             device const {ty}* q [[buffer(1)]],\n\
             device const {ty}* k [[buffer(2)]],\n\
             device const {ty}* v [[buffer(3)]],\n\
             device const {ty}* fwd_out [[buffer(4)]],\n\
             device {ty}* d_q [[buffer(5)]],\n\
             device atomic_uint* d_k [[buffer(6)]],\n\
             device atomic_uint* d_v [[buffer(7)]],\n\
             constant {sym}_params& p [[buffer(8)]],\n\
             uint3 tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
             constexpr uint kDefaultHeadDim = {head_dim}u;\n\
             constexpr bool kCausal = {causal_lit};\n\
             constexpr uint kDefaultWindow = {sw}u;\n\
             (void)kDefaultHeadDim; (void)kDefaultWindow;\n\
             uint q_pos = tgid.x;\n\
             uint qh = tgid.y;\n\
             uint b = tgid.z;\n\
             if (b >= p.batch || q_pos >= p.seq_len || qh >= p.num_q_heads) return;\n\
             uint D = p.head_dim;\n\
             bool active = tid < D;\n\
             uint group = p.num_q_heads / p.num_kv_heads;\n\
             uint kvh = qh / group;\n\
             ulong q_off = (ulong(b * p.seq_len + q_pos) * ulong(p.num_q_heads) + ulong(qh)) * ulong(D);\n\
             float q_val = active ? {load_fn}(q[q_off + tid]) : 0.0f;\n\
             float do_val = active ? {load_fn}(d_out[q_off + tid]) : 0.0f;\n\
             float o_val = active ? {load_fn}(fwd_out[q_off + tid]) : 0.0f;\n\
             float scale = rsqrt(float(D));\n\
             threadgroup float s_red[256];\n\
             if (active) s_red[tid] = do_val * o_val;\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float d_scalar = 0.0f;\n\
             for (uint i = 0; i < D; ++i) d_scalar += s_red[i];\n\
             uint k_end = kCausal ? (q_pos + 1u) : p.seq_len;\n\
             uint win = p.sliding_window;\n\
             uint k_start = (win > 0u && k_end > win) ? (k_end - win) : 0u;\n\
             float max_s = -INFINITY;\n\
             for (uint kp = k_start; kp < k_end; ++kp) {{\n\
                 ulong kv_off = (ulong(b * p.seq_len + kp) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(D);\n\
                 if (active) s_red[tid] = q_val * {load_fn}(k[kv_off + tid]);\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 float dot = 0.0f;\n\
                 for (uint i = 0; i < D; ++i) dot += s_red[i];\n\
                 max_s = max(max_s, dot * scale);\n\
             }}\n\
             float sum_exp = 0.0f;\n\
             for (uint kp = k_start; kp < k_end; ++kp) {{\n\
                 ulong kv_off = (ulong(b * p.seq_len + kp) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(D);\n\
                 if (active) s_red[tid] = q_val * {load_fn}(k[kv_off + tid]);\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 float dot = 0.0f;\n\
                 for (uint i = 0; i < D; ++i) dot += s_red[i];\n\
                 sum_exp += exp(dot * scale - max_s);\n\
             }}\n\
             float dq_acc = 0.0f;\n\
             for (uint kp = k_start; kp < k_end; ++kp) {{\n\
                 ulong kv_off = (ulong(b * p.seq_len + kp) * ulong(p.num_kv_heads) + ulong(kvh)) * ulong(D);\n\
                 float kv_k = active ? {load_fn}(k[kv_off + tid]) : 0.0f;\n\
                 float kv_v = active ? {load_fn}(v[kv_off + tid]) : 0.0f;\n\
                 if (active) s_red[tid] = q_val * kv_k;\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 float dot = 0.0f;\n\
                 for (uint i = 0; i < D; ++i) dot += s_red[i];\n\
                 float prob = exp(dot * scale - max_s) / sum_exp;\n\
                 if (active) s_red[tid] = do_val * kv_v;\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 float dp = 0.0f;\n\
                 for (uint i = 0; i < D; ++i) dp += s_red[i];\n\
                 float ds = prob * (dp - d_scalar) * scale;\n\
                 if (active) {{\n\
                     dq_acc += ds * kv_k;\n\
                     atomic_add_f32(&d_k[kv_off + tid], ds * q_val);\n\
                     atomic_add_f32(&d_v[kv_off + tid], prob * do_val);\n\
                 }}\n\
             }}\n\
             if (active) d_q[q_off + tid] = {store_fn}(dq_acc);\n\
         }}"
    );
    [1, num_q_heads as u32, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::AdamWStep fields directly for MSL codegen."
)]
fn emit_adamw_step(
    out: &mut String,
    sym: &str,
    num_elems: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    param_enc: QuantEncoding,
    state_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let p_ty = param_enc.metal_storage_type();
    let s_ty = state_enc.metal_storage_type();
    let p_load = msl_load_fn(param_enc);
    let p_store = msl_store_fn(param_enc);
    let s_load = msl_load_fn(state_enc);
    let s_store = msl_store_fn(state_enc);
    let _ = writeln!(
        out,
        "struct {sym}_params {{\n\
             uint num_elems;\n\
             float lr;\n\
             float beta1;\n\
             float beta2;\n\
             float eps;\n\
             float weight_decay;\n\
             float inv_bc1;\n\
             float inv_bc2;\n\
         }};\n\
         \n\
         kernel void {sym}(\n\
             device {p_ty}* param [[buffer(0)]],\n\
             device const {p_ty}* grad [[buffer(1)]],\n\
             device {s_ty}* exp_avg [[buffer(2)]],\n\
             device {s_ty}* exp_avg_sq [[buffer(3)]],\n\
             constant {sym}_params& p [[buffer(4)]],\n\
             uint gid [[thread_position_in_grid]]\n\
         ) {{\n\
             constexpr uint kDefaultN = {num_elems}u;\n\
             constexpr float kDefaultLr = {lr:?}f;\n\
             constexpr float kDefaultBeta1 = {beta1:?}f;\n\
             constexpr float kDefaultBeta2 = {beta2:?}f;\n\
             constexpr float kDefaultEps = {eps:?}f;\n\
             constexpr float kDefaultWd = {weight_decay:?}f;\n\
             (void)kDefaultN; (void)kDefaultLr; (void)kDefaultBeta1;\n\
             (void)kDefaultBeta2; (void)kDefaultEps; (void)kDefaultWd;\n\
             if (gid >= p.num_elems) return;\n\
             float w = {p_load}(param[gid]);\n\
             float g = {p_load}(grad[gid]);\n\
             float m = p.beta1 * {s_load}(exp_avg[gid]) + (1.0f - p.beta1) * g;\n\
             float v = p.beta2 * {s_load}(exp_avg_sq[gid]) + (1.0f - p.beta2) * g * g;\n\
             float m_hat = m * p.inv_bc1;\n\
             float v_hat = v * p.inv_bc2;\n\
             w = w * (1.0f - p.lr * p.weight_decay) - p.lr * m_hat / (sqrt(v_hat) + p.eps);\n\
             param[gid] = {p_store}(w);\n\
             exp_avg[gid] = {s_store}(m);\n\
             exp_avg_sq[gid] = {s_store}(v);\n\
         }}"
    );
    [(num_elems as u32).div_ceil(threads).max(1), 1, 1]
}

fn msl_pointwise_expr(op: PointwiseOp, args: &[String]) -> String {
    match op {
        PointwiseOp::Neg => format!("(-{})", args[0]),
        PointwiseOp::Abs => format!("fabs({})", args[0]),
        PointwiseOp::Exp => format!("exp({})", args[0]),
        PointwiseOp::Log => format!("log({})", args[0]),
        PointwiseOp::Sqrt => format!("sqrt({})", args[0]),
        PointwiseOp::Rsqrt => format!("rsqrt({})", args[0]),
        PointwiseOp::Sin => format!("sin({})", args[0]),
        PointwiseOp::Cos => format!("cos({})", args[0]),
        PointwiseOp::Tanh => format!("tanh({})", args[0]),
        PointwiseOp::Sigmoid => format!("(1.0f / (1.0f + exp(-{})))", args[0]),
        PointwiseOp::Relu => format!("max({}, 0.0f)", args[0]),
        PointwiseOp::Relu2 => format!("(max({a}, 0.0f) * max({a}, 0.0f))", a = args[0]),
        PointwiseOp::Silu => format!("({a} / (1.0f + exp(-{a})))", a = args[0]),
        PointwiseOp::Gelu => format!(
            "(0.5f * {a} * (1.0f + tanh(0.7978845608f * ({a} + 0.044715f * {a} * {a} * {a}))))",
            a = args[0]
        ),
        PointwiseOp::Square => format!("({a} * {a})", a = args[0]),
        PointwiseOp::Recip => format!("(1.0f / {})", args[0]),
        PointwiseOp::Scale(c) => format!("({} * {c:?}f)", args[0]),
        PointwiseOp::AddScalar(c) => format!("({} + {c:?}f)", args[0]),
        PointwiseOp::Clamp { min, max } => format!("clamp({}, {min:?}f, {max:?}f)", args[0]),
        PointwiseOp::LeakyRelu(alpha) => {
            format!("({a} >= 0.0f ? {a} : ({a} * {alpha:?}f))", a = args[0])
        }
        PointwiseOp::Cast(_) => args[0].clone(),
        PointwiseOp::Add => format!("({} + {})", args[0], args[1]),
        PointwiseOp::Sub => format!("({} - {})", args[0], args[1]),
        PointwiseOp::Mul => format!("({} * {})", args[0], args[1]),
        PointwiseOp::Div => format!("({} / {})", args[0], args[1]),
        PointwiseOp::Max => format!("max({}, {})", args[0], args[1]),
        PointwiseOp::Min => format!("min({}, {})", args[0], args[1]),
        PointwiseOp::Pow => format!("pow({}, {})", args[0], args[1]),
        PointwiseOp::Where => format!("({} != 0.0f ? {} : {})", args[0], args[1], args[2]),
    }
}

fn emit_fused_elementwise(
    out: &mut String,
    sym: &str,
    num_inputs: usize,
    steps: &[PointwiseStep],
    output_steps: &[usize],
    act_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let ty = act_enc.metal_storage_type();
    let load = msl_load_fn(act_enc);
    let store = msl_store_fn(act_enc);
    let mut params = Vec::new();
    let mut buf_idx = 0usize;
    for i in 0..num_inputs {
        params.push(format!("device const {ty}* in_{i} [[buffer({buf_idx})]]"));
        buf_idx += 1;
    }
    for o in 0..output_steps.len() {
        params.push(format!("device {ty}* out_{o} [[buffer({buf_idx})]]"));
        buf_idx += 1;
    }
    params.push(format!("constant uint& num_elems [[buffer({buf_idx})]]"));
    params.push("uint gid [[thread_position_in_grid]]".to_owned());

    let mut body = String::new();
    for i in 0..num_inputs {
        let _ = writeln!(body, "    float v{i} = {load}(in_{i}[gid]);");
    }
    for (si, step) in steps.iter().enumerate() {
        let vid = num_inputs + si;
        let arg_names: Vec<String> = step.args.iter().map(|&a| format!("v{a}")).collect();
        let expr = msl_pointwise_expr(step.op, &arg_names);
        let _ = writeln!(body, "    float v{vid} = {expr};");
    }
    for (oi, &ostep) in output_steps.iter().enumerate() {
        let vid = num_inputs + ostep;
        let _ = writeln!(body, "    out_{oi}[gid] = {store}(v{vid});");
    }
    let _ = writeln!(
        out,
        "\nkernel void {sym}(\n    {}\n) {{\n    if (gid >= num_elems) return;\n{body}}}",
        params.join(",\n    ")
    );
    [threads.max(1), 1, 1]
}

fn emit_embed_lookup(
    out: &mut String,
    sym: &str,
    vocab_size: usize,
    hidden: usize,
    weight_enc: QuantEncoding,
    out_enc: QuantEncoding,
    _program: &KernelProgram,
) -> [u32; 3] {
    let w_ty = weight_enc.metal_storage_type();
    let o_ty = out_enc.metal_storage_type();
    let w_load = msl_load_fn(weight_enc);
    let o_store = msl_store_fn(out_enc);
    let _ = writeln!(
        out,
        "\nstruct {sym}_params {{ uint num_tokens; uint hidden; uint vocab_size; }};\n\
         kernel void {sym}(\n\
             device const uint* token_ids [[buffer(0)]],\n\
             device const {w_ty}* weight [[buffer(1)]],\n\
             device {o_ty}* out [[buffer(2)]],\n\
             constant {sym}_params& p [[buffer(3)]],\n\
             uint row [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_position_in_threadgroup]],\n\
             uint tpg [[threads_per_threadgroup]]\n\
         ) {{\n\
             (void){vocab_size}u; (void){hidden}u;\n\
             if (row >= p.num_tokens) return;\n\
             uint tok = token_ids[row];\n\
             if (tok >= p.vocab_size) return;\n\
             for (uint d = tid; d < p.hidden; d += tpg) {{\n\
                 out[(ulong)row * p.hidden + d] = {o_store}({w_load}(weight[(ulong)tok * p.hidden + d]));\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_embed_bwd(
    out: &mut String,
    sym: &str,
    vocab_size: usize,
    hidden: usize,
    act_enc: QuantEncoding,
    _program: &KernelProgram,
) -> [u32; 3] {
    emit_metal_atomic_add_f32_helper(out);
    let ty = act_enc.metal_storage_type();
    let load = msl_load_fn(act_enc);
    let _ = writeln!(
        out,
        "\nstruct {sym}_params {{ uint num_tokens; uint hidden; uint vocab_size; }};\n\
         kernel void {sym}(\n\
             device const {ty}* d_out [[buffer(0)]],\n\
             device const uint* token_ids [[buffer(1)]],\n\
             device atomic_uint* d_weight [[buffer(2)]],\n\
             constant {sym}_params& p [[buffer(3)]],\n\
             uint row [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_position_in_threadgroup]],\n\
             uint tpg [[threads_per_threadgroup]]\n\
         ) {{\n\
             (void){vocab_size}u; (void){hidden}u;\n\
             if (row >= p.num_tokens) return;\n\
             uint tok = token_ids[row];\n\
             if (tok >= p.vocab_size) return;\n\
             for (uint d = tid; d < p.hidden; d += tpg) {{\n\
                 siphon_atomic_add_f32(&d_weight[(ulong)tok * p.hidden + d], {load}(d_out[(ulong)row * p.hidden + d]));\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_grad_clip_norm(
    out: &mut String,
    sym: &str,
    num_elems: usize,
    max_norm: f32,
    act_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    emit_metal_atomic_add_f32_helper(out);
    let threads = program.schedule.block_threads.max(32);
    let ty = act_enc.metal_storage_type();
    let load = msl_load_fn(act_enc);
    let store = msl_store_fn(act_enc);
    let _ = writeln!(
        out,
        "\nstruct {sym}_params {{ uint num_elems; float max_norm; }};\n\
         kernel void {sym}_norm_sq(\n\
             device const {ty}* grad [[buffer(0)]],\n\
             device atomic_uint* norm_sq_acc [[buffer(1)]],\n\
             constant {sym}_params& p [[buffer(2)]],\n\
             uint gid [[thread_position_in_grid]],\n\
             uint tid [[thread_position_in_threadgroup]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             (void){num_elems}u;\n\
             float v = (gid < p.num_elems) ? {load}(grad[gid]) : 0.0f;\n\
             float s = simd_sum(v * v);\n\
             threadgroup float sm[32];\n\
             if (lane == 0) sm[sg] = s;\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (sg == 0) {{\n\
                 float t = (lane < 32) ? sm[lane] : 0.0f;\n\
                 t = simd_sum(t);\n\
                 if (lane == 0) siphon_atomic_add_f32(norm_sq_acc, t);\n\
             }}\n\
         }}\n\
         kernel void {sym}(\n\
             device const {ty}* grad [[buffer(0)]],\n\
             device {ty}* out_grad [[buffer(1)]],\n\
             device const float* norm_sq_acc [[buffer(2)]],\n\
             constant {sym}_params& p [[buffer(3)]],\n\
             uint gid [[thread_position_in_grid]]\n\
         ) {{\n\
             (void){max_norm:?}f;\n\
             if (gid >= p.num_elems) return;\n\
             float norm = sqrt(max(*norm_sq_acc, 0.0f));\n\
             float scale = (norm > p.max_norm && norm > 1e-6f) ? (p.max_norm / (norm + 1e-6f)) : 1.0f;\n\
             out_grad[gid] = {store}({load}(grad[gid]) * scale);\n\
         }}"
    );
    [(num_elems as u32).div_ceil(threads).max(1), 1, 1]
}

fn emit_layer_norm(
    out: &mut String,
    sym: &str,
    hidden: usize,
    eps: f32,
    has_bias: bool,
    act_enc: QuantEncoding,
    _program: &KernelProgram,
) -> [u32; 3] {
    let ty = act_enc.metal_storage_type();
    let load = msl_load_fn(act_enc);
    let store = msl_store_fn(act_enc);
    let (b_param, o_idx, p_idx, b_expr) = if has_bias {
        (
            format!("device const {ty}* bias [[buffer(2)]],\n    "),
            3,
            4,
            format!(" + {load}(bias[d])"),
        )
    } else {
        (String::new(), 2, 3, String::new())
    };
    let _ = writeln!(
        out,
        "\nstruct {sym}_params {{ uint num_rows; uint hidden; float eps; }};\n\
         kernel void {sym}(\n\
             device const {ty}* x [[buffer(0)]],\n\
             device const {ty}* weight [[buffer(1)]],\n\
             {b_param}device {ty}* out [[buffer({o_idx})]],\n\
             constant {sym}_params& p [[buffer({p_idx})]],\n\
             uint row [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_position_in_threadgroup]],\n\
             uint tpg [[threads_per_threadgroup]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             (void){hidden}u; (void){eps:?}f;\n\
             if (row >= p.num_rows) return;\n\
             device const {ty}* rx = x + (ulong)row * p.hidden;\n\
             device {ty}* ro = out + (ulong)row * p.hidden;\n\
             float s = 0.0f, q = 0.0f;\n\
             for (uint d = tid; d < p.hidden; d += tpg) {{\n\
                 float v = {load}(rx[d]); s += v; q += v * v;\n\
             }}\n\
             s = simd_sum(s); q = simd_sum(q);\n\
             threadgroup float sm_s[32], sm_q[32];\n\
             if (tid < 32) {{ sm_s[tid] = 0.0f; sm_q[tid] = 0.0f; }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (lane == 0) {{ sm_s[sg] = s; sm_q[sg] = q; }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (sg == 0) {{\n\
                 float ts = simd_sum(sm_s[lane]);\n\
                 float tq = simd_sum(sm_q[lane]);\n\
                 if (lane == 0) {{ sm_s[0] = ts; sm_q[0] = tq; }}\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float inv_h = 1.0f / float(p.hidden);\n\
             float mean = sm_s[0] * inv_h;\n\
             float inv = rsqrt(max(sm_q[0] * inv_h - mean * mean, 0.0f) + p.eps);\n\
             for (uint d = tid; d < p.hidden; d += tpg) {{\n\
                 float val = ({load}(rx[d]) - mean) * inv * {load}(weight[d]){b_expr};\n\
                 ro[d] = {store}(val);\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_layer_norm_bwd(
    out: &mut String,
    sym: &str,
    hidden: usize,
    eps: f32,
    has_bias: bool,
    act_enc: QuantEncoding,
    _program: &KernelProgram,
) -> [u32; 3] {
    emit_metal_atomic_add_f32_helper(out);
    let ty = act_enc.metal_storage_type();
    let load = msl_load_fn(act_enc);
    let store = msl_store_fn(act_enc);
    let (db_param, p_idx, db_accum) = if has_bias {
        (
            "device atomic_uint* d_b [[buffer(5)]],\n    ".to_owned(),
            6,
            "siphon_atomic_add_f32(&d_b[d], dy_v);",
        )
    } else {
        (String::new(), 5, "")
    };
    let _ = writeln!(
        out,
        "\nstruct {sym}_params {{ uint num_rows; uint hidden; float eps; }};\n\
         kernel void {sym}(\n\
             device const {ty}* d_y [[buffer(0)]],\n\
             device const {ty}* x [[buffer(1)]],\n\
             device const {ty}* weight [[buffer(2)]],\n\
             device {ty}* d_x [[buffer(3)]],\n\
             device atomic_uint* d_w [[buffer(4)]],\n\
             {db_param}constant {sym}_params& p [[buffer({p_idx})]],\n\
             uint row [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_position_in_threadgroup]],\n\
             uint tpg [[threads_per_threadgroup]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             (void){hidden}u; (void){eps:?}f;\n\
             if (row >= p.num_rows) return;\n\
             device const {ty}* rx = x + (ulong)row * p.hidden;\n\
             device const {ty}* rdy = d_y + (ulong)row * p.hidden;\n\
             device {ty}* rdx = d_x + (ulong)row * p.hidden;\n\
             float s = 0.0f, q = 0.0f;\n\
             for (uint d = tid; d < p.hidden; d += tpg) {{\n\
                 float v = {load}(rx[d]); s += v; q += v * v;\n\
             }}\n\
             s = simd_sum(s); q = simd_sum(q);\n\
             threadgroup float sm_a[32], sm_b[32];\n\
             if (tid < 32) {{ sm_a[tid] = 0.0f; sm_b[tid] = 0.0f; }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (lane == 0) {{ sm_a[sg] = s; sm_b[sg] = q; }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (sg == 0) {{\n\
                 float ta = simd_sum(sm_a[lane]);\n\
                 float tb = simd_sum(sm_b[lane]);\n\
                 if (lane == 0) {{ sm_a[0] = ta; sm_b[0] = tb; }}\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float inv_h = 1.0f / float(p.hidden);\n\
             float mean = sm_a[0] * inv_h;\n\
             float inv = rsqrt(max(sm_b[0] * inv_h - mean * mean, 0.0f) + p.eps);\n\
             float s1 = 0.0f, s2 = 0.0f;\n\
             for (uint d = tid; d < p.hidden; d += tpg) {{\n\
                 float xh = ({load}(rx[d]) - mean) * inv;\n\
                 float dy_v = {load}(rdy[d]);\n\
                 float dyw = dy_v * {load}(weight[d]);\n\
                 s1 += dyw; s2 += dyw * xh;\n\
                 siphon_atomic_add_f32(&d_w[d], dy_v * xh);\n\
                 {db_accum}\n\
             }}\n\
             s1 = simd_sum(s1); s2 = simd_sum(s2);\n\
             if (tid < 32) {{ sm_a[tid] = 0.0f; sm_b[tid] = 0.0f; }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (lane == 0) {{ sm_a[sg] = s1; sm_b[sg] = s2; }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             if (sg == 0) {{\n\
                 float ta = simd_sum(sm_a[lane]);\n\
                 float tb = simd_sum(sm_b[lane]);\n\
                 if (lane == 0) {{ sm_a[0] = ta * inv_h; sm_b[0] = tb * inv_h; }}\n\
             }}\n\
             threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             float m1 = sm_a[0], m2 = sm_b[0];\n\
             for (uint d = tid; d < p.hidden; d += tpg) {{\n\
                 float xh = ({load}(rx[d]) - mean) * inv;\n\
                 float dx_v = inv * ({load}(rdy[d]) * {load}(weight[d]) - m1 - xh * m2);\n\
                 rdx[d] = {store}(dx_v);\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

fn emit_quantize_mxfp8(
    out: &mut String,
    sym: &str,
    cols: usize,
    act_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    let ty = act_enc.metal_storage_type();
    let threads = program.schedule.block_threads.max(32);
    let _ = writeln!(
        out,
        "\nkernel void {sym}(\n\
             device const {ty}* x [[buffer(0)]],\n\
             device uchar* out_q [[buffer(1)]],\n\
             device uchar* out_scales [[buffer(2)]],\n\
             constant int& rows [[buffer(3)]],\n\
             constant int& cols [[buffer(4)]],\n\
             uint gid [[thread_position_in_grid]]\n\
         ) {{\n\
             const int total_blocks = (rows * cols) / 32;\n\
             const int blk = int(gid) / 32;\n\
             const int lane = int(gid) & 31;\n\
             if (blk >= total_blocks) return;\n\
             float v = float(x[size_t(blk) * 32 + lane]);\n\
             float amax = simd_max(fabs(v));\n\
             float scaled = max(amax / 448.0f, 1.17549435e-38f);\n\
             uint bits = as_type<uint>(scaled);\n\
             uint exp_u = (bits >> 23) & 0xffu;\n\
             if ((bits & 0x7fffffu) != 0u && exp_u < 254u) exp_u += 1u;\n\
             float inv_sc = 1.0f / as_type<float>(exp_u == 0u ? 0x00400000u : (exp_u << 23));\n\
             out_q[size_t(blk) * 32 + lane] = f32_to_fp8_e4m3_bits(v * inv_sc);\n\
             if (lane == 0) out_scales[blk] = uchar(exp_u);\n\
         }}"
    );
    let _ = (cols, threads);
    [1, 1, 1]
}

fn emit_softmax(
    out: &mut String,
    sym: &str,
    cols: usize,
    act_enc: QuantEncoding,
    backward: bool,
    _program: &KernelProgram,
) -> [u32; 3] {
    let ty = act_enc.metal_storage_type();
    let load = msl_load_fn(act_enc);
    let store = msl_store_fn(act_enc);
    if backward {
        let _ = writeln!(
            out,
            "\nstruct {sym}_params {{ uint num_rows; uint cols; }};\n\
             kernel void {sym}(\n\
                 device const {ty}* d_y [[buffer(0)]],\n\
                 device const {ty}* y [[buffer(1)]],\n\
                 device {ty}* d_x [[buffer(2)]],\n\
                 constant {sym}_params& p [[buffer(3)]],\n\
                 uint row [[threadgroup_position_in_grid]],\n\
                 uint tid [[thread_position_in_threadgroup]],\n\
                 uint tpg [[threads_per_threadgroup]],\n\
                 uint sg [[simdgroup_index_in_threadgroup]],\n\
                 uint lane [[thread_index_in_simdgroup]]\n\
             ) {{\n\
                 (void){cols}u;\n\
                 if (row >= p.num_rows) return;\n\
                 device const {ty}* rdy = d_y + (ulong)row * p.cols;\n\
                 device const {ty}* ry = y + (ulong)row * p.cols;\n\
                 device {ty}* rdx = d_x + (ulong)row * p.cols;\n\
                 float dot = 0.0f;\n\
                 for (uint c = tid; c < p.cols; c += tpg) dot += {load}(rdy[c]) * {load}(ry[c]);\n\
                 dot = simd_sum(dot);\n\
                 threadgroup float sm[32];\n\
                 if (tid < 32) sm[tid] = 0.0f;\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 if (lane == 0) sm[sg] = dot;\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 if (sg == 0) {{ float t = simd_sum(sm[lane]); if (lane == 0) sm[0] = t; }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 float rd = sm[0];\n\
                 for (uint c = tid; c < p.cols; c += tpg) {{\n\
                     rdx[c] = {store}({load}(ry[c]) * ({load}(rdy[c]) - rd));\n\
                 }}\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "\nstruct {sym}_params {{ uint num_rows; uint cols; }};\n\
             kernel void {sym}(\n\
                 device const {ty}* x [[buffer(0)]],\n\
                 device {ty}* out [[buffer(1)]],\n\
                 constant {sym}_params& p [[buffer(2)]],\n\
                 uint row [[threadgroup_position_in_grid]],\n\
                 uint tid [[thread_position_in_threadgroup]],\n\
                 uint tpg [[threads_per_threadgroup]],\n\
                 uint sg [[simdgroup_index_in_threadgroup]],\n\
                 uint lane [[thread_index_in_simdgroup]]\n\
             ) {{\n\
                 (void){cols}u;\n\
                 if (row >= p.num_rows) return;\n\
                 device const {ty}* rx = x + (ulong)row * p.cols;\n\
                 device {ty}* ro = out + (ulong)row * p.cols;\n\
                 float mx = -3.402823466e+38f;\n\
                 for (uint c = tid; c < p.cols; c += tpg) mx = max(mx, {load}(rx[c]));\n\
                 mx = simd_max(mx);\n\
                 threadgroup float sm[32];\n\
                 if (tid < 32) sm[tid] = -3.402823466e+38f;\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 if (lane == 0) sm[sg] = mx;\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 if (sg == 0) {{ float t = simd_max(sm[lane]); if (lane == 0) sm[0] = t; }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 float rmax = sm[0];\n\
                 float denom = 0.0f;\n\
                 for (uint c = tid; c < p.cols; c += tpg) denom += exp({load}(rx[c]) - rmax);\n\
                 denom = simd_sum(denom);\n\
                 if (tid < 32) sm[tid] = 0.0f;\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 if (lane == 0) sm[sg] = denom;\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 if (sg == 0) {{ float t = simd_sum(sm[lane]); if (lane == 0) sm[0] = 1.0f / max(t, 1e-30f); }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 float inv = sm[0];\n\
                 for (uint c = tid; c < p.cols; c += tpg) ro[c] = {store}(exp({load}(rx[c]) - rmax) * inv);\n\
             }}"
        );
    }
    [1, 1, 1]
}

fn emit_metal_h256_helpers(out: &mut String) {
    out.push_str(
        "\n#ifndef LAMINAR_METAL_H256_HELPERS\n\
         #define LAMINAR_METAL_H256_HELPERS 1\n\
         namespace laminar_h256 {\n\
         constant uchar kH256SignMask[512] = {\n\
             0x8b, 0xb8, 0x23, 0x02, 0x3d, 0xd6, 0x45, 0xb3, 0xe7, 0xa6, 0x4b, 0x71, 0x2f, 0xc2, 0xd4, 0x58,\n\
             0x16, 0xdb, 0x96, 0x94, 0xe4, 0x43, 0xeb, 0xe8, 0xba, 0x91, 0xdc, 0x6e, 0x67, 0xd7, 0xb4, 0x68,\n\
             0xd1, 0xbb, 0xc0, 0xb7, 0xf1, 0x02, 0xc5, 0x7b, 0xe4, 0x1c, 0xaf, 0x00, 0x9b, 0x53, 0x08, 0x76,\n\
             0x69, 0xcd, 0x71, 0x98, 0xd8, 0x53, 0xeb, 0x1e, 0x3b, 0x36, 0x47, 0x2a, 0xe8, 0x65, 0x3c, 0x5a,\n\
             0x22, 0x32, 0x2d, 0xe5, 0x68, 0xed, 0x8d, 0x51, 0xb8, 0xaf, 0x00, 0xff, 0x7d, 0x89, 0xd7, 0x8a,\n\
             0x04, 0x9f, 0x4a, 0x81, 0xcd, 0xa6, 0xbb, 0x56, 0x3e, 0x94, 0x52, 0xa4, 0xb7, 0x76, 0x41, 0xa7,\n\
             0x2f, 0x59, 0x60, 0x74, 0xfe, 0xa7, 0x21, 0x98, 0xc8, 0x8c, 0x9a, 0x5b, 0x0b, 0x9b, 0xe1, 0xa6,\n\
             0x81, 0x0b, 0xc2, 0x26, 0x2c, 0x85, 0x74, 0x5f, 0xc0, 0xb8, 0xc7, 0x34, 0x25, 0xe4, 0xc4, 0xba,\n\
             0xe6, 0x06, 0x4d, 0xc6, 0x59, 0xd1, 0xc1, 0x9e, 0x1e, 0xc0, 0x95, 0x86, 0xf9, 0x81, 0x98, 0x50,\n\
             0x3f, 0x10, 0xd1, 0xe7, 0xb3, 0x07, 0x9a, 0x3a, 0xe3, 0x1e, 0x76, 0x15, 0x8e, 0x1d, 0x06, 0x31,\n\
             0x00, 0xae, 0x8d, 0xe8, 0x1f, 0x3f, 0x33, 0xb7, 0xb5, 0x78, 0x7c, 0x77, 0xc6, 0x51, 0x49, 0x3d,\n\
             0x9e, 0xe1, 0x83, 0xd9, 0x4c, 0x89, 0x4e, 0x57, 0x75, 0xd5, 0x5e, 0x14, 0xf1, 0x43, 0xde, 0xd4,\n\
             0xf9, 0x70, 0xfe, 0xa5, 0xc6, 0x64, 0xe1, 0xa6, 0x60, 0x5c, 0x5c, 0x59, 0x8b, 0xa4, 0x17, 0xd7,\n\
             0xf5, 0x84, 0x84, 0xfb, 0x80, 0x54, 0x33, 0xb0, 0x64, 0x98, 0x55, 0x87, 0xc5, 0xe7, 0x9b, 0x4c,\n\
             0x37, 0xf1, 0x28, 0x8a, 0x88, 0x1e, 0x4d, 0xa7, 0x39, 0xea, 0x19, 0xa3, 0xea, 0xd0, 0x0b, 0x19,\n\
             0xa5, 0x60, 0xfe, 0xa8, 0x80, 0x25, 0xc3, 0x1f, 0x07, 0xed, 0xc9, 0xa1, 0xe3, 0xa7, 0x79, 0x1e,\n\
             0xee, 0x53, 0x05, 0x09, 0xc3, 0xbd, 0x77, 0x44, 0x3f, 0xe3, 0x63, 0xd3, 0xc5, 0xae, 0x39, 0x07,\n\
             0x98, 0x22, 0xcd, 0x9b, 0xbf, 0x1f, 0xa0, 0x7d, 0xe5, 0x10, 0x9b, 0x05, 0xbf, 0x8d, 0x45, 0x3b,\n\
             0xbe, 0x63, 0xcd, 0x55, 0xb0, 0x20, 0x85, 0xcf, 0xa8, 0x50, 0xbd, 0x4b, 0xab, 0xf1, 0xa2, 0x44,\n\
             0x71, 0x7d, 0x55, 0x14, 0x1b, 0x0d, 0x5b, 0xd2, 0x0e, 0xba, 0x5f, 0xc3, 0x14, 0xec, 0xf0, 0xaf,\n\
             0xde, 0x16, 0x2d, 0xc9, 0x2f, 0x66, 0x5f, 0x06, 0x23, 0xf9, 0xcf, 0x48, 0x4d, 0xc0, 0xfe, 0xcc,\n\
             0x3f, 0x9d, 0xa2, 0x67, 0x52, 0x32, 0x12, 0xcb, 0x9b, 0x30, 0xf1, 0xa1, 0xca, 0x5b, 0x65, 0x9d,\n\
             0x0e, 0x2f, 0xbe, 0xfe, 0x4c, 0x52, 0xce, 0xa7, 0xd6, 0xfd, 0x53, 0xfc, 0x58, 0xeb, 0xf7, 0x14,\n\
             0x05, 0xec, 0x24, 0xf2, 0xbb, 0x64, 0x84, 0xe6, 0x06, 0xdc, 0x71, 0x1e, 0xce, 0xc4, 0x53, 0x36,\n\
             0x5e, 0xb1, 0x70, 0xe9, 0x6e, 0xc5, 0x2d, 0x34, 0xb4, 0x03, 0x94, 0x51, 0x92, 0x7a, 0x85, 0xe4,\n\
             0x42, 0xcd, 0x90, 0x6f, 0x3f, 0x66, 0x22, 0x44, 0xc9, 0x67, 0x8b, 0xd7, 0xbf, 0xd0, 0xb1, 0x08,\n\
             0xc8, 0x48, 0xb2, 0x74, 0x3d, 0x17, 0x40, 0xa9, 0x9f, 0x83, 0x77, 0x7f, 0xfd, 0x35, 0x37, 0xdb,\n\
             0x36, 0x8e, 0x19, 0x5b, 0x68, 0x02, 0x32, 0x7f, 0x9c, 0x7b, 0xc5, 0x73, 0xf2, 0xda, 0x40, 0xaa,\n\
             0xa7, 0x75, 0x46, 0x96, 0x97, 0xdd, 0x7c, 0xfc, 0x6d, 0x63, 0xb7, 0xf4, 0x8d, 0xac, 0x7f, 0x8a,\n\
             0x18, 0xd4, 0x37, 0x1b, 0xca, 0xb0, 0xa1, 0x8e, 0x20, 0xe7, 0xca, 0x76, 0x5a, 0x96, 0x90, 0xa2,\n\
             0xe1, 0x1f, 0x1f, 0x66, 0xbd, 0x30, 0xf0, 0x29, 0xe8, 0x08, 0xc5, 0xf9, 0xc9, 0x94, 0x41, 0xf2,\n\
             0xdd, 0x22, 0xbd, 0x85, 0xc2, 0xd7, 0xa6, 0x22, 0x58, 0x28, 0x28, 0xe3, 0xfa, 0x51, 0x44, 0xfe\n\
         };\n\
         static inline float h256_sign(ulong k) {\n\
             ulong z = k + 0x9e3779b97f4a7c15ul;\n\
             z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ul;\n\
             z = (z ^ (z >> 27)) * 0x94d049bb133111ebul;\n\
             z = z ^ (z >> 31);\n\
             return (z & 1ul) ? -1.0f : 1.0f;\n\
         }\n\
         static inline void simd_h256_fwht(thread float (&v)[8], uint k_base, uint lane) {\n\
             if (k_base < 4096u) {\n\
                 uint mask = uint(kH256SignMask[k_base >> 3]);\n\
                 #pragma unroll\n\
                 for (uint i = 0u; i < 8u; ++i) {\n\
                     v[i] = as_type<float>(as_type<uint>(v[i]) ^ (((mask >> i) & 1u) << 31u));\n\
                 }\n\
             } else {\n\
                 #pragma unroll\n\
                 for (uint i = 0u; i < 8u; ++i) v[i] *= h256_sign(ulong(k_base + i));\n\
             }\n\
             #pragma unroll\n\
             for (uint i = 0u; i < 8u; i += 2u) { float a = v[i], b = v[i + 1u]; v[i] = a + b; v[i + 1u] = a - b; }\n\
             #pragma unroll\n\
             for (uint i = 0u; i < 8u; i += 4u) {\n\
                 float a0 = v[i], b0 = v[i + 2u], a1 = v[i + 1u], b1 = v[i + 3u];\n\
                 v[i] = a0 + b0; v[i + 2u] = a0 - b0; v[i + 1u] = a1 + b1; v[i + 3u] = a1 - b1;\n\
             }\n\
             #pragma unroll\n\
             for (uint i = 0u; i < 4u; ++i) { float a = v[i], b = v[i + 4u]; v[i] = a + b; v[i + 4u] = a - b; }\n\
             #pragma unroll\n\
             for (ushort mask = 1u; mask < 32u; mask <<= 1u) {\n\
                 bool upper = (lane & uint(mask)) != 0u;\n\
                 #pragma unroll\n\
                 for (uint i = 0u; i < 8u; ++i) {\n\
                     float peer = simd_shuffle_xor(v[i], mask);\n\
                     v[i] = upper ? (peer - v[i]) : (v[i] + peer);\n\
                 }\n\
             }\n\
             #pragma unroll\n\
             for (uint i = 0u; i < 8u; ++i) v[i] *= 0.0625f;\n\
         }\n\
         static inline int dp4a_i8(char4 a, char4 b) {\n\
             return int(a.x) * int(b.x) + int(a.y) * int(b.y) + int(a.z) * int(b.z) + int(a.w) * int(b.w);\n\
         }\n\
         } // namespace laminar_h256\n\
         #endif\n",
    );
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::if_not_else,
    reason = "Emits single-pass register-cached Hyper-Connections up-mix+RMSNorm first, then down-mix MSL kernel."
)]
fn emit_hyper_connections_mix(
    out: &mut String,
    sym: &str,
    hidden: usize,
    streams: usize,
    is_down: bool,
    eps: f32,
    act_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let sgs = (threads / 32).max(1);
    let ty = act_enc.metal_storage_type();
    if !is_down {
        let _ = writeln!(
            out,
            "\nstruct {sym}_params {{ uint rows; uint hidden; float eps; }};\n\
             kernel void {sym}(\n\
                 device const {ty}* hyper [[buffer(0)]],\n\
                 device const float* h_pre [[buffer(1)]],\n\
                 device const {ty}* norm_w [[buffer(2)]],\n\
                 device {ty}* out_norm [[buffer(3)]],\n\
                 constant {sym}_params& p [[buffer(4)]],\n\
                 uint3 tgid [[threadgroup_position_in_grid]],\n\
                 uint tid [[thread_index_in_threadgroup]],\n\
                 uint sg [[simdgroup_index_in_threadgroup]],\n\
                 uint lane [[thread_index_in_simdgroup]]\n\
             ) {{\n\
                 (void){hidden}u; (void){eps:?}f;\n\
                 uint row = tgid.x;\n\
                 if (row >= p.rows) return;\n\
                 constexpr uint kStreams = {streams}u;\n\
                 uint vec_n = p.hidden >> 2;\n\
                 device const {ty}* h_base = hyper + ulong(row) * ulong(kStreams * p.hidden);\n\
                 float sum_sq = 0.0f;\n\
                 float4 cached[4];\n\
                 uint cnt = 0u;\n\
                 bool single_pass = (p.hidden <= {threads}u * 16u);\n\
                 for (uint i = tid; i < vec_n; i += {threads}u) {{\n\
                     uint c = i << 2;\n\
                     float4 m = float4(0.0f);\n\
                     for (uint s = 0u; s < kStreams; ++s) {{\n\
                         device const {ty}* hs = h_base + ulong(s) * ulong(p.hidden) + c;\n\
                         float4 v = float4(*((device const {ty}4*)hs));\n\
                         m = fma(v, float4(h_pre[row * kStreams + s]), m);\n\
                     }}\n\
                     if (single_pass) cached[cnt++] = m;\n\
                     sum_sq += dot(m, m);\n\
                 }}\n\
                 sum_sq = simd_sum(sum_sq);\n\
                 threadgroup float sg_sums[{sgs}];\n\
                 if (lane == 0u) sg_sums[sg] = sum_sq;\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 if (sg == 0u) {{\n\
                     float tot = (lane < {sgs}u) ? sg_sums[lane] : 0.0f;\n\
                     tot = simd_sum(tot);\n\
                     if (lane == 0u) sg_sums[0] = rsqrt(tot / float(p.hidden) + p.eps);\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 float inv_rms = sg_sums[0];\n\
                 device {ty}* o_row = out_norm + ulong(row) * ulong(p.hidden);\n\
                 cnt = 0u;\n\
                 for (uint i = tid; i < vec_n; i += {threads}u) {{\n\
                     uint c = i << 2;\n\
                     float4 m;\n\
                     if (single_pass) {{\n\
                         m = cached[cnt++];\n\
                     }} else {{\n\
                         m = float4(0.0f);\n\
                         for (uint s = 0u; s < kStreams; ++s) {{\n\
                             device const {ty}* hs = h_base + ulong(s) * ulong(p.hidden) + c;\n\
                             float4 v = float4(*((device const {ty}4*)hs));\n\
                             m = fma(v, float4(h_pre[row * kStreams + s]), m);\n\
                         }}\n\
                     }}\n\
                     float4 nw = float4(1.0f) + float4(*((device const {ty}4*)(norm_w + c)));\n\
                     *((device {ty}4*)(o_row + c)) = {ty}4(m * inv_rms * nw);\n\
                 }}\n\
             }}"
        );
        [1, 1, 1]
    } else {
        let grid_x = ((hidden / 4) as u32).div_ceil(threads).max(1);
        let _ = writeln!(
            out,
            "\nstruct {sym}_params {{ uint rows; uint hidden; }};\n\
             kernel void {sym}(\n\
                 device {ty}* hyper [[buffer(0)]],\n\
                 device const {ty}* branch_out [[buffer(1)]],\n\
                 device const float* h_res [[buffer(2)]],\n\
                 device const float* h_post [[buffer(3)]],\n\
                 constant {sym}_params& p [[buffer(4)]],\n\
                 uint3 tgid [[threadgroup_position_in_grid]],\n\
                 uint tid [[thread_index_in_threadgroup]]\n\
             ) {{\n\
                 constexpr uint kStreams = {streams}u;\n\
                 uint row = tgid.y;\n\
                 if (row >= p.rows) return;\n\
                 uint vec_idx = tgid.x * {threads}u + tid;\n\
                 uint vec_n = p.hidden >> 2;\n\
                 if (vec_idx >= vec_n) return;\n\
                 uint c = vec_idx << 2;\n\
                 device {ty}* h_base = hyper + ulong(row) * ulong(kStreams * p.hidden);\n\
                 float4 s_in[kStreams];\n\
                 for (uint s = 0u; s < kStreams; ++s) {{\n\
                     device const {ty}* hs = h_base + ulong(s) * ulong(p.hidden) + c;\n\
                     s_in[s] = float4(*((device const {ty}4*)hs));\n\
                 }}\n\
                 device const {ty}* br = branch_out + ulong(row) * ulong(p.hidden) + c;\n\
                 float4 b = float4(*((device const {ty}4*)br));\n\
                 device const float* hr = h_res + ulong(row) * ulong(kStreams * kStreams);\n\
                 device const float* hp = h_post + ulong(row) * ulong(kStreams);\n\
                 for (uint s = 0u; s < kStreams; ++s) {{\n\
                     float4 acc = b * hp[s];\n\
                     for (uint k = 0u; k < kStreams; ++k) acc = fma(s_in[k], float4(hr[s * kStreams + k]), acc);\n\
                     device {ty}* dst = h_base + ulong(s) * ulong(p.hidden) + c;\n\
                     *((device {ty}4*)dst) = {ty}4(acc);\n\
                 }}\n\
             }}"
        );
        [grid_x, 1, 1]
    }
}

fn emit_ple_gather_add(
    out: &mut String,
    sym: &str,
    hidden: usize,
    act_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let ty = act_enc.metal_storage_type();
    let grid_x = (hidden as u32).div_ceil(threads).max(1);
    let _ = writeln!(
        out,
        "\nstruct {sym}_params {{ uint rows; uint hidden; float scale; }};\n\
         kernel void {sym}(\n\
             device {ty}* x [[buffer(0)]],\n\
             device const {ty}* ple_table [[buffer(1)]],\n\
             device const int* ple_ids [[buffer(2)]],\n\
             constant {sym}_params& p [[buffer(3)]],\n\
             uint3 tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
             uint row = tgid.y;\n\
             uint c = tgid.x * {threads}u + tid;\n\
             if (row >= p.rows || c >= p.hidden) return;\n\
             int pid = ple_ids[row];\n\
             ulong dst_idx = ulong(row) * ulong(p.hidden) + ulong(c);\n\
             float xv = float(x[dst_idx]);\n\
             float pv = float(ple_table[ulong(pid) * ulong(p.hidden) + ulong(c)]);\n\
             x[dst_idx] = {ty}(fma(pv, p.scale, xv));\n\
         }}"
    );
    [grid_x, 1, 1]
}

fn emit_h256_quant_b256f(
    out: &mut String,
    sym: &str,
    cols: usize,
    act_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    emit_metal_h256_helpers(out);
    let threads = program.schedule.block_threads.max(32);
    let sgs = (threads / 32).max(1);
    let ty = act_enc.metal_storage_type();
    let grid_x = ((cols / 256) as u32).div_ceil(sgs).max(1);
    let _ = writeln!(
        out,
        "\nstruct {sym}_params {{ uint rows; uint K; }};\n\
         kernel void {sym}(\n\
             device const {ty}* x_in [[buffer(0)]],\n\
             device char* x_i8 [[buffer(1)]],\n\
             device float* x_scales [[buffer(2)]],\n\
             constant {sym}_params& p [[buffer(3)]],\n\
             uint3 tgid [[threadgroup_position_in_grid]],\n\
             uint sg [[simdgroup_index_in_threadgroup]],\n\
             uint lane [[thread_index_in_simdgroup]]\n\
         ) {{\n\
             uint num_hblks = p.K >> 8;\n\
             uint total_blks = p.rows * num_hblks;\n\
             uint gb = tgid.x * {sgs}u + sg;\n\
             if (gb >= total_blks) return;\n\
             uint row = gb / num_hblks;\n\
             uint hb = gb - row * num_hblks;\n\
             uint k_base = (hb << 8) + (lane << 3);\n\
             device const {ty}* src = x_in + ulong(row) * ulong(p.K) + k_base;\n\
             float4 a4 = float4(*((device const {ty}4*)(src + 0u)));\n\
             float4 b4 = float4(*((device const {ty}4*)(src + 4u)));\n\
             float v[8] = {{ a4.x, a4.y, a4.z, a4.w, b4.x, b4.y, b4.z, b4.w }};\n\
             laminar_h256::simd_h256_fwht(v, k_base, lane);\n\
             float amax = 0.0f;\n\
             #pragma unroll\n\
             for (uint i = 0u; i < 8u; ++i) amax = max(amax, abs(v[i]));\n\
             amax = simd_max(amax);\n\
             float inv_s = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;\n\
             if (lane == 0u) x_scales[gb] = amax / 127.0f;\n\
             device char* dst = x_i8 + ulong(row) * ulong(p.K) + k_base;\n\
             *((device char4*)(dst + 0u)) = char4(int8_t(rint(v[0]*inv_s)), int8_t(rint(v[1]*inv_s)), int8_t(rint(v[2]*inv_s)), int8_t(rint(v[3]*inv_s)));\n\
             *((device char4*)(dst + 4u)) = char4(int8_t(rint(v[4]*inv_s)), int8_t(rint(v[5]*inv_s)), int8_t(rint(v[6]*inv_s)), int8_t(rint(v[7]*inv_s)));\n\
         }}"
    );
    [grid_x, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Emits Metal 4.1 MPP 8sg 128x64x128 DEV-A x TG-B HINT4XL INT8 GEMM (B256F & per-row) with M1-M4 fallback."
)]
fn emit_hint4xl_gemm(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    per_row: bool,
    out_enc: QuantEncoding,
    _program: &KernelProgram,
) -> [u32; 3] {
    let out_ty = out_enc.metal_storage_type();
    let grid_x = (n as u32).div_ceil(64).max(1);
    let grid_y = (m as u32).div_ceil(128).max(1);
    let _ = writeln!(
        out,
        "\nstruct {sym}_params {{ uint M; uint N; uint K; }};\n\
         kernel void {sym}(\n\
             device const char* a_i8 [[buffer(0)]],\n\
             device const float* a_scales [[buffer(1)]],\n\
             device const uchar* codes [[buffer(2)]],\n\
             device const uchar* sels [[buffer(3)]],\n\
             device const float* w_scales [[buffer(4)]],\n\
             device const char* lut_table [[buffer(5)]],\n\
             device {out_ty}* c_out [[buffer(6)]],\n\
             constant {sym}_params& p [[buffer(7)]],\n\
             uint3 tgid [[threadgroup_position_in_grid]],\n\
             uint tid [[thread_index_in_threadgroup]]\n\
         ) {{\n\
             (void){k}u;\n\
             uint m0 = tgid.y * 128u;\n\
             uint n0 = tgid.x * 64u;\n\
         #if SIPHON_HAS_METAL4_MPP\n\
             threadgroup int8_t b_tg[64 * 128];\n\
             tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA((device int8_t*)(a_i8), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));\n\
             tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> tB(b_tg, dextents<int32_t, 2>(128, 64));\n\
             tensor<device {out_ty}, dextents<int32_t, 2>, tensor_inline> tC(c_out, dextents<int32_t, 2>(int32_t(p.N), int32_t(p.M)));\n\
             constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(128, 64, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n\
             mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<8>> mm_op;\n\
             auto mA0 = tA.slice(0, int32_t(m0));"
    );
    if per_row {
        let _ = writeln!(
            out,
            "    auto cBlk = mm_op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), int32_t>();\n\
             #pragma clang loop unroll(full)\n\
             for (uint16_t i = 0; i < cBlk.get_capacity(); ++i) {{ if (cBlk.is_valid_element(i)) cBlk[i] = 0; }}\n\
             for (uint k0 = 0u; k0 < p.K; k0 += 128u) {{\n\
                 for (uint i = tid; i < 64u * 8u; i += 256u) {{\n\
                     uint r = i >> 3; uint c16 = (i & 7u) << 4;\n\
                     char4 v0(0), v1(0), v2(0), v3(0);\n\
                     if (n0 + r < p.N && k0 + c16 + 15u < p.K) {{\n\
                         uint2 pk = *((device const uint2*)(codes + ulong(n0 + r) * ulong(p.K >> 1) + ulong((k0 + c16) >> 1)));\n\
                         uint sel = uint(sels[ulong(n0 + r) * ulong(p.K >> 4) + ulong((k0 + c16) >> 4)]) << 4;\n\
                         v0 = char4(lut_table[sel | (pk.x & 0xfu)], lut_table[sel | ((pk.x >> 4u) & 0xfu)], lut_table[sel | ((pk.x >> 8u) & 0xfu)], lut_table[sel | ((pk.x >> 12u) & 0xfu)]);\n\
                         v1 = char4(lut_table[sel | ((pk.x >> 16u) & 0xfu)], lut_table[sel | ((pk.x >> 20u) & 0xfu)], lut_table[sel | ((pk.x >> 24u) & 0xfu)], lut_table[sel | ((pk.x >> 28u) & 0xfu)]);\n\
                         v2 = char4(lut_table[sel | (pk.y & 0xfu)], lut_table[sel | ((pk.y >> 4u) & 0xfu)], lut_table[sel | ((pk.y >> 8u) & 0xfu)], lut_table[sel | ((pk.y >> 12u) & 0xfu)]);\n\
                         v3 = char4(lut_table[sel | ((pk.y >> 16u) & 0xfu)], lut_table[sel | ((pk.y >> 20u) & 0xfu)], lut_table[sel | ((pk.y >> 24u) & 0xfu)], lut_table[sel | ((pk.y >> 28u) & 0xfu)]);\n\
                     }}\n\
                     threadgroup char4* dst = (threadgroup char4*)(b_tg + r * 128u + c16);\n\
                     dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 auto sA = tA.slice(int32_t(k0), int32_t(m0));\n\
                 mm_op.run(sA, tB, cBlk);\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
             }}\n\
             auto cOut = mm_op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), {out_ty}>();\n\
             #pragma clang loop unroll(full)\n\
             for (uint16_t i = 0; i < cBlk.get_capacity(); ++i) {{\n\
                 if (cBlk.is_valid_element(i)) {{\n\
                     auto idx = cBlk.get_multidimensional_index(i);\n\
                     uint col = n0 + uint(idx[0]); uint row = m0 + uint(idx[1]);\n\
                     cOut[i] = {out_ty}((row < p.M && col < p.N) ? (float(cBlk[i]) * a_scales[row] * w_scales[col]) : 0.0f);\n\
                 }}\n\
             }}\n\
             auto sC = tC.slice(int32_t(n0), int32_t(m0));\n\
             cOut.store(sC);\n\
         #else\n\
             for (uint i = tid; i < 128u * 64u; i += 256u) {{\n\
                 uint r = m0 + (i >> 6); uint c = n0 + (i & 63u);\n\
                 if (r < p.M && c < p.N) {{\n\
                     int dot = 0;\n\
                     for (uint k0 = 0u; k0 < p.K; k0 += 16u) {{\n\
                         uint sel = uint(sels[ulong(c) * ulong(p.K >> 4) + ulong(k0 >> 4)]) << 4;\n\
                         for (uint j = 0u; j < 8u; ++j) {{\n\
                             uchar b = codes[ulong(c) * ulong(p.K >> 1) + ulong((k0 >> 1) + j)];\n\
                             dot += int(a_i8[ulong(r) * ulong(p.K) + ulong(k0 + 2u * j)]) * int(lut_table[sel | (b & 0xfu)]);\n\
                             dot += int(a_i8[ulong(r) * ulong(p.K) + ulong(k0 + 2u * j + 1u)]) * int(lut_table[sel | (b >> 4u)]);\n\
                         }}\n\
                     }}\n\
                     c_out[ulong(r) * ulong(p.N) + ulong(c)] = {out_ty}(float(dot) * a_scales[r] * w_scales[c]);\n\
                 }}\n\
             }}\n\
         #endif\n\
         }}"
        );
    } else {
        let _ = writeln!(
            out,
            "    uint num_hblks = p.K >> 8;\n\
             threadgroup float tg_asc[128];\n\
             auto cAcc = mm_op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), float>();\n\
             auto cBlk = mm_op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), int32_t>();\n\
             #pragma clang loop unroll(full)\n\
             for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {{ if (cAcc.is_valid_element(i)) cAcc[i] = 0.0f; }}\n\
             for (uint hb = 0u; hb < num_hblks; ++hb) {{\n\
                 if (tid < 128u) {{ uint r = m0 + tid; tg_asc[tid] = (r < p.M) ? a_scales[ulong(r) * ulong(num_hblks) + ulong(hb)] : 0.0f; }}\n\
                 #pragma clang loop unroll(full)\n\
                 for (uint16_t i = 0; i < cBlk.get_capacity(); ++i) {{ if (cBlk.is_valid_element(i)) cBlk[i] = 0; }}\n\
                 uint k_blk = hb << 8;\n\
                 for (uint sub = 0u; sub < 256u; sub += 128u) {{\n\
                     uint k0 = k_blk + sub;\n\
                     for (uint i = tid; i < 64u * 8u; i += 256u) {{\n\
                         uint r = i >> 3; uint c16 = (i & 7u) << 4;\n\
                         char4 v0(0), v1(0), v2(0), v3(0);\n\
                         if (n0 + r < p.N && k0 + c16 + 15u < p.K) {{\n\
                             uint2 pk = *((device const uint2*)(codes + ulong(n0 + r) * ulong(p.K >> 1) + ulong((k0 + c16) >> 1)));\n\
                             uint sel = uint(sels[ulong(n0 + r) * ulong(p.K >> 4) + ulong((k0 + c16) >> 4)]) << 4;\n\
                             v0 = char4(lut_table[sel | (pk.x & 0xfu)], lut_table[sel | ((pk.x >> 4u) & 0xfu)], lut_table[sel | ((pk.x >> 8u) & 0xfu)], lut_table[sel | ((pk.x >> 12u) & 0xfu)]);\n\
                             v1 = char4(lut_table[sel | ((pk.x >> 16u) & 0xfu)], lut_table[sel | ((pk.x >> 20u) & 0xfu)], lut_table[sel | ((pk.x >> 24u) & 0xfu)], lut_table[sel | ((pk.x >> 28u) & 0xfu)]);\n\
                             v2 = char4(lut_table[sel | (pk.y & 0xfu)], lut_table[sel | ((pk.y >> 4u) & 0xfu)], lut_table[sel | ((pk.y >> 8u) & 0xfu)], lut_table[sel | ((pk.y >> 12u) & 0xfu)]);\n\
                             v3 = char4(lut_table[sel | ((pk.y >> 16u) & 0xfu)], lut_table[sel | ((pk.y >> 20u) & 0xfu)], lut_table[sel | ((pk.y >> 24u) & 0xfu)], lut_table[sel | ((pk.y >> 28u) & 0xfu)]);\n\
                         }}\n\
                         threadgroup char4* dst = (threadgroup char4*)(b_tg + r * 128u + c16);\n\
                         dst[0] = v0; dst[1] = v1; dst[2] = v2; dst[3] = v3;\n\
                     }}\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                     auto sA = tA.slice(int32_t(k0), int32_t(m0));\n\
                     mm_op.run(sA, tB, cBlk);\n\
                     threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 }}\n\
                 #pragma clang loop unroll(full)\n\
                 for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {{\n\
                     if (cAcc.is_valid_element(i)) {{ auto idx = cAcc.get_multidimensional_index(i); cAcc[i] = fma(float(cBlk[i]), tg_asc[uint(idx[1])], cAcc[i]); }}\n\
                 }}\n\
             }}\n\
             auto cOut = mm_op.get_destination_cooperative_tensor<decltype(mA0), decltype(tB), {out_ty}>();\n\
             #pragma clang loop unroll(full)\n\
             for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {{\n\
                 if (cAcc.is_valid_element(i)) {{\n\
                     auto idx = cAcc.get_multidimensional_index(i);\n\
                     uint col = n0 + uint(idx[0]);\n\
                     cOut[i] = {out_ty}((col < p.N) ? (cAcc[i] * w_scales[col]) : 0.0f);\n\
                 }}\n\
             }}\n\
             auto sC = tC.slice(int32_t(n0), int32_t(m0));\n\
             cOut.store(sC);\n\
         #else\n\
             uint num_hblks = p.K >> 8;\n\
             for (uint i = tid; i < 128u * 64u; i += 256u) {{\n\
                 uint r = m0 + (i >> 6); uint c = n0 + (i & 63u);\n\
                 if (r < p.M && c < p.N) {{\n\
                     float acc = 0.0f;\n\
                     for (uint hb = 0u; hb < num_hblks; ++hb) {{\n\
                         int blk_dot = 0;\n\
                         for (uint k_off = 0u; k_off < 256u; k_off += 16u) {{\n\
                             uint k0 = (hb << 8) + k_off;\n\
                             uint sel = uint(sels[ulong(c) * ulong(p.K >> 4) + ulong(k0 >> 4)]) << 4;\n\
                             for (uint j = 0u; j < 8u; ++j) {{\n\
                                 uchar b = codes[ulong(c) * ulong(p.K >> 1) + ulong((k0 >> 1) + j)];\n\
                                 blk_dot += int(a_i8[ulong(r) * ulong(p.K) + ulong(k0 + 2u * j)]) * int(lut_table[sel | (b & 0xfu)]);\n\
                                 blk_dot += int(a_i8[ulong(r) * ulong(p.K) + ulong(k0 + 2u * j + 1u)]) * int(lut_table[sel | (b >> 4u)]);\n\
                             }}\n\
                         }}\n\
                         acc = fma(float(blk_dot), a_scales[ulong(r) * ulong(num_hblks) + ulong(hb)], acc);\n\
                     }}\n\
                     c_out[ulong(r) * ulong(p.N) + ulong(c)] = {out_ty}(acc * w_scales[c]);\n\
                 }}\n\
             }}\n\
         #endif\n\
         }}"
        );
    }
    [grid_x, grid_y, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::if_not_else,
    reason = "Emits HINT4XL top-k MoE Gate+Up+SwiGLU (smem_lut + uint2) first, then Down+Combine (L1 LUT + hoisted simd_sum)."
)]
fn emit_hint4xl_moe(
    out: &mut String,
    sym: &str,
    hidden: usize,
    intermediate: usize,
    top_k: usize,
    is_down: bool,
    out_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    emit_metal_h256_helpers(out);
    let threads = program.schedule.block_threads.max(32);
    let sgs = (threads / 32).max(1);
    let rps = program.schedule.rows_per_warp.max(1);
    let out_ty = out_enc.metal_storage_type();
    if !is_down {
        let grid_x = (intermediate as u32).div_ceil(sgs * rps).max(1);
        let _ = writeln!(
            out,
            "\nstruct {sym}_params {{ uint hidden; uint inter; }};\n\
             kernel void {sym}(\n\
                 device const char* x_i8 [[buffer(0)]],\n\
                 device const float* x_scales [[buffer(1)]],\n\
                 device const int* topk_ids [[buffer(2)]],\n\
                 device const uchar* w_gu [[buffer(3)]],\n\
                 device const uchar* sel_gu [[buffer(4)]],\n\
                 device const float* sc_gu [[buffer(5)]],\n\
                 device const char* lut_table [[buffer(6)]],\n\
                 device {out_ty}* mid_out [[buffer(7)]],\n\
                 constant {sym}_params& p [[buffer(8)]],\n\
                 uint3 tgid [[threadgroup_position_in_grid]],\n\
                 uint tid [[thread_index_in_threadgroup]],\n\
                 uint sg [[simdgroup_index_in_threadgroup]],\n\
                 uint lane [[thread_index_in_simdgroup]]\n\
             ) {{\n\
                 (void){hidden}u;\n\
                 uint slot = tgid.y;\n\
                 uint row0 = (tgid.x * {sgs}u + sg) * {rps}u;\n\
                 threadgroup int8_t smem_lut[4096];\n\
                 {{\n\
                     device const uint4* lut_u4 = (device const uint4*)lut_table;\n\
                     threadgroup uint4* dst_u4 = (threadgroup uint4*)smem_lut;\n\
                     for (uint i = tid; i < 256u; i += {threads}u) dst_u4[i] = lut_u4[i];\n\
                 }}\n\
                 threadgroup_barrier(mem_flags::mem_threadgroup);\n\
                 if (row0 >= p.inter) return;\n\
                 int eid = topk_ids[slot];\n\
                 ulong row_bytes = ulong(p.hidden >> 1);\n\
                 ulong sel_bytes = ulong(p.hidden >> 4);\n\
                 ulong expert_rows = ulong(2u * p.inter);\n\
                 uint num_blk16 = p.hidden >> 4;"
        );
        for r in 0..rps {
            let _ = writeln!(
                out,
                "    bool live_{r} = (row0 + {r}u) < p.inter;\n\
                 ulong g_row_{r} = ulong(eid) * expert_rows + ulong(live_{r} ? (row0 + {r}u) : row0);\n\
                 ulong u_row_{r} = g_row_{r} + ulong(p.inter);\n\
                 device const uint2* wg_{r} = (device const uint2*)(w_gu + g_row_{r} * row_bytes);\n\
                 device const uint2* wu_{r} = (device const uint2*)(w_gu + u_row_{r} * row_bytes);\n\
                 device const uchar* selg_{r} = sel_gu + g_row_{r} * sel_bytes;\n\
                 device const uchar* selu_{r} = sel_gu + u_row_{r} * sel_bytes;\n\
                 float acc_g_{r} = 0.0f, acc_u_{r} = 0.0f;"
            );
        }
        let _ = writeln!(
            out,
            "    for (uint blk16 = lane; blk16 < num_blk16; blk16 += 32u) {{\n\
                 uint4 x_raw = *((device const uint4*)(x_i8 + (blk16 << 4)));\n\
                 char4 x0 = as_type<char4>(x_raw.x), x1 = as_type<char4>(x_raw.y), x2 = as_type<char4>(x_raw.z), x3 = as_type<char4>(x_raw.w);\n\
                 float xs = x_scales[blk16 >> 4];"
        );
        for r in 0..rps {
            let _ = writeln!(
                out,
                "        {{\n\
                     uint2 pg = wg_{r}[blk16], pu = wu_{r}[blk16];\n\
                     uint og = uint(selg_{r}[blk16]) << 4, ou = uint(selu_{r}[blk16]) << 4;\n\
                     int dg = laminar_h256::dp4a_i8(x0, char4(smem_lut[og | (pg.x & 0xfu)], smem_lut[og | ((pg.x >> 4u) & 0xfu)], smem_lut[og | ((pg.x >> 8u) & 0xfu)], smem_lut[og | ((pg.x >> 12u) & 0xfu)]))\n\
                            + laminar_h256::dp4a_i8(x1, char4(smem_lut[og | ((pg.x >> 16u) & 0xfu)], smem_lut[og | ((pg.x >> 20u) & 0xfu)], smem_lut[og | ((pg.x >> 24u) & 0xfu)], smem_lut[og | ((pg.x >> 28u) & 0xfu)]))\n\
                            + laminar_h256::dp4a_i8(x2, char4(smem_lut[og | (pg.y & 0xfu)], smem_lut[og | ((pg.y >> 4u) & 0xfu)], smem_lut[og | ((pg.y >> 8u) & 0xfu)], smem_lut[og | ((pg.y >> 12u) & 0xfu)]))\n\
                            + laminar_h256::dp4a_i8(x3, char4(smem_lut[og | ((pg.y >> 16u) & 0xfu)], smem_lut[og | ((pg.y >> 20u) & 0xfu)], smem_lut[og | ((pg.y >> 24u) & 0xfu)], smem_lut[og | ((pg.y >> 28u) & 0xfu)]));\n\
                     int du = laminar_h256::dp4a_i8(x0, char4(smem_lut[ou | (pu.x & 0xfu)], smem_lut[ou | ((pu.x >> 4u) & 0xfu)], smem_lut[ou | ((pu.x >> 8u) & 0xfu)], smem_lut[ou | ((pu.x >> 12u) & 0xfu)]))\n\
                            + laminar_h256::dp4a_i8(x1, char4(smem_lut[ou | ((pu.x >> 16u) & 0xfu)], smem_lut[ou | ((pu.x >> 20u) & 0xfu)], smem_lut[ou | ((pu.x >> 24u) & 0xfu)], smem_lut[ou | ((pu.x >> 28u) & 0xfu)]))\n\
                            + laminar_h256::dp4a_i8(x2, char4(smem_lut[ou | (pu.y & 0xfu)], smem_lut[ou | ((pu.y >> 4u) & 0xfu)], smem_lut[ou | ((pu.y >> 8u) & 0xfu)], smem_lut[ou | ((pu.y >> 12u) & 0xfu)]))\n\
                            + laminar_h256::dp4a_i8(x3, char4(smem_lut[ou | ((pu.y >> 16u) & 0xfu)], smem_lut[ou | ((pu.y >> 20u) & 0xfu)], smem_lut[ou | ((pu.y >> 24u) & 0xfu)], smem_lut[ou | ((pu.y >> 28u) & 0xfu)]));\n\
                     acc_g_{r} = fma(float(dg), xs, acc_g_{r});\n\
                     acc_u_{r} = fma(float(du), xs, acc_u_{r});\n\
                 }}"
            );
        }
        let _ = writeln!(out, "    }}");
        for r in 0..rps {
            let _ = writeln!(
                out,
                "    acc_g_{r} = simd_sum(acc_g_{r}) * sc_gu[g_row_{r}];\n\
                 acc_u_{r} = simd_sum(acc_u_{r}) * sc_gu[u_row_{r}];\n\
                 if (lane == 0u && live_{r}) mid_out[ulong(slot) * ulong(p.inter) + ulong(row0 + {r}u)] = {out_ty}(silu_f32(acc_g_{r}) * acc_u_{r});"
            );
        }
        let _ = writeln!(out, "}}");
        [grid_x, top_k as u32, 1]
    } else {
        let grid_x = (hidden as u32).div_ceil(sgs * rps).max(1);
        let _ = writeln!(
            out,
            "\nstruct {sym}_params {{ uint hidden; uint inter; uint top_k; }};\n\
             kernel void {sym}(\n\
                 device const char* mid_i8 [[buffer(0)]],\n\
                 device const float* mid_scales [[buffer(1)]],\n\
                 device const int* topk_ids [[buffer(2)]],\n\
                 device const float* topk_weights [[buffer(3)]],\n\
                 device const uchar* w_down [[buffer(4)]],\n\
                 device const uchar* sel_down [[buffer(5)]],\n\
                 device const float* sc_down [[buffer(6)]],\n\
                 device const char* lut_table [[buffer(7)]],\n\
                 device {out_ty}* out_buf [[buffer(8)]],\n\
                 constant {sym}_params& p [[buffer(9)]],\n\
                 uint3 tgid [[threadgroup_position_in_grid]],\n\
                 uint sg [[simdgroup_index_in_threadgroup]],\n\
                 uint lane [[thread_index_in_simdgroup]]\n\
             ) {{\n\
                 (void){intermediate}u; (void){top_k}u;\n\
                 uint col0 = (tgid.x * {sgs}u + sg) * {rps}u;\n\
                 if (col0 >= p.hidden) return;\n\
                 uint num_blk16 = p.inter >> 4;\n\
                 uint num_hblks = p.inter >> 8;\n\
                 ulong row_bytes = ulong(p.inter >> 1);\n\
                 ulong sel_bytes = ulong(p.inter >> 4);"
        );
        for r in 0..rps {
            let _ = writeln!(
                out,
                "    bool live_{r} = (col0 + {r}u) < p.hidden;\n\
                 float total_{r} = 0.0f;"
            );
        }
        let _ = writeln!(
            out,
            "    for (uint slot = 0u; slot < p.top_k; ++slot) {{\n\
                 int eid = topk_ids[slot];\n\
                 float rw = topk_weights[slot];\n\
                 device const char* m_row = mid_i8 + ulong(slot) * ulong(p.inter);"
        );
        for r in 0..rps {
            let _ = writeln!(
                out,
                "        ulong w_row_{r} = ulong(eid) * ulong(p.hidden) + ulong(live_{r} ? (col0 + {r}u) : col0);\n\
                 device const uint2* wd_{r} = (device const uint2*)(w_down + w_row_{r} * row_bytes);\n\
                 device const uchar* seld_{r} = sel_down + w_row_{r} * sel_bytes;\n\
                 float s_slot_{r} = rw * sc_down[w_row_{r}];\n\
                 float acc_{r} = 0.0f;"
            );
        }
        let _ = writeln!(
            out,
            "        for (uint blk16 = lane; blk16 < num_blk16; blk16 += 32u) {{\n\
                 uint4 x_raw = *((device const uint4*)(m_row + (blk16 << 4)));\n\
                 char4 x0 = as_type<char4>(x_raw.x), x1 = as_type<char4>(x_raw.y), x2 = as_type<char4>(x_raw.z), x3 = as_type<char4>(x_raw.w);\n\
                 float ms = mid_scales[slot * num_hblks + (blk16 >> 4)];"
        );
        for r in 0..rps {
            let _ = writeln!(
                out,
                "            {{\n\
                     uint2 pk = wd_{r}[blk16];\n\
                     uint o = uint(seld_{r}[blk16]) << 4;\n\
                     int d = laminar_h256::dp4a_i8(x0, char4(lut_table[o | (pk.x & 0xfu)], lut_table[o | ((pk.x >> 4u) & 0xfu)], lut_table[o | ((pk.x >> 8u) & 0xfu)], lut_table[o | ((pk.x >> 12u) & 0xfu)]))\n\
                           + laminar_h256::dp4a_i8(x1, char4(lut_table[o | ((pk.x >> 16u) & 0xfu)], lut_table[o | ((pk.x >> 20u) & 0xfu)], lut_table[o | ((pk.x >> 24u) & 0xfu)], lut_table[o | ((pk.x >> 28u) & 0xfu)]))\n\
                           + laminar_h256::dp4a_i8(x2, char4(lut_table[o | (pk.y & 0xfu)], lut_table[o | ((pk.y >> 4u) & 0xfu)], lut_table[o | ((pk.y >> 8u) & 0xfu)], lut_table[o | ((pk.y >> 12u) & 0xfu)]))\n\
                           + laminar_h256::dp4a_i8(x3, char4(lut_table[o | ((pk.y >> 16u) & 0xfu)], lut_table[o | ((pk.y >> 20u) & 0xfu)], lut_table[o | ((pk.y >> 24u) & 0xfu)], lut_table[o | ((pk.y >> 28u) & 0xfu)]));\n\
                     acc_{r} = fma(float(d), ms, acc_{r});\n\
                 }}"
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
        for r in 0..rps {
            let _ = writeln!(
                out,
                "    total_{r} = simd_sum(total_{r});\n\
                 if (lane == 0u && live_{r}) out_buf[col0 + {r}u] = {out_ty}(total_{r});"
            );
        }
        let _ = writeln!(out, "}}");
        [grid_x, 1, 1]
    }
}
