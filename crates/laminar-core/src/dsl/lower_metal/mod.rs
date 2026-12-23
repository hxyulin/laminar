//! Apple Silicon Metal Shading Language (MSL 3.x) lowerer.
//!
//! Emits complete, self-contained MSL 3.x source ready for `MTLDevice::newLibraryWithSource`
//! using `simd_sum`, `float4`/`half4` vectorized loads, E2M1/Int4/FP8 decoders,
//! `simdgroup_float8x8` cooperative matrix multiply-accumulate for `TiledGemm`, and fused
//! epilogues.

use std::fmt::Write as _;

use crate::dsl::{
    EmittedKernelSource,
    epilogue::{EpilogueContext, EpilogueOp, EpilogueRequirements, emit_metal_epilogue},
    ext::{CustomKernelOp, InlineTarget},
    schedule::TargetArch,
    spec::{ArgRole, KernelBody, KernelProgram, QuantEncoding},
};

mod attention;
mod gemm;
mod hint4xl;
mod metal4;
mod metal4_attn;
mod metal4_gemm;
mod metal4_macro_fused;
mod metal4_t16_prefill;
mod metal4_verify;
mod mla_recurrent;
mod moe;
mod norm_elem;
mod parametric_gemm;
mod train;

pub use metal4::{append_canonical_metal4_fast_paths, emit_canonical_metal4_fast_paths_source};
pub use parametric_gemm::{
    Bf16ScaleCodec, Fp8B32Ue8m0Codec, Int8RowwiseCodec, MetalWeightCodec, Nvfp4E4m3Gs2Codec,
    registered_metal_weight_codecs,
};

use attention::{emit_attention_decode, emit_attention_prefill, emit_attention_split_reduce};
use gemm::{emit_quant_gemv, emit_tiled_gemm};
use hint4xl::{
    emit_hint4xl_gemm, emit_hint4xl_moe, emit_hyper_connections_mix, emit_ple_gather_add,
};
use mla_recurrent::{
    emit_causal_conv1d, emit_mla_decode, emit_recurrent_gdn, emit_recurrent_ssm,
    emit_rope_qknorm_kv_write,
};
use moe::{emit_moe_combine, emit_swiglu_fused};
use norm_elem::{
    emit_embed_lookup, emit_fused_elementwise, emit_layer_norm, emit_quantize_mxfp8, emit_rms_norm,
    emit_softmax,
};
use train::{
    emit_adamw_step, emit_attention_bwd, emit_cross_entropy_loss, emit_embed_bwd,
    emit_grad_clip_norm, emit_layer_norm_bwd, emit_metal_atomic_add_f32_helper, emit_rms_norm_bwd,
    emit_rope_bwd, emit_silu_mul_bwd,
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
    if programs
        .iter()
        .any(|p| matches!(p.body, KernelBody::AttentionDesc(_)))
    {
        super::lower_attention_metal::emit_attention_metal_prelude(out);
    }
    if programs.iter().any(|p| {
        matches!(
            &p.body,
            KernelBody::AttentionDesc(a)
                if a.op == crate::dsl::attention_ir::AttentionOp::SparseKvAttnSink
                    && matches!(a.kv_enc, QuantEncoding::Nvfp4 | QuantEncoding::Bf16)
        )
    }) {
        super::lower_sparse_attn_metal::emit_sparse_attn_metal_prelude(out);
    }
    if programs
        .iter()
        .any(|p| matches!(p.body, KernelBody::MoeDesc(_)))
    {
        super::lower_moe_metal::emit_moe_metal_prelude(out);
    }
    if programs.iter().any(|p| {
        matches!(
            p.body,
            KernelBody::MoeDesc(ref m) if m.weight_enc.is_qtip_v2()
        )
    }) {
        super::lower_qtip_metal::emit_qtip_v2_decode_helpers_metal(out);
    }
    if programs.iter().any(|p| {
        matches!(
            p.body,
            KernelBody::MoeDesc(ref m) if m.weight_enc.is_t16()
        )
    }) {
        super::lower_t16_metal::emit_t16_decode_helpers_metal(out);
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
    let smem_bytes = sched.estimate_smem_bytes_for_arch(&program.body, TargetArch::Metal);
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
    if let KernelBody::AttentionDesc(a) = &program.body
        && ((a.op == crate::dsl::attention_ir::AttentionOp::SparseKvAttnSink
            && matches!(a.kv_enc, QuantEncoding::Nvfp4 | QuantEncoding::Bf16))
            || (a.op == crate::dsl::attention_ir::AttentionOp::GqaAttn
                && a.kv_enc == QuantEncoding::Bf16)
            || (a.op == crate::dsl::attention_ir::AttentionOp::GqaSplitk
                && matches!(a.kv_enc, QuantEncoding::Bf16 | QuantEncoding::Nvfp4)))
    {
        return Ok(super::lower_attention_metal::emit_attention_desc_metal(
            src,
            entry_symbol,
            a,
            program,
        ));
    }
    if let KernelBody::TiledGemmDesc(g) = &program.body
        && g.extra_params.is_empty()
        && g.epilogue.is_none()
        && g.is_u32_bf16()
        && !(g.bm <= 4 && g.bn <= 8)
    {
        return Ok(super::lower_tiled_gemm_metal::emit_tiled_gemm_desc_metal(
            src,
            entry_symbol,
            g,
            program,
        ));
    }
    if let Some(res) = super::lower_to_block_ir::try_lower_to_block_ir(program) {
        let (mut kernel, _report) = res?;
        entry_symbol.clone_into(&mut kernel.name);
        return Ok(super::emit_block_metal::emit_block_kernel_metal(
            src, &kernel,
        ));
    }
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
        KernelBody::H256QuantB256f { .. } => {
            unreachable!("H256QuantB256f is lowered via universal BlockIr Horizon 2")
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
        KernelBody::ScalarKernel(_) | KernelBody::BlockKernel(_) => {
            unreachable!("ScalarKernel/BlockKernel is always lowered via try_lower_to_block_ir")
        }
        KernelBody::Contract(c) => {
            super::lower_contract_metal::emit_contract_metal(src, entry_symbol, c, program)
        }
        KernelBody::TiledGemmDesc(g) => {
            super::lower_tiled_gemm_metal::emit_tiled_gemm_desc_metal(src, entry_symbol, g, program)
        }
        KernelBody::Scan(s) => {
            super::lower_scan_metal::emit_scan_metal(src, entry_symbol, s, program)
        }
        KernelBody::AttentionDesc(a) => {
            super::lower_attention_metal::emit_attention_desc_metal(src, entry_symbol, a, program)
        }
        KernelBody::DflashDesc(d) => {
            super::lower_dflash_metal::emit_dflash_desc_metal(src, entry_symbol, d)
        }
        KernelBody::UtilityDesc(u) => {
            super::lower_utility_metal::emit_utility_desc_metal(src, entry_symbol, u)
        }
        KernelBody::MoeDesc(m) => super::lower_moe_metal::emit_moe_desc_metal(src, entry_symbol, m),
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

pub(super) fn sanitize_ident(name: &str) -> String {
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
         #include <metal_simdgroup>\n\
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
         // Pure branchless ALU E2M1 (NVFP4) 4-nibble decoder -> half4 (exact IEEE FP16 bit layout; safe under MTLMathModeFast).\n\
         static inline half4 e2m1_u16_to_h4(ushort4 n) {{\n\
             ushort4 mag = n & ushort4(7u);\n\
             ushort4 sgn = (n & ushort4(8u)) << 12u;\n\
             ushort4 norm = ushort4(0x3800u) + (mag << 9u);\n\
             ushort4 sub = select(ushort4(0x0000u), ushort4(0x3800u), mag == ushort4(1u));\n\
             return as_type<half4>(sgn | select(norm, sub, mag < ushort4(2u)));\n\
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
         static inline float gelu_erf_f32(float x) {{ const float a = abs(x) * 0.70710678118654752f; const float t = 1.0f / (1.0f + 0.3275911f * a); const float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t; const float e = 1.0f - poly * exp(-a * a); return 0.5f * x * (1.0f + ((x < 0.0f) ? -e : e)); }}\n\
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
         }}\n\
         \n\
         namespace laminar_metal {{\n\
         \n\
         constant float E2M1_LUT[16] = {{\n\
             0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,\n\
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f\n\
         }};\n\
         \n\
         constant float E4M3_POS_F[128] = {{\n\
             0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,\n\
             0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,\n\
             0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,\n\
             0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,\n\
             0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,\n\
             0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,\n\
             0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,\n\
             1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,\n\
             2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,\n\
             4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,\n\
             8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,\n\
             16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,\n\
             32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,\n\
             64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,\n\
             128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,\n\
             256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 480.0f,\n\
         }};\n\
         \n\
         constant half E4M3_POS_H[128] = {{\n\
             half(0.0f), half(0.001953125f), half(0.00390625f), half(0.005859375f), half(0.0078125f), half(0.009765625f), half(0.01171875f), half(0.013671875f),\n\
             half(0.015625f), half(0.017578125f), half(0.01953125f), half(0.021484375f), half(0.0234375f), half(0.025390625f), half(0.02734375f), half(0.029296875f),\n\
             half(0.03125f), half(0.03515625f), half(0.0390625f), half(0.04296875f), half(0.046875f), half(0.05078125f), half(0.0546875f), half(0.05859375f),\n\
             half(0.0625f), half(0.0703125f), half(0.078125f), half(0.0859375f), half(0.09375f), half(0.1015625f), half(0.109375f), half(0.1171875f),\n\
             half(0.125f), half(0.140625f), half(0.15625f), half(0.171875f), half(0.1875f), half(0.203125f), half(0.21875f), half(0.234375f),\n\
             half(0.25f), half(0.28125f), half(0.3125f), half(0.34375f), half(0.375f), half(0.40625f), half(0.4375f), half(0.46875f),\n\
             half(0.5f), half(0.5625f), half(0.625f), half(0.6875f), half(0.75f), half(0.8125f), half(0.875f), half(0.9375f),\n\
             half(1.0f), half(1.125f), half(1.25f), half(1.375f), half(1.5f), half(1.625f), half(1.75f), half(1.875f),\n\
             half(2.0f), half(2.25f), half(2.5f), half(2.75f), half(3.0f), half(3.25f), half(3.5f), half(3.75f),\n\
             half(4.0f), half(4.5f), half(5.0f), half(5.5f), half(6.0f), half(6.5f), half(7.0f), half(7.5f),\n\
             half(8.0f), half(9.0f), half(10.0f), half(11.0f), half(12.0f), half(13.0f), half(14.0f), half(15.0f),\n\
             half(16.0f), half(18.0f), half(20.0f), half(22.0f), half(24.0f), half(26.0f), half(28.0f), half(30.0f),\n\
             half(32.0f), half(36.0f), half(40.0f), half(44.0f), half(48.0f), half(52.0f), half(56.0f), half(60.0f),\n\
             half(64.0f), half(72.0f), half(80.0f), half(88.0f), half(96.0f), half(104.0f), half(112.0f), half(120.0f),\n\
             half(128.0f), half(144.0f), half(160.0f), half(176.0f), half(192.0f), half(208.0f), half(224.0f), half(240.0f),\n\
             half(256.0f), half(288.0f), half(320.0f), half(352.0f), half(384.0f), half(416.0f), half(448.0f), half(480.0f),\n\
         }};\n\
         \n\
         constant half2 E2M1_PAIR_H2[256] = {{\n\
             half2(0.0h, 0.0h), half2(0.5h, 0.0h), half2(1.0h, 0.0h), half2(1.5h, 0.0h),\n\
             half2(2.0h, 0.0h), half2(3.0h, 0.0h), half2(4.0h, 0.0h), half2(6.0h, 0.0h),\n\
             half2(-0.0h, 0.0h), half2(-0.5h, 0.0h), half2(-1.0h, 0.0h), half2(-1.5h, 0.0h),\n\
             half2(-2.0h, 0.0h), half2(-3.0h, 0.0h), half2(-4.0h, 0.0h), half2(-6.0h, 0.0h),\n\
             half2(0.0h, 0.5h), half2(0.5h, 0.5h), half2(1.0h, 0.5h), half2(1.5h, 0.5h),\n\
             half2(2.0h, 0.5h), half2(3.0h, 0.5h), half2(4.0h, 0.5h), half2(6.0h, 0.5h),\n\
             half2(-0.0h, 0.5h), half2(-0.5h, 0.5h), half2(-1.0h, 0.5h), half2(-1.5h, 0.5h),\n\
             half2(-2.0h, 0.5h), half2(-3.0h, 0.5h), half2(-4.0h, 0.5h), half2(-6.0h, 0.5h),\n\
             half2(0.0h, 1.0h), half2(0.5h, 1.0h), half2(1.0h, 1.0h), half2(1.5h, 1.0h),\n\
             half2(2.0h, 1.0h), half2(3.0h, 1.0h), half2(4.0h, 1.0h), half2(6.0h, 1.0h),\n\
             half2(-0.0h, 1.0h), half2(-0.5h, 1.0h), half2(-1.0h, 1.0h), half2(-1.5h, 1.0h),\n\
             half2(-2.0h, 1.0h), half2(-3.0h, 1.0h), half2(-4.0h, 1.0h), half2(-6.0h, 1.0h),\n\
             half2(0.0h, 1.5h), half2(0.5h, 1.5h), half2(1.0h, 1.5h), half2(1.5h, 1.5h),\n\
             half2(2.0h, 1.5h), half2(3.0h, 1.5h), half2(4.0h, 1.5h), half2(6.0h, 1.5h),\n\
             half2(-0.0h, 1.5h), half2(-0.5h, 1.5h), half2(-1.0h, 1.5h), half2(-1.5h, 1.5h),\n\
             half2(-2.0h, 1.5h), half2(-3.0h, 1.5h), half2(-4.0h, 1.5h), half2(-6.0h, 1.5h),\n\
             half2(0.0h, 2.0h), half2(0.5h, 2.0h), half2(1.0h, 2.0h), half2(1.5h, 2.0h),\n\
             half2(2.0h, 2.0h), half2(3.0h, 2.0h), half2(4.0h, 2.0h), half2(6.0h, 2.0h),\n\
             half2(-0.0h, 2.0h), half2(-0.5h, 2.0h), half2(-1.0h, 2.0h), half2(-1.5h, 2.0h),\n\
             half2(-2.0h, 2.0h), half2(-3.0h, 2.0h), half2(-4.0h, 2.0h), half2(-6.0h, 2.0h),\n\
             half2(0.0h, 3.0h), half2(0.5h, 3.0h), half2(1.0h, 3.0h), half2(1.5h, 3.0h),\n\
             half2(2.0h, 3.0h), half2(3.0h, 3.0h), half2(4.0h, 3.0h), half2(6.0h, 3.0h),\n\
             half2(-0.0h, 3.0h), half2(-0.5h, 3.0h), half2(-1.0h, 3.0h), half2(-1.5h, 3.0h),\n\
             half2(-2.0h, 3.0h), half2(-3.0h, 3.0h), half2(-4.0h, 3.0h), half2(-6.0h, 3.0h),\n\
             half2(0.0h, 4.0h), half2(0.5h, 4.0h), half2(1.0h, 4.0h), half2(1.5h, 4.0h),\n\
             half2(2.0h, 4.0h), half2(3.0h, 4.0h), half2(4.0h, 4.0h), half2(6.0h, 4.0h),\n\
             half2(-0.0h, 4.0h), half2(-0.5h, 4.0h), half2(-1.0h, 4.0h), half2(-1.5h, 4.0h),\n\
             half2(-2.0h, 4.0h), half2(-3.0h, 4.0h), half2(-4.0h, 4.0h), half2(-6.0h, 4.0h),\n\
             half2(0.0h, 6.0h), half2(0.5h, 6.0h), half2(1.0h, 6.0h), half2(1.5h, 6.0h),\n\
             half2(2.0h, 6.0h), half2(3.0h, 6.0h), half2(4.0h, 6.0h), half2(6.0h, 6.0h),\n\
             half2(-0.0h, 6.0h), half2(-0.5h, 6.0h), half2(-1.0h, 6.0h), half2(-1.5h, 6.0h),\n\
             half2(-2.0h, 6.0h), half2(-3.0h, 6.0h), half2(-4.0h, 6.0h), half2(-6.0h, 6.0h),\n\
             half2(0.0h, -0.0h), half2(0.5h, -0.0h), half2(1.0h, -0.0h), half2(1.5h, -0.0h),\n\
             half2(2.0h, -0.0h), half2(3.0h, -0.0h), half2(4.0h, -0.0h), half2(6.0h, -0.0h),\n\
             half2(-0.0h, -0.0h), half2(-0.5h, -0.0h), half2(-1.0h, -0.0h), half2(-1.5h, -0.0h),\n\
             half2(-2.0h, -0.0h), half2(-3.0h, -0.0h), half2(-4.0h, -0.0h), half2(-6.0h, -0.0h),\n\
             half2(0.0h, -0.5h), half2(0.5h, -0.5h), half2(1.0h, -0.5h), half2(1.5h, -0.5h),\n\
             half2(2.0h, -0.5h), half2(3.0h, -0.5h), half2(4.0h, -0.5h), half2(6.0h, -0.5h),\n\
             half2(-0.0h, -0.5h), half2(-0.5h, -0.5h), half2(-1.0h, -0.5h), half2(-1.5h, -0.5h),\n\
             half2(-2.0h, -0.5h), half2(-3.0h, -0.5h), half2(-4.0h, -0.5h), half2(-6.0h, -0.5h),\n\
             half2(0.0h, -1.0h), half2(0.5h, -1.0h), half2(1.0h, -1.0h), half2(1.5h, -1.0h),\n\
             half2(2.0h, -1.0h), half2(3.0h, -1.0h), half2(4.0h, -1.0h), half2(6.0h, -1.0h),\n\
             half2(-0.0h, -1.0h), half2(-0.5h, -1.0h), half2(-1.0h, -1.0h), half2(-1.5h, -1.0h),\n\
             half2(-2.0h, -1.0h), half2(-3.0h, -1.0h), half2(-4.0h, -1.0h), half2(-6.0h, -1.0h),\n\
             half2(0.0h, -1.5h), half2(0.5h, -1.5h), half2(1.0h, -1.5h), half2(1.5h, -1.5h),\n\
             half2(2.0h, -1.5h), half2(3.0h, -1.5h), half2(4.0h, -1.5h), half2(6.0h, -1.5h),\n\
             half2(-0.0h, -1.5h), half2(-0.5h, -1.5h), half2(-1.0h, -1.5h), half2(-1.5h, -1.5h),\n\
             half2(-2.0h, -1.5h), half2(-3.0h, -1.5h), half2(-4.0h, -1.5h), half2(-6.0h, -1.5h),\n\
             half2(0.0h, -2.0h), half2(0.5h, -2.0h), half2(1.0h, -2.0h), half2(1.5h, -2.0h),\n\
             half2(2.0h, -2.0h), half2(3.0h, -2.0h), half2(4.0h, -2.0h), half2(6.0h, -2.0h),\n\
             half2(-0.0h, -2.0h), half2(-0.5h, -2.0h), half2(-1.0h, -2.0h), half2(-1.5h, -2.0h),\n\
             half2(-2.0h, -2.0h), half2(-3.0h, -2.0h), half2(-4.0h, -2.0h), half2(-6.0h, -2.0h),\n\
             half2(0.0h, -3.0h), half2(0.5h, -3.0h), half2(1.0h, -3.0h), half2(1.5h, -3.0h),\n\
             half2(2.0h, -3.0h), half2(3.0h, -3.0h), half2(4.0h, -3.0h), half2(6.0h, -3.0h),\n\
             half2(-0.0h, -3.0h), half2(-0.5h, -3.0h), half2(-1.0h, -3.0h), half2(-1.5h, -3.0h),\n\
             half2(-2.0h, -3.0h), half2(-3.0h, -3.0h), half2(-4.0h, -3.0h), half2(-6.0h, -3.0h),\n\
             half2(0.0h, -4.0h), half2(0.5h, -4.0h), half2(1.0h, -4.0h), half2(1.5h, -4.0h),\n\
             half2(2.0h, -4.0h), half2(3.0h, -4.0h), half2(4.0h, -4.0h), half2(6.0h, -4.0h),\n\
             half2(-0.0h, -4.0h), half2(-0.5h, -4.0h), half2(-1.0h, -4.0h), half2(-1.5h, -4.0h),\n\
             half2(-2.0h, -4.0h), half2(-3.0h, -4.0h), half2(-4.0h, -4.0h), half2(-6.0h, -4.0h),\n\
             half2(0.0h, -6.0h), half2(0.5h, -6.0h), half2(1.0h, -6.0h), half2(1.5h, -6.0h),\n\
             half2(2.0h, -6.0h), half2(3.0h, -6.0h), half2(4.0h, -6.0h), half2(6.0h, -6.0h),\n\
             half2(-0.0h, -6.0h), half2(-0.5h, -6.0h), half2(-1.0h, -6.0h), half2(-1.5h, -6.0h),\n\
             half2(-2.0h, -6.0h), half2(-3.0h, -6.0h), half2(-4.0h, -6.0h), half2(-6.0h, -6.0h),\n\
         }};\n\
         \n\
         inline float dot32_nvfp4_h4(\n\
             half4 x0, half4 x1, half4 x2, half4 x3,\n\
             half4 x4, half4 x5, half4 x6, half4 x7,\n\
             uint4 wv, ushort sc_pair\n\
         ) {{\n\
             half d0 = dot(half4(E2M1_PAIR_H2[wv.x & 255u],        E2M1_PAIR_H2[(wv.x >> 8u) & 255u]), x0)\n\
                     + dot(half4(E2M1_PAIR_H2[(wv.x >> 16u) & 255u], E2M1_PAIR_H2[wv.x >> 24u]),       x1)\n\
                     + dot(half4(E2M1_PAIR_H2[wv.y & 255u],        E2M1_PAIR_H2[(wv.y >> 8u) & 255u]), x2)\n\
                     + dot(half4(E2M1_PAIR_H2[(wv.y >> 16u) & 255u], E2M1_PAIR_H2[wv.y >> 24u]),       x3);\n\
             half d1 = dot(half4(E2M1_PAIR_H2[wv.z & 255u],        E2M1_PAIR_H2[(wv.z >> 8u) & 255u]), x4)\n\
                     + dot(half4(E2M1_PAIR_H2[(wv.z >> 16u) & 255u], E2M1_PAIR_H2[wv.z >> 24u]),       x5)\n\
                     + dot(half4(E2M1_PAIR_H2[wv.w & 255u],        E2M1_PAIR_H2[(wv.w >> 8u) & 255u]), x6)\n\
                     + dot(half4(E2M1_PAIR_H2[(wv.w >> 16u) & 255u], E2M1_PAIR_H2[wv.w >> 24u]),       x7);\n\
             return fma(float(d1), E4M3_POS_F[(sc_pair >> 8u) & 0x7Fu], float(d0) * E4M3_POS_F[sc_pair & 0x7Fu]);\n\
         }}\n\
         \n\
         inline void unpack32_nvfp4_to_half4(threadgroup half4* sw4, uint4 wv, ushort sc_pair) {{\n\
             half2 s0 = half2(E4M3_POS_H[sc_pair & 0x7Fu]);\n\
             half2 s1 = half2(E4M3_POS_H[(sc_pair >> 8u) & 0x7Fu]);\n\
             sw4[0] = half4(E2M1_PAIR_H2[wv.x & 255u] * s0, E2M1_PAIR_H2[(wv.x >> 8u) & 255u] * s0);\n\
             sw4[1] = half4(E2M1_PAIR_H2[(wv.x >> 16u) & 255u] * s0, E2M1_PAIR_H2[wv.x >> 24u] * s0);\n\
             sw4[2] = half4(E2M1_PAIR_H2[wv.y & 255u] * s0, E2M1_PAIR_H2[(wv.y >> 8u) & 255u] * s0);\n\
             sw4[3] = half4(E2M1_PAIR_H2[(wv.y >> 16u) & 255u] * s0, E2M1_PAIR_H2[wv.y >> 24u] * s0);\n\
             sw4[4] = half4(E2M1_PAIR_H2[wv.z & 255u] * s1, E2M1_PAIR_H2[(wv.z >> 8u) & 255u] * s1);\n\
             sw4[5] = half4(E2M1_PAIR_H2[(wv.z >> 16u) & 255u] * s1, E2M1_PAIR_H2[wv.z >> 24u] * s1);\n\
             sw4[6] = half4(E2M1_PAIR_H2[wv.w & 255u] * s1, E2M1_PAIR_H2[(wv.w >> 8u) & 255u] * s1);\n\
             sw4[7] = half4(E2M1_PAIR_H2[(wv.w >> 16u) & 255u] * s1, E2M1_PAIR_H2[wv.w >> 24u] * s1);\n\
         }}\n\
         \n\
         inline uint float_to_ordered_u32(float f) {{\n\
             uint u = as_type<uint>(f);\n\
             return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);\n\
         }}\n\
         \n\
         inline int dot4_i8(int a, int b, int acc) {{\n\
             char4 va = as_type<char4>(a);\n\
             char4 vb = as_type<char4>(b);\n\
             return acc + int(va.x) * int(vb.x) + int(va.y) * int(vb.y)\n\
                        + int(va.z) * int(vb.z) + int(va.w) * int(vb.w);\n\
         }}\n\
         \n\
         inline float atomic_add_f32_tg(threadgroup atomic_uint* addr, float val) {{\n\
             uint expected = atomic_load_explicit(addr, memory_order_relaxed);\n\
             for (;;) {{\n\
                 float old_f = as_type<float>(expected);\n\
                 uint desired = as_type<uint>(old_f + val);\n\
                 if (atomic_compare_exchange_weak_explicit(\n\
                         addr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {{\n\
                     return old_f;\n\
                 }}\n\
             }}\n\
         }}\n\
         \n\
         inline float atomic_add_f32_dev(device atomic_uint* addr, float val) {{\n\
             uint expected = atomic_load_explicit(addr, memory_order_relaxed);\n\
             for (;;) {{\n\
                 float old_f = as_type<float>(expected);\n\
                 uint desired = as_type<uint>(old_f + val);\n\
                 if (atomic_compare_exchange_weak_explicit(\n\
                         addr, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {{\n\
                     return old_f;\n\
                 }}\n\
             }}\n\
         }}\n\
         \n\
         }} // namespace laminar_metal\n",
        program.name,
        program.body.kind_name(),
        program.description,
    );
}

pub(super) fn msl_load_fn(enc: QuantEncoding) -> &'static str {
    if matches!(enc, QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8) {
        "e4m3_to_f32"
    } else {
        "float"
    }
}

pub(super) fn msl_store_fn(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => "f32_to_fp8_e4m3_bits",
        QuantEncoding::Bf16 => "bfloat",
        QuantEncoding::F16 => "half",
        _ => "float",
    }
}

pub(super) fn msl_store_expr(enc: QuantEncoding, val: &str) -> String {
    match enc {
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => format!("f32_to_fp8_e4m3_bits({val})"),
        QuantEncoding::Int8 => format!("char(clamp(rint({val}), -127.0f, 127.0f))"),
        QuantEncoding::Bf16 => format!("bfloat({val})"),
        QuantEncoding::F16 => format!("half({val})"),
        _ => val.to_owned(),
    }
}

pub(super) fn msl_scalar_type(ty: &str) -> &str {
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
    params.push("uint3 ntg [[threadgroups_per_grid]]".to_owned());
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
    let _ = writeln!(
        out,
        "    (void)tgid; (void)ntg; (void)tid; (void)sg; (void)lane;"
    );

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
