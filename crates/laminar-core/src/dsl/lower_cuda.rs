//! CUDA C++ lowerer targeting NVIDIA Ada (`sm_89`) and Blackwell (`sm_120a`).
//!
//! Emits standalone, NVRTC/nvcc-compilable CUDA C++ matching Siphon's real hardware idioms:
//! - Ada `e2m1x2_to_f16x2_sm89` (`prmt.b32`) + `__hfma2` and Blackwell `cvt.rn.f16x2.e2m1x2`
//! - `createpolicy.fractional.L2::evict_first.b64` + `ld.global.L1::no_allocate.L2::cache_hint.v4.u32`
//!   (never `.nc` when PDL is active)
//! - Multi-stage `cp.async.cg.shared.global` SMEM pipelines and `mma.sync.aligned.m16n8k16` loops
//! - Branch-guarded `pdl_wait()` after read-only weight preloads, `pdl_trigger()` placement, and
//!   strict omission of `__restrict__` on all `ActivationIn`/`Scratch`/`State`/`Metadata` pointers
//!   whenever PDL is enabled.

use std::fmt::Write as _;

use crate::{
    dsl::{
        EmittedKernelSource,
        epilogue::{EpilogueContext, EpilogueRequirements, emit_cuda_epilogue},
        ext::{CustomKernelOp, InlineTarget},
        schedule::{
            KReductionOrder, L2Swizzle, LoadPolicy, MmaInst, PdlTrigger, ReduceScope, StagingMode,
            TargetArch, TileSchedule, WarpSpecialize,
        },
        spec::{ArgRole, HcInjectMode, KernelBody, KernelProgram, QuantEncoding},
    },
    graph::{PointwiseOp, PointwiseStep},
};

/// Canonical HINT4L / HINT4XL LUT tables and templated CUDA device helpers, lazily emitted
/// once per translation unit when any kernel references `siphon_hint4::`.
const HINT4_CUDA_PRELUDE: &str = include_str!("hint4_cuda_prelude.cuh");
/// Canonical Qwen 4 common math/PTX/quant helpers, lazily emitted once per translation unit
/// when any kernel references `siphon_qwen4`.
const QWEN4_COMMON_PRELUDE: &str = include_str!("qwen4_common_prelude.cuh");
/// Canonical Qwen 4 vision helpers, lazily emitted when any kernel references `siphon_qwen4_vision`.
const QWEN4_VISION_PRELUDE: &str = include_str!("qwen4_vision_prelude.cuh");
/// Canonical Qwen 4 grouped MoE templates, lazily emitted when any kernel references `siphon_qwen4_experts`.
const QWEN4_EXPERTS_PRELUDE: &str = include_str!("qwen4_experts_prelude.cuh");
/// Canonical Qwen 4 Hyper-Connection/PLE helpers, lazily emitted when any kernel references `siphon_qwen4_hc`.
const QWEN4_HC_PRELUDE: &str = include_str!("qwen4_hc_prelude.cuh");
/// Canonical Qwen 4 MoE/router/INT8 helpers, lazily emitted when any kernel references `siphon_qwen4_moe`.
const QWEN4_MOE_PRELUDE: &str = include_str!("qwen4_moe_prelude.cuh");
/// Canonical Qwen 4 Gated DeltaNet helpers, lazily emitted when any kernel references `siphon_qwen4_gdn`.
const QWEN4_GDN_PRELUDE: &str = include_str!("qwen4_gdn_prelude.cuh");
/// Canonical Qwen 4 MTP/DFlash/sampler helpers, lazily emitted when any kernel references `siphon_qwen4_mtp`.
const QWEN4_MTP_PRELUDE: &str = include_str!("qwen4_mtp_prelude.cuh");
/// Canonical Qwen 4 QSA attention/indexer helpers, lazily emitted when any kernel references `siphon_qwen4_qsa`.
const QWEN4_QSA_PRELUDE: &str = include_str!("qwen4_qsa_prelude.cuh");

fn program_uses_marker(program: &KernelProgram, marker: &str) -> bool {
    let KernelBody::Custom(custom) = &program.body else {
        return false;
    };
    custom.targets.values().any(|t| match t {
        InlineTarget::CudaPtx {
            helper_code,
            body_code,
            ..
        } => helper_code.contains(marker) || body_code.contains(marker),
        _ => false,
    })
}

fn emit_needed_preludes(out: &mut String, programs: &[KernelProgram]) {
    if programs
        .iter()
        .any(|p| program_uses_marker(p, "siphon_hint4::"))
    {
        out.push('\n');
        out.push_str(HINT4_CUDA_PRELUDE);
    }
    let uses_experts = programs
        .iter()
        .any(|p| program_uses_marker(p, "siphon_qwen4_experts"));
    let uses_hc = programs
        .iter()
        .any(|p| program_uses_marker(p, "siphon_qwen4_hc"));
    let uses_moe = programs
        .iter()
        .any(|p| program_uses_marker(p, "siphon_qwen4_moe"));
    let uses_gdn = programs
        .iter()
        .any(|p| program_uses_marker(p, "siphon_qwen4_gdn"));
    let uses_mtp = programs
        .iter()
        .any(|p| program_uses_marker(p, "siphon_qwen4_mtp"));
    let uses_qsa = programs
        .iter()
        .any(|p| program_uses_marker(p, "siphon_qwen4_qsa"));
    let uses_common = uses_experts
        || uses_hc
        || uses_moe
        || uses_gdn
        || uses_mtp
        || uses_qsa
        || programs.iter().any(|p| {
            program_uses_marker(p, "siphon_qwen4::") || program_uses_marker(p, "siphon_qwen4;")
        });
    if uses_common {
        out.push('\n');
        out.push_str(QWEN4_COMMON_PRELUDE);
    }
    if programs
        .iter()
        .any(|p| program_uses_marker(p, "siphon_qwen4_vision"))
    {
        out.push('\n');
        out.push_str(QWEN4_VISION_PRELUDE);
    }
    if uses_experts {
        out.push('\n');
        out.push_str(QWEN4_EXPERTS_PRELUDE);
    }
    if uses_hc {
        out.push('\n');
        out.push_str(QWEN4_HC_PRELUDE);
    }
    if uses_moe {
        out.push('\n');
        out.push_str(QWEN4_MOE_PRELUDE);
    }
    if uses_gdn {
        out.push('\n');
        out.push_str(QWEN4_GDN_PRELUDE);
    }
    if uses_mtp {
        out.push('\n');
        out.push_str(QWEN4_MTP_PRELUDE);
    }
    if uses_qsa {
        out.push('\n');
        out.push_str(QWEN4_QSA_PRELUDE);
    }

    // Emit any `.lam`-defined `prelude cuda <name>` blocks referenced via `uses <name>;` once per TU.
    let mut emitted_custom = std::collections::BTreeSet::new();
    for prog in programs {
        if let KernelBody::Custom(custom) = &prog.body {
            for name in &custom.uses_preludes {
                let qualified = format!("cuda::{name}");
                let resolved = custom
                    .preludes
                    .get(&qualified)
                    .or_else(|| custom.preludes.get(name));
                if let Some(code) = resolved
                    && emitted_custom.insert(name.clone())
                {
                    let _ = writeln!(out, "\n// --- Laminar prelude: {name} ---\n{code}");
                }
            }
            for (key, code) in &custom.preludes {
                let bare = if let Some(rest) = key.strip_prefix("cuda::") {
                    rest
                } else if key.contains("::") {
                    continue;
                } else {
                    key.as_str()
                };
                if emitted_custom.insert(bare.to_owned()) {
                    let _ = writeln!(out, "\n// --- Laminar prelude: {bare} ---\n{code}");
                }
            }
        }
    }
}

/// Lowers `program` into CUDA C++ for any CUDA `TargetArch` (`sm_75` through `sm_120a`).
pub fn emit_cuda(program: &KernelProgram, arch: TargetArch) -> anyhow::Result<EmittedKernelSource> {
    let sched = &program.schedule;
    let is_sm89 = !arch.has_hopper_isa();
    let pdl_enabled = sched.pdl.enabled && arch.has_hopper_isa();
    let smem_bytes = sched.estimate_smem_bytes(&program.body);
    let entry_symbol = cuda_entry_symbol(program);
    let arch_flag = arch.cuda_arch_flag().unwrap_or("sm_89");
    let sm_num = arch.cuda_sm_num().unwrap_or(89);

    let mut src = String::with_capacity(8192);
    emit_header(&mut src, program, arch, pdl_enabled);
    emit_needed_preludes(&mut src, std::slice::from_ref(program));
    let launch_grid = emit_cuda_body(&mut src, program, &entry_symbol, arch, is_sm89, pdl_enabled)?;
    emit_standalone_harness(&mut src, &entry_symbol);

    let mut compile_flags = vec![
        format!("--gpu-architecture={arch_flag}"),
        "--std=c++20".to_owned(),
        format!("-DSIPHON_SM89={}", u8::from(is_sm89)),
        format!("-DSIPHON_CUDA_SM={sm_num}"),
        "-Xptxas=-v".to_owned(),
    ];
    if let Some(max_reg) = sched.occupancy.max_registers {
        compile_flags.push(format!("--maxrregcount={max_reg}"));
    }

    Ok(EmittedKernelSource {
        program_name: program.name.clone(),
        arch,
        file_ext: arch.file_ext().to_owned(),
        entry_symbol,
        source: src,
        compile_flags,
        launch_grid,
        launch_block: [sched.block_threads, 1, 1],
        dynamic_smem_bytes: smem_bytes,
        pdl_safe: true,
    })
}

/// Emits multiple CUDA kernels into a single self-contained `.cu` translation unit with one
/// shared `siphon_dsl::` PTX prelude and per-kernel namespace isolation for helper symbols.
///
/// Each kernel is automatically adapted and validated for `arch` (`sm_75` through `sm_120a`).
/// All `extern "C" __global__` entry points keep their exact unmangled C symbol names.
///
/// # Errors
///
/// Returns an error if `programs` is empty, `arch` is not a CUDA target, or any program fails
/// validation or CUDA lowering.
pub fn emit_cuda_bundle(programs: &[KernelProgram], arch: TargetArch) -> anyhow::Result<String> {
    anyhow::ensure!(
        !programs.is_empty(),
        "emit_cuda_bundle requires at least one program"
    );
    anyhow::ensure!(
        arch.is_cuda(),
        "emit_cuda_bundle requires a CUDA target arch, got {arch}"
    );
    let is_sm89 = !arch.has_hopper_isa();

    let mut adapted = Vec::with_capacity(programs.len());
    for raw in programs {
        let p = raw.adapted_for(arch);
        p.validate(arch)?;
        adapted.push(p);
    }

    let any_pdl = arch.has_hopper_isa() && adapted.iter().any(|p| p.schedule.pdl.enabled);
    let mut out = String::with_capacity(programs.len() * 8192);
    emit_header(&mut out, &adapted[0], arch, any_pdl);
    emit_needed_preludes(&mut out, &adapted);

    for (idx, prog) in adapted.iter().enumerate() {
        let pdl_enabled = prog.schedule.pdl.enabled && arch.has_hopper_isa();
        let entry_symbol = cuda_entry_symbol(prog);
        let mut body = String::with_capacity(8192);
        emit_cuda_body(&mut body, prog, &entry_symbol, arch, is_sm89, pdl_enabled)?;
        let _ = writeln!(out, "\nnamespace laminar_k_{idx} {{");
        for line in body.lines() {
            if line.trim_start().starts_with("#include") {
                continue;
            }
            out.push_str(line);
            out.push('\n');
        }
        let _ = writeln!(out, "}} // namespace laminar_k_{idx}");
    }
    Ok(out)
}

fn cuda_entry_symbol(program: &KernelProgram) -> String {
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

#[expect(
    clippy::too_many_lines,
    reason = "Dispatches all KernelBody variants into CUDA codegen."
)]
fn emit_cuda_body(
    src: &mut String,
    program: &KernelProgram,
    entry_symbol: &str,
    arch: TargetArch,
    is_sm89: bool,
    pdl_enabled: bool,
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
            is_sm89,
            pdl_enabled,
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
            arch,
            is_sm89,
            pdl_enabled,
            req,
        ),
        KernelBody::RmsNorm {
            hidden,
            eps,
            one_plus_weight,
            residual_add,
            grouped,
            round_normed_bf16,
            ..
        } => emit_rms_norm(
            src,
            entry_symbol,
            *hidden,
            *eps,
            *one_plus_weight,
            *residual_add,
            *grouped,
            *round_normed_bf16,
            program,
            arch,
            pdl_enabled,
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
            is_sm89,
            pdl_enabled,
            req,
        ),
        KernelBody::MoeCombine {
            hidden,
            top_k,
            weight_enc,
            shared_gate,
        } => emit_moe_combine(
            src,
            entry_symbol,
            *hidden,
            *top_k,
            *weight_enc,
            *shared_gate,
            program,
            is_sm89,
            pdl_enabled,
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
            is_sm89,
            pdl_enabled,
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
            is_sm89,
            pdl_enabled,
            req,
        ),
        KernelBody::AttentionPrefill {
            head_dim,
            num_q_heads,
            num_kv_heads,
            sliding_window,
            logit_softcap,
            causal,
            save_lse,
            varlen,
            out_enc,
        } => {
            if *varlen {
                emit_attention_prefill_varlen(
                    src,
                    entry_symbol,
                    *head_dim,
                    *num_q_heads,
                    *num_kv_heads,
                    *sliding_window,
                    *logit_softcap,
                    *causal,
                    *save_lse,
                    *out_enc,
                    program,
                    is_sm89,
                    pdl_enabled,
                    req,
                )
            } else {
                emit_attention_prefill(
                    src,
                    entry_symbol,
                    *head_dim,
                    *num_q_heads,
                    *num_kv_heads,
                    *sliding_window,
                    *logit_softcap,
                    *causal,
                    *save_lse,
                    *out_enc,
                    program,
                    is_sm89,
                    pdl_enabled,
                    req,
                )
            }
        }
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
            is_sm89,
            pdl_enabled,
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
            is_sm89,
            pdl_enabled,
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
            is_sm89,
            pdl_enabled,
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
            is_sm89,
            pdl_enabled,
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
            is_sm89,
            pdl_enabled,
            req,
        ),
        KernelBody::CrossEntropyLoss {
            vocab_size,
            act_enc,
            backward,
        } => emit_cross_entropy_loss(
            src,
            entry_symbol,
            *vocab_size,
            *act_enc,
            *backward,
            program,
            pdl_enabled,
        ),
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
            pdl_enabled,
        ),
        KernelBody::SiluMulBwd { hidden, act_enc } => {
            emit_silu_mul_bwd(src, entry_symbol, *hidden, *act_enc, program, pdl_enabled)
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
            pdl_enabled,
        ),
        KernelBody::AttentionBwd {
            head_dim,
            num_q_heads,
            num_kv_heads,
            causal,
            sliding_window,
            act_enc,
            use_lse,
            varlen,
            out_enc,
        } => {
            if *varlen {
                emit_attention_bwd_varlen(
                    src,
                    entry_symbol,
                    *head_dim,
                    *num_q_heads,
                    *num_kv_heads,
                    *causal,
                    *sliding_window,
                    *act_enc,
                    *use_lse,
                    *out_enc,
                    program,
                    pdl_enabled,
                    req,
                )
            } else {
                emit_attention_bwd(
                    src,
                    entry_symbol,
                    *head_dim,
                    *num_q_heads,
                    *num_kv_heads,
                    *causal,
                    *sliding_window,
                    *act_enc,
                    *use_lse,
                    *out_enc,
                    program,
                    pdl_enabled,
                    req,
                )
            }
        }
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
            pdl_enabled,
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
            pdl_enabled,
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
            pdl_enabled,
        ),
        KernelBody::EmbedBwd {
            vocab_size,
            hidden,
            act_enc,
        } => emit_embed_bwd(
            src,
            entry_symbol,
            *vocab_size,
            *hidden,
            *act_enc,
            program,
            pdl_enabled,
        ),
        KernelBody::GradClipNorm {
            num_elems,
            max_norm,
            act_enc,
        } => emit_grad_clip_norm(
            src,
            entry_symbol,
            *num_elems,
            *max_norm,
            *act_enc,
            program,
            pdl_enabled,
        ),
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
            pdl_enabled,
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
            pdl_enabled,
        ),
        KernelBody::Softmax {
            cols,
            act_enc,
            backward,
        } => emit_softmax(
            src,
            entry_symbol,
            *cols,
            *act_enc,
            *backward,
            program,
            pdl_enabled,
        ),
        KernelBody::QuantizeMxfp8 { cols, act_enc } => {
            emit_quantize_mxfp8(src, entry_symbol, *cols, *act_enc, program, pdl_enabled)
        }
        KernelBody::HyperConnectionsMix {
            hidden,
            streams,
            is_down,
            eps,
            act_enc,
            inject_mode,
        } => emit_hyper_connections_mix_cuda(
            src,
            entry_symbol,
            *hidden,
            *streams,
            *is_down,
            *eps,
            *act_enc,
            *inject_mode,
            program,
            is_sm89,
            pdl_enabled,
        ),
        KernelBody::PleGatherAdd { hidden, act_enc } => {
            emit_ple_gather_add_cuda(src, entry_symbol, *hidden, *act_enc, program)
        }
        KernelBody::MoeRouter {
            num_experts,
            top_k,
            sigmoid_bias,
        } => emit_moe_router_cuda(
            src,
            entry_symbol,
            *num_experts,
            *top_k,
            *sigmoid_bias,
            program,
            is_sm89,
        ),
        KernelBody::ArgmaxPartials { block_threads } => emit_argmax_partials_cuda(
            src,
            entry_symbol,
            *block_threads,
            program,
            is_sm89,
            pdl_enabled,
        ),
        KernelBody::H256QuantB256f { cols, act_enc } => {
            emit_h256_quant_b256f_cuda(src, entry_symbol, *cols, *act_enc, program)
        }
        KernelBody::Hint4XlGemm {
            m,
            n,
            k,
            per_row,
            out_enc,
        } => emit_hint4xl_gemm_cuda(src, entry_symbol, *m, *n, *k, *per_row, *out_enc),
        KernelBody::Hint4XlMoe {
            hidden,
            intermediate,
            top_k,
            is_down,
            out_enc,
        } => emit_hint4xl_moe_cuda(
            src,
            entry_symbol,
            *hidden,
            *intermediate,
            *top_k,
            *is_down,
            *out_enc,
            program,
        ),
        KernelBody::TileProgram(tp) => super::lower_tile_cuda::emit_tile_program_cuda(
            src,
            entry_symbol,
            tp,
            program,
            arch,
            is_sm89,
            pdl_enabled,
        ),
        KernelBody::Custom(custom) => {
            if custom.resolve_target(arch).is_none()
                && let Some(fallback) = &custom.fallback_op
            {
                let mut fb_prog = program.clone();
                fb_prog.body = (**fallback).clone();
                emit_cuda_body(src, &fb_prog, entry_symbol, arch, is_sm89, pdl_enabled)?
            } else {
                emit_custom_cuda(
                    src,
                    entry_symbol,
                    custom,
                    program,
                    arch,
                    is_sm89,
                    pdl_enabled,
                    req,
                )?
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
        "siphon_kernel".to_owned()
    } else {
        out
    }
}

/// Formats a CUDA pointer parameter with strict PDL `__restrict__` hygiene.
fn ptr_param(ty: &str, name: &str, role: ArgRole, read_only: bool, pdl_enabled: bool) -> String {
    let cv = if read_only { "const " } else { "" };
    let restrict = if role.allows_cuda_restrict(pdl_enabled) {
        " __restrict__"
    } else {
        ""
    };
    format!("{cv}{ty}*{restrict} {name}")
}

fn cluster_attr(sched: &TileSchedule, is_sm89: bool) -> String {
    if is_sm89 {
        String::new()
    } else if let ReduceScope::Cluster { size } = sched.reduce_scope {
        if size > 8 {
            format!("SIPHON_CLUSTER16_DIMS({size}) ")
        } else {
            format!("SIPHON_CLUSTER_DIMS({size}) ")
        }
    } else {
        String::new()
    }
}

fn launch_bounds_attr(sched: &TileSchedule) -> String {
    if sched.occupancy.min_blocks_per_sm == 0 {
        String::new()
    } else {
        format!(
            "__launch_bounds__({}, {})",
            sched.block_threads, sched.occupancy.min_blocks_per_sm
        )
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits self-contained CUDA PTX helper prologue matching Siphon headers."
)]
fn emit_header(out: &mut String, program: &KernelProgram, arch: TargetArch, pdl_enabled: bool) {
    let is_sm89 = !arch.has_hopper_isa();
    let sm_num = arch.cuda_sm_num().unwrap_or(89);
    let _ = writeln!(
        out,
        "// Auto-generated by Siphon Tile-Schedule Kernel DSL\n\
         // Program: {} ({})\n\
         // Target:  {} | PDL: {} | LoadPolicy: {:?} | MMA: {:?}\n\
         // Description: {}\n\
         \n\
         #if !defined(SIPHON_CUDA_SM)\n\
         #if defined(__CUDA_ARCH__)\n\
         #define SIPHON_CUDA_SM (__CUDA_ARCH__ / 10)\n\
         #else\n\
         #define SIPHON_CUDA_SM {sm_num}\n\
         #endif\n\
         #endif\n\
         \n\
         #if !defined(SIPHON_SM89)\n\
         #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900\n\
         #define SIPHON_SM89 1\n\
         #else\n\
         #define SIPHON_SM89 {}\n\
         #endif\n\
         #endif\n\
         \n\
         #if defined(__CUDA_ARCH__)\n\
         #define SIPHON_HAS_AMPERE (__CUDA_ARCH__ >= 800)\n\
         #define SIPHON_HAS_FP8_MMA (__CUDA_ARCH__ >= 890)\n\
         #define SIPHON_HAS_HOPPER (__CUDA_ARCH__ >= 900)\n\
         #define SIPHON_HAS_WGMMA (__CUDA_ARCH__ == 900)\n\
         #define SIPHON_HAS_BLACKWELL_FP4 (__CUDA_ARCH__ >= 1200)\n\
         #else\n\
         #define SIPHON_HAS_AMPERE (SIPHON_CUDA_SM >= 80)\n\
         #define SIPHON_HAS_FP8_MMA (SIPHON_CUDA_SM >= 89)\n\
         #define SIPHON_HAS_HOPPER (SIPHON_CUDA_SM >= 90)\n\
         #define SIPHON_HAS_WGMMA (SIPHON_CUDA_SM == 90)\n\
         #define SIPHON_HAS_BLACKWELL_FP4 (SIPHON_CUDA_SM >= 120)\n\
         #endif\n\
         \n\
         #if SIPHON_SM89\n\
         #undef SIPHON_CLUSTER16\n\
         #define SIPHON_CLUSTER16 0\n\
         #elif !defined(SIPHON_CLUSTER16)\n\
         #define SIPHON_CLUSTER16 1\n\
         #endif\n\
         \n\
         #if SIPHON_SM89\n\
         #define SIPHON_CLUSTER_DIMS(x)\n\
         #else\n\
         #define SIPHON_CLUSTER_DIMS(x) __cluster_dims__(x, 1, 1)\n\
         #endif\n\
         \n\
         #if SIPHON_CLUSTER16\n\
         #define SIPHON_CLUSTER16_DIMS(x) __cluster_dims__(x, 1, 1)\n\
         #else\n\
         #define SIPHON_CLUSTER16_DIMS(x)\n\
         #endif\n\
         \n\
         #include <cuda_bf16.h>\n\
         #include <cuda_fp16.h>\n\
         #include <cuda_fp8.h>\n\
         #if !defined(__CUDACC_RTC__)\n\
         #include <cmath>\n\
         #include <cstdint>\n\
         #else\n\
         #if !defined(UINT8_MAX)\n\
         typedef signed char int8_t;\n\
         typedef unsigned char uint8_t;\n\
         typedef short int16_t;\n\
         typedef unsigned short uint16_t;\n\
         typedef int int32_t;\n\
         typedef unsigned int uint32_t;\n\
         typedef long long int64_t;\n\
         typedef unsigned long long uint64_t;\n\
         #endif\n\
         #endif\n\
         \n\
         namespace siphon_dsl {{\n\
         \n\
         __device__ __forceinline__ uint32_t smem_addr(const void* p) {{\n\
             return static_cast<uint32_t>(__cvta_generic_to_shared(p));\n\
         }}\n\
         \n\
         __device__ __forceinline__ void pdl_wait() {{\n\
         #if SIPHON_HAS_HOPPER\n\
             asm volatile(\"griddepcontrol.wait;\" ::: \"memory\");\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ void pdl_trigger() {{\n\
         #if SIPHON_HAS_HOPPER\n\
             asm volatile(\"griddepcontrol.launch_dependents;\" ::: \"memory\");\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint32_t cluster_cta_rank() {{\n\
         #if SIPHON_HAS_HOPPER\n\
             uint32_t r;\n\
             asm volatile(\"mov.u32 %0, %%cluster_ctarank;\" : \"=r\"(r));\n\
             return r;\n\
         #else\n\
             return 0u;\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ float ld_cluster_f32(uint32_t addr, uint32_t rank) {{\n\
         #if SIPHON_HAS_HOPPER\n\
             uint32_t remote;\n\
             float v;\n\
             asm volatile(\"mapa.shared::cluster.u32 %0, %1, %2;\" : \"=r\"(remote) : \"r\"(addr), \"r\"(rank));\n\
             asm volatile(\"ld.shared::cluster.f32 %0, [%1];\" : \"=f\"(v) : \"r\"(remote) : \"memory\");\n\
             return v;\n\
         #else\n\
             (void)addr;\n\
             (void)rank;\n\
             return 0.0f;\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ void cluster_barrier_arrive() {{\n\
         #if SIPHON_HAS_HOPPER\n\
             asm volatile(\"barrier.cluster.arrive.release.aligned;\" ::: \"memory\");\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ void cluster_barrier_wait() {{\n\
         #if SIPHON_HAS_HOPPER\n\
             asm volatile(\"barrier.cluster.wait.acquire.aligned;\" ::: \"memory\");\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint64_t evict_first_policy() {{\n\
         #if SIPHON_HAS_AMPERE\n\
             uint64_t policy;\n\
             asm volatile(\"createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\" : \"=l\"(policy));\n\
             return policy;\n\
         #else\n\
             return 0ull;\n\
         #endif\n\
         }}\n\
         \n\
         // Coherent L1-bypass + L2 evict-first vector load (never .nc when PDL is active).\n\
         __device__ __forceinline__ uint4 load_weight_evict(const uint4* p, uint64_t policy) {{\n\
             uint4 v;\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\"ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {{%0, %1, %2, %3}}, [%4], %5;\"\n\
                          : \"=r\"(v.x), \"=r\"(v.y), \"=r\"(v.z), \"=r\"(v.w)\n\
                          : \"l\"(p), \"l\"(policy));\n\
         #else\n\
             (void)policy;\n\
             asm volatile(\"ld.global.cs.v4.u32 {{%0, %1, %2, %3}}, [%4];\"\n\
                          : \"=r\"(v.x), \"=r\"(v.y), \"=r\"(v.z), \"=r\"(v.w)\n\
                          : \"l\"(p));\n\
         #endif\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint4 load_weight_evict_256b(const void* p, uint64_t policy) {{\n\
             uint4 v;\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\n\
                 \"ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {{%0, %1, %2, %3}}, [%4], %5;\"\n\
                 : \"=r\"(v.x), \"=r\"(v.y), \"=r\"(v.z), \"=r\"(v.w)\n\
                 : \"l\"(p), \"l\"(policy));\n\
         #else\n\
             (void)policy;\n\
             asm volatile(\"ld.global.cs.v4.u32 {{%0, %1, %2, %3}}, [%4];\"\n\
                          : \"=r\"(v.x), \"=r\"(v.y), \"=r\"(v.z), \"=r\"(v.w)\n\
                          : \"l\"(p));\n\
         #endif\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint2 load_weight_u2(const void* p) {{\n\
             uint2 v;\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\"ld.global.L1::no_allocate.v2.u32 {{%0, %1}}, [%2];\"\n\
                          : \"=r\"(v.x), \"=r\"(v.y)\n\
                          : \"l\"(p));\n\
         #else\n\
             asm volatile(\"ld.global.cs.v2.u32 {{%0, %1}}, [%2];\"\n\
                          : \"=r\"(v.x), \"=r\"(v.y)\n\
                          : \"l\"(p));\n\
         #endif\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint2 load_weight_u2_evict(const void* p, uint64_t policy) {{\n\
             uint2 v;\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\n\
                 \"ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {{%0, %1}}, [%2], %3;\"\n\
                 : \"=r\"(v.x), \"=r\"(v.y)\n\
                 : \"l\"(p), \"l\"(policy));\n\
         #else\n\
             (void)policy;\n\
             asm volatile(\"ld.global.cs.v2.u32 {{%0, %1}}, [%2];\"\n\
                          : \"=r\"(v.x), \"=r\"(v.y)\n\
                          : \"l\"(p));\n\
         #endif\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint4 load_weight_stream(const uint4* p) {{\n\
             uint4 v;\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\"ld.global.L1::no_allocate.v4.u32 {{%0, %1, %2, %3}}, [%4];\"\n\
                          : \"=r\"(v.x), \"=r\"(v.y), \"=r\"(v.z), \"=r\"(v.w)\n\
                          : \"l\"(p));\n\
         #else\n\
             asm volatile(\"ld.global.cs.v4.u32 {{%0, %1, %2, %3}}, [%4];\"\n\
                          : \"=r\"(v.x), \"=r\"(v.y), \"=r\"(v.z), \"=r\"(v.w)\n\
                          : \"l\"(p));\n\
         #endif\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint4 load_weight_ca(const uint4* p) {{\n\
             uint4 v;\n\
             asm volatile(\"ld.global.ca.v4.u32 {{%0, %1, %2, %3}}, [%4];\"\n\
                          : \"=r\"(v.x), \"=r\"(v.y), \"=r\"(v.z), \"=r\"(v.w)\n\
                          : \"l\"(p));\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint4 load_weight_u4(const void* p) {{\n\
             uint4 v;\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\"ld.global.L1::no_allocate.v4.u32 {{%0, %1, %2, %3}}, [%4];\"\n\
                          : \"=r\"(v.x), \"=r\"(v.y), \"=r\"(v.z), \"=r\"(v.w)\n\
                          : \"l\"(p));\n\
         #else\n\
             asm volatile(\"ld.global.cs.v4.u32 {{%0, %1, %2, %3}}, [%4];\"\n\
                          : \"=r\"(v.x), \"=r\"(v.y), \"=r\"(v.z), \"=r\"(v.w)\n\
                          : \"l\"(p));\n\
         #endif\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint4 load_weight_u4_evict(const void* p, uint64_t pol) {{\n\
             uint4 v;\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\n\
                 \"ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {{%0, %1, %2, %3}}, [%4], %5;\"\n\
                 : \"=r\"(v.x), \"=r\"(v.y), \"=r\"(v.z), \"=r\"(v.w)\n\
                 : \"l\"(p), \"l\"(pol));\n\
         #else\n\
             (void)pol;\n\
             asm volatile(\"ld.global.cs.v4.u32 {{%0, %1, %2, %3}}, [%4];\"\n\
                          : \"=r\"(v.x), \"=r\"(v.y), \"=r\"(v.z), \"=r\"(v.w)\n\
                          : \"l\"(p));\n\
         #endif\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint32_t pack_bf16x2_f32(float lo, float hi) {{\n\
             const uint16_t a = __bfloat16_as_ushort(__float2bfloat16_rn(lo));\n\
             const uint16_t b = __bfloat16_as_ushort(__float2bfloat16_rn(hi));\n\
             return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint2 load_global_ca_u2(const void* p) {{\n\
             uint2 v;\n\
             asm volatile(\"ld.global.ca.v2.u32 {{%0, %1}}, [%2];\"\n\
                          : \"=r\"(v.x), \"=r\"(v.y)\n\
                          : \"l\"(p));\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint32_t load_global_ca_u32(const void* p) {{\n\
             uint32_t v;\n\
             asm volatile(\"ld.global.ca.u32 %0, [%1];\" : \"=r\"(v) : \"l\"(p));\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint16_t load_global_ca_u16(const void* p) {{\n\
             uint16_t v;\n\
             asm volatile(\"ld.global.ca.u16 %0, [%1];\" : \"=h\"(v) : \"l\"(p));\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ float load_global_cg_f32(const float* p) {{\n\
             float v;\n\
             asm volatile(\"ld.global.cg.f32 %0, [%1];\" : \"=f\"(v) : \"l\"(p) : \"memory\");\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ void store_global_cg_f32(float* p, float v) {{\n\
             asm volatile(\"st.global.cg.f32 [%0], %1;\" :: \"l\"(p), \"f\"(v) : \"memory\");\n\
         }}\n\
         \n\
         __device__ __forceinline__ void cp_async16_cg(void* dst, const void* src) {{\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\" ::\"r\"(smem_addr(dst)), \"l\"(src)\n\
                          : \"memory\");\n\
         #else\n\
             *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ void cp_async16_cg_smem(uint32_t smem_dst, const void* src) {{\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\" ::\"r\"(smem_dst), \"l\"(src)\n\
                          : \"memory\");\n\
         #else\n\
             uint4 v = *reinterpret_cast<const uint4*>(src);\n\
             asm volatile(\"st.shared.v4.u32 [%0], {{%1, %2, %3, %4}};\" ::\"r\"(smem_dst), \"r\"(v.x), \"r\"(v.y), \"r\"(v.z), \"r\"(v.w) : \"memory\");\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ void cp_async8_ca_smem(uint32_t smem_dst, const void* src) {{\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\"cp.async.ca.shared.global [%0], [%1], 8;\" ::\"r\"(smem_dst), \"l\"(src)\n\
                          : \"memory\");\n\
         #else\n\
             uint2 v = *reinterpret_cast<const uint2*>(src);\n\
             asm volatile(\"st.shared.v2.u32 [%0], {{%1, %2}};\" ::\"r\"(smem_dst), \"r\"(v.x), \"r\"(v.y) : \"memory\");\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint32_t lds_u32_smem(uint32_t smem_src) {{\n\
             uint32_t v;\n\
             asm volatile(\"ld.shared.b32 %0, [%1];\" : \"=r\"(v) : \"r\"(smem_src));\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ void cp_async16_cg_evict(void* dst, const void* src, uint64_t policy) {{\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\"cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\"\n\
                          ::\"r\"(smem_addr(dst)), \"l\"(src), \"l\"(policy)\n\
                          : \"memory\");\n\
         #else\n\
             (void)policy;\n\
             *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ void cp_async16_cg_w(void* dst, const void* src, uint64_t policy) {{\n\
         #if SIPHON_SM89 && SIPHON_HAS_AMPERE\n\
             cp_async16_cg_evict(dst, src, policy);\n\
         #else\n\
             (void)policy;\n\
             cp_async16_cg(dst, src);\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {{\n\
             uint32_t r;\n\
             asm(\"prmt.b32 %0, %1, %2, %3;\" : \"=r\"(r) : \"r\"(a), \"r\"(b), \"r\"(sel));\n\
             return r;\n\
         }}\n\
         \n\
         // Transposes a 16-row x 8-col FP8 tile in-place across 4-lane quads (xor 4, xor 8) into\n\
         // mma.m16n8k32 fragment layout using only 2 shfl + 2 prmt: lane (g=lane>>2, q=lane&3)\n\
         // loads row r_t = q*4 + (g&3), cols (g&4)+0..3 and receives [M(q*4+0..3, g)].\n\
         __device__ __forceinline__ uint32_t transpose_fp8_8x16_frag(uint32_t v, int lane) {{\n\
             const int g_lo = (lane >> 2) & 3;\n\
             const uint32_t v1 = __shfl_xor_sync(0xffffffffu, v, 4);\n\
             const uint32_t t = (g_lo & 1) ? prmt_b32(v1, v, 0x7351u) : prmt_b32(v, v1, 0x6240u);\n\
             const uint32_t t2 = __shfl_xor_sync(0xffffffffu, t, 8);\n\
             return (g_lo & 2) ? prmt_b32(t2, t, 0x7632u) : prmt_b32(t, t2, 0x5410u);\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {{\n\
         #if SIPHON_HAS_AMPERE\n\
             __nv_bfloat162 ha = *reinterpret_cast<const __nv_bfloat162*>(&a);\n\
             __nv_bfloat162 hb = *reinterpret_cast<const __nv_bfloat162*>(&b);\n\
             __nv_bfloat162 hr = __hmul2(ha, hb);\n\
             return *reinterpret_cast<const uint32_t*>(&hr);\n\
         #else\n\
             float lo = __uint_as_float(a << 16) * __uint_as_float(b << 16);\n\
             float hi = __uint_as_float(a & 0xffff0000u) * __uint_as_float(b & 0xffff0000u);\n\
             uint32_t rlo = __float_as_uint(lo) >> 16;\n\
             uint32_t rhi = __float_as_uint(hi) & 0xffff0000u;\n\
             return rlo | rhi;\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t bits) {{\n\
         #if SIPHON_HAS_FP8_MMA\n\
             const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(\n\
                 static_cast<__nv_fp8x2_storage_t>(bits), __NV_E4M3);\n\
             return static_cast<uint32_t>(h.x) | (static_cast<uint32_t>(h.y) << 16);\n\
         #else\n\
             uint32_t p;\n\
             asm(\"prmt.b32 %0, %1, 0, 0x1404;\" : \"=r\"(p) : \"r\"(bits));\n\
             const uint32_t raw = (p & 0x80008000u) | ((p & 0x7f007f00u) >> 1);\n\
             const uint32_t scale256 = 0x5c005c00u;\n\
             const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&raw),\n\
                                       *reinterpret_cast<const __half2*>(&scale256));\n\
             return *reinterpret_cast<const uint32_t*>(&r);\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t bits) {{\n\
             const uint32_t u = e4m3x2_to_f16x2(bits);\n\
             const uint32_t scaled = ((u & 0x7fff7fffu) >> 3) | (u & 0x80008000u);\n\
             return bf16x2_mul(scaled, 0x77807780u);\n\
         }}\n\
         \n\
         __device__ __forceinline__ void e4m3x2_bf16_pairs(uint32_t bits, uint32_t& lo_pair, uint32_t& hi_pair) {{\n\
             const uint32_t bp = e4m3x2_to_bf16x2(bits);\n\
             const uint32_t lo = bp & 0xffffu;\n\
             const uint32_t hi = bp >> 16;\n\
             lo_pair = lo | (lo << 16);\n\
             hi_pair = hi | (hi << 16);\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint4 e2m1x8_to_bf16x8(uint32_t w) {{\n\
             const uint32_t mag = w & 0x77777777u;\n\
             const uint32_t up = w << 4;\n\
             const uint32_t sign0 = prmt_b32(up, w, 0xd9c8u) & 0x80808080u;\n\
             const uint32_t sign1 = prmt_b32(up, w, 0xfbeau) & 0x80808080u;\n\
             const uint32_t hi0 = prmt_b32(0x3f3f3f00u, 0x40404040u, mag) | sign0;\n\
             const uint32_t lo0 = prmt_b32(0xc0800000u, 0xc0804000u, mag);\n\
             const uint32_t hi1 = prmt_b32(0x3f3f3f00u, 0x40404040u, mag >> 16) | sign1;\n\
             const uint32_t lo1 = prmt_b32(0xc0800000u, 0xc0804000u, mag >> 16);\n\
             return make_uint4(\n\
                 prmt_b32(lo0, hi0, 0x5140u), prmt_b32(lo0, hi0, 0x7362u),\n\
                 prmt_b32(lo1, hi1, 0x5140u), prmt_b32(lo1, hi1, 0x7362u));\n\
         }}\n\
         \n\
         __device__ __forceinline__ float warp_reduce_max(float v) {{\n\
         #pragma unroll\n\
             for (int offset = 16; offset >= 1; offset >>= 1) {{\n\
                 v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));\n\
             }}\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ float block_sum_256(float v, float* smem) {{\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             const int warp = tid >> 5;\n\
             const int lane = tid & 31;\n\
         #pragma unroll\n\
             for (int offset = 16; offset >= 1; offset >>= 1) {{\n\
                 v += __shfl_xor_sync(0xffffffffu, v, offset);\n\
             }}\n\
             if (lane == 0) smem[warp] = v;\n\
             __syncthreads();\n\
             if (warp == 0) {{\n\
                 float t = (lane < 8) ? smem[lane] : 0.0f;\n\
         #pragma unroll\n\
                 for (int offset = 4; offset >= 1; offset >>= 1) {{\n\
                     t += __shfl_xor_sync(0xffffffffu, t, offset);\n\
                 }}\n\
                 if (lane == 0) smem[0] = t;\n\
             }}\n\
             __syncthreads();\n\
             const float res = smem[0];\n\
             __syncthreads();\n\
             return res;\n\
         }}\n\
         \n\
         __device__ __forceinline__ bool argmax_better(float a, int ia, float b, int ib) {{\n\
             const bool na = (a != a);\n\
             const bool nb = (b != b);\n\
             if (na || nb) {{\n\
                 if (na && nb) return ia < ib;\n\
                 return na;\n\
             }}\n\
             return (a > b) || (a == b && ia < ib);\n\
         }}\n\
         \n\
         __device__ __forceinline__ void cp_async_commit() {{\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n\
         #endif\n\
         }}\n\
         \n\
         template <int kPending>\n\
         __device__ __forceinline__ void cp_async_wait() {{\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\"cp.async.wait_group %0;\" ::\"n\"(kPending) : \"memory\");\n\
         #endif\n\
         }}\n\
         \n\
         // Ada/Ampere/Turing exact 1-instruction E2M1x2 -> F16x2 byte permute decoder (matches arch.cuh).\n\
         __device__ __forceinline__ uint32_t e2m1x2_to_f16x2_sm89(uint32_t byte) {{\n\
             const uint32_t select = ((byte & 0x7u) << 4) | ((byte & 0x70u) << 8);\n\
             uint32_t h;\n\
             asm(\"prmt.b32 %0, %1, %2, %3;\" : \"=r\"(h) : \"r\"(0x3e3c3800u), \"r\"(0x46444240u), \"r\"(select));\n\
             return h | ((byte & 0x8u) << 12) | ((byte & 0x80u) << 24);\n\
         }}\n\
         \n\
         __device__ __forceinline__ __half2 e2m1x2_to_half2(uint32_t byte) {{\n\
         #if !SIPHON_HAS_BLACKWELL_FP4\n\
             const uint32_t bits = e2m1x2_to_f16x2_sm89(byte);\n\
         #else\n\
             uint32_t bits;\n\
             asm(\"{{ .reg .b8 b0, b1, b2, b3; mov.b32 {{b0, b1, b2, b3}}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }}\" : \"=r\"(bits) : \"r\"(byte));\n\
         #endif\n\
             __half2_raw raw;\n\
             raw.x = static_cast<uint16_t>(bits & 0xffffu);\n\
             raw.y = static_cast<uint16_t>(bits >> 16);\n\
             return __half2(raw);\n\
         }}\n\
         \n\
         __device__ __forceinline__ float2 e2m1x2_to_float2(uint32_t byte) {{\n\
             return __half22float2(e2m1x2_to_half2(byte));\n\
         }}\n\
         \n\
         __device__ __forceinline__ float bf16_lo(uint32_t pair) {{ return __uint_as_float(pair << 16); }}\n\
         __device__ __forceinline__ float bf16_hi(uint32_t pair) {{ return __uint_as_float(pair & 0xffff0000u); }}\n\
         __device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {{ return __bfloat162float(x); }}\n\
         __device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {{ return __float2bfloat16_rn(x); }}\n\
         __device__ __forceinline__ float sigmoidf_fast(float x) {{ return 1.0f / (1.0f + expf(-x)); }}\n\
         __device__ __forceinline__ float ex2_approx_ftz(float x) {{\n\
             float r;\n\
             asm(\"ex2.approx.ftz.f32 %0, %1;\" : \"=f\"(r) : \"f\"(x));\n\
             return r;\n\
         }}\n\
         __device__ __forceinline__ float siluf(float x) {{ return x * sigmoidf_fast(x); }}\n\
         __device__ __forceinline__ float softplusf(float x) {{ return (x > 20.0f) ? x : log1pf(expf(x)); }}\n\
         \n\
         __device__ __forceinline__ uint16_t ld_global_cs_u16(const void* p) {{\n\
             uint16_t v;\n\
             asm volatile(\"ld.global.cs.u16 %0, [%1];\" : \"=h\"(v) : \"l\"(p));\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ void st_global_cs_u16(void* p, uint16_t v) {{\n\
             asm volatile(\"st.global.cs.u16 [%0], %1;\" : : \"l\"(p), \"h\"(v) : \"memory\");\n\
         }}\n\
         \n\
         __device__ __forceinline__ void st_global_cs_u4(void* p, uint4 v) {{\n\
             asm volatile(\"st.global.cs.v4.u32 [%0], {{%1, %2, %3, %4}};\" : : \"l\"(p), \"r\"(v.x), \"r\"(v.y), \"r\"(v.z), \"r\"(v.w) : \"memory\");\n\
         }}\n\
         \n\
         __device__ __forceinline__ void red_global_add_f32(float* p, float v) {{\n\
             asm volatile(\"red.global.add.f32 [%0], %1;\" : : \"l\"(p), \"f\"(v) : \"memory\");\n\
         }}\n\
         \n\
         __device__ __forceinline__ float2 e4m3x2_to_float2(uint32_t pair) {{\n\
             const uint32_t u = e4m3x2_to_f16x2(pair);\n\
             return __half22float2(*reinterpret_cast<const __half2*>(&u));\n\
         }}\n\
         \n\
         __device__ __forceinline__ void decode_e4m3x4(uint32_t w, float* dst) {{\n\
             const float2 a = e4m3x2_to_float2(w & 0xffffu);\n\
             const float2 b = e4m3x2_to_float2(w >> 16);\n\
             dst[0] = a.x; dst[1] = a.y; dst[2] = b.x; dst[3] = b.y;\n\
         }}\n\
         \n\
         __device__ __forceinline__ void decode_i8x4(uint32_t w, float* dst) {{\n\
             const int32_t s = static_cast<int32_t>(w);\n\
             dst[0] = static_cast<float>(static_cast<int8_t>(s & 0xff));\n\
             dst[1] = static_cast<float>(static_cast<int8_t>((s >> 8) & 0xff));\n\
             dst[2] = static_cast<float>(static_cast<int8_t>((s >> 16) & 0xff));\n\
             dst[3] = static_cast<float>(static_cast<int8_t>(s >> 24));\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint32_t pack_i8x4_f32(float a, float b, float c, float d) {{\n\
             const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(a, -127.0f), 127.0f)))));\n\
             const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(b, -127.0f), 127.0f)))));\n\
             const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(c, -127.0f), 127.0f)))));\n\
             const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(d, -127.0f), 127.0f)))));\n\
             return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);\n\
         }}\n\
         \n\
         __device__ __forceinline__ void decode_bf16x4(uint2 w, float* dst) {{\n\
             dst[0] = bf16_lo(w.x); dst[1] = bf16_hi(w.x);\n\
             dst[2] = bf16_lo(w.y); dst[3] = bf16_hi(w.y);\n\
         }}\n\
         \n\
         __device__ __forceinline__ void decode_f16x4(uint2 w, float* dst) {{\n\
             __half2_raw h0, h1;\n\
             h0.x = static_cast<uint16_t>(w.x & 0xffffu); h0.y = static_cast<uint16_t>(w.x >> 16);\n\
             h1.x = static_cast<uint16_t>(w.y & 0xffffu); h1.y = static_cast<uint16_t>(w.y >> 16);\n\
             const float2 a = __half22float2(__half2(h0));\n\
             const float2 b = __half22float2(__half2(h1));\n\
             dst[0] = a.x; dst[1] = a.y; dst[2] = b.x; dst[3] = b.y;\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint32_t e4m3x2_to_bf16x2_scaled(uint32_t pair, uint32_t scale_pair) {{\n\
             const uint32_t u = e4m3x2_to_f16x2(pair);\n\
             const uint32_t scaled = ((u & 0x7fff7fffu) >> 3) | (u & 0x80008000u);\n\
             return bf16x2_mul(scaled, scale_pair);\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint16_t pack_e4m3x2_f32(float a, float b) {{\n\
             return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));\n\
         }}\n\
         \n\
         __device__ __forceinline__ float2 unpack_e4m3x2_scaled(uint16_t raw, float s0, float s1) {{\n\
             const float2 v = e4m3x2_to_float2(static_cast<uint32_t>(raw));\n\
             return make_float2(v.x * s0, v.y * s1);\n\
         }}\n\
         \n\
         __device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], const void* p) {{\n\
             asm volatile(\"ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{%0,%1}}, [%2];\"\n\
                          : \"=r\"(r[0]), \"=r\"(r[1])\n\
                          : \"r\"(smem_addr(p)));\n\
         }}\n\
         \n\
         __device__ __forceinline__ void ldmatrix_x2_smem(uint32_t (&r)[2], uint32_t smem_src) {{\n\
             asm volatile(\"ldmatrix.sync.aligned.m8n8.x2.shared.b16 {{%0,%1}}, [%2];\"\n\
                          : \"=r\"(r[0]), \"=r\"(r[1])\n\
                          : \"r\"(smem_src));\n\
         }}\n\
         \n\
         __device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {{\n\
             asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%0,%1,%2,%3}}, [%4];\"\n\
                          : \"=r\"(r[0]), \"=r\"(r[1]), \"=r\"(r[2]), \"=r\"(r[3])\n\
                          : \"r\"(smem_addr(p)));\n\
         }}\n\
         \n\
         __device__ __forceinline__ void ldmatrix_x4_smem(uint32_t (&r)[4], uint32_t smem_src) {{\n\
             asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%0,%1,%2,%3}}, [%4];\"\n\
                          : \"=r\"(r[0]), \"=r\"(r[1]), \"=r\"(r[2]), \"=r\"(r[3])\n\
                          : \"r\"(smem_src));\n\
         }}\n\
         \n\
         __device__ __forceinline__ void ldmatrix_x2_trans(uint32_t (&r)[2], const void* p) {{\n\
             asm volatile(\"ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {{%0,%1}}, [%2];\"\n\
                          : \"=r\"(r[0]), \"=r\"(r[1])\n\
                          : \"r\"(smem_addr(p)));\n\
         }}\n\
         \n\
         __device__ __forceinline__ void ldmatrix_x2_trans_smem(uint32_t (&r)[2], uint32_t smem_src) {{\n\
             asm volatile(\"ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {{%0,%1}}, [%2];\"\n\
                          : \"=r\"(r[0]), \"=r\"(r[1])\n\
                          : \"r\"(smem_src));\n\
         }}\n\
         \n\
         __device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* p) {{\n\
             asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%0,%1,%2,%3}}, [%4];\"\n\
                          : \"=r\"(r[0]), \"=r\"(r[1]), \"=r\"(r[2]), \"=r\"(r[3])\n\
                          : \"r\"(smem_addr(p)));\n\
         }}\n\
         \n\
         __device__ __forceinline__ void ldmatrix_x4_trans_smem(uint32_t (&r)[4], uint32_t smem_src) {{\n\
             asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%0,%1,%2,%3}}, [%4];\"\n\
                          : \"=r\"(r[0]), \"=r\"(r[1]), \"=r\"(r[2]), \"=r\"(r[3])\n\
                          : \"r\"(smem_src));\n\
         }}\n\
         \n\
         // Exact 4-way ILP 16-element E2M1 x BF16 dot product matching qwen4.cu bit-for-bit.\n\
         __device__ __forceinline__ float dot16_e2m1_bf16(\n\
             const uint32_t* x_bf16x2, const uint32_t w0, const uint32_t w1) {{\n\
             const uint4 x0 = reinterpret_cast<const uint4*>(x_bf16x2)[0];\n\
             const uint4 x1 = reinterpret_cast<const uint4*>(x_bf16x2)[1];\n\
             const float2 w00 = e2m1x2_to_float2(w0 & 0xffu);\n\
             const float2 w01 = e2m1x2_to_float2((w0 >> 8) & 0xffu);\n\
             const float2 w02 = e2m1x2_to_float2((w0 >> 16) & 0xffu);\n\
             const float2 w03 = e2m1x2_to_float2(w0 >> 24);\n\
             const float2 w10 = e2m1x2_to_float2(w1 & 0xffu);\n\
             const float2 w11 = e2m1x2_to_float2((w1 >> 8) & 0xffu);\n\
             const float2 w12 = e2m1x2_to_float2((w1 >> 16) & 0xffu);\n\
             const float2 w13 = e2m1x2_to_float2(w1 >> 24);\n\
             float a0 = fmaf(bf16_lo(x0.x), w00.x, 0.0f);\n\
             float a1 = fmaf(bf16_hi(x0.x), w00.y, 0.0f);\n\
             float a2 = fmaf(bf16_lo(x0.y), w01.x, 0.0f);\n\
             float a3 = fmaf(bf16_hi(x0.y), w01.y, 0.0f);\n\
             a0 = fmaf(bf16_lo(x0.z), w02.x, a0);\n\
             a1 = fmaf(bf16_hi(x0.z), w02.y, a1);\n\
             a2 = fmaf(bf16_lo(x0.w), w03.x, a2);\n\
             a3 = fmaf(bf16_hi(x0.w), w03.y, a3);\n\
             a0 = fmaf(bf16_lo(x1.x), w10.x, a0);\n\
             a1 = fmaf(bf16_hi(x1.x), w10.y, a1);\n\
             a2 = fmaf(bf16_lo(x1.y), w11.x, a2);\n\
             a3 = fmaf(bf16_hi(x1.y), w11.y, a3);\n\
             a0 = fmaf(bf16_lo(x1.z), w12.x, a0);\n\
             a1 = fmaf(bf16_hi(x1.z), w12.y, a1);\n\
             a2 = fmaf(bf16_lo(x1.w), w13.x, a2);\n\
             a3 = fmaf(bf16_hi(x1.w), w13.y, a3);\n\
             return (a0 + a1) + (a2 + a3);\n\
         }}\n\
         \n\
         __device__ __forceinline__ __half2 dot8_e2m1_h2(\n\
             const uint32_t wd, const __half2 x0, const __half2 x1, const __half2 x2, const __half2 x3) {{\n\
             __half2 acc = __hmul2(e2m1x2_to_half2(wd & 0xffu), x0);\n\
             acc = __hfma2(e2m1x2_to_half2((wd >> 8) & 0xffu), x1, acc);\n\
             acc = __hfma2(e2m1x2_to_half2((wd >> 16) & 0xffu), x2, acc);\n\
             acc = __hfma2(e2m1x2_to_half2(wd >> 24), x3, acc);\n\
             return acc;\n\
         }}\n\
         \n\
         __device__ __forceinline__ __half2 dot8_q4_h2(\n\
             const uint32_t wd, const __half2 x0, const __half2 x1, const __half2 x2, const __half2 x3) {{\n\
             const __half2 bias = __float2half2_rn(-1032.0f);\n\
             const uint32_t p0 = ((wd & 0x0000000fu) | ((wd & 0x000000f0u) << 12)) | 0x64006400u;\n\
             const uint32_t p1 = (((wd >> 8) & 0x0000000fu) | (((wd >> 8) & 0x000000f0u) << 12)) | 0x64006400u;\n\
             const uint32_t p2 = (((wd >> 16) & 0x0000000fu) | (((wd >> 16) & 0x000000f0u) << 12)) | 0x64006400u;\n\
             const uint32_t p3 = (((wd >> 24) & 0x0000000fu) | (((wd >> 24) & 0x000000f0u) << 12)) | 0x64006400u;\n\
             __half2 acc = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p0), bias), x0);\n\
             acc = __hfma2(__hadd2(*reinterpret_cast<const __half2*>(&p1), bias), x1, acc);\n\
             acc = __hfma2(__hadd2(*reinterpret_cast<const __half2*>(&p2), bias), x2, acc);\n\
             acc = __hfma2(__hadd2(*reinterpret_cast<const __half2*>(&p3), bias), x3, acc);\n\
             return acc;\n\
         }}\n\
         \n\
         __device__ __forceinline__ float dot8_q4_f4(\n\
             const uint32_t wd, const float4 x0, const float4 x1) {{\n\
             float a = fmaf(static_cast<float>(wd & 0xfu), x0.x, 0.0f);\n\
             float b = fmaf(static_cast<float>((wd >> 4) & 0xfu), x0.y, 0.0f);\n\
             a = fmaf(static_cast<float>((wd >> 8) & 0xfu), x0.z, a);\n\
             b = fmaf(static_cast<float>((wd >> 12) & 0xfu), x0.w, b);\n\
             a = fmaf(static_cast<float>((wd >> 16) & 0xfu), x1.x, a);\n\
             b = fmaf(static_cast<float>((wd >> 20) & 0xfu), x1.y, b);\n\
             a = fmaf(static_cast<float>((wd >> 24) & 0xfu), x1.z, a);\n\
             b = fmaf(static_cast<float>(wd >> 28), x1.w, b);\n\
             return a + b;\n\
         }}\n\
         \n\
         __device__ __forceinline__ float dot4_e4m3_f4(const uint32_t wd, const float4 xv) {{\n\
             const float2 w0 = e4m3x2_to_float2(wd & 0xffffu);\n\
             const float2 w1 = e4m3x2_to_float2(wd >> 16);\n\
             return fmaf(w0.x, xv.x, fmaf(w0.y, xv.y, fmaf(w1.x, xv.z, w1.y * xv.w)));\n\
         }}\n\
         \n\
         __device__ __forceinline__ int32_t dot16_i8_dp4a(const uint4 wv, const uint4 xv, int32_t acc) {{\n\
             acc = __dp4a(static_cast<int>(wv.x), static_cast<int>(xv.x), acc);\n\
             acc = __dp4a(static_cast<int>(wv.y), static_cast<int>(xv.y), acc);\n\
             acc = __dp4a(static_cast<int>(wv.z), static_cast<int>(xv.z), acc);\n\
             acc = __dp4a(static_cast<int>(wv.w), static_cast<int>(xv.w), acc);\n\
             return acc;\n\
         }}\n\
         \n\
         __device__ __forceinline__ float dot4_i8_f4(const uint32_t wd, const float4 xv) {{\n\
             const int32_t s = static_cast<int32_t>(wd);\n\
             const float w0 = static_cast<float>(static_cast<int8_t>(s & 0xff));\n\
             const float w1 = static_cast<float>(static_cast<int8_t>((s >> 8) & 0xff));\n\
             const float w2 = static_cast<float>(static_cast<int8_t>((s >> 16) & 0xff));\n\
             const float w3 = static_cast<float>(static_cast<int8_t>(s >> 24));\n\
             return fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, w3 * xv.w)));\n\
         }}\n\
         \n\
         __device__ __forceinline__ float e4m3_to_f32(uint8_t bits) {{\n\
         #if SIPHON_HAS_FP8_MMA\n\
             const __half_raw h = __nv_cvt_fp8_to_halfraw(bits, __NV_E4M3);\n\
             return __half2float(__half(h));\n\
         #else\n\
             const uint16_t raw = static_cast<uint16_t>((static_cast<uint32_t>(bits & 0x80u) << 8) |\n\
                                                        (static_cast<uint32_t>(bits & 0x7fu) << 7));\n\
             return __half2float(__ushort_as_half(raw)) * 256.0f;\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ float ue8m0_to_f32(uint8_t bits) {{\n\
             return __uint_as_float(bits == 0u ? 0x00400000u : (static_cast<uint32_t>(bits) << 23));\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint8_t amax_to_ue8m0(float amax) {{\n\
             float scaled = fmaxf(amax / 448.0f, 1.17549435e-38f);\n\
             uint32_t bits = __float_as_uint(scaled);\n\
             uint32_t exp_u = (bits >> 23) & 0xffu;\n\
             if ((bits & 0x7fffffu) != 0u && exp_u < 254u) {{\n\
                 exp_u += 1u;\n\
             }}\n\
             return static_cast<uint8_t>(exp_u);\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint8_t f32_to_fp8_e4m3_bits(float v) {{\n\
             return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint8_t f32_to_e2m1_nibble(float v) {{\n\
             uint8_t sign = v < 0.0f ? 8u : 0u;\n\
             float a = fminf(fabsf(v), 6.0f);\n\
             uint8_t code = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :\n\
                            (a < 1.75f) ? 3u : (a < 2.50f) ? 4u : (a < 3.50f) ? 5u :\n\
                            (a < 5.00f) ? 6u : 7u;\n\
             return static_cast<uint8_t>(sign | code);\n\
         }}\n\
         \n\
         __device__ __forceinline__ void mma_f16_m16n8k8_f32(\n\
             float* c, uint32_t a0, uint32_t a1, uint32_t b0) {{\n\
             asm volatile(\n\
                 \"mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {{%0, %1, %2, %3}}, \"\n\
                 \"{{%4, %5}}, {{%6}}, {{%0, %1, %2, %3}};\"\n\
                 : \"+f\"(c[0]), \"+f\"(c[1]), \"+f\"(c[2]), \"+f\"(c[3])\n\
                 : \"r\"(a0), \"r\"(a1), \"r\"(b0));\n\
         }}\n\
         \n\
         __device__ __forceinline__ void mma_f16_m16n8k8_f16(\n\
             uint32_t* c, uint32_t a0, uint32_t a1, uint32_t b0) {{\n\
             asm volatile(\n\
                 \"mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {{%0, %1}}, \"\n\
                 \"{{%2, %3}}, {{%4}}, {{%0, %1}};\"\n\
                 : \"+r\"(c[0]), \"+r\"(c[1])\n\
                 : \"r\"(a0), \"r\"(a1), \"r\"(b0));\n\
         }}\n\
         \n\
         __device__ __forceinline__ void mma_int8_m8n8k16(\n\
             int32_t* c, uint32_t a0, uint32_t b0) {{\n\
             asm volatile(\n\
                 \"mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {{%0, %1}}, \"\n\
                 \"{{%2}}, {{%3}}, {{%0, %1}};\"\n\
                 : \"+r\"(c[0]), \"+r\"(c[1])\n\
                 : \"r\"(a0), \"r\"(b0));\n\
         }}\n\
         \n\
         __device__ __forceinline__ void mma_bf16_m16n8k16(\n\
             float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {{\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\n\
                 \"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {{%0, %1, %2, %3}}, \"\n\
                 \"{{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\"\n\
                 : \"+f\"(c[0]), \"+f\"(c[1]), \"+f\"(c[2]), \"+f\"(c[3])\n\
                 : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));\n\
         #else\n\
             (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ void mma_f16_m16n8k16(\n\
             float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {{\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\n\
                 \"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {{%0, %1, %2, %3}}, \"\n\
                 \"{{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\"\n\
                 : \"+f\"(c[0]), \"+f\"(c[1]), \"+f\"(c[2]), \"+f\"(c[3])\n\
                 : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));\n\
         #else\n\
             mma_f16_m16n8k8_f32(c, a0, a1, b0);\n\
             mma_f16_m16n8k8_f32(c, a2, a3, b1);\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ void mma_f16_m16n8k16_f16(\n\
             uint32_t* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {{\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\n\
                 \"mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{%0, %1}}, \"\n\
                 \"{{%2, %3, %4, %5}}, {{%6, %7}}, {{%0, %1}};\"\n\
                 : \"+r\"(c[0]), \"+r\"(c[1])\n\
                 : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));\n\
         #else\n\
             mma_f16_m16n8k8_f16(c, a0, a1, b0);\n\
             mma_f16_m16n8k8_f16(c, a2, a3, b1);\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ void mma_fp8_m16n8k32(\n\
             float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {{\n\
         #if SIPHON_HAS_FP8_MMA\n\
             asm volatile(\n\
                 \"mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {{%0, %1, %2, %3}}, \"\n\
                 \"{{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\"\n\
                 : \"+f\"(c[0]), \"+f\"(c[1]), \"+f\"(c[2]), \"+f\"(c[3])\n\
                 : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));\n\
         #else\n\
             (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ void mma_fp8_m16n8k32_f16(\n\
             uint32_t* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {{\n\
         #if SIPHON_HAS_FP8_MMA\n\
             asm volatile(\n\
                 \"mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {{%0, %1}}, \"\n\
                 \"{{%2, %3, %4, %5}}, {{%6, %7}}, {{%0, %1}};\"\n\
                 : \"+r\"(c[0]), \"+r\"(c[1])\n\
                 : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));\n\
         #else\n\
             (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ void mma_int8_m16n8k32(\n\
             int32_t* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {{\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\n\
                 \"mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {{%0, %1, %2, %3}}, \"\n\
                 \"{{%4, %5, %6, %7}}, {{%8, %9}}, {{%0, %1, %2, %3}};\"\n\
                 : \"+r\"(c[0]), \"+r\"(c[1]), \"+r\"(c[2]), \"+r\"(c[3])\n\
                 : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));\n\
         #else\n\
             (void)c; (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;\n\
         #endif\n\
         }}\n\
         \n\
         // Hopper sm_90a warpgroup asynchronous MMA (WGMMA) helpers (128B swizzle K-major).\n\
         __device__ __forceinline__ uint64_t make_wgmma_desc_sw128(uint32_t smem_ptr, uint32_t sbo_bytes) {{\n\
             uint64_t desc = 0ull;\n\
             desc |= static_cast<uint64_t>((smem_ptr & 0x3ffffu) >> 4);\n\
             desc |= static_cast<uint64_t>(1ull) << 16;\n\
             desc |= static_cast<uint64_t>((sbo_bytes & 0x3ffffu) >> 4) << 32;\n\
             desc |= (1ull << 62);\n\
             return desc;\n\
         }}\n\
         \n\
         __device__ __forceinline__ void wgmma_fence() {{\n\
         #if SIPHON_HAS_WGMMA\n\
             asm volatile(\"wgmma.fence.sync.aligned;\\n\" ::: \"memory\");\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ void wgmma_commit_group() {{\n\
         #if SIPHON_HAS_WGMMA\n\
             asm volatile(\"wgmma.commit_group.sync.aligned;\\n\" ::: \"memory\");\n\
         #endif\n\
         }}\n\
         \n\
         template <int kN>\n\
         __device__ __forceinline__ void wgmma_wait_group() {{\n\
         #if SIPHON_HAS_WGMMA\n\
             asm volatile(\"wgmma.wait_group.sync.aligned %0;\\n\" :: \"n\"(kN) : \"memory\");\n\
         #endif\n\
         }}\n\
         \n\
         // Blackwell sm_120a block-scaled MXFP8 MMA (M=16, N=8, K=32, 1x UE8M0 scales) with Ada/Hopper FP8 TC fallback.\n\
        __device__ __forceinline__ void mma_mxf8_m16n8k32(\n\
            float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,\n\
            uint32_t scale_a, uint32_t scale_b) {{\n\
        #if SIPHON_HAS_BLACKWELL_FP4\n\
            asm volatile(\n\
                \"mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.\"\n\
                \"e4m3.f32.ue8m0 {{%0,%1,%2,%3}}, {{%4,%5,%6,%7}}, {{%8,%9}}, {{%0,%1,%2,%3}}, {{%10}}, {{%11,%12}}, \"\n\
                \"{{%13}}, {{%14,%15}};\"\n\
                : \"+f\"(c[0]), \"+f\"(c[1]), \"+f\"(c[2]), \"+f\"(c[3])\n\
                : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"r\"(b0), \"r\"(b1),\n\
                  \"r\"(scale_a), \"h\"(static_cast<uint16_t>(0)), \"h\"(static_cast<uint16_t>(0)),\n\
                  \"r\"(scale_b), \"h\"(static_cast<uint16_t>(0)), \"h\"(static_cast<uint16_t>(0)));\n\
        #else\n\
            float tmp[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n\
            mma_fp8_m16n8k32(tmp, a[0], a[1], a[2], a[3], b0, b1);\n\
            const int lane = static_cast<int>(threadIdx.x) & 31;\n\
            const int qbase = lane & ~3;\n\
            const int c0 = (lane & 3) * 2;\n\
            const float sa0 = ue8m0_to_f32(static_cast<uint8_t>(__shfl_sync(0xffffffffu, scale_a, qbase) & 0xffu));\n\
            const float sa1 = ue8m0_to_f32(static_cast<uint8_t>(__shfl_sync(0xffffffffu, scale_a, qbase | 1) & 0xffu));\n\
            const float sb0 = ue8m0_to_f32(static_cast<uint8_t>(__shfl_sync(0xffffffffu, scale_b, c0 * 4) & 0xffu));\n\
            const float sb1 = ue8m0_to_f32(static_cast<uint8_t>(__shfl_sync(0xffffffffu, scale_b, (c0 + 1) * 4) & 0xffu));\n\
            c[0] = fmaf(tmp[0], sa0 * sb0, c[0]);\n\
            c[1] = fmaf(tmp[1], sa0 * sb1, c[1]);\n\
            c[2] = fmaf(tmp[2], sa1 * sb0, c[2]);\n\
            c[3] = fmaf(tmp[3], sa1 * sb1, c[3]);\n\
        #endif\n\
        }}\n\
        \n\
        // Blackwell sm_120a block-scaled NVFP4 MMA (M=16, N=8, K=64, 4x UE4M3 scales) with Ada/Hopper fallback.\n\
         __device__ __forceinline__ void mma_mxf4nvf4_m16n8k64(\n\
             float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1,\n\
             uint32_t scale_a, uint32_t scale_b) {{\n\
         #if SIPHON_HAS_BLACKWELL_FP4\n\
             asm volatile(\n\
                 \"mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.\"\n\
                 \"e2m1.f32.ue4m3 {{%0,%1,%2,%3}}, {{%4,%5,%6,%7}}, {{%8,%9}}, {{%0,%1,%2,%3}}, {{%10}}, {{%11,%12}}, \"\n\
                 \"{{%13}}, {{%14,%15}};\"\n\
                 : \"+f\"(c[0]), \"+f\"(c[1]), \"+f\"(c[2]), \"+f\"(c[3])\n\
                 : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"r\"(b0), \"r\"(b1),\n\
                   \"r\"(scale_a), \"h\"(static_cast<uint16_t>(0)), \"h\"(static_cast<uint16_t>(0)),\n\
                   \"r\"(scale_b), \"h\"(static_cast<uint16_t>(0)), \"h\"(static_cast<uint16_t>(0)));\n\
         #else\n\
             const float sa = e4m3_to_f32(static_cast<uint8_t>(scale_a & 0xffu));\n\
             const float sb = e4m3_to_f32(static_cast<uint8_t>(scale_b & 0xffu));\n\
             const float sc = sa * sb;\n\
             const uint32_t bw[2] = {{b0, b1}};\n\
             #pragma unroll\n\
             for (int ri = 0; ri < 2; ++ri) {{\n\
                 const uint32_t aw0 = a[ri * 2];\n\
                 const uint32_t aw1 = a[ri * 2 + 1];\n\
                 #pragma unroll\n\
                 for (int ci = 0; ci < 2; ++ci) {{\n\
                     __half2 acc_h = __float2half2_rn(0.0f);\n\
                     const uint32_t bword = bw[ci];\n\
                     #pragma unroll\n\
                     for (int bi = 0; bi < 4; ++bi) {{\n\
                         const __half2 ah0 = e2m1x2_to_half2((aw0 >> (bi * 8)) & 0xffu);\n\
                         const __half2 ah1 = e2m1x2_to_half2((aw1 >> (bi * 8)) & 0xffu);\n\
                         const __half2 bh = e2m1x2_to_half2((bword >> (bi * 8)) & 0xffu);\n\
                         acc_h = __hfma2(ah0, bh, acc_h);\n\
                         acc_h = __hfma2(ah1, bh, acc_h);\n\
                     }}\n\
                     c[ri * 2 + ci] = fmaf(sc, __low2float(acc_h) + __high2float(acc_h), c[ri * 2 + ci]);\n\
                 }}\n\
             }}\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ float warp_reduce_sum(float v) {{\n\
         #pragma unroll\n\
             for (int offset = 16; offset >= 1; offset >>= 1) {{\n\
                 v += __shfl_xor_sync(0xffffffffu, v, offset);\n\
             }}\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ float load_act_f32(const __nv_bfloat16* p, int i) {{ return __bfloat162float(p[i]); }}\n\
         __device__ __forceinline__ float load_act_f32(const __half* p, int i) {{ return __half2float(p[i]); }}\n\
         __device__ __forceinline__ float load_act_f32(const float* p, int i) {{ return p[i]; }}\n\
         __device__ __forceinline__ float load_act_f32(const uint8_t* p, int i) {{ return e4m3_to_f32(p[i]); }}\n\
         __device__ __forceinline__ float load_act_f32(const int8_t* p, int i) {{ return static_cast<float>(p[i]); }}\n\
         \n\
         __device__ __forceinline__ float load_kv_f32(const __nv_bfloat16* p, size_t i) {{ return __bfloat162float(p[i]); }}\n\
         __device__ __forceinline__ float load_kv_f32(const __half* p, size_t i) {{ return __half2float(p[i]); }}\n\
         __device__ __forceinline__ float load_kv_f32(const float* p, size_t i) {{ return p[i]; }}\n\
         __device__ __forceinline__ float load_kv_f32(const uint8_t* p, size_t i) {{ return e4m3_to_f32(p[i]); }}\n\
         __device__ __forceinline__ float load_kv_f32(const int8_t* p, size_t i) {{ return static_cast<float>(p[i]); }}\n\
         \n\
         __device__ __forceinline__ void store_elem(__nv_bfloat16* p, size_t i, float v) {{ p[i] = __float2bfloat16_rn(v); }}\n\
         __device__ __forceinline__ void store_elem(__half* p, size_t i, float v) {{ p[i] = __float2half_rn(v); }}\n\
         __device__ __forceinline__ void store_elem(float* p, size_t i, float v) {{ p[i] = v; }}\n\
         __device__ __forceinline__ void store_elem(uint8_t* p, size_t i, float v) {{ p[i] = f32_to_fp8_e4m3_bits(v); }}\n\
         __device__ __forceinline__ void store_elem(int8_t* p, size_t i, float v) {{ p[i] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v, -127.0f), 127.0f))); }}\n\
         \n\
         __device__ __forceinline__ float block_reduce_sum(float v, float* red_smem) {{\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             const int warp = tid >> 5;\n\
             const int lane = tid & 31;\n\
             const int nwarps = (static_cast<int>(blockDim.x) + 31) >> 5;\n\
             v = warp_reduce_sum(v);\n\
             if (lane == 0) red_smem[warp] = v;\n\
             __syncthreads();\n\
             if (warp == 0) {{\n\
                 float t = (lane < nwarps) ? red_smem[lane] : 0.0f;\n\
                 t = warp_reduce_sum(t);\n\
                 if (lane == 0) red_smem[0] = t;\n\
             }}\n\
             __syncthreads();\n\
             const float res = red_smem[0];\n\
             __syncthreads();\n\
             return res;\n\
         }}\n\
         \n\
         __device__ __forceinline__ float block_reduce_max(float v, float* red_smem) {{\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             const int warp = tid >> 5;\n\
             const int lane = tid & 31;\n\
             const int nwarps = (static_cast<int>(blockDim.x) + 31) >> 5;\n\
             v = warp_reduce_max(v);\n\
             if (lane == 0) red_smem[warp] = v;\n\
             __syncthreads();\n\
             if (warp == 0) {{\n\
                 float t = (lane < nwarps) ? red_smem[lane] : -1.0e30f;\n\
                 t = warp_reduce_max(t);\n\
                 if (lane == 0) red_smem[0] = t;\n\
             }}\n\
             __syncthreads();\n\
             const float res = red_smem[0];\n\
             __syncthreads();\n\
             return res;\n\
         }}\n\
         \n\
         }}  // namespace siphon_dsl\n",
        program.name,
        program.body.kind_name(),
        arch,
        pdl_enabled,
        program.schedule.load_policy,
        program.schedule.mma,
        program.description,
        u8::from(is_sm89),
    );
}

/// Emits a zero-weight-SMEM register-direct Tensor Core (`mma_bf16_m16n8k16`) small-M GEMV
/// kernel for FP8 E4M3 or BF16 weights with BF16 activations.
///
/// Preloads weight `uint4` chunks directly into warp registers ahead of `pdl_wait()`, feeds
/// `mma.sync.aligned.m16n8k16` directly from registers without weight SMEM or `LDS.128`, and
/// reduces across K-warps with an explicit balanced binary pairwise tree (`RowInvariantTree`)
/// so `B=1` and `B=4`/`W=2..8` stay 0-ULP bit-exact.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "First-class register-direct zero-SMEM MMA GEMV emitter with row-invariant reduction tree."
)]
fn emit_quant_gemv_mma_reg_direct(
    out: &mut String,
    sym: &str,
    m: usize,
    k: usize,
    weight_enc: QuantEncoding,
    out_enc: QuantEncoding,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let warps = (sched.block_threads / 32).max(1);
    let k_nt = (sched.tile_n / 8).clamp(1, 2);
    let split_k = sched.split_k.max(1);
    let k_per_split = (k as u32).div_ceil(split_k);
    let k_per_warp = k_per_split.div_ceil(warps);
    let is_fp8 = weight_enc == QuantEncoding::Fp8E4m3;
    let row_invariant = sched.k_reduce == KReductionOrder::RowInvariantTree;

    let grid_x = (m as u32).div_ceil(16);
    let grid_y = 1u32;
    let grid_z = split_k;

    let w_ty = weight_enc.cuda_storage_type();
    let effective_out_enc = req.quantize_out.unwrap_or(out_enc);
    let out_ty = if req.split_k_atomic_add {
        "float"
    } else {
        effective_out_enc.cuda_storage_type()
    };

    let mut params = vec![
        ptr_param(w_ty, "w", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(
            "float",
            "w_scales",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "__nv_bfloat16",
            "x",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
    ];
    if req.needs_bias {
        params.push(ptr_param(
            "float",
            "bias",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ));
    }
    params.push("int M".to_owned());
    params.push("int K".to_owned());
    params.push("int rows".to_owned());
    params.push("int pdl_active".to_owned());

    let reduce_fn_body = if row_invariant && warps == 8 {
        "return ((s_red[0][reg][lane] + s_red[1][reg][lane]) +\n\
                 (s_red[2][reg][lane] + s_red[3][reg][lane])) +\n\
                ((s_red[4][reg][lane] + s_red[5][reg][lane]) +\n\
                 (s_red[6][reg][lane] + s_red[7][reg][lane]));"
            .to_owned()
    } else if row_invariant && warps == 4 {
        "return (s_red[0][reg][lane] + s_red[1][reg][lane]) +\n\
                (s_red[2][reg][lane] + s_red[3][reg][lane]);"
            .to_owned()
    } else {
        format!(
            "float acc_sum = s_red[0][reg][lane];\n\
             #pragma unroll\n\
             for (int rw = 1; rw < {warps}; ++rw) {{ acc_sum += s_red[rw][reg][lane]; }}\n\
             return acc_sum;"
        )
    };

    let pdl_wait_stmt = if pdl_enabled {
        "if (pdl_active) { siphon_dsl::pdl_wait(); }\n    siphon_dsl::pdl_trigger();"
    } else {
        "(void)pdl_active;"
    };

    // Number of 64-element FP8 chunks (or 32-element BF16 chunks) processed per warp.
    let fp8_chunks = (k_per_warp / 64).max(1);
    let bf16_chunks = (k_per_warp / 32).max(1);

    let _ = writeln!(
        out,
        "\n// Zero-SMEM register-direct mma_bf16_m16n8k16 small-M GEMV (row_invariant_tree={row_invariant}, kNT={k_nt}, warps={warps})\n\
         extern \"C\" __global__ {}{}\n\
         void {sym}(\n    {}\n) {{\n\
             constexpr int kWarps = {warps};\n\
             constexpr int kNT = {k_nt};\n\
             constexpr int kSplitK = {split_k};\n\
             constexpr int kDefaultM = {m};\n\
             constexpr int kDefaultK = {k};\n\
             (void)kDefaultM; (void)kDefaultK;\n\
             const int m0 = static_cast<int>(blockIdx.x) * 16;\n\
             const int row_base = static_cast<int>(blockIdx.y) * (kNT * 8);\n\
             const int sp = static_cast<int>(blockIdx.z);\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             const int warp = tid >> 5;\n\
             const int lane = tid & 31;\n\
             const int g = lane >> 2;\n\
             const int t = lane & 3;\n\
             const int out_ra = m0 + g;\n\
             const int out_rb = m0 + g + 8;\n\
             const int clamped_ra = (out_ra < M) ? out_ra : (M - 1);\n\
             const int clamped_rb = (out_rb < M) ? out_rb : (M - 1);\n\
             const uint64_t pol = siphon_dsl::evict_first_policy();\n\
             const int k_split_len = K / kSplitK;\n\
             const int k_warp_len = k_split_len / kWarps;\n\
             const int k_warp_base = sp * k_split_len + warp * k_warp_len;",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    "),
    );

    if is_fp8 {
        let _ = writeln!(
            out,
            "    constexpr int kChunks = {fp8_chunks};\n\
             const uint8_t* ra_ptr = w + static_cast<uint64_t>(clamped_ra) * K + k_warp_base + t * 16;\n\
             const uint8_t* rb_ptr = w + static_cast<uint64_t>(clamped_rb) * K + k_warp_base + t * 16;\n\
             uint4 wa[kChunks], wb[kChunks];\n\
             #pragma unroll\n\
             for (int j = 0; j < kChunks; ++j) {{\n\
                 wa[j] = (j == 0) ? siphon_dsl::load_weight_u4_evict(ra_ptr + j * 64, pol)\n\
                                  : siphon_dsl::load_weight_u4(ra_ptr + j * 64);\n\
                 wb[j] = (j == 0) ? siphon_dsl::load_weight_u4_evict(rb_ptr + j * 64, pol)\n\
                                  : siphon_dsl::load_weight_u4(rb_ptr + j * 64);\n\
             }}\n\
             const float sc_a = (w_scales != nullptr && warp < kNT) ? __ldg(w_scales + clamped_ra) : 1.0f;\n\
             const float sc_b = (w_scales != nullptr && warp < kNT) ? __ldg(w_scales + clamped_rb) : 1.0f;\n\
             {pdl_wait_stmt}\n\
             const uint4* xv4[kNT];\n\
             bool live[kNT];\n\
             #pragma unroll\n\
             for (int nt = 0; nt < kNT; ++nt) {{\n\
                 const int r_idx = row_base + nt * 8 + g;\n\
                 live[nt] = r_idx < rows;\n\
                 xv4[nt] = live[nt] ? reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r_idx) * K) : nullptr;\n\
             }}\n\
             float acc[kNT][4];\n\
             #pragma unroll\n\
             for (int nt = 0; nt < kNT; ++nt) {{\n\
                 acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;\n\
             }}\n\
             const int x_u4_base = (k_warp_base >> 3) + t * 2;\n\
             #pragma unroll\n\
             for (int j = 0; j < kChunks; ++j) {{\n\
                 const int x_off = x_u4_base + j * 8;\n\
                 uint4 xa[kNT], xb[kNT];\n\
                 #pragma unroll\n\
                 for (int nt = 0; nt < kNT; ++nt) {{\n\
                     xa[nt] = live[nt] ? xv4[nt][x_off] : make_uint4(0u, 0u, 0u, 0u);\n\
                     xb[nt] = live[nt] ? xv4[nt][x_off + 1] : make_uint4(0u, 0u, 0u, 0u);\n\
                 }}\n\
                 const uint32_t aw[4] = {{wa[j].x, wa[j].y, wa[j].z, wa[j].w}};\n\
                 const uint32_t bw[4] = {{wb[j].x, wb[j].y, wb[j].z, wb[j].w}};\n\
                 #pragma unroll\n\
                 for (int q = 0; q < 4; ++q) {{\n\
                     const uint32_t a0 = siphon_dsl::e4m3x2_to_bf16x2(aw[q] & 0xffffu);\n\
                     const uint32_t a1 = siphon_dsl::e4m3x2_to_bf16x2(bw[q] & 0xffffu);\n\
                     const uint32_t a2 = siphon_dsl::e4m3x2_to_bf16x2(aw[q] >> 16);\n\
                     const uint32_t a3 = siphon_dsl::e4m3x2_to_bf16x2(bw[q] >> 16);\n\
                     #pragma unroll\n\
                     for (int nt = 0; nt < kNT; ++nt) {{\n\
                         const uint32_t x0 = (q == 0) ? xa[nt].x : (q == 1) ? xa[nt].z : (q == 2) ? xb[nt].x : xb[nt].z;\n\
                         const uint32_t x1 = (q == 0) ? xa[nt].y : (q == 1) ? xa[nt].w : (q == 2) ? xb[nt].y : xb[nt].w;\n\
                         siphon_dsl::mma_bf16_m16n8k16(acc[nt], a0, a1, a2, a3, x0, x1);\n\
                     }}\n\
                 }}\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "    constexpr int kChunks = {bf16_chunks};\n\
             const uint4* ra_ptr = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(clamped_ra) * K) + (k_warp_base >> 3) + t;\n\
             const uint4* rb_ptr = reinterpret_cast<const uint4*>(w + static_cast<uint64_t>(clamped_rb) * K) + (k_warp_base >> 3) + t;\n\
             uint4 wa[kChunks], wb[kChunks];\n\
             #pragma unroll\n\
             for (int j = 0; j < kChunks; ++j) {{\n\
                 wa[j] = (j == 0) ? siphon_dsl::load_weight_u4_evict(ra_ptr + j * 4, pol)\n\
                                  : siphon_dsl::load_weight_u4(ra_ptr + j * 4);\n\
                 wb[j] = (j == 0) ? siphon_dsl::load_weight_u4_evict(rb_ptr + j * 4, pol)\n\
                                  : siphon_dsl::load_weight_u4(rb_ptr + j * 4);\n\
             }}\n\
             const float sc_a = (w_scales != nullptr && warp < kNT) ? __ldg(w_scales + clamped_ra) : 1.0f;\n\
             const float sc_b = (w_scales != nullptr && warp < kNT) ? __ldg(w_scales + clamped_rb) : 1.0f;\n\
             {pdl_wait_stmt}\n\
             const uint4* xv4[kNT];\n\
             bool live[kNT];\n\
             #pragma unroll\n\
             for (int nt = 0; nt < kNT; ++nt) {{\n\
                 const int r_idx = row_base + nt * 8 + g;\n\
                 live[nt] = r_idx < rows;\n\
                 xv4[nt] = live[nt] ? reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(r_idx) * K) : nullptr;\n\
             }}\n\
             float acc[kNT][4];\n\
             #pragma unroll\n\
             for (int nt = 0; nt < kNT; ++nt) {{\n\
                 acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;\n\
             }}\n\
             const int x_u4_base = (k_warp_base >> 3) + t;\n\
             #pragma unroll\n\
             for (int j = 0; j < kChunks; ++j) {{\n\
                 const int x_off = x_u4_base + j * 4;\n\
                 #pragma unroll\n\
                 for (int nt = 0; nt < kNT; ++nt) {{\n\
                     const uint4 xv = live[nt] ? xv4[nt][x_off] : make_uint4(0u, 0u, 0u, 0u);\n\
                     siphon_dsl::mma_bf16_m16n8k16(acc[nt], wa[j].x, wb[j].x, wa[j].y, wb[j].y, xv.x, xv.y);\n\
                     siphon_dsl::mma_bf16_m16n8k16(acc[nt], wa[j].z, wb[j].z, wa[j].w, wb[j].w, xv.z, xv.w);\n\
                 }}\n\
             }}"
        );
    }

    let store_stmt = |row_expr: &str, col_expr: &str, val_expr: &str| -> String {
        if req.split_k_atomic_add {
            format!(
                "atomicAdd(&out[static_cast<uint64_t>({row_expr}) * M + ({col_expr})], {val_expr});"
            )
        } else {
            match effective_out_enc {
                QuantEncoding::Bf16 => format!(
                    "out[static_cast<uint64_t>({row_expr}) * M + ({col_expr})] = siphon_dsl::f32_to_bf16({val_expr});"
                ),
                QuantEncoding::F16 => format!(
                    "out[static_cast<uint64_t>({row_expr}) * M + ({col_expr})] = __float2half_rn({val_expr});"
                ),
                _ => format!(
                    "out[static_cast<uint64_t>({row_expr}) * M + ({col_expr})] = {val_expr};"
                ),
            }
        }
    };
    let s0a = store_stmt("tok0", "out_ra", "sum_k(nt * 4 + 0) * sc_a");
    let s0b = store_stmt("tok0", "out_rb", "sum_k(nt * 4 + 2) * sc_b");
    let s1a = store_stmt("tok1", "out_ra", "sum_k(nt * 4 + 1) * sc_a");
    let s1b = store_stmt("tok1", "out_rb", "sum_k(nt * 4 + 3) * sc_b");

    let _ = writeln!(
        out,
        "    __shared__ float s_red[kWarps][kNT * 4][32];\n\
         #pragma unroll\n\
         for (int nt = 0; nt < kNT; ++nt) {{\n\
             const int tok0 = row_base + nt * 8 + 2 * t;\n\
             const int tok1 = tok0 + 1;\n\
             if (tok0 < rows) {{\n\
                 s_red[warp][nt * 4 + 0][lane] = acc[nt][0];\n\
                 s_red[warp][nt * 4 + 2][lane] = acc[nt][2];\n\
             }}\n\
             if (tok1 < rows) {{\n\
                 s_red[warp][nt * 4 + 1][lane] = acc[nt][1];\n\
                 s_red[warp][nt * 4 + 3][lane] = acc[nt][3];\n\
             }}\n\
         }}\n\
         __syncthreads();\n\
         if (warp < kNT) {{\n\
             const int nt = warp;\n\
             const int tok0 = row_base + nt * 8 + 2 * t;\n\
             const int tok1 = tok0 + 1;\n\
             auto sum_k = [&](int reg) -> float {{\n\
                 {reduce_fn_body}\n\
             }};\n\
             if (tok0 < rows) {{\n\
                 if (out_ra < M) {{ {s0a} }}\n\
                 if (out_rb < M) {{ {s0b} }}\n\
             }}\n\
             if (tok1 < rows) {{\n\
                 if (out_ra < M) {{ {s1a} }}\n\
                 if (out_rb < M) {{ {s1b} }}\n\
             }}\n\
         }}\n\
         }}"
    );

    [grid_x, grid_y, grid_z]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::QuantGemv fields directly for clear CUDA codegen."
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
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    if sched.staging == StagingMode::RegisterDirect
        && sched.mma == MmaInst::CudaM16n8k16Bf16
        && matches!(weight_enc, QuantEncoding::Fp8E4m3 | QuantEncoding::Bf16)
        && act_enc == QuantEncoding::Bf16
        && grouped_experts.is_none()
    {
        return emit_quant_gemv_mma_reg_direct(
            out,
            sym,
            m,
            k,
            weight_enc,
            out_enc,
            program,
            is_sm89,
            pdl_enabled,
            req,
        );
    }
    let warps = sched.block_threads / 32;
    let rows_per_block = warps * sched.rows_per_warp;
    let cluster_size = match sched.reduce_scope {
        ReduceScope::Cluster { size } if !is_sm89 => Some(size),
        _ => None,
    };
    let grid_x = (m as u32).div_ceil(rows_per_block) * u32::from(cluster_size.unwrap_or(1));
    let grid_y = grouped_experts.unwrap_or(1) as u32;
    let grid_z = if cluster_size.is_some() {
        1
    } else {
        sched.split_k.max(1)
    };
    let use_global_split_k = cluster_size.is_none() && grid_z > 1;
    let splitk_max_m = m.max(1);
    let splitk_max_y = (grid_y as usize).max(1);
    let splitk_total_rows = splitk_max_m.saturating_mul(splitk_max_y);
    let splitk_partials_len = splitk_total_rows.saturating_mul(grid_z as usize);
    let splitk_barriers_len = (grid_x as usize)
        .max(1)
        .saturating_mul(splitk_max_y)
        .saturating_mul((warps as usize).max(1));

    let w_ty = weight_enc.cuda_storage_type();
    let act_ty = act_enc.cuda_storage_type();
    let effective_out_enc = req.quantize_out.unwrap_or(out_enc);
    let out_ty = if req.split_k_atomic_add || req.weighted_scatter_add {
        "float"
    } else {
        effective_out_enc.cuda_storage_type()
    };

    let mut params = vec![
        ptr_param(w_ty, "w", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(
            "uint8_t",
            "w_scales",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "w_outer",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(act_ty, "x", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
    ];
    if req.needs_residual {
        params.push(ptr_param(
            act_ty,
            "residual",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ));
    }
    if req.needs_bias {
        params.push(ptr_param(
            "float",
            "bias",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ));
    }
    if req.quantize_out == Some(QuantEncoding::Mxfp8) {
        params.push(ptr_param(
            "uint8_t",
            "out_scales",
            ArgRole::Output,
            false,
            pdl_enabled,
        ));
    }
    if grouped_experts.is_some() {
        params.push(ptr_param(
            "int32_t",
            "expert_ids",
            ArgRole::Metadata,
            true,
            pdl_enabled,
        ));
    }
    if req.weighted_scatter_add {
        params.push(ptr_param(
            "float",
            "expert_weights",
            ArgRole::Metadata,
            true,
            pdl_enabled,
        ));
    }
    params.push("int M".to_owned());
    params.push("int K".to_owned());
    params.push("int pdl_active".to_owned());

    let low_reg_mode = sched.occupancy.max_registers.is_some_and(|r| r <= 64);
    let preload = if pdl_enabled && sched.pdl.wait_after_preload {
        if low_reg_mode {
            1
        } else {
            sched.preload_stages.max(1)
        }
    } else {
        0
    };
    let load_call = match sched.load_policy {
        LoadPolicy::EvictFirstL2 => "siphon_dsl::load_weight_evict(w_vec + idx, l2_policy)",
        LoadPolicy::StreamingCs => "siphon_dsl::load_weight_stream(w_vec + idx)",
        LoadPolicy::CachedCa | LoadPolicy::CpAsync | LoadPolicy::TmaBulk => {
            "siphon_dsl::load_weight_ca(w_vec + idx)"
        }
    };

    if use_global_split_k {
        let _ = writeln!(
            out,
            "\n// Self-contained single-pass global split-K reduction workspace (zero-init .bss,\n\
             // deterministic summation across k_split_id=0..split_k, barrier reset by final CTA).\n\
             static __device__ float {sym}_splitk_partials[{splitk_partials_len}];\n\
             static __device__ uint32_t {sym}_splitk_barriers[{splitk_barriers_len}];"
        );
    }

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kBlockThreads = {};\n\
         constexpr int kWarps = kBlockThreads / 32;\n\
         constexpr int kRowsPerWarp = {};\n\
         constexpr int kPreloadStages = {preload};\n\
         constexpr int kDefaultM = {m};\n\
         constexpr int kDefaultK = {k};\n\
         (void)kWarps;\n\
         (void)kDefaultM;\n\
         (void)kDefaultK;\n\
         const int lane = static_cast<int>(threadIdx.x) & 31;\n\
         const int warp = static_cast<int>(threadIdx.x) >> 5;",
        sched.block_threads, sched.rows_per_warp
    );

    let cluster_guard = cluster_size.map(|sz| {
        if sz > 8 {
            "!SIPHON_SM89 && SIPHON_CLUSTER16"
        } else {
            "!SIPHON_SM89"
        }
    });

    if let (Some(csize), Some(cguard)) = (cluster_size, cluster_guard) {
        let _ = writeln!(
            out,
            "#if {cguard}\n\
             constexpr int kClusterSize = {csize};\n\
             const int cluster_rank = static_cast<int>(siphon_dsl::cluster_cta_rank());\n\
             const int cluster_id = static_cast<int>(blockIdx.x) / kClusterSize;\n\
             const int row_base = (cluster_id * kWarps + warp) * kRowsPerWarp;\n\
             const int k_split_id = cluster_rank;\n\
             const int k_splits = kClusterSize;\n\
             __shared__ float cluster_partials[kWarps * kRowsPerWarp];\n\
             #else\n\
             const int row_base = (static_cast<int>(blockIdx.x) * kWarps + warp) * kRowsPerWarp;\n\
             const int k_split_id = static_cast<int>(blockIdx.z);\n\
             const int k_splits = static_cast<int>(gridDim.z);\n\
             #endif"
        );
    } else {
        let _ = writeln!(
            out,
            "    const int row_base = (static_cast<int>(blockIdx.x) * kWarps + warp) * kRowsPerWarp;\n\
             const int k_split_id = static_cast<int>(blockIdx.z);\n\
             const int k_splits = static_cast<int>(gridDim.z);"
        );
    }

    if grouped_experts.is_some() {
        let _ = writeln!(
            out,
            "    const int expert_slot = static_cast<int>(blockIdx.y);\n\
             const int expert_id = expert_ids ? expert_ids[expert_slot] : expert_slot;\n\
             const size_t expert_row_offset = static_cast<size_t>(expert_id) * static_cast<size_t>(M);"
        );
    } else {
        let _ = writeln!(out, "    const size_t expert_row_offset = 0;");
    }

    if sched.load_policy == LoadPolicy::EvictFirstL2 {
        let _ = writeln!(
            out,
            "    const uint64_t l2_policy = siphon_dsl::evict_first_policy();"
        );
    }

    let row_bytes_expr = match weight_enc {
        QuantEncoding::Nvfp4 | QuantEncoding::Int4G32 | QuantEncoding::Int4G64 => {
            "static_cast<size_t>(K) / 2"
        }
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 | QuantEncoding::Int8 | QuantEncoding::U8 => {
            "static_cast<size_t>(K)"
        }
        QuantEncoding::Bf16 | QuantEncoding::F16 => "static_cast<size_t>(K) * 2",
        QuantEncoding::F64
        | QuantEncoding::F32
        | QuantEncoding::U16
        | QuantEncoding::I32
        | QuantEncoding::U32
        | QuantEncoding::I64
        | QuantEncoding::U64 => "static_cast<size_t>(K) * 4",
    };

    let _ = writeln!(
        out,
        "    const size_t row_bytes = {row_bytes_expr};\n\
         const int vecs_per_row = static_cast<int>(row_bytes / 16);\n\
         const int vec_begin = (vecs_per_row * k_split_id) / k_splits;\n\
         const int vec_end = (vecs_per_row * (k_split_id + 1)) / k_splits;\n\
         (void)kPreloadStages;"
    );

    if preload > 0 {
        let _ = writeln!(
            out,
            "    // Stage 1: Preload read-only weight vectors & outer scale BEFORE pdl_wait().\n\
             uint4 w_preload[kRowsPerWarp][kPreloadStages];\n\
             float outer_preload[kRowsPerWarp];\n\
             #pragma unroll\n\
             for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                 const int row = row_base + r;\n\
                 const bool live = row < M;\n\
                 const uint8_t* w_row_bytes = reinterpret_cast<const uint8_t*>(w) + (expert_row_offset + static_cast<size_t>(live ? row : 0)) * row_bytes;\n\
                 const uint4* w_vec = reinterpret_cast<const uint4*>(w_row_bytes);\n\
                 outer_preload[r] = (live && w_outer != nullptr) ? w_outer[expert_row_offset + static_cast<size_t>(row)] : 1.0f;\n\
                 #pragma unroll\n\
                 for (int s = 0; s < kPreloadStages; ++s) {{\n\
                     const int idx = vec_begin + s * 32 + lane;\n\
                     w_preload[r][s] = (live && idx < vec_end) ? {load_call} : make_uint4(0, 0, 0, 0);\n\
                 }}\n\
             }}"
        );
    }

    if pdl_enabled && sched.pdl.wait_after_preload {
        let _ = writeln!(
            out,
            "\n    // Branch-guarded pdl_wait() prevents ptxas from hoisting wait ahead of weight preloads.\n\
             if (pdl_active) {{\n\
                 siphon_dsl::pdl_wait();\n\
             }}"
        );
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }

    let use_int8_smem = weight_enc == QuantEncoding::Int8 && act_enc == QuantEncoding::Int8;
    let use_bf16_x_smem = act_enc == QuantEncoding::Bf16
        && matches!(
            weight_enc,
            QuantEncoding::Bf16
                | QuantEncoding::Fp8E4m3
                | QuantEncoding::Mxfp8
                | QuantEncoding::Int8
        );
    let use_h2_x_smem = matches!(weight_enc, QuantEncoding::Nvfp4 | QuantEncoding::Int4G32);
    // Stage activation x into shared memory AFTER pdl_wait() (vectorized uint4/float4 when aligned).
    let x_smem_decl_and_load = if use_int8_smem {
        "extern __shared__ __align__(16) int8_t x_smem_i8[];\n\
         if ((K & 15) == 0) {\n\
             const int k_vecs = K >> 4;\n\
             const uint4* xv = reinterpret_cast<const uint4*>(x);\n\
             uint4* xs = reinterpret_cast<uint4*>(x_smem_i8);\n\
             for (int v = static_cast<int>(threadIdx.x); v < k_vecs; v += kBlockThreads) {\n\
                 xs[v] = xv[v];\n\
             }\n\
         } else {\n\
             for (int i = static_cast<int>(threadIdx.x); i < K; i += kBlockThreads) {\n\
                 x_smem_i8[i] = x[i];\n\
             }\n\
         }"
    } else if use_h2_x_smem {
        match act_enc {
            QuantEncoding::Bf16 => {
                "extern __shared__ __align__(16) __half2 x_smem_h2[];\n\
                 if ((K & 7) == 0) {\n\
                     const int k_vecs = K >> 3;\n\
                     const uint4* xv = reinterpret_cast<const uint4*>(x);\n\
                     uint4* xs = reinterpret_cast<uint4*>(x_smem_h2);\n\
                     for (int v = static_cast<int>(threadIdx.x); v < k_vecs; v += kBlockThreads) {\n\
                         const uint4 raw = xv[v];\n\
                         const __half2 h0 = __floats2half2_rn(siphon_dsl::bf16_lo(raw.x), siphon_dsl::bf16_hi(raw.x));\n\
                         const __half2 h1 = __floats2half2_rn(siphon_dsl::bf16_lo(raw.y), siphon_dsl::bf16_hi(raw.y));\n\
                         const __half2 h2 = __floats2half2_rn(siphon_dsl::bf16_lo(raw.z), siphon_dsl::bf16_hi(raw.z));\n\
                         const __half2 h3 = __floats2half2_rn(siphon_dsl::bf16_lo(raw.w), siphon_dsl::bf16_hi(raw.w));\n\
                         xs[v] = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),\n\
                                            *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));\n\
                     }\n\
                 } else {\n\
                     for (int i = static_cast<int>(threadIdx.x); i < (K >> 1); i += kBlockThreads) {\n\
                         x_smem_h2[i] = __floats2half2_rn(siphon_dsl::load_act_f32(x, i * 2), siphon_dsl::load_act_f32(x, i * 2 + 1));\n\
                     }\n\
                 }"
            }
            QuantEncoding::F16 => {
                "extern __shared__ __align__(16) __half2 x_smem_h2[];\n\
                 if ((K & 7) == 0) {\n\
                     const int k_vecs = K >> 3;\n\
                     const uint4* xv = reinterpret_cast<const uint4*>(x);\n\
                     uint4* xs = reinterpret_cast<uint4*>(x_smem_h2);\n\
                     for (int v = static_cast<int>(threadIdx.x); v < k_vecs; v += kBlockThreads) {\n\
                         xs[v] = xv[v];\n\
                     }\n\
                 } else {\n\
                     for (int i = static_cast<int>(threadIdx.x); i < (K >> 1); i += kBlockThreads) {\n\
                         x_smem_h2[i] = __floats2half2_rn(siphon_dsl::load_act_f32(x, i * 2), siphon_dsl::load_act_f32(x, i * 2 + 1));\n\
                     }\n\
                 }"
            }
            _ => {
                "extern __shared__ __align__(16) __half2 x_smem_h2[];\n\
                 for (int i = static_cast<int>(threadIdx.x); i < (K >> 1); i += kBlockThreads) {\n\
                     x_smem_h2[i] = __floats2half2_rn(siphon_dsl::load_act_f32(x, i * 2), siphon_dsl::load_act_f32(x, i * 2 + 1));\n\
                 }"
            }
        }
    } else if use_bf16_x_smem {
        "extern __shared__ __align__(16) uint16_t x_smem_bf16[];\n\
         if ((K & 7) == 0) {\n\
             const int k_vecs = K >> 3;\n\
             const uint4* xv = reinterpret_cast<const uint4*>(x);\n\
             uint4* xs = reinterpret_cast<uint4*>(x_smem_bf16);\n\
             for (int v = static_cast<int>(threadIdx.x); v < k_vecs; v += kBlockThreads) {\n\
                 xs[v] = xv[v];\n\
             }\n\
         } else {\n\
             const uint16_t* xu = reinterpret_cast<const uint16_t*>(x);\n\
             for (int i = static_cast<int>(threadIdx.x); i < K; i += kBlockThreads) {\n\
                 x_smem_bf16[i] = xu[i];\n\
             }\n\
         }"
    } else {
        match act_enc {
            QuantEncoding::Bf16 => {
                "extern __shared__ float x_smem[];\n\
                 if ((K & 7) == 0) {\n\
                     const int k_vecs = K >> 3;\n\
                     const uint4* xv = reinterpret_cast<const uint4*>(x);\n\
                     float4* xs = reinterpret_cast<float4*>(x_smem);\n\
                     for (int v = static_cast<int>(threadIdx.x); v < k_vecs; v += kBlockThreads) {\n\
                         const uint4 raw = xv[v];\n\
                         xs[v * 2] = make_float4(siphon_dsl::bf16_lo(raw.x), siphon_dsl::bf16_hi(raw.x),\n\
                                                 siphon_dsl::bf16_lo(raw.y), siphon_dsl::bf16_hi(raw.y));\n\
                         xs[v * 2 + 1] = make_float4(siphon_dsl::bf16_lo(raw.z), siphon_dsl::bf16_hi(raw.z),\n\
                                                     siphon_dsl::bf16_lo(raw.w), siphon_dsl::bf16_hi(raw.w));\n\
                     }\n\
                 } else {\n\
                     for (int i = static_cast<int>(threadIdx.x); i < K; i += kBlockThreads) {\n\
                         x_smem[i] = siphon_dsl::load_act_f32(x, i);\n\
                     }\n\
                 }"
            }
            QuantEncoding::F32 => {
                "extern __shared__ float x_smem[];\n\
                 if ((K & 3) == 0) {\n\
                     const int k_vecs = K >> 2;\n\
                     const float4* xv = reinterpret_cast<const float4*>(x);\n\
                     float4* xs = reinterpret_cast<float4*>(x_smem);\n\
                     for (int v = static_cast<int>(threadIdx.x); v < k_vecs; v += kBlockThreads) {\n\
                         xs[v] = xv[v];\n\
                     }\n\
                 } else {\n\
                     for (int i = static_cast<int>(threadIdx.x); i < K; i += kBlockThreads) {\n\
                         x_smem[i] = siphon_dsl::load_act_f32(x, i);\n\
                     }\n\
                 }"
            }
            _ => {
                "extern __shared__ float x_smem[];\n\
                 for (int i = static_cast<int>(threadIdx.x); i < K; i += kBlockThreads) {\n\
                     x_smem[i] = siphon_dsl::load_act_f32(x, i);\n\
                 }"
            }
        }
    };
    let outer_init = if preload == 0 {
        "    float outer_preload[kRowsPerWarp];\n"
    } else {
        ""
    };
    let outer_load_stmt = if preload == 0 {
        "        outer_preload[r] = (row_live[r] && w_outer != nullptr) ? w_outer[grow] : 1.0f;\n"
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "\n    // Stage 2: Load activation vector x into shared memory (only after pdl_wait).\n\
         {x_smem_decl_and_load}\n\
         __syncthreads();\n\
         \n\
         // Stage 3: Accumulate preloaded + streaming weight chunks, sharing x across kRowsPerWarp rows.\n\
         bool row_live[kRowsPerWarp];\n\
         float acc[kRowsPerWarp];\n\
{outer_init}\
         #pragma unroll\n\
         for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
             const int row = row_base + r;\n\
             row_live[r] = row < M;\n\
             const size_t grow = expert_row_offset + static_cast<size_t>(row_live[r] ? row : 0);\n\
             (void)grow;\n\
{outer_load_stmt}\
             acc[r] = 0.0f;\n\
         }}"
    );

    // Inner dot product for preloaded chunks + remaining chunks (x loaded once per K-chunk, reused across rows).
    let stream_load_call = if weight_enc == QuantEncoding::Nvfp4 {
        match sched.load_policy {
            LoadPolicy::EvictFirstL2 => "siphon_dsl::load_weight_evict(w_row_ptr + idx, l2_policy)",
            LoadPolicy::StreamingCs => "siphon_dsl::load_weight_stream(w_row_ptr + idx)",
            LoadPolicy::CachedCa | LoadPolicy::CpAsync | LoadPolicy::TmaBulk => {
                "siphon_dsl::load_weight_ca(w_row_ptr + idx)"
            }
        }
    } else {
        let _ = writeln!(
            out,
            "    const uint4* w_rows[kRowsPerWarp];\n\
             #pragma unroll\n\
             for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                 const size_t grow = expert_row_offset + static_cast<size_t>(row_live[r] ? (row_base + r) : 0);\n\
                 w_rows[r] = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w) + grow * row_bytes);\n\
             }}"
        );
        match sched.load_policy {
            LoadPolicy::EvictFirstL2 => "siphon_dsl::load_weight_evict(w_rows[r] + idx, l2_policy)",
            LoadPolicy::StreamingCs => "siphon_dsl::load_weight_stream(w_rows[r] + idx)",
            LoadPolicy::CachedCa | LoadPolicy::CpAsync | LoadPolicy::TmaBulk => {
                "siphon_dsl::load_weight_ca(w_rows[r] + idx)"
            }
        }
    };
    emit_cuda_gemv_chunk_body(
        out,
        weight_enc,
        stream_load_call,
        preload,
        use_bf16_x_smem,
        use_int8_smem,
        low_reg_mode,
    );

    let scatter_w = if req.weighted_scatter_add {
        "expert_weights[static_cast<int>(blockIdx.y)]"
    } else {
        "1.0f"
    };
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "val",
        outer_scale: "outer_scale",
        residual_expr: "siphon_dsl::load_act_f32(residual, out_idx)",
        bias_expr: "bias[out_idx]",
        scatter_weight: scatter_w,
        out_buf: "out",
        out_scale_buf: "out_scales",
        out_idx: "out_idx",
        default_out_enc: effective_out_enc,
        indent: "            ",
    };
    let epilogue_code = emit_cuda_epilogue(&program.epilogue, &epilogue_ctx);

    if let Some(cguard) = cluster_guard {
        let _ = writeln!(
            out,
            "    #pragma unroll\n\
             for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                 if (!row_live[r]) continue;\n\
                 const int row = row_base + r;\n\
                 float val = siphon_dsl::warp_reduce_sum(acc[r]);"
        );
        let _ = writeln!(
            out,
            "#if {cguard}\n\
             if (lane == 0) {{\n\
                 cluster_partials[warp * kRowsPerWarp + r] = val;\n\
             }}\n\
             #else\n\
             const float outer_scale = outer_preload[r];"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
            let _ = writeln!(out, "        siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(
            out,
            "        if (lane == 0) {{\n\
                 const int out_idx = static_cast<int>(expert_row_offset) + row;"
        );
        out.push_str(&epilogue_code);
        let _ = writeln!(out, "        }}\n#endif\n    }}");

        let _ = writeln!(
            out,
            "#if {cguard}\n\
             // Stage 4: Cross-CTA DSMEM cluster split-K reduction via mapa.shared::cluster.u32.\n\
             __syncthreads();\n\
             siphon_dsl::cluster_barrier_arrive();\n\
             siphon_dsl::cluster_barrier_wait();\n\
             if (cluster_rank == 0) {{\n\
                 #pragma unroll\n\
                 for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                     const int row = row_base + r;\n\
                     if (row >= M) continue;\n\
                     const uint32_t partial_addr = siphon_dsl::smem_addr(&cluster_partials[warp * kRowsPerWarp + r]);\n\
                     const float peer_val = (lane < kClusterSize)\n\
                         ? siphon_dsl::ld_cluster_f32(partial_addr, static_cast<uint32_t>(lane))\n\
                         : 0.0f;\n\
                     float val = siphon_dsl::warp_reduce_sum(peer_val);\n\
                     const float outer_scale = outer_preload[r];"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
            let _ = writeln!(out, "            siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(
            out,
            "            if (lane == 0) {{\n\
                 const int out_idx = static_cast<int>(expert_row_offset) + row;"
        );
        out.push_str(&epilogue_code);
        let _ = writeln!(
            out,
            "            }}\n\
                 }}\n\
             }}\n\
             siphon_dsl::cluster_barrier_arrive();\n\
             siphon_dsl::cluster_barrier_wait();\n\
             #endif"
        );
    } else if use_global_split_k {
        let _ = writeln!(
            out,
            "    // Stage 4: Self-contained single-pass global split-K reduction.\n\
             float partial_vals[kRowsPerWarp];\n\
             #pragma unroll\n\
             for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                 partial_vals[r] = row_live[r] ? siphon_dsl::warp_reduce_sum(acc[r]) : 0.0f;\n\
             }}\n\
             if (k_splits <= 1) {{\n\
                 #pragma unroll\n\
                 for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                     if (!row_live[r]) continue;\n\
                     const int row = row_base + r;\n\
                     float val = partial_vals[r];\n\
                     const float outer_scale = outer_preload[r];\n\
                     (void)outer_scale;\n\
                     if (lane == 0) {{\n\
                         const int out_idx = static_cast<int>(expert_row_offset) + row;"
        );
        out.push_str(&epilogue_code);
        let _ = writeln!(
            out,
            "                    }}\n\
                 }}\n\
             }} else if (row_live[0]) {{\n\
                 if (lane == 0) {{\n\
                     constexpr size_t kSplitKMaxSplits = {grid_z};\n\
                     constexpr size_t kSplitKMaxM = {splitk_max_m};\n\
                     constexpr size_t kSplitKTotalRows = {splitk_total_rows};\n\
                     constexpr size_t kSplitKMaxWarps = {splitk_barriers_len};\n\
                     const size_t splitk_slot_y = static_cast<size_t>(blockIdx.y);\n\
                     const size_t slot_base = splitk_slot_y * kSplitKMaxM;\n\
                     const size_t warp_slot = (splitk_slot_y * static_cast<size_t>(gridDim.x) + static_cast<size_t>(blockIdx.x)) * static_cast<size_t>(kWarps) + static_cast<size_t>(warp);\n\
                     if (warp_slot < kSplitKMaxWarps && static_cast<size_t>(k_split_id) < kSplitKMaxSplits) {{\n\
                         #pragma unroll\n\
                         for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                             if (!row_live[r]) continue;\n\
                             const size_t row_slot = slot_base + static_cast<size_t>(row_base + r);\n\
                             if (row_slot < kSplitKTotalRows) {{\n\
                                 const size_t idx = static_cast<size_t>(k_split_id) * kSplitKTotalRows + row_slot;\n\
                                 siphon_dsl::store_global_cg_f32(&{sym}_splitk_partials[idx], partial_vals[r]);\n\
                             }}\n\
                         }}\n\
                         __threadfence();\n\
                         const uint32_t arrived = atomicAdd(&{sym}_splitk_barriers[warp_slot], 1u) + 1u;\n\
                         if (arrived == static_cast<uint32_t>(k_splits)) {{\n\
                             #pragma unroll\n\
                             for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                                 if (!row_live[r]) continue;\n\
                                 const int row = row_base + r;\n\
                                 const size_t row_slot = slot_base + static_cast<size_t>(row);\n\
                                 float val = 0.0f;\n\
                                 if (row_slot < kSplitKTotalRows) {{\n\
                                     const int eff_splits = (k_splits <= static_cast<int>(kSplitKMaxSplits)) ? k_splits : static_cast<int>(kSplitKMaxSplits);\n\
                                     for (int s = 0; s < eff_splits; ++s) {{\n\
                                         const size_t idx = static_cast<size_t>(s) * kSplitKTotalRows + row_slot;\n\
                                         val += siphon_dsl::load_global_cg_f32(&{sym}_splitk_partials[idx]);\n\
                                     }}\n\
                                 }}\n\
                                 const float outer_scale = outer_preload[r];\n\
                                 (void)outer_scale;\n\
                                 const int out_idx = static_cast<int>(expert_row_offset) + row;"
        );
        out.push_str(&epilogue_code);
        let _ = writeln!(
            out,
            "                            }}\n\
                             atomicExch(&{sym}_splitk_barriers[warp_slot], 0u);\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
            let _ = writeln!(out, "    __syncthreads();\n    siphon_dsl::pdl_trigger();");
        }
    } else {
        let _ = writeln!(
            out,
            "    #pragma unroll\n\
             for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                 if (!row_live[r]) continue;\n\
                 const int row = row_base + r;\n\
                 float val = siphon_dsl::warp_reduce_sum(acc[r]);\n\
                 const float outer_scale = outer_preload[r];\n\
                 (void)outer_scale;"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
            let _ = writeln!(out, "        siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(out, "        if (lane == 0) {{");
        let _ = writeln!(
            out,
            "            const int out_idx = static_cast<int>(expert_row_offset) + row;"
        );
        out.push_str(&epilogue_code);
        let _ = writeln!(out, "        }}");
        let _ = writeln!(out, "    }}");
    }

    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }

    let _ = writeln!(out, "}}");
    [grid_x, grid_y, grid_z]
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits vectorized multi-row quantized dot-product CUDA templates for each QuantEncoding."
)]
fn emit_cuda_gemv_chunk_body(
    out: &mut String,
    weight_enc: QuantEncoding,
    load_call: &str,
    preload: u32,
    use_bf16_x_smem: bool,
    use_int8_smem: bool,
    low_reg_mode: bool,
) {
    match weight_enc {
        QuantEncoding::Nvfp4 => {
            let _ = writeln!(
                out,
                "    const size_t sc_stride = static_cast<size_t>(K >> 4);\n\
                 const uint8_t* w_base_u8 = reinterpret_cast<const uint8_t*>(w) + (expert_row_offset + static_cast<size_t>(row_base)) * row_bytes;\n\
                 const uint8_t* sc_base_u8 = (w_scales != nullptr) ? (w_scales + (expert_row_offset + static_cast<size_t>(row_base)) * sc_stride) : nullptr;\n\
                 (void)w_base_u8;\n\
                 auto accumulate_multi = [&](const uint4 (&wvs)[kRowsPerWarp], int vec_idx) {{\n\
                     const __half2* xh = x_smem_h2 + vec_idx * 16;\n\
                     const __half2 h0 = xh[0], h1 = xh[1], h2 = xh[2], h3 = xh[3];\n\
                     const __half2 h4 = xh[4], h5 = xh[5], h6 = xh[6], h7 = xh[7];\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                         const float sc0 = (sc_base_u8 != nullptr && row_live[r]) ? siphon_dsl::e4m3_to_f32(sc_base_u8[static_cast<size_t>(r) * sc_stride + vec_idx * 2]) : 1.0f;\n\
                         const __half2 g0 = __hadd2(siphon_dsl::dot8_e2m1_h2(wvs[r].x, h0, h1, h2, h3),\n\
                                                    siphon_dsl::dot8_e2m1_h2(wvs[r].y, h4, h5, h6, h7));\n\
                         acc[r] = fmaf(sc0, __low2float(g0) + __high2float(g0), acc[r]);\n\
                     }}\n\
                     const __half2 h8 = xh[8], h9 = xh[9], ha = xh[10], hb = xh[11];\n\
                     const __half2 hc = xh[12], hd = xh[13], he = xh[14], hf = xh[15];\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                         const float sc1 = (sc_base_u8 != nullptr && row_live[r]) ? siphon_dsl::e4m3_to_f32(sc_base_u8[static_cast<size_t>(r) * sc_stride + vec_idx * 2 + 1]) : 1.0f;\n\
                         const __half2 g1 = __hadd2(siphon_dsl::dot8_e2m1_h2(wvs[r].z, h8, h9, ha, hb),\n\
                                                    siphon_dsl::dot8_e2m1_h2(wvs[r].w, hc, hd, he, hf));\n\
                         acc[r] = fmaf(sc1, __low2float(g1) + __high2float(g1), acc[r]);\n\
                     }}\n\
                 }};"
            );
        }
        QuantEncoding::Int4G64 => {
            let _ = writeln!(
                out,
                "    // Vectorized affine Q4G64: half2 (scale, bias) per 64 weights; xsum shared across kRowsPerWarp rows.\n\
                 const __half2* sb_rows[kRowsPerWarp];\n\
                 const size_t sb_stride = static_cast<size_t>(K >> 6);\n\
                 #pragma unroll\n\
                 for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                     const size_t grow = expert_row_offset + static_cast<size_t>(row_live[r] ? (row_base + r) : 0);\n\
                     sb_rows[r] = (w_scales != nullptr) ? (reinterpret_cast<const __half2*>(w_scales) + grow * sb_stride) : nullptr;\n\
                 }}\n\
                 auto accumulate_multi = [&](const uint4 (&wvs)[kRowsPerWarp], int vec_idx) {{\n\
                     const float4* xf4 = reinterpret_cast<const float4*>(x_smem + vec_idx * 32);\n\
                     const float4 x0 = xf4[0], x1 = xf4[1], x2 = xf4[2], x3 = xf4[3];\n\
                     const float4 x4 = xf4[4], x5 = xf4[5], x6 = xf4[6], x7 = xf4[7];\n\
                     const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) +\n\
                                        (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w) +\n\
                                        (x4.x + x4.y + x4.z + x4.w) + (x5.x + x5.y + x5.z + x5.w) +\n\
                                        (x6.x + x6.y + x6.z + x6.w) + (x7.x + x7.y + x7.z + x7.w);\n\
                     const int g = vec_idx >> 1;\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                         const float2 sb = (sb_rows[r] != nullptr) ? __half22float2(sb_rows[r][g]) : make_float2(1.0f, -8.0f);\n\
                         const float d = (siphon_dsl::dot8_q4_f4(wvs[r].x, x0, x1) + siphon_dsl::dot8_q4_f4(wvs[r].y, x2, x3)) +\n\
                                         (siphon_dsl::dot8_q4_f4(wvs[r].z, x4, x5) + siphon_dsl::dot8_q4_f4(wvs[r].w, x6, x7));\n\
                         acc[r] = fmaf(d, sb.x, fmaf(xsum, sb.y, acc[r]));\n\
                     }}\n\
                 }};"
            );
        }
        QuantEncoding::Int4G32 => {
            let _ = writeln!(
                out,
                "    // Fast half2 magic-bias Q4G32 (0x64006400 -> half2(q-8), zero I2F, 2x throughput).\n\
                 const __half* sc_rows[kRowsPerWarp];\n\
                 const size_t sc_stride = static_cast<size_t>(K >> 5);\n\
                 #pragma unroll\n\
                 for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                     const size_t grow = expert_row_offset + static_cast<size_t>(row_live[r] ? (row_base + r) : 0);\n\
                     sc_rows[r] = (w_scales != nullptr) ? (reinterpret_cast<const __half*>(w_scales) + grow * sc_stride) : nullptr;\n\
                 }}\n\
                 auto accumulate_multi = [&](const uint4 (&wvs)[kRowsPerWarp], int vec_idx) {{\n\
                     const uint4* x4 = reinterpret_cast<const uint4*>(x_smem_h2 + vec_idx * 16);\n\
                     const uint4 xa = x4[0], xb = x4[1], xc = x4[2], xd = x4[3];\n\
                     const __half2* ha = reinterpret_cast<const __half2*>(&xa);\n\
                     const __half2* hb = reinterpret_cast<const __half2*>(&xb);\n\
                     const __half2* hc = reinterpret_cast<const __half2*>(&xc);\n\
                     const __half2* hd = reinterpret_cast<const __half2*>(&xd);\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                         const float sc = (sc_rows[r] != nullptr) ? __half2float(sc_rows[r][vec_idx]) : 1.0f;\n\
                         const __half2 s0 = __hadd2(siphon_dsl::dot8_q4_h2(wvs[r].x, ha[0], ha[1], ha[2], ha[3]),\n\
                                                    siphon_dsl::dot8_q4_h2(wvs[r].y, hb[0], hb[1], hb[2], hb[3]));\n\
                         const __half2 s1 = __hadd2(siphon_dsl::dot8_q4_h2(wvs[r].z, hc[0], hc[1], hc[2], hc[3]),\n\
                                                    siphon_dsl::dot8_q4_h2(wvs[r].w, hd[0], hd[1], hd[2], hd[3]));\n\
                         const float2 f0 = __half22float2(__hadd2(s0, s1));\n\
                         acc[r] = fmaf(sc, f0.x + f0.y, acc[r]);\n\
                     }}\n\
                 }};"
            );
        }
        QuantEncoding::Mxfp8 | QuantEncoding::Fp8E4m3 => {
            let is_mx = weight_enc == QuantEncoding::Mxfp8;
            let sc_decl = if is_mx {
                "const uint8_t* sc_rows[kRowsPerWarp];\n\
                 const size_t sc_stride = static_cast<size_t>(K >> 5);\n\
                 #pragma unroll\n\
                 for (int r = 0; r < kRowsPerWarp; ++r) {\n\
                     const size_t grow = expert_row_offset + static_cast<size_t>(row_live[r] ? (row_base + r) : 0);\n\
                     sc_rows[r] = (w_scales != nullptr) ? (w_scales + grow * sc_stride) : nullptr;\n\
                 }"
            } else {
                ""
            };
            let sc_apply = if is_mx {
                "const float sc = (sc_rows[r] != nullptr) ? siphon_dsl::ue8m0_to_f32(sc_rows[r][vec_idx >> 1]) : 1.0f;\n\
                 acc[r] = fmaf(sc, d, acc[r]);"
            } else {
                "acc[r] += d;"
            };
            let x_load_fp8 = if use_bf16_x_smem {
                "const uint4* xv = reinterpret_cast<const uint4*>(x_smem_bf16) + vec_idx * 2;\n\
                 const uint4 r0 = xv[0], r1 = xv[1];\n\
                 const float4 x0 = make_float4(siphon_dsl::bf16_lo(r0.x), siphon_dsl::bf16_hi(r0.x), siphon_dsl::bf16_lo(r0.y), siphon_dsl::bf16_hi(r0.y));\n\
                 const float4 x1 = make_float4(siphon_dsl::bf16_lo(r0.z), siphon_dsl::bf16_hi(r0.z), siphon_dsl::bf16_lo(r0.w), siphon_dsl::bf16_hi(r0.w));\n\
                 const float4 x2 = make_float4(siphon_dsl::bf16_lo(r1.x), siphon_dsl::bf16_hi(r1.x), siphon_dsl::bf16_lo(r1.y), siphon_dsl::bf16_hi(r1.y));\n\
                 const float4 x3 = make_float4(siphon_dsl::bf16_lo(r1.z), siphon_dsl::bf16_hi(r1.z), siphon_dsl::bf16_lo(r1.w), siphon_dsl::bf16_hi(r1.w));"
            } else {
                "const float4* xf4 = reinterpret_cast<const float4*>(x_smem + vec_idx * 16);\n\
                 const float4 x0 = xf4[0], x1 = xf4[1], x2 = xf4[2], x3 = xf4[3];"
            };
            let _ = writeln!(
                out,
                "    // Vectorized FP8/MXFP8: 1 uint4 = 16 E4M3 weights decoded via hardware e4m3x2_to_float2.\n\
                 {sc_decl}\n\
                 auto accumulate_multi = [&](const uint4 (&wvs)[kRowsPerWarp], int vec_idx) {{\n\
                     {x_load_fp8}\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                         const float d = (siphon_dsl::dot4_e4m3_f4(wvs[r].x, x0) + siphon_dsl::dot4_e4m3_f4(wvs[r].y, x1)) +\n\
                                         (siphon_dsl::dot4_e4m3_f4(wvs[r].z, x2) + siphon_dsl::dot4_e4m3_f4(wvs[r].w, x3));\n\
                         {sc_apply}\n\
                     }}\n\
                 }};"
            );
        }
        QuantEncoding::Int8 => {
            if use_int8_smem {
                let _ = writeln!(
                    out,
                    "    // Native W8A8 hardware __dp4a path: 1 uint4 = 16 int8 weights = 4x __dp4a per row.\n\
                     int32_t acc_i32[kRowsPerWarp];\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) acc_i32[r] = 0;\n\
                     auto accumulate_multi = [&](const uint4 (&wvs)[kRowsPerWarp], int vec_idx) {{\n\
                         const uint4 xv = reinterpret_cast<const uint4*>(x_smem_i8)[vec_idx];\n\
                         #pragma unroll\n\
                         for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                             acc_i32[r] = siphon_dsl::dot16_i8_dp4a(wvs[r], xv, acc_i32[r]);\n\
                         }}\n\
                     }};"
                );
            } else {
                let x_load_i8 = if use_bf16_x_smem {
                    "const uint4* xv = reinterpret_cast<const uint4*>(x_smem_bf16) + vec_idx * 2;\n\
                     const uint4 r0 = xv[0], r1 = xv[1];\n\
                     const float4 x0 = make_float4(siphon_dsl::bf16_lo(r0.x), siphon_dsl::bf16_hi(r0.x), siphon_dsl::bf16_lo(r0.y), siphon_dsl::bf16_hi(r0.y));\n\
                     const float4 x1 = make_float4(siphon_dsl::bf16_lo(r0.z), siphon_dsl::bf16_hi(r0.z), siphon_dsl::bf16_lo(r0.w), siphon_dsl::bf16_hi(r0.w));\n\
                     const float4 x2 = make_float4(siphon_dsl::bf16_lo(r1.x), siphon_dsl::bf16_hi(r1.x), siphon_dsl::bf16_lo(r1.y), siphon_dsl::bf16_hi(r1.y));\n\
                     const float4 x3 = make_float4(siphon_dsl::bf16_lo(r1.z), siphon_dsl::bf16_hi(r1.z), siphon_dsl::bf16_lo(r1.w), siphon_dsl::bf16_hi(r1.w));"
                } else {
                    "const float4* xf4 = reinterpret_cast<const float4*>(x_smem + vec_idx * 16);\n\
                     const float4 x0 = xf4[0], x1 = xf4[1], x2 = xf4[2], x3 = xf4[3];"
                };
                let _ = writeln!(
                    out,
                    "    // Vectorized W8A16/W8AF32 INT8: 1 uint4 = 16 signed int8 weights.\n\
                     auto accumulate_multi = [&](const uint4 (&wvs)[kRowsPerWarp], int vec_idx) {{\n\
                         {x_load_i8}\n\
                         #pragma unroll\n\
                         for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                             const float d = (siphon_dsl::dot4_i8_f4(wvs[r].x, x0) + siphon_dsl::dot4_i8_f4(wvs[r].y, x1)) +\n\
                                             (siphon_dsl::dot4_i8_f4(wvs[r].z, x2) + siphon_dsl::dot4_i8_f4(wvs[r].w, x3));\n\
                             acc[r] += d;\n\
                         }}\n\
                     }};"
                );
            }
        }
        QuantEncoding::Bf16 => {
            let x_load_bf16 = if use_bf16_x_smem {
                "const uint4 r0 = reinterpret_cast<const uint4*>(x_smem_bf16)[vec_idx];\n\
                 const float4 x0 = make_float4(siphon_dsl::bf16_lo(r0.x), siphon_dsl::bf16_hi(r0.x), siphon_dsl::bf16_lo(r0.y), siphon_dsl::bf16_hi(r0.y));\n\
                 const float4 x1 = make_float4(siphon_dsl::bf16_lo(r0.z), siphon_dsl::bf16_hi(r0.z), siphon_dsl::bf16_lo(r0.w), siphon_dsl::bf16_hi(r0.w));"
            } else {
                "const float4* xf4 = reinterpret_cast<const float4*>(x_smem + vec_idx * 8);\n\
                 const float4 x0 = xf4[0], x1 = xf4[1];"
            };
            let _ = writeln!(
                out,
                "    auto accumulate_multi = [&](const uint4 (&wvs)[kRowsPerWarp], int vec_idx) {{\n\
                     {x_load_bf16}\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                         float a0 = fmaf(siphon_dsl::bf16_lo(wvs[r].x), x0.x, acc[r]);\n\
                         float a1 = fmaf(siphon_dsl::bf16_hi(wvs[r].x), x0.y, 0.0f);\n\
                         a0 = fmaf(siphon_dsl::bf16_lo(wvs[r].y), x0.z, a0);\n\
                         a1 = fmaf(siphon_dsl::bf16_hi(wvs[r].y), x0.w, a1);\n\
                         a0 = fmaf(siphon_dsl::bf16_lo(wvs[r].z), x1.x, a0);\n\
                         a1 = fmaf(siphon_dsl::bf16_hi(wvs[r].z), x1.y, a1);\n\
                         a0 = fmaf(siphon_dsl::bf16_lo(wvs[r].w), x1.z, a0);\n\
                         a1 = fmaf(siphon_dsl::bf16_hi(wvs[r].w), x1.w, a1);\n\
                         acc[r] = a0 + a1;\n\
                     }}\n\
                 }};"
            );
        }
        QuantEncoding::F16 => {
            let _ = writeln!(
                out,
                "    auto accumulate_multi = [&](const uint4 (&wvs)[kRowsPerWarp], int vec_idx) {{\n\
                     const float4* xf4 = reinterpret_cast<const float4*>(x_smem + vec_idx * 8);\n\
                     const float4 x0 = xf4[0], x1 = xf4[1];\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                         uint32_t wd = wvs[r].x; float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&wd));\n\
                         float a0 = fmaf(wf.x, x0.x, acc[r]); float a1 = fmaf(wf.y, x0.y, 0.0f);\n\
                         wd = wvs[r].y; wf = __half22float2(*reinterpret_cast<const __half2*>(&wd));\n\
                         a0 = fmaf(wf.x, x0.z, a0); a1 = fmaf(wf.y, x0.w, a1);\n\
                         wd = wvs[r].z; wf = __half22float2(*reinterpret_cast<const __half2*>(&wd));\n\
                         a0 = fmaf(wf.x, x1.x, a0); a1 = fmaf(wf.y, x1.y, a1);\n\
                         wd = wvs[r].w; wf = __half22float2(*reinterpret_cast<const __half2*>(&wd));\n\
                         a0 = fmaf(wf.x, x1.z, a0); a1 = fmaf(wf.y, x1.w, a1);\n\
                         acc[r] = a0 + a1;\n\
                     }}\n\
                 }};"
            );
        }
        QuantEncoding::F64
        | QuantEncoding::F32
        | QuantEncoding::U8
        | QuantEncoding::U16
        | QuantEncoding::I32
        | QuantEncoding::U32
        | QuantEncoding::I64
        | QuantEncoding::U64 => {
            let _ = writeln!(
                out,
                "    auto accumulate_multi = [&](const uint4 (&wvs)[kRowsPerWarp], int vec_idx) {{\n\
                     const float4 x0 = *reinterpret_cast<const float4*>(x_smem + vec_idx * 4);\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                         const float4 wf = *reinterpret_cast<const float4*>(&wvs[r]);\n\
                         acc[r] = fmaf(wf.x, x0.x, fmaf(wf.y, x0.y, fmaf(wf.z, x0.z, fmaf(wf.w, x0.w, acc[r]))));\n\
                     }}\n\
                 }};"
            );
        }
    }

    if preload > 0 {
        let _ = writeln!(
            out,
            "    #pragma unroll\n\
             for (int s = 0; s < kPreloadStages; ++s) {{\n\
                 const int idx = vec_begin + s * 32 + lane;\n\
                 if (idx < vec_end) {{\n\
                     uint4 wvs[kRowsPerWarp];\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) wvs[r] = w_preload[r][s];\n\
                     accumulate_multi(wvs, idx);\n\
                 }}\n\
             }}"
        );
    }
    let unroll_hint = if low_reg_mode { 1 } else { 4 };
    if weight_enc == QuantEncoding::Nvfp4 {
        let _ = writeln!(
            out,
            "    #pragma unroll {unroll_hint}\n\
             for (int idx = vec_begin + kPreloadStages * 32 + lane; idx < vec_end; idx += 32) {{\n\
                 uint4 wvs[kRowsPerWarp];\n\
                 #pragma unroll\n\
                 for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                     const uint4* w_row_ptr = reinterpret_cast<const uint4*>(w_base_u8 + static_cast<size_t>(r) * row_bytes);\n\
                     wvs[r] = row_live[r] ? {load_call} : make_uint4(0, 0, 0, 0);\n\
                 }}\n\
                 accumulate_multi(wvs, idx);\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "    #pragma unroll {unroll_hint}\n\
             for (int idx = vec_begin + kPreloadStages * 32 + lane; idx < vec_end; idx += 32) {{\n\
                 uint4 wvs[kRowsPerWarp];\n\
                 #pragma unroll\n\
                 for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                     wvs[r] = row_live[r] ? {load_call} : make_uint4(0, 0, 0, 0);\n\
                 }}\n\
                 accumulate_multi(wvs, idx);\n\
             }}"
        );
    }
    if use_int8_smem {
        let _ = writeln!(
            out,
            "    #pragma unroll\n\
             for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                 acc[r] = static_cast<float>(acc_i32[r]);\n\
             }}"
        );
    }
}

fn pick_cuda_warp_grid(m_tiles: u32, n_tiles: u32, num_warps: u32) -> (u32, u32) {
    let mut best = (1u32, 1u32);
    let mut best_prod = 1u32;
    for wm in 1..=m_tiles {
        if !m_tiles.is_multiple_of(wm) {
            continue;
        }
        for wn in 1..=n_tiles {
            if !n_tiles.is_multiple_of(wn) {
                continue;
            }
            let prod = wm * wn;
            if prod <= num_warps
                && (prod > best_prod
                    || (prod == best_prod && wm.abs_diff(wn) < best.0.abs_diff(best.1)))
            {
                best = (wm, wn);
                best_prod = prod;
            }
        }
    }
    best
}

fn swizzle_expr_for_chunks(chunks: u32) -> &'static str {
    match chunks {
        8.. => "(c8) ^ ((r) & 7)",
        4 => "(c8) ^ (((r) >> 1) & 3)",
        _ => "(c8) ^ (((r) >> 2) & 1)",
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "Passes unpacked KernelBody::TiledGemm fields directly for multi-fragment CUDA MMA (NT/NN/TN/TT + accumulate) and general training codegen."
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
    arch: TargetArch,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let use_turing_tc = (arch == TargetArch::CudaSm75
        || matches!(
            sched.mma,
            MmaInst::CudaM16n8k8F16 | MmaInst::CudaM16n8k8F16Accum | MmaInst::CudaM8n8k16Int8
        ))
        && !trans_a
        && trans_b
        && !accumulate
        && matches!(
            (act_enc, weight_enc),
            (QuantEncoding::F16, QuantEncoding::F16) | (QuantEncoding::Int8, QuantEncoding::Int8)
        );
    if use_turing_tc {
        return emit_tiled_gemm_turing_sm75(out, sym, m, n, k, weight_enc, out_enc, program, req);
    }
    let use_wgmma = arch == TargetArch::CudaSm90a
        && sched.mma == MmaInst::CudaWgmmaSm90
        && !trans_a
        && trans_b
        && !accumulate
        && matches!(
            (act_enc, weight_enc),
            (QuantEncoding::Bf16, QuantEncoding::Bf16)
                | (QuantEncoding::F16, QuantEncoding::F16)
                | (QuantEncoding::Fp8E4m3, QuantEncoding::Fp8E4m3)
                | (QuantEncoding::Int8, QuantEncoding::Int8)
        );
    if use_wgmma {
        return emit_tiled_gemm_wgmma_sm90(
            out,
            sym,
            m,
            n,
            k,
            weight_enc,
            out_enc,
            program,
            pdl_enabled,
            req,
        );
    }
    let use_mxf4 = sched.mma == MmaInst::CudaMxf4Nvf4Sm120
        || (weight_enc == QuantEncoding::Nvfp4 && act_enc == QuantEncoding::Nvfp4);
    if use_mxf4 && !trans_a && trans_b && !accumulate {
        return emit_tiled_gemm_mxf4nvf4(
            out,
            sym,
            m,
            n,
            k,
            out_enc,
            program,
            is_sm89,
            pdl_enabled,
            req,
        );
    }
    let use_mxf8 = sched.mma == MmaInst::CudaMxf8Sm120
        || (weight_enc == QuantEncoding::Mxfp8 && act_enc == QuantEncoding::Mxfp8);
    if use_mxf8 && !trans_a && trans_b {
        return emit_tiled_gemm_mxf8(
            out,
            sym,
            m,
            n,
            k,
            out_enc,
            accumulate,
            program,
            is_sm89,
            pdl_enabled,
            req,
        );
    }
    let is_int8 = (act_enc == QuantEncoding::Int8 && weight_enc == QuantEncoding::Int8)
        || sched.mma == MmaInst::CudaM16n8k32Int8;
    if is_int8 {
        return emit_tiled_gemm_fp8_sm89(
            out,
            sym,
            m,
            n,
            k,
            out_enc,
            trans_a,
            trans_b,
            accumulate,
            true,
            program,
            is_sm89,
            pdl_enabled,
            req,
        );
    }
    let is_fp8 = act_enc == QuantEncoding::Fp8E4m3 && weight_enc == QuantEncoding::Fp8E4m3;
    if is_fp8 {
        return emit_tiled_gemm_fp8_sm89(
            out,
            sym,
            m,
            n,
            k,
            out_enc,
            trans_a,
            trans_b,
            accumulate,
            false,
            program,
            is_sm89,
            pdl_enabled,
            req,
        );
    }
    let is_bf16_or_f16 = matches!(act_enc, QuantEncoding::Bf16 | QuantEncoding::F16)
        && matches!(weight_enc, QuantEncoding::Bf16 | QuantEncoding::F16);
    if !is_bf16_or_f16 && (trans_a || !trans_b || accumulate) {
        return emit_tiled_gemm_general(
            out,
            sym,
            m,
            n,
            k,
            weight_enc,
            act_enc,
            out_enc,
            trans_a,
            trans_b,
            accumulate,
            program,
            pdl_enabled,
        );
    }
    let tm = (sched.tile_m.clamp(16, 128) / 16) * 16;
    let tn = (sched.tile_n.clamp(16, 128) / 8) * 8;
    let tk: u32 = match sched.tile_k {
        0..=23 => 16,
        24..=47 => 32,
        _ => 64,
    };
    let stages = sched.stages.clamp(1, 4);
    let num_warps = (sched.block_threads / 32).max(1);
    let (warp_rows, warp_cols) = pick_cuda_warp_grid(tm / 16, tn / 8, num_warps);
    let sub_m = (tm / 16) / warp_rows;
    let sub_n = (tn / 8) / warp_cols;
    let active_warps = warp_rows * warp_cols;
    let chunks_lhs = if trans_a { tm / 8 } else { tk / 8 };
    let chunks_rhs = if trans_b { tk / 8 } else { tn / 8 };
    let swizzle_lhs = swizzle_expr_for_chunks(chunks_lhs);
    let swizzle_rhs = swizzle_expr_for_chunks(chunks_rhs);
    let total_smem_bytes = (stages as usize) * ((tm + tn) as usize) * (tk as usize) * 2;
    let use_dynamic_smem = total_smem_bytes > 49_152;

    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);
    let grid_z = sched.split_k;

    let act_ty = act_enc.cuda_storage_type();
    let w_ty = weight_enc.cuda_storage_type();
    let effective_out_enc = req.quantize_out.unwrap_or(out_enc);
    let out_ty = if req.split_k_atomic_add {
        "float"
    } else {
        effective_out_enc.cuda_storage_type()
    };

    let mut params = vec![
        ptr_param(act_ty, "a", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(w_ty, "b", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
    ];
    if req.needs_residual {
        params.push(ptr_param(
            act_ty,
            "residual",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ));
    }
    if req.needs_bias {
        params.push(ptr_param(
            "float",
            "bias",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ));
    }
    params.push("int M".to_owned());
    params.push("int N".to_owned());
    params.push("int K".to_owned());
    params.push("int pdl_active".to_owned());

    let can_cp_async = matches!(act_enc, QuantEncoding::Bf16 | QuantEncoding::F16)
        && matches!(weight_enc, QuantEncoding::Bf16 | QuantEncoding::F16);
    let use_cp_async = matches!(sched.load_policy, LoadPolicy::CpAsync | LoadPolicy::TmaBulk)
        && stages >= 2
        && can_cp_async;
    let use_f16_accum = sched.mma == MmaInst::CudaM16n8k16F16Accum
        && act_enc == QuantEncoding::F16
        && weight_enc == QuantEncoding::F16;
    let mma_call = match sched.mma {
        MmaInst::CudaM16n8k16F16Accum if use_f16_accum => "siphon_dsl::mma_f16_m16n8k16_f16",
        MmaInst::CudaM16n8k16F16 | MmaInst::CudaM16n8k16F16Accum => "siphon_dsl::mma_f16_m16n8k16",
        _ => "siphon_dsl::mma_bf16_m16n8k16",
    };
    let lb_attr = if (sub_m * sub_n) > 8
        && sched.block_threads >= 256
        && sched.occupancy.min_blocks_per_sm >= 2
    {
        format!("__launch_bounds__({}, 1)", sched.block_threads)
    } else {
        launch_bounds_attr(sched)
    };

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        lb_attr,
        params.join(",\n    ")
    );
    let smem_decl = if use_dynamic_smem {
        "extern __shared__ __align__(128) uint16_t dyn_smem[];\n\
         uint16_t (*smem_a)[kTileM * kTileK] = reinterpret_cast<uint16_t (*)[kTileM * kTileK]>(dyn_smem);\n\
         uint16_t (*smem_b)[kTileN * kTileK] = reinterpret_cast<uint16_t (*)[kTileN * kTileK]>(dyn_smem + kStages * kTileM * kTileK);"
    } else {
        "__shared__ alignas(128) uint16_t smem_a[kStages][kTileM * kTileK];\n\
         __shared__ alignas(128) uint16_t smem_b[kStages][kTileN * kTileK];"
    };
    let _ = writeln!(
        out,
        "    constexpr int kTileM = {tm};\n\
         constexpr int kTileN = {tn};\n\
         constexpr int kTileK = {tk};\n\
         constexpr int kChunksA = {chunks_lhs};\n\
         constexpr int kChunksB = {chunks_rhs};\n\
         constexpr int kStages = {stages};\n\
         constexpr int kBlockThreads = {};\n\
         constexpr int kSubM = {sub_m};\n\
         constexpr int kSubN = {sub_n};\n\
         constexpr int kWnGrid = {warp_cols};\n\
         constexpr int kActiveWarps = {active_warps};\n\
         constexpr int kDefaultM = {m};\n\
         constexpr int kDefaultN = {n};\n\
         constexpr int kDefaultK = {k};\n\
         (void)kDefaultM; (void)kDefaultN; (void)kDefaultK;\n\
         // L2-friendly CTA swizzling (4 on small-L2 Turing/GA102, 8 on large-L2 A100/Ada/Hopper/Blackwell).\n\
         const int linear_cta = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);\n\
         constexpr int kGroupM = (SIPHON_CUDA_SM == 75 || SIPHON_CUDA_SM == 86) ? 4 : 8;\n\
         const int group_ctas = kGroupM * static_cast<int>(gridDim.x);\n\
         const int group_id = linear_cta / group_ctas;\n\
         const int first_m = group_id * kGroupM;\n\
         const int rem_m = static_cast<int>(gridDim.y) - first_m;\n\
         const int group_m = (rem_m < kGroupM) ? rem_m : kGroupM;\n\
         const int tile_m0 = (first_m + (linear_cta % group_m)) * kTileM;\n\
         const int tile_n0 = ((linear_cta % group_ctas) / group_m) * kTileN;\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int warp = tid >> 5;\n\
         const int lane = tid & 31;\n\
         auto swizzle_a = [](int r, int c8) -> int {{ return {swizzle_lhs}; }};\n\
         auto swizzle_b = [](int r, int c8) -> int {{ return {swizzle_rhs}; }};\n\
         {smem_decl}",
        sched.block_threads
    );

    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    let is_mma = matches!(
        sched.mma,
        MmaInst::CudaM16n8k16Bf16
            | MmaInst::CudaM16n8k16F16
            | MmaInst::CudaM16n8k16F16Accum
            | MmaInst::CudaMxf4Nvf4Sm120
            | MmaInst::CudaMxf8Sm120
    );
    let double_buf_frags = (sub_m * sub_n) <= 8;
    let lhs_tile_vecs = (tm * tk) / 8;
    let rhs_tile_vecs = (tn * tk) / 8;
    let use_cutlass_fast_path = use_cp_async
        && is_mma
        && tk >= 32
        && (sub_m * sub_n) <= 16
        && active_warps == num_warps
        && lhs_tile_vecs.is_multiple_of(sched.block_threads)
        && rhs_tile_vecs.is_multiple_of(sched.block_threads);

    if use_f16_accum {
        let _ = writeln!(
            out,
            "\n    uint32_t acc[kSubM][kSubN][2];\n\
             #pragma unroll\n\
             for (int mi = 0; mi < kSubM; ++mi) {{\n\
                 #pragma unroll\n\
                 for (int ni = 0; ni < kSubN; ++ni) {{\n\
                     acc[mi][ni][0] = 0u; acc[mi][ni][1] = 0u;\n\
                 }}\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "\n    float acc[kSubM][kSubN][4];\n\
             #pragma unroll\n\
             for (int mi = 0; mi < kSubM; ++mi) {{\n\
                 #pragma unroll\n\
                 for (int ni = 0; ni < kSubN; ++ni) {{\n\
                     acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;\n\
                 }}\n\
             }}"
        );
    }
    let _ = writeln!(
        out,
        "    const int warp_m0 = (warp / kWnGrid) * (kSubM * 16);\n\
         const int warp_n0 = (warp % kWnGrid) * (kSubN * 8);\n\
         const int a_lane_row = lane & 15;\n\
         const int a_lane_c8 = lane >> 4;\n\
         const int a_km_row = ((lane >> 4) * 8) + (lane & 7);\n\
         const int a_km_m8 = (lane >> 3) & 1;\n\
         const int b_lane_row4 = ((lane >> 4) * 8) + (lane & 7);\n\
         const int b_lane_c8 = (lane >> 3) & 1;\n\
         const int b_kn_row = lane & 15;\n\
         const int b_kn_n8 = lane >> 4;\n\
         (void)a_lane_row; (void)a_lane_c8; (void)a_km_row; (void)a_km_m8;\n\
         (void)b_lane_row4; (void)b_lane_c8; (void)b_kn_row; (void)b_kn_n8;\n\
         const int num_k_tiles = (K + kTileK - 1) / kTileK;"
    );

    if use_cutlass_fast_path {
        let pending = stages.saturating_sub(2);
        let k_steps = tk / 16;
        let lhs_vecs_pt = lhs_tile_vecs / sched.block_threads;
        let rhs_vecs_pt = rhs_tile_vecs / sched.block_threads;
        let b_loads = sub_n.div_ceil(2);

        let a_cp_init = if trans_a {
            "                     const int rk = v / kChunksA;\n\
                     const int cm8 = v % kChunksA;\n\
                     const int scm8 = swizzle_a(rk, cm8);\n\
                     a_cp_smem[i] = smem_a_base + static_cast<uint32_t>((rk * kChunksA + scm8) * 16);\n\
                     a_cp_ptr[i] = reinterpret_cast<const uint16_t*>(a) + static_cast<size_t>(rk) * M + (tile_m0 + cm8 * 8);"
        } else {
            "                     const int r = v / kChunksA;\n\
                     const int c8 = v % kChunksA;\n\
                     const int sc8 = swizzle_a(r, c8);\n\
                     a_cp_smem[i] = smem_a_base + static_cast<uint32_t>((r * kChunksA + sc8) * 16);\n\
                     a_cp_ptr[i] = reinterpret_cast<const uint16_t*>(a) + static_cast<size_t>(tile_m0 + r) * K + c8 * 8;"
        };
        let a_cp_step = if trans_a {
            "static_cast<size_t>(kTileK) * M"
        } else {
            "kTileK"
        };
        let b_cp_init = if trans_b {
            "                     const int r = v / kChunksB;\n\
                     const int c8 = v % kChunksB;\n\
                     const int sc8 = swizzle_b(r, c8);\n\
                     b_cp_smem[i] = smem_b_base + static_cast<uint32_t>((r * kChunksB + sc8) * 16);\n\
                     b_cp_ptr[i] = reinterpret_cast<const uint16_t*>(b) + static_cast<size_t>(tile_n0 + r) * K + c8 * 8;"
        } else {
            "                     const int rk = v / kChunksB;\n\
                     const int cn8 = v % kChunksB;\n\
                     const int scn8 = swizzle_b(rk, cn8);\n\
                     b_cp_smem[i] = smem_b_base + static_cast<uint32_t>((rk * kChunksB + scn8) * 16);\n\
                     b_cp_ptr[i] = reinterpret_cast<const uint16_t*>(b) + static_cast<size_t>(rk) * N + (tile_n0 + cn8 * 8);"
        };
        let b_cp_step = if trans_b {
            "kTileK"
        } else {
            "static_cast<size_t>(kTileK) * N"
        };

        let a_ld_init = if trans_a {
            "                     const int m8 = (warp_m0 >> 3) + mi * 2 + a_km_m8;\n\
                     const int sm8 = swizzle_a(a_km_row, m8);\n\
                     a_ld_base[mi] = smem_a_base + static_cast<uint32_t>((a_km_row * kChunksA + sm8) * 16);"
        } else {
            "                     const int ar = warp_m0 + mi * 16 + a_lane_row;\n\
                     const int asc8 = swizzle_a(ar, a_lane_c8);\n\
                     a_ld_base[mi] = smem_a_base + static_cast<uint32_t>((ar * kChunksA + asc8) * 16);"
        };
        let b_ld_init = if trans_b {
            "                     const int br = warp_n0 + bi * 16 + b_lane_row4;\n\
                     const int bsc8 = swizzle_b(br, b_lane_c8);\n\
                     b_ld_base[bi] = smem_b_base + static_cast<uint32_t>((br * kChunksB + bsc8) * 16);"
        } else {
            "                     const int n8 = (warp_n0 >> 3) + bi * 2 + b_kn_n8;\n\
                     const int sn8 = swizzle_b(b_kn_row, n8);\n\
                     b_ld_base[bi] = smem_b_base + static_cast<uint32_t>((b_kn_row * kChunksB + sn8) * 16);"
        };
        let odd_b_init = if sub_n.is_multiple_of(2) {
            ""
        } else if trans_b {
            "                 {\n\
                     const int br = warp_n0 + (kSubN - 1) * 8 + (lane & 7);\n\
                     const int bsc8 = swizzle_b(br, b_lane_c8);\n\
                     b_ld_base[kBLoads - 1] = smem_b_base + static_cast<uint32_t>((br * kChunksB + bsc8) * 16);\n\
                 }\n"
        } else {
            "                 {\n\
                     const int n8 = (warp_n0 >> 3) + (kSubN - 1);\n\
                     const int sn8 = swizzle_b(b_kn_row, n8);\n\
                     b_ld_base[kBLoads - 1] = smem_b_base + static_cast<uint32_t>((b_kn_row * kChunksB + sn8) * 16);\n\
                 }\n"
        };

        let a_ld_stmt = if trans_a {
            "siphon_dsl::ldmatrix_x4_trans_smem(fa[buf][mi], a_ld_base[mi] + a_soff + ks_idx * static_cast<uint32_t>(16 * kTileM * 2));"
        } else {
            "siphon_dsl::ldmatrix_x4_smem(fa[buf][mi], (a_ld_base[mi] + a_soff) ^ (ks_idx * 32u));"
        };
        let b_ld_stmt = if trans_b {
            "siphon_dsl::ldmatrix_x4_smem(fb4, (b_ld_base[bi] + b_soff) ^ (ks_idx * 32u));"
        } else {
            "siphon_dsl::ldmatrix_x4_trans_smem(fb4, b_ld_base[bi] + b_soff + ks_idx * static_cast<uint32_t>(16 * kTileN * 2));"
        };
        let odd_b_load = if sub_n.is_multiple_of(2) {
            ""
        } else if trans_b {
            "                     siphon_dsl::ldmatrix_x2_smem(fb[buf][kSubN - 1], (b_ld_base[kBLoads - 1] + b_soff) ^ (ks_idx * 32u));\n"
        } else {
            "                     siphon_dsl::ldmatrix_x2_trans_smem(fb[buf][kSubN - 1], b_ld_base[kBLoads - 1] + b_soff + ks_idx * static_cast<uint32_t>(16 * kTileN * 2));\n"
        };

        let align_cond = match (trans_a, trans_b) {
            (false, true) => "((K % kTileK) == 0)",
            (false, false) => "((K % kTileK) == 0) && ((N & 7) == 0)",
            (true, false) => "((K % kTileK) == 0) && ((M & 7) == 0) && ((N & 7) == 0)",
            (true, true) => "((K % kTileK) == 0) && ((M & 7) == 0)",
        };

        let init_frag_load = if double_buf_frags {
            "                 load_frag_fast(0, 0u, 0u, 0u);\n"
        } else {
            ""
        };
        let b_ld_decls = if double_buf_frags {
            format!(
                "                 uint32_t b_ld_base[kBLoads];\n\
                 #pragma unroll\n\
                 for (int bi = 0; bi < kSubN / 2; ++bi) {{\n\
{b_ld_init}\n\
                 }}\n\
{odd_b_init}"
            )
        } else {
            String::new()
        };
        let (a_ld_decls, frag_decls, load_and_mma_defs) = if double_buf_frags {
            (
                format!(
                    "                 uint32_t a_ld_base[kSubM];\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {{\n\
{a_ld_init}\n\
                 }}"
                ),
                "                 uint32_t fa[2][kSubM][4];\n\
                 uint32_t fb[2][kSubN][2];",
                format!(
                    "                 auto load_frag_fast = [&](int buf, uint32_t a_soff, uint32_t b_soff, uint32_t ks_idx) {{\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         {a_ld_stmt}\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int bi = 0; bi < kSubN / 2; ++bi) {{\n\
                         uint32_t fb4[4];\n\
                         {b_ld_stmt}\n\
                         fb[buf][bi * 2][0] = fb4[0]; fb[buf][bi * 2][1] = fb4[1];\n\
                         fb[buf][bi * 2 + 1][0] = fb4[2]; fb[buf][bi * 2 + 1][1] = fb4[3];\n\
                     }}\n\
{odd_b_load}\
                 }};\n\
                 auto run_mma = [&](int cur, uint32_t a_soff_arg, uint32_t b_soff_arg, uint32_t ks_arg) {{\n\
                     (void)a_soff_arg; (void)b_soff_arg; (void)ks_arg;\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         #pragma unroll\n\
                         for (int nj = 0; nj < kSubN; ++nj) {{\n\
                             const int ni = (mi & 1) ? (kSubN - 1 - nj) : nj;\n\
                             {mma_call}(acc[mi][ni], fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], fb[cur][ni][0], fb[cur][ni][1]);\n\
                         }}\n\
                     }}\n\
                 }};"
                ),
            )
        } else {
            let a_ld_stream = if trans_a {
                "const int m8 = (warp_m0 >> 3) + mi * 2 + a_km_m8;\n\
                         const uint32_t a_addr = smem_a_base + static_cast<uint32_t>((a_km_row * kChunksA + swizzle_a(a_km_row, m8)) * 16) + a_soff + ks_idx * static_cast<uint32_t>(16 * kTileM * 2);\n\
                         siphon_dsl::ldmatrix_x4_trans_smem(fa_cur, a_addr);"
                    .to_owned()
            } else {
                "const uint32_t a_addr = (a_ld_base0 + static_cast<uint32_t>(mi * 16 * kTileK * 2) + a_soff) ^ (ks_idx * 32u);\n\
                         siphon_dsl::ldmatrix_x4_smem(fa_cur, a_addr);"
                    .to_owned()
            };
            let a_decl = if trans_a {
                String::new()
            } else {
                "                 const int ar0 = warp_m0 + a_lane_row;\n\
                 const uint32_t a_ld_base0 = smem_a_base + static_cast<uint32_t>((ar0 * kChunksA + swizzle_a(ar0, a_lane_c8)) * 16);"
                    .to_owned()
            };
            let b_ld_stream = if trans_b {
                "const int br = warp_n0 + bi * 16 + b_lane_row4;\n\
                         const uint32_t b_addr = (smem_b_base + static_cast<uint32_t>((br * kChunksB + swizzle_b(br, b_lane_c8)) * 16) + b_soff) ^ (ks_idx * 32u);\n\
                         siphon_dsl::ldmatrix_x4_smem(fb4, b_addr);"
            } else {
                "const int n8 = (warp_n0 >> 3) + bi * 2 + b_kn_n8;\n\
                         const uint32_t b_addr = smem_b_base + static_cast<uint32_t>((b_kn_row * kChunksB + swizzle_b(b_kn_row, n8)) * 16) + b_soff + ks_idx * static_cast<uint32_t>(16 * kTileN * 2);\n\
                         siphon_dsl::ldmatrix_x4_trans_smem(fb4, b_addr);"
            };
            let odd_b_stream = if sub_n.is_multiple_of(2) {
                ""
            } else if trans_b {
                "                     {\n\
                         const int br = warp_n0 + (kSubN - 1) * 8 + (lane & 7);\n\
                         const uint32_t b_addr = (smem_b_base + static_cast<uint32_t>((br * kChunksB + swizzle_b(br, b_lane_c8)) * 16) + b_soff) ^ (ks_idx * 32u);\n\
                         siphon_dsl::ldmatrix_x2_smem(fb[0][kSubN - 1], b_addr);\n\
                     }\n"
            } else {
                "                     {\n\
                         const int n8 = (warp_n0 >> 3) + (kSubN - 1);\n\
                         const uint32_t b_addr = smem_b_base + static_cast<uint32_t>((b_kn_row * kChunksB + swizzle_b(b_kn_row, n8)) * 16) + b_soff + ks_idx * static_cast<uint32_t>(16 * kTileN * 2);\n\
                         siphon_dsl::ldmatrix_x2_trans_smem(fb[0][kSubN - 1], b_addr);\n\
                     }\n"
            };
            (
                a_decl,
                "",
                format!(
                    "                 auto run_mma = [&](int cur, uint32_t a_soff, uint32_t b_soff, uint32_t ks_idx) {{\n\
                     (void)cur;\n\
                     uint32_t fb[1][kSubN][2];\n\
                     #pragma unroll\n\
                     for (int bi = 0; bi < kSubN / 2; ++bi) {{\n\
                         uint32_t fb4[4];\n\
                         {b_ld_stream}\n\
                         fb[0][bi * 2][0] = fb4[0]; fb[0][bi * 2][1] = fb4[1];\n\
                         fb[0][bi * 2 + 1][0] = fb4[2]; fb[0][bi * 2 + 1][1] = fb4[3];\n\
                     }}\n\
{odd_b_stream}\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         uint32_t fa_cur[4];\n\
                         {a_ld_stream}\n\
                         #pragma unroll\n\
                         for (int nj = 0; nj < kSubN; ++nj) {{\n\
                             const int ni = (mi & 1) ? (kSubN - 1 - nj) : nj;\n\
                             {mma_call}(acc[mi][ni], fa_cur[0], fa_cur[1], fa_cur[2], fa_cur[3], fb[0][ni][0], fb[0][ni][1]);\n\
                         }}\n\
                     }}\n\
                 }};"
                ),
            )
        };
        let compact_cp = !double_buf_frags
            && sched.block_threads.is_multiple_of(chunks_lhs * 8)
            && sched.block_threads.is_multiple_of(chunks_rhs * 8);
        let (cp_decls, issue_defs) = if compact_cp {
            let a_row_dim = if trans_a { "M" } else { "K" };
            let b_row_dim = if trans_b { "K" } else { "N" };
            let a_cp0 = a_cp_init
                .replace("a_cp_smem[i]", "a_cp_smem0")
                .replace("a_cp_ptr[i]", "a_cp_ptr0");
            let b_cp0 = b_cp_init
                .replace("b_cp_smem[i]", "b_cp_smem0")
                .replace("b_cp_ptr[i]", "b_cp_ptr0");
            (
                format!(
                    "                 uint32_t a_cp_smem0;\n\
                 const uint16_t* a_cp_ptr0;\n\
                 {{\n\
                     const int v = tid;\n\
{a_cp0}\n\
                 }}\n\
                 uint32_t b_cp_smem0;\n\
                 const uint16_t* b_cp_ptr0;\n\
                 {{\n\
                     const int v = tid;\n\
{b_cp0}\n\
                 }}"
                ),
                format!(
                    "                 auto issue_a = [&](uint32_t a_soff) {{\n\
                     #pragma unroll\n\
                     for (int i = 0; i < kAVecsPT; ++i) {{\n\
                         siphon_dsl::cp_async16_cg_smem(a_cp_smem0 + a_soff + static_cast<uint32_t>(i * kBlockThreads * 16), a_cp_ptr0 + static_cast<size_t>(i * (kBlockThreads / kChunksA)) * {a_row_dim});\n\
                     }}\n\
                     a_cp_ptr0 += {a_cp_step};\n\
                 }};\n\
                 auto issue_b = [&](uint32_t b_soff) {{\n\
                     #pragma unroll\n\
                     for (int i = 0; i < kBVecsPT; ++i) {{\n\
                         siphon_dsl::cp_async16_cg_smem(b_cp_smem0 + b_soff + static_cast<uint32_t>(i * kBlockThreads * 16), b_cp_ptr0 + static_cast<size_t>(i * (kBlockThreads / kChunksB)) * {b_row_dim});\n\
                     }}\n\
                     b_cp_ptr0 += {b_cp_step};\n\
                 }};"
                ),
            )
        } else {
            (
                format!(
                    "                 uint32_t a_cp_smem[kAVecsPT];\n\
                 const uint16_t* a_cp_ptr[kAVecsPT];\n\
                 #pragma unroll\n\
                 for (int i = 0; i < kAVecsPT; ++i) {{\n\
                     const int v = tid + i * kBlockThreads;\n\
{a_cp_init}\n\
                 }}\n\
                 uint32_t b_cp_smem[kBVecsPT];\n\
                 const uint16_t* b_cp_ptr[kBVecsPT];\n\
                 #pragma unroll\n\
                 for (int i = 0; i < kBVecsPT; ++i) {{\n\
                     const int v = tid + i * kBlockThreads;\n\
{b_cp_init}\n\
                 }}"
                ),
                format!(
                    "                 auto issue_a = [&](uint32_t a_soff) {{\n\
                     #pragma unroll\n\
                     for (int i = 0; i < kAVecsPT; ++i) {{\n\
                         siphon_dsl::cp_async16_cg_smem(a_cp_smem[i] + a_soff, a_cp_ptr[i]);\n\
                         a_cp_ptr[i] += {a_cp_step};\n\
                     }}\n\
                 }};\n\
                 auto issue_b = [&](uint32_t b_soff) {{\n\
                     #pragma unroll\n\
                     for (int i = 0; i < kBVecsPT; ++i) {{\n\
                         siphon_dsl::cp_async16_cg_smem(b_cp_smem[i] + b_soff, b_cp_ptr[i]);\n\
                         b_cp_ptr[i] += {b_cp_step};\n\
                     }}\n\
                 }};"
                ),
            )
        };
        let _ = writeln!(
            out,
            "\n    // CUTLASS-grade branchless unrolled mainloop for interior tiles (supports NT, NN/dX, TN/dW, TT):\n\
             // precomputed uint32_t SMEM offsets, XOR-swizzled ldmatrix(.trans), compile-time stage rotation, and interleaved cp.async + HMMA.\n\
             const bool full_m = (tile_m0 + kTileM <= M);\n\
             const bool full_n = (tile_n0 + kTileN <= N);\n\
             if (full_m && full_n && {align_cond} && num_k_tiles >= kStages) {{\n\
                 constexpr int kAVecsPT = {lhs_vecs_pt};\n\
                 constexpr int kBVecsPT = {rhs_vecs_pt};\n\
                 constexpr int kBLoads = {b_loads};\n\
                 (void)kBLoads;\n\
                 constexpr uint32_t kStageABytes = kTileM * kTileK * 2;\n\
                 constexpr uint32_t kStageBBytes = kTileN * kTileK * 2;\n\
                 const uint32_t smem_a_base = siphon_dsl::smem_addr(&smem_a[0][0]);\n\
                 const uint32_t smem_b_base = siphon_dsl::smem_addr(&smem_b[0][0]);\n\
{cp_decls}\n\
{a_ld_decls}\n\
{b_ld_decls}\
{frag_decls}\n\
{load_and_mma_defs}\n\
{issue_defs}\n\
                 #pragma unroll\n\
                 for (uint32_t s = 0; s < kStages - 1; ++s) {{\n\
                     issue_a(s * kStageABytes);\n\
                     issue_b(s * kStageBBytes);\n\
                     siphon_dsl::cp_async_commit();\n\
                 }}\n\
                 siphon_dsl::cp_async_wait<{pending}>();\n\
                 __syncthreads();\n\
{init_frag_load}\
                 const int main_iters = num_k_tiles - (kStages - 1);\n\
                 int kt = 0;\n\
                 for (; kt + kStages <= main_iters; kt += kStages) {{"
        );
        for s in 0..stages {
            let w_stage = (s + stages - 1) % stages;
            let next_r = (s + 1) % stages;
            for ks in 0..k_steps {
                if double_buf_frags {
                    let cur = ks & 1;
                    let nxt = (ks + 1) & 1;
                    if ks == 0 {
                        let _ = writeln!(
                            out,
                            "            load_frag_fast(1, {s}u * kStageABytes, {s}u * kStageBBytes, 1u);\n\
                             issue_a({w_stage}u * kStageABytes);\n\
                             run_mma(0, {s}u * kStageABytes, {s}u * kStageBBytes, 0u);"
                        );
                    } else if ks + 1 < k_steps {
                        let next_ks = ks + 1;
                        let _ = writeln!(
                            out,
                            "            load_frag_fast({nxt}, {s}u * kStageABytes, {s}u * kStageBBytes, {next_ks}u);\n\
                             run_mma({cur}, {s}u * kStageABytes, {s}u * kStageBBytes, {ks}u);"
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "            issue_b({w_stage}u * kStageBBytes);\n\
                             siphon_dsl::cp_async_commit();\n\
                             run_mma({cur}, {s}u * kStageABytes, {s}u * kStageBBytes, {ks}u);"
                        );
                    }
                } else if ks == 0 {
                    let _ = writeln!(
                        out,
                        "            issue_a({w_stage}u * kStageABytes);\n\
                         run_mma(0, {s}u * kStageABytes, {s}u * kStageBBytes, 0u);"
                    );
                } else if ks + 1 < k_steps {
                    let _ = writeln!(
                        out,
                        "            run_mma(0, {s}u * kStageABytes, {s}u * kStageBBytes, {ks}u);"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "            issue_b({w_stage}u * kStageBBytes);\n\
                         siphon_dsl::cp_async_commit();\n\
                         run_mma(0, {s}u * kStageABytes, {s}u * kStageBBytes, {ks}u);"
                    );
                }
            }
            if double_buf_frags {
                let _ = writeln!(
                    out,
                    "            siphon_dsl::cp_async_wait<{pending}>();\n\
                     __syncthreads();\n\
                     load_frag_fast(0, {next_r}u * kStageABytes, {next_r}u * kStageBBytes, 0u);"
                );
            } else {
                let _ = writeln!(
                    out,
                    "            siphon_dsl::cp_async_wait<{pending}>();\n\
                     __syncthreads();"
                );
            }
        }
        let _ = writeln!(
            out,
            "        }}\n\
             for (; kt < main_iters; ++kt) {{\n\
                 const uint32_t s = static_cast<uint32_t>(kt % kStages);\n\
                 const uint32_t ws = static_cast<uint32_t>((kt + kStages - 1) % kStages);\n\
                 const uint32_t ns = static_cast<uint32_t>((kt + 1) % kStages);\n\
                 const uint32_t a_so = s * kStageABytes;\n\
                 const uint32_t b_so = s * kStageBBytes;"
        );
        for ks in 0..k_steps {
            if double_buf_frags {
                let cur = ks & 1;
                let nxt = (ks + 1) & 1;
                if ks == 0 {
                    let _ = writeln!(
                        out,
                        "            load_frag_fast(1, a_so, b_so, 1u);\n\
                         issue_a(ws * kStageABytes);\n\
                         run_mma(0, a_so, b_so, 0u);"
                    );
                } else if ks + 1 < k_steps {
                    let next_ks = ks + 1;
                    let _ = writeln!(
                        out,
                        "            load_frag_fast({nxt}, a_so, b_so, {next_ks}u);\n\
                         run_mma({cur}, a_so, b_so, {ks}u);"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "            issue_b(ws * kStageBBytes);\n\
                         siphon_dsl::cp_async_commit();\n\
                         run_mma({cur}, a_so, b_so, {ks}u);"
                    );
                }
            } else if ks == 0 {
                let _ = writeln!(
                    out,
                    "            issue_a(ws * kStageABytes);\n\
                     run_mma(0, a_so, b_so, 0u);"
                );
            } else if ks + 1 < k_steps {
                let _ = writeln!(out, "            run_mma(0, a_so, b_so, {ks}u);");
            } else {
                let _ = writeln!(
                    out,
                    "            issue_b(ws * kStageBBytes);\n\
                     siphon_dsl::cp_async_commit();\n\
                     run_mma(0, a_so, b_so, {ks}u);"
                );
            }
        }
        if double_buf_frags {
            let _ = writeln!(
                out,
                "            siphon_dsl::cp_async_wait<{pending}>();\n\
                 __syncthreads();\n\
                 load_frag_fast(0, ns * kStageABytes, ns * kStageBBytes, 0u);\n\
             }}"
            );
        } else {
            let _ = writeln!(
                out,
                "            (void)ns;\n\
                 siphon_dsl::cp_async_wait<{pending}>();\n\
                 __syncthreads();\n\
             }}"
            );
        }
        let _ = writeln!(
            out,
            "         for (; kt < num_k_tiles; ++kt) {{\n\
                 const uint32_t s = static_cast<uint32_t>(kt % kStages);\n\
                 const uint32_t a_so = s * kStageABytes;\n\
                 const uint32_t b_so = s * kStageBBytes;"
        );
        for ks in 0..k_steps {
            if double_buf_frags {
                let cur = ks & 1;
                let nxt = (ks + 1) & 1;
                if ks + 1 < k_steps {
                    let next_ks = ks + 1;
                    let _ = writeln!(
                        out,
                        "            load_frag_fast({nxt}, a_so, b_so, {next_ks}u);\n\
                         run_mma({cur}, a_so, b_so, {ks}u);"
                    );
                } else {
                    let _ = writeln!(out, "            run_mma({cur}, a_so, b_so, {ks}u);");
                }
            } else {
                let _ = writeln!(out, "            run_mma(0, a_so, b_so, {ks}u);");
            }
        }
        if double_buf_frags {
            let _ = writeln!(
                out,
                "            if (kt + 1 < num_k_tiles) {{\n\
                     const uint32_t ns = static_cast<uint32_t>((kt + 1) % kStages);\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                     load_frag_fast(0, ns * kStageABytes, ns * kStageBBytes, 0u);\n\
                 }}\n\
             }}\n\
         }} else {{"
            );
        } else {
            let _ = writeln!(
                out,
                "            if (kt + 1 < num_k_tiles) {{\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                 }}\n\
             }}\n\
         }} else {{"
            );
        }
    }

    // General fallback (handles partial edge tiles, small K < kStages * kTileK, and non-cp.async conversions).
    let a_edge_load = if trans_a {
        match act_enc {
            QuantEncoding::Bf16 | QuantEncoding::F16 => {
                "reinterpret_cast<const uint16_t*>(a)[static_cast<size_t>(k0 + rk) * M + (tile_m0 + cm)]"
            }
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
                "__bfloat16_as_ushort(__float2bfloat16_rn(siphon_dsl::e4m3_to_f32(reinterpret_cast<const uint8_t*>(a)[static_cast<size_t>(k0 + rk) * M + (tile_m0 + cm)])))"
            }
            _ => {
                "__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(a[static_cast<size_t>(k0 + rk) * M + (tile_m0 + cm)])))"
            }
        }
    } else {
        match act_enc {
            QuantEncoding::Bf16 | QuantEncoding::F16 => {
                "reinterpret_cast<const uint16_t*>(a)[static_cast<size_t>(tile_m0 + r) * K + (k0 + c)]"
            }
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
                "__bfloat16_as_ushort(__float2bfloat16_rn(siphon_dsl::e4m3_to_f32(reinterpret_cast<const uint8_t*>(a)[static_cast<size_t>(tile_m0 + r) * K + (k0 + c)])))"
            }
            _ => {
                "__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(a[static_cast<size_t>(tile_m0 + r) * K + (k0 + c)])))"
            }
        }
    };
    let b_edge_load = if trans_b {
        match weight_enc {
            QuantEncoding::Bf16 | QuantEncoding::F16 => {
                "reinterpret_cast<const uint16_t*>(b)[static_cast<size_t>(tile_n0 + r) * K + (k0 + c)]"
            }
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
                "__bfloat16_as_ushort(__float2bfloat16_rn(siphon_dsl::e4m3_to_f32(reinterpret_cast<const uint8_t*>(b)[static_cast<size_t>(tile_n0 + r) * K + (k0 + c)])))"
            }
            _ => {
                "__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(b[static_cast<size_t>(tile_n0 + r) * K + (k0 + c)])))"
            }
        }
    } else {
        match weight_enc {
            QuantEncoding::Bf16 | QuantEncoding::F16 => {
                "reinterpret_cast<const uint16_t*>(b)[static_cast<size_t>(k0 + rk) * N + (tile_n0 + cn)]"
            }
            QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
                "__bfloat16_as_ushort(__float2bfloat16_rn(siphon_dsl::e4m3_to_f32(reinterpret_cast<const uint8_t*>(b)[static_cast<size_t>(k0 + rk) * N + (tile_n0 + cn)])))"
            }
            _ => {
                "__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(b[static_cast<size_t>(k0 + rk) * N + (tile_n0 + cn)])))"
            }
        }
    };
    let load_lhs_sync_loop = if trans_a {
        format!(
            "for (int idx = tid; idx < kTileK * kTileM; idx += kBlockThreads) {{\n\
                 const int rk = idx / kTileM;\n\
                 const int cm = idx % kTileM;\n\
                 const int scm8 = swizzle_a(rk, cm >> 3);\n\
                 smem_a[stage][(rk * kChunksA + scm8) * 8 + (cm & 7)] = (k0 + rk < K && tile_m0 + cm < M) ? ({a_edge_load}) : 0u;\n\
             }}"
        )
    } else {
        format!(
            "for (int idx = tid; idx < kTileM * kTileK; idx += kBlockThreads) {{\n\
                 const int r = idx / kTileK;\n\
                 const int c = idx % kTileK;\n\
                 const int sc8 = swizzle_a(r, c >> 3);\n\
                 smem_a[stage][(r * kChunksA + sc8) * 8 + (c & 7)] = (tile_m0 + r < M && k0 + c < K) ? ({a_edge_load}) : 0u;\n\
             }}"
        )
    };
    let weight_sync_loop = if trans_b {
        format!(
            "for (int idx = tid; idx < kTileN * kTileK; idx += kBlockThreads) {{\n\
                 const int r = idx / kTileK;\n\
                 const int c = idx % kTileK;\n\
                 const int sc8 = swizzle_b(r, c >> 3);\n\
                 smem_b[stage][(r * kChunksB + sc8) * 8 + (c & 7)] = (tile_n0 + r < N && k0 + c < K) ? ({b_edge_load}) : 0u;\n\
             }}"
        )
    } else {
        format!(
            "for (int idx = tid; idx < kTileK * kTileN; idx += kBlockThreads) {{\n\
                 const int rk = idx / kTileN;\n\
                 const int cn = idx % kTileN;\n\
                 const int scn8 = swizzle_b(rk, cn >> 3);\n\
                 smem_b[stage][(rk * kChunksB + scn8) * 8 + (cn & 7)] = (k0 + rk < K && tile_n0 + cn < N) ? ({b_edge_load}) : 0u;\n\
             }}"
        )
    };
    let _ = writeln!(
        out,
        "    auto load_stage_sync = [&](int stage, int k0) {{\n\
             {load_lhs_sync_loop}\n\
             {weight_sync_loop}\n\
             __syncthreads();\n\
         }};\n\
         for (int kt = 0; kt < num_k_tiles; ++kt) {{\n\
             const int stage = kt % kStages;\n\
             load_stage_sync(stage, kt * kTileK);"
    );

    if is_mma {
        let a_fb_load = if trans_a {
            "const int rk = kk + a_km_row;\n\
             const int m8 = (warp_m0 >> 3) + mi * 2 + a_km_m8;\n\
             const int sm8 = swizzle_a(rk, m8);\n\
             siphon_dsl::ldmatrix_x4_trans(fa[mi], &smem_a[stage][(rk * kChunksA + sm8) * 8]);"
        } else {
            "const int ar = warp_m0 + mi * 16 + a_lane_row;\n\
             const int asc8 = swizzle_a(ar, (kk >> 3) + a_lane_c8);\n\
             siphon_dsl::ldmatrix_x4(fa[mi], &smem_a[stage][(ar * kChunksA + asc8) * 8]);"
        };
        let b_fb_load = if trans_b {
            "const int br = warp_n0 + ni * 8 + b_lane_row4;\n\
             const int bsc8 = swizzle_b(br, (kk >> 3) + b_lane_c8);\n\
             siphon_dsl::ldmatrix_x4(fb4, &smem_b[stage][(br * kChunksB + bsc8) * 8]);"
        } else {
            "const int rk = kk + b_kn_row;\n\
             const int n8 = (warp_n0 >> 3) + ni + b_kn_n8;\n\
             const int sn8 = swizzle_b(rk, n8);\n\
             siphon_dsl::ldmatrix_x4_trans(fb4, &smem_b[stage][(rk * kChunksB + sn8) * 8]);"
        };
        let odd_b_fb = if sub_n.is_multiple_of(2) {
            ""
        } else if trans_b {
            "                 {\n\
                     constexpr int ni = kSubN - 1;\n\
                     const int br = warp_n0 + ni * 8 + (lane & 7);\n\
                     const int bsc8 = swizzle_b(br, (kk >> 3) + b_lane_c8);\n\
                     siphon_dsl::ldmatrix_x2(fb_buf[ni], &smem_b[stage][(br * kChunksB + bsc8) * 8]);\n\
                 }\n"
        } else {
            "                 {\n\
                     constexpr int ni = kSubN - 1;\n\
                     const int rk = kk + b_kn_row;\n\
                     const int n8 = (warp_n0 >> 3) + ni;\n\
                     const int sn8 = swizzle_b(rk, n8);\n\
                     siphon_dsl::ldmatrix_x2_trans(fb_buf[ni], &smem_b[stage][(rk * kChunksB + sn8) * 8]);\n\
                 }\n"
        };
        let _ = writeln!(
            out,
            "        if (warp < kActiveWarps) {{\n\
                 #pragma unroll\n\
                 for (int kk = 0; kk < kTileK; kk += 16) {{\n\
                     uint32_t fa[kSubM][4];\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         {a_fb_load}\n\
                     }}\n\
                     uint32_t fb_buf[kSubN][2];\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni + 1 < kSubN; ni += 2) {{\n\
                         uint32_t fb4[4];\n\
                         {b_fb_load}\n\
                         fb_buf[ni][0] = fb4[0]; fb_buf[ni][1] = fb4[1];\n\
                         fb_buf[ni + 1][0] = fb4[2]; fb_buf[ni + 1][1] = fb4[3];\n\
                     }}\n\
{odd_b_fb}\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < kSubN; ++ni) {{\n\
                             {mma_call}(acc[mi][ni], fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], fb_buf[ni][0], fb_buf[ni][1]);\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}"
        );
    } else {
        let a0_idx = if trans_a {
            "(kk * kChunksA + swizzle_a(kk, out_rows[0] >> 3)) * 8 + (out_rows[0] & 7)"
        } else {
            "(out_rows[0] * kChunksA + swizzle_a(out_rows[0], kk >> 3)) * 8 + (kk & 7)"
        };
        let a1_idx = if trans_a {
            "(kk * kChunksA + swizzle_a(kk, out_rows[1] >> 3)) * 8 + (out_rows[1] & 7)"
        } else {
            "(out_rows[1] * kChunksA + swizzle_a(out_rows[1], kk >> 3)) * 8 + (kk & 7)"
        };
        let b0_idx = if trans_b {
            "(out_cols[0] * kChunksB + swizzle_b(out_cols[0], kk >> 3)) * 8 + (kk & 7)"
        } else {
            "(kk * kChunksB + swizzle_b(kk, out_cols[0] >> 3)) * 8 + (out_cols[0] & 7)"
        };
        let b1_idx = if trans_b {
            "(out_cols[1] * kChunksB + swizzle_b(out_cols[1], kk >> 3)) * 8 + (kk & 7)"
        } else {
            "(kk * kChunksB + swizzle_b(kk, out_cols[1] >> 3)) * 8 + (out_cols[1] & 7)"
        };
        let _ = writeln!(
            out,
            "        if (warp < kActiveWarps) {{\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {{\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kSubN; ++ni) {{\n\
                         const int out_rows[2] = {{warp_m0 + mi * 16 + (lane >> 2), warp_m0 + mi * 16 + (lane >> 2) + 8}};\n\
                         const int out_cols[2] = {{warp_n0 + ni * 8 + (lane & 3) * 2, warp_n0 + ni * 8 + (lane & 3) * 2 + 1}};\n\
                         for (int kk = 0; kk < kTileK; ++kk) {{\n\
                             const float a0 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&smem_a[stage][{a0_idx}]));\n\
                             const float a1 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&smem_a[stage][{a1_idx}]));\n\
                             const float b0 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&smem_b[stage][{b0_idx}]));\n\
                             const float b1 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&smem_b[stage][{b1_idx}]));\n\
                             acc[mi][ni][0] = fmaf(a0, b0, acc[mi][ni][0]);\n\
                             acc[mi][ni][1] = fmaf(a0, b1, acc[mi][ni][1]);\n\
                             acc[mi][ni][2] = fmaf(a1, b0, acc[mi][ni][2]);\n\
                             acc[mi][ni][3] = fmaf(a1, b1, acc[mi][ni][3]);\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}"
        );
    }

    let _ = writeln!(out, "        __syncthreads();\n    }}");
    if use_cutlass_fast_path {
        let _ = writeln!(out, "    }}");
    }

    if use_f16_accum {
        emit_cuda_gemm_epilogue_store_f16_accum(out, effective_out_enc, accumulate, true);
    } else {
        emit_cuda_gemm_epilogue_store(out, effective_out_enc, accumulate, program, req);
    }

    [grid_x, grid_y, grid_z]
}

fn emit_cuda_gemm_epilogue_store_f16_accum(
    out: &mut String,
    effective_out_enc: QuantEncoding,
    accumulate: bool,
    close_fn: bool,
) {
    let close_brace = if close_fn { "\n}" } else { "" };
    if effective_out_enc == QuantEncoding::F16 && !accumulate {
        let _ = writeln!(
            out,
            "\n    if (warp < kActiveWarps) {{\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {{\n\
                     const int r0 = tile_m0 + warp_m0 + mi * 16 + (lane >> 2);\n\
                     const int r1 = r0 + 8;\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kSubN; ++ni) {{\n\
                         const int c0 = tile_n0 + warp_n0 + ni * 8 + (lane & 3) * 2;\n\
                         if (r0 < M && c0 + 1 < N) {{\n\
                             *reinterpret_cast<uint32_t*>(&out[static_cast<size_t>(r0) * N + c0]) = acc[mi][ni][0];\n\
                         }} else if (r0 < M && c0 < N) {{\n\
                             out[static_cast<size_t>(r0) * N + c0] = __low2half(*reinterpret_cast<const __half2*>(&acc[mi][ni][0]));\n\
                         }}\n\
                         if (r1 < M && c0 + 1 < N) {{\n\
                             *reinterpret_cast<uint32_t*>(&out[static_cast<size_t>(r1) * N + c0]) = acc[mi][ni][1];\n\
                         }} else if (r1 < M && c0 < N) {{\n\
                             out[static_cast<size_t>(r1) * N + c0] = __low2half(*reinterpret_cast<const __half2*>(&acc[mi][ni][1]));\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}{close_brace}"
        );
    } else {
        let _ = writeln!(
            out,
            "\n    if (warp < kActiveWarps) {{\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {{\n\
                     const int r0 = tile_m0 + warp_m0 + mi * 16 + (lane >> 2);\n\
                     const int r1 = r0 + 8;\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kSubN; ++ni) {{\n\
                         const int c0 = tile_n0 + warp_n0 + ni * 8 + (lane & 3) * 2;\n\
                         const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&acc[mi][ni][0]));\n\
                         const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&acc[mi][ni][1]));\n\
                         if (r0 < M && c0 < N) siphon_dsl::store_elem(out, static_cast<size_t>(r0) * N + c0, f0.x);\n\
                         if (r0 < M && c0 + 1 < N) siphon_dsl::store_elem(out, static_cast<size_t>(r0) * N + c0 + 1, f0.y);\n\
                         if (r1 < M && c0 < N) siphon_dsl::store_elem(out, static_cast<size_t>(r1) * N + c0, f1.x);\n\
                         if (r1 < M && c0 + 1 < N) siphon_dsl::store_elem(out, static_cast<size_t>(r1) * N + c0 + 1, f1.y);\n\
                     }}\n\
                 }}\n\
             }}{close_brace}"
        );
    }
}

fn emit_cuda_gemm_epilogue_store(
    out: &mut String,
    effective_out_enc: QuantEncoding,
    accumulate: bool,
    program: &KernelProgram,
    req: EpilogueRequirements,
) {
    emit_cuda_gemm_epilogue_store_layout(
        out,
        effective_out_enc,
        accumulate,
        false,
        false,
        false,
        true,
        program,
        req,
    );
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "Supports normal and interleaved M/N MMA output layouts across vectorized bf162/half2, scaled W8A8 INT8, and general epilogues."
)]
fn emit_cuda_gemm_epilogue_store_layout(
    out: &mut String,
    effective_out_enc: QuantEncoding,
    accumulate: bool,
    interleave_m: bool,
    interleave_n: bool,
    scaled_ab: bool,
    close_fn: bool,
    program: &KernelProgram,
    req: EpilogueRequirements,
) {
    let close_brace = if close_fn { "\n}" } else { "" };
    let only_scale_outer = scaled_ab
        && program.epilogue.len() == 1
        && matches!(program.epilogue[0], crate::dsl::EpilogueOp::ScaleOuter);
    let fast_vec2_store = (program.epilogue.is_empty() || only_scale_outer)
        && !req.split_k_atomic_add
        && matches!(effective_out_enc, QuantEncoding::Bf16 | QuantEncoding::F16);
    let out_rows_expr = if interleave_m {
        "{tile_m0 + warp_m0 + mi * 16 + (lane >> 2) * 2, tile_m0 + warp_m0 + mi * 16 + (lane >> 2) * 2 + 1}"
    } else {
        "{tile_m0 + warp_m0 + mi * 16 + (lane >> 2), tile_m0 + warp_m0 + mi * 16 + (lane >> 2) + 8}"
    };
    if fast_vec2_store {
        let (vec_ty, pack_fn, unpack_fn, scalar_fn, scalar_to_f32) =
            if effective_out_enc == QuantEncoding::Bf16 {
                (
                    "__nv_bfloat162",
                    "__floats2bfloat162_rn",
                    "__bfloat1622float2",
                    "__float2bfloat16_rn",
                    "__bfloat162float",
                )
            } else {
                (
                    "__half2",
                    "__floats2half2_rn",
                    "__half22float2",
                    "__float2half_rn",
                    "__half2float",
                )
            };
        let vec_acc_stmt = if accumulate {
            format!(
                "const float2 prev = {unpack_fn}(*reinterpret_cast<const {vec_ty}*>(&out[static_cast<size_t>(r) * N + c0]));\n\
                 v0 += prev.x; v1 += prev.y;"
            )
        } else {
            String::new()
        };
        let scalar_acc0 = if accumulate {
            format!("v0 += {scalar_to_f32}(out[static_cast<size_t>(r) * N + c0]);")
        } else {
            String::new()
        };
        let scalar_acc1 = if accumulate {
            format!("v1 += {scalar_to_f32}(out[static_cast<size_t>(r) * N + c0 + 1]);")
        } else {
            String::new()
        };
        if interleave_n {
            let vec_acc_hi = if accumulate {
                format!(
                    "const float2 prev2 = {unpack_fn}(*reinterpret_cast<const {vec_ty}*>(&out[static_cast<size_t>(r) * N + c0 + 2]));\n\
                     v2 += prev2.x; v3 += prev2.y;"
                )
            } else {
                String::new()
            };
            let scalar_acc2 = if accumulate {
                format!("v2 += {scalar_to_f32}(out[static_cast<size_t>(r) * N + c0 + 2]);")
            } else {
                String::new()
            };
            let scalar_acc3 = if accumulate {
                format!("v3 += {scalar_to_f32}(out[static_cast<size_t>(r) * N + c0 + 3]);")
            } else {
                String::new()
            };
            let scale_ab_4 = if only_scale_outer {
                "const float sa = (scale_a != nullptr) ? scale_a[r] : 1.0f;\n\
                 v0 *= sa * ((scale_b != nullptr && c0 < N) ? __ldg(&scale_b[c0]) : 1.0f);\n\
                 v1 *= sa * ((scale_b != nullptr && c0 + 1 < N) ? __ldg(&scale_b[c0 + 1]) : 1.0f);\n\
                 v2 *= sa * ((scale_b != nullptr && c0 + 2 < N) ? __ldg(&scale_b[c0 + 2]) : 1.0f);\n\
                 v3 *= sa * ((scale_b != nullptr && c0 + 3 < N) ? __ldg(&scale_b[c0 + 3]) : 1.0f);"
            } else {
                ""
            };
            let _ = writeln!(
                out,
                "\n    // Vectorized 64-bit (2x bf162/half2) de-interleaving epilogue stores for transposed-B FP8/INT8 MMA fragments.\n\
                 if (warp < kActiveWarps) {{\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         const int out_rows[2] = {out_rows_expr};\n\
                         #pragma unroll\n\
                         for (int bi = 0; bi < kSubN / 2; ++bi) {{\n\
                             const int c0 = tile_n0 + warp_n0 + bi * 16 + (lane & 3) * 4;\n\
                             #pragma unroll\n\
                             for (int ri = 0; ri < 2; ++ri) {{\n\
                                 const int r = out_rows[ri];\n\
                                 if (r < M) {{\n\
                                     float v0 = static_cast<float>(acc[mi][bi * 2][ri * 2]);\n\
                                     float v1 = static_cast<float>(acc[mi][bi * 2 + 1][ri * 2]);\n\
                                     float v2 = static_cast<float>(acc[mi][bi * 2][ri * 2 + 1]);\n\
                                     float v3 = static_cast<float>(acc[mi][bi * 2 + 1][ri * 2 + 1]);\n\
                                     {scale_ab_4}\n\
                                     if (c0 + 3 < N && ((N & 3) == 0)) {{\n\
                                         {vec_acc_stmt}\n\
                                         {vec_acc_hi}\n\
                                         const {vec_ty} p0 = {pack_fn}(v0, v1);\n\
                                         const {vec_ty} p1 = {pack_fn}(v2, v3);\n\
                                         const uint2 packed = make_uint2(*reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1));\n\
                                         *reinterpret_cast<uint2*>(&out[static_cast<size_t>(r) * N + c0]) = packed;\n\
                                     }} else {{\n\
                                         if (c0 < N) {{ {scalar_acc0} out[static_cast<size_t>(r) * N + c0] = {scalar_fn}(v0); }}\n\
                                         if (c0 + 1 < N) {{ {scalar_acc1} out[static_cast<size_t>(r) * N + c0 + 1] = {scalar_fn}(v1); }}\n\
                                         if (c0 + 2 < N) {{ {scalar_acc2} out[static_cast<size_t>(r) * N + c0 + 2] = {scalar_fn}(v2); }}\n\
                                         if (c0 + 3 < N) {{ {scalar_acc3} out[static_cast<size_t>(r) * N + c0 + 3] = {scalar_fn}(v3); }}\n\
                                     }}\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}{close_brace}"
            );
        } else {
            let scale_ab_2 = if only_scale_outer {
                "const float sa = (scale_a != nullptr) ? scale_a[r] : 1.0f;\n\
                 v0 *= sa * ((scale_b != nullptr && c0 < N) ? __ldg(&scale_b[c0]) : 1.0f);\n\
                 v1 *= sa * ((scale_b != nullptr && c0 + 1 < N) ? __ldg(&scale_b[c0 + 1]) : 1.0f);"
            } else {
                ""
            };
            let _ = writeln!(
                out,
                "\n    // Vectorized 32-bit bf162/half2 epilogue stores for all kSubM x kSubN 16x8 MMA fragments.\n\
                 if (warp < kActiveWarps) {{\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         const int out_rows[2] = {out_rows_expr};\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < kSubN; ++ni) {{\n\
                             const int c0 = tile_n0 + warp_n0 + ni * 8 + (lane & 3) * 2;\n\
                             #pragma unroll\n\
                             for (int ri = 0; ri < 2; ++ri) {{\n\
                                 const int r = out_rows[ri];\n\
                                 if (r < M) {{\n\
                                     float v0 = static_cast<float>(acc[mi][ni][ri * 2]);\n\
                                     float v1 = static_cast<float>(acc[mi][ni][ri * 2 + 1]);\n\
                                     {scale_ab_2}\n\
                                     if (c0 + 1 < N && ((N & 1) == 0)) {{\n\
                                         {vec_acc_stmt}\n\
                                         *reinterpret_cast<{vec_ty}*>(&out[static_cast<size_t>(r) * N + c0]) = {pack_fn}(v0, v1);\n\
                                     }} else {{\n\
                                         if (c0 < N) {{ {scalar_acc0} out[static_cast<size_t>(r) * N + c0] = {scalar_fn}(v0); }}\n\
                                         if (c0 + 1 < N) {{ {scalar_acc1} out[static_cast<size_t>(r) * N + c0 + 1] = {scalar_fn}(v1); }}\n\
                                     }}\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}{close_brace}"
            );
        }
    } else if effective_out_enc == QuantEncoding::I32
        && program.epilogue.is_empty()
        && !req.split_k_atomic_add
    {
        let out_cols_expr = if interleave_n {
            "{tile_n0 + warp_n0 + (ni & ~1) * 8 + (lane & 3) * 4 + (ni & 1), tile_n0 + warp_n0 + (ni & ~1) * 8 + (lane & 3) * 4 + (ni & 1) + 2}"
        } else {
            "{tile_n0 + warp_n0 + ni * 8 + (lane & 3) * 2, tile_n0 + warp_n0 + ni * 8 + (lane & 3) * 2 + 1}"
        };
        let store_stmt = if accumulate {
            "out[out_idx] += static_cast<int32_t>(acc[mi][ni][ri * 2 + ci]);"
        } else {
            "out[out_idx] = static_cast<int32_t>(acc[mi][ni][ri * 2 + ci]);"
        };
        let _ = writeln!(
            out,
            "\n    // Exact 32-bit integer epilogue stores (zero FP32 rounding loss for INT8xINT8->INT32 MMA).\n\
             if (warp < kActiveWarps) {{\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {{\n\
                     const int out_rows[2] = {out_rows_expr};\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kSubN; ++ni) {{\n\
                         const int out_cols[2] = {out_cols_expr};\n\
                         #pragma unroll\n\
                         for (int ri = 0; ri < 2; ++ri) {{\n\
                             #pragma unroll\n\
                             for (int ci = 0; ci < 2; ++ci) {{\n\
                                 const int r = out_rows[ri];\n\
                                 const int c = out_cols[ci];\n\
                                 if (r < M && c < N) {{\n\
                                     const size_t out_idx = static_cast<size_t>(r) * N + c;\n\
                                     {store_stmt}\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}{close_brace}"
        );
    } else {
        let acc_add = if accumulate {
            format!("val += {};", cuda_to_f32(effective_out_enc, "out[out_idx]"))
        } else {
            String::new()
        };
        let out_cols_expr = if interleave_n {
            "{tile_n0 + warp_n0 + (ni & ~1) * 8 + (lane & 3) * 4 + (ni & 1), tile_n0 + warp_n0 + (ni & ~1) * 8 + (lane & 3) * 4 + (ni & 1) + 2}"
        } else {
            "{tile_n0 + warp_n0 + ni * 8 + (lane & 3) * 2, tile_n0 + warp_n0 + ni * 8 + (lane & 3) * 2 + 1}"
        };
        let _ = writeln!(
            out,
            "\n    // Store all kSubM x kSubN 16x8 MMA fragment accumulators with fused epilogue.\n\
             if (warp < kActiveWarps) {{\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {{\n\
                     const int out_rows[2] = {out_rows_expr};\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kSubN; ++ni) {{\n\
                         const int out_cols[2] = {out_cols_expr};\n\
                         #pragma unroll\n\
                         for (int ri = 0; ri < 2; ++ri) {{\n\
                             #pragma unroll\n\
                             for (int ci = 0; ci < 2; ++ci) {{\n\
                                 const int r = out_rows[ri];\n\
                                 const int c = out_cols[ci];\n\
                                 if (r < M && c < N) {{\n\
                                     const int out_idx = r * N + c;\n\
                                     float val = static_cast<float>(acc[mi][ni][ri * 2 + ci]);\n\
                                     {acc_add}"
        );
        let outer_scale_expr = if scaled_ab {
            "((scale_a != nullptr ? scale_a[r] : 1.0f) * (scale_b != nullptr ? __ldg(&scale_b[c]) : 1.0f))"
        } else {
            "1.0f"
        };
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: outer_scale_expr,
            residual_expr: "siphon_dsl::load_act_f32(residual, out_idx)",
            bias_expr: "bias[c]",
            scatter_weight: "1.0f",
            out_buf: "out",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: effective_out_enc,
            indent: "                                ",
        };
        out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "                            }}\n                        }}\n                    }}\n                }}\n            }}\n        }}{close_brace}"
        );
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "Emits native Ada sm_89 / Blackwell sm_120a FP8 E4M3 m16n8k32 Tensor Core GEMM across NT/NN/TN/TT + accumulate."
)]
fn emit_tiled_gemm_fp8_sm89(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    out_enc: QuantEncoding,
    trans_a: bool,
    trans_b: bool,
    accumulate: bool,
    is_int8: bool,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let tm = (sched.tile_m.clamp(16, 128) / 16) * 16;
    let tn = (sched.tile_n.clamp(16, 128) / 8) * 8;
    let tk: u32 = match sched.tile_k {
        0..=95 => 64,
        _ => 128,
    };
    let stages = sched.stages.clamp(2, 4);
    let num_warps = (sched.block_threads / 32).max(1);
    let (warp_rows, warp_cols) = pick_cuda_warp_grid(tm / 16, tn / 8, num_warps);
    let sub_m = (tm / 16) / warp_rows;
    let sub_n = (tn / 8) / warp_cols;
    let active_warps = warp_rows * warp_cols;
    let chunks_k = tk / 16;
    let chunks_m = (tm / 16).max(1);
    let chunks_n = (tn / 16).max(1);
    let swizzle_k = swizzle_expr_for_chunks(chunks_k);
    let swizzle_m = swizzle_expr_for_chunks(chunks_m);
    let swizzle_n = swizzle_expr_for_chunks(chunks_n);
    let total_smem_bytes = (stages as usize) * ((tm + tn) as usize) * (tk as usize);
    let use_dynamic_smem = total_smem_bytes > 49_152;
    let k_steps = tk / 32;
    let ta_lit = if trans_a { "true" } else { "false" };
    let tb_lit = if trans_b { "true" } else { "false" };

    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);
    let grid_z = sched.split_k;

    let effective_out_enc = req.quantize_out.unwrap_or(out_enc);
    let out_ty = if req.split_k_atomic_add {
        "float"
    } else {
        effective_out_enc.cuda_storage_type()
    };

    let scaled_ab = is_int8 && req.needs_outer_scale;
    let in_ty = if is_int8 { "int8_t" } else { "uint8_t" };
    let mut params = vec![
        ptr_param(in_ty, "a", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(in_ty, "b", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
    ];
    if scaled_ab {
        params.push(ptr_param(
            "float",
            "scale_a",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ));
        params.push(ptr_param(
            "float",
            "scale_b",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ));
    }
    if req.needs_residual {
        params.push(ptr_param(
            "__nv_bfloat16",
            "residual",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ));
    }
    if req.needs_bias {
        params.push(ptr_param(
            "float",
            "bias",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ));
    }
    params.push("int M".to_owned());
    params.push("int N".to_owned());
    params.push("int K".to_owned());
    params.push("int pdl_active".to_owned());

    let smem_decl = if use_dynamic_smem {
        "extern __shared__ __align__(128) uint8_t dyn_smem[];\n\
         uint8_t (*smem_a)[kTileM * kTileK] = reinterpret_cast<uint8_t (*)[kTileM * kTileK]>(dyn_smem);\n\
         uint8_t (*smem_b)[kTileN * kTileK] = reinterpret_cast<uint8_t (*)[kTileN * kTileK]>(dyn_smem + kStages * kTileM * kTileK);"
    } else {
        "__shared__ alignas(128) uint8_t smem_a[kStages][kTileM * kTileK];\n\
         __shared__ alignas(128) uint8_t smem_b[kStages][kTileN * kTileK];"
    };

    let smem_carveout_note = sched
        .preferred_smem_carveout(
            &program.body,
            if is_sm89 {
                TargetArch::CudaSm89
            } else {
                TargetArch::CudaSm120a
            },
        )
        .map_or_else(String::new, |pct| {
            format!("// PREFERRED_SHARED_MEMORY_CARVEOUT = {pct}\n")
        });
    let (warp_spec_producer_warps, warp_spec_consumer_warps) = match sched.warp_spec {
        WarpSpecialize::ProducerConsumer {
            producer_warps,
            consumer_warps,
        } => (producer_warps, consumer_warps),
        WarpSpecialize::None => (0, active_warps),
    };
    let use_tma_hint = sched.load_policy == LoadPolicy::TmaBulk && !is_sm89;
    let swizzle_cta_code = match sched.l2_swizzle {
        L2Swizzle::ColGroup { group_n } => format!(
            "         const int linear_cta = static_cast<int>(blockIdx.x) * static_cast<int>(gridDim.y) + static_cast<int>(blockIdx.y);\n\
         constexpr int kGroupN = {group_n};\n\
         const int group_ctas = kGroupN * static_cast<int>(gridDim.y);\n\
         const int group_id = linear_cta / group_ctas;\n\
         const int first_n = group_id * kGroupN;\n\
         const int rem_n = static_cast<int>(gridDim.x) - first_n;\n\
         const int group_n = (rem_n < kGroupN) ? rem_n : kGroupN;\n\
         const int tile_n0 = (first_n + (linear_cta % group_n)) * kTileN;\n\
         const int tile_m0 = ((linear_cta % group_ctas) / group_n) * kTileM;"
        ),
        L2Swizzle::RowGroup { group_m } => format!(
            "         const int linear_cta = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);\n\
         constexpr int kGroupM = {group_m};\n\
         const int group_ctas = kGroupM * static_cast<int>(gridDim.x);\n\
         const int group_id = linear_cta / group_ctas;\n\
         const int first_m = group_id * kGroupM;\n\
         const int rem_m = static_cast<int>(gridDim.y) - first_m;\n\
         const int group_m = (rem_m < kGroupM) ? rem_m : kGroupM;\n\
         const int tile_m0 = (first_m + (linear_cta % group_m)) * kTileM;\n\
         const int tile_n0 = ((linear_cta % group_ctas) / group_m) * kTileN;"
        ),
        L2Swizzle::None => "         const int linear_cta = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);\n\
         constexpr int kGroupM = 8;\n\
         const int group_ctas = kGroupM * static_cast<int>(gridDim.x);\n\
         const int group_id = linear_cta / group_ctas;\n\
         const int first_m = group_id * kGroupM;\n\
         const int rem_m = static_cast<int>(gridDim.y) - first_m;\n\
         const int group_m = (rem_m < kGroupM) ? rem_m : kGroupM;\n\
         const int tile_m0 = (first_m + (linear_cta % group_m)) * kTileM;\n\
         const int tile_n0 = ((linear_cta % group_ctas) / group_m) * kTileN;"
            .to_owned(),
    };
    let _ = writeln!(
        out,
        "\n{smem_carveout_note}extern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    let lhs_swizzle_decl = if trans_a {
        format!("         auto swizzle_m = [](int r, int c8) -> int {{ return {swizzle_m}; }};\n")
    } else {
        String::new()
    };
    let rhs_swizzle_decl = if trans_b {
        String::new()
    } else {
        format!("         auto swizzle_n = [](int r, int c8) -> int {{ return {swizzle_n}; }};\n")
    };
    let _ = writeln!(
        out,
        "    constexpr int kTileM = {tm};\n\
         constexpr int kTileN = {tn};\n\
         constexpr int kTileK = {tk};\n\
         constexpr int kChunksK = {chunks_k};\n\
         constexpr int kChunksM = {chunks_m};\n\
         constexpr int kChunksN = {chunks_n};\n\
         constexpr bool kTransA = {ta_lit};\n\
         constexpr bool kTransB = {tb_lit};\n\
         constexpr int kStages = {stages};\n\
         constexpr int kBlockThreads = {};\n\
         constexpr int kSubM = {sub_m};\n\
         constexpr int kSubN = {sub_n};\n\
         constexpr int kWnGrid = {warp_cols};\n\
         constexpr int kActiveWarps = {active_warps};\n\
         constexpr int kProducerWarps = {warp_spec_producer_warps};\n\
         constexpr int kConsumerWarps = {warp_spec_consumer_warps};\n\
         constexpr bool kUseTmaBulk = {use_tma_hint};\n\
         constexpr int kDefaultM = {m};\n\
         constexpr int kDefaultN = {n};\n\
         constexpr int kDefaultK = {k};\n\
         (void)kDefaultM; (void)kDefaultN; (void)kDefaultK;\n\
         (void)kProducerWarps; (void)kConsumerWarps; (void)kUseTmaBulk;\n\
{swizzle_cta_code}\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int warp = tid >> 5;\n\
         const int lane = tid & 31;\n\
         auto swizzle_k = [](int r, int c8) -> int {{ return {swizzle_k}; }};\n\
{lhs_swizzle_decl}\
{rhs_swizzle_decl}\
         (void)kChunksM; (void)kChunksN; (void)kTransA; (void)kTransB;\n\
         {smem_decl}",
        sched.block_threads
    );
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    let lhs_tile_vecs = (tm * tk) / 16;
    let rhs_tile_vecs = (tn * tk) / 16;
    let use_fast = active_warps == num_warps
        && (sub_m * sub_n) <= 16
        && lhs_tile_vecs.is_multiple_of(sched.block_threads)
        && rhs_tile_vecs.is_multiple_of(sched.block_threads)
        && (!trans_a || tm.is_multiple_of(16))
        && (trans_b || (tn.is_multiple_of(16) && sub_n.is_multiple_of(2)));
    let pending = stages.saturating_sub(2);

    let use_f16_accum = !is_int8
        && sched.mma == MmaInst::CudaM16n8k32Fp8F16Accum
        && !trans_a
        && trans_b
        && !accumulate;
    let (acc_ty, acc_zero, mma_fn) = if is_int8 {
        ("int32_t", "0", "siphon_dsl::mma_int8_m16n8k32")
    } else if use_f16_accum {
        ("uint32_t", "0u", "siphon_dsl::mma_fp8_m16n8k32_f16")
    } else {
        ("float", "0.0f", "siphon_dsl::mma_fp8_m16n8k32")
    };

    if use_f16_accum {
        let _ = writeln!(
            out,
            "\n    uint32_t acc[kSubM][kSubN][2];\n\
             #pragma unroll\n\
             for (int mi = 0; mi < kSubM; ++mi) {{\n\
                 #pragma unroll\n\
                 for (int ni = 0; ni < kSubN; ++ni) {{\n\
                     acc[mi][ni][0] = 0u; acc[mi][ni][1] = 0u;\n\
                 }}\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "\n    {acc_ty} acc[kSubM][kSubN][4];\n\
             #pragma unroll\n\
             for (int mi = 0; mi < kSubM; ++mi) {{\n\
                 #pragma unroll\n\
                 for (int ni = 0; ni < kSubN; ++ni) {{\n\
                     acc[mi][ni][0] = {acc_zero}; acc[mi][ni][1] = {acc_zero}; acc[mi][ni][2] = {acc_zero}; acc[mi][ni][3] = {acc_zero};\n\
                 }}\n\
             }}"
        );
    }
    let _ = writeln!(
        out,
        "    const int warp_m0 = (warp / kWnGrid) * (kSubM * 16);\n\
         const int warp_n0 = (warp % kWnGrid) * (kSubN * 8);\n\
         const int a_lane_row = lane & 15;\n\
         const int a_lane_c8 = lane >> 4;\n\
         const int b_lane_row4 = ((lane >> 4) * 8) + (lane & 7);\n\
         const int b_lane_c8 = (lane >> 3) & 1;\n\
         const int num_k_tiles = (K + kTileK - 1) / kTileK;"
    );

    if use_fast {
        let lhs_vecs_pt = lhs_tile_vecs / sched.block_threads;
        let rhs_vecs_pt = rhs_tile_vecs / sched.block_threads;
        let b_loads = if trans_b { sub_n.div_ceil(2) } else { sub_n };
        let a_cp_init = if trans_a {
            "                     const int r = v / kChunksM;\n\
                     const int c8 = v % kChunksM;\n\
                     const int sc8 = swizzle_m(r, c8);\n\
                     a_cp_smem[i] = smem_a_base + static_cast<uint32_t>((r * kChunksM + sc8) * 16);\n\
                     a_cp_ptr[i] = reinterpret_cast<const uint8_t*>(a) + static_cast<size_t>(r) * M + (tile_m0 + c8 * 16);"
        } else {
            "                     const int r = v / kChunksK;\n\
                     const int c8 = v % kChunksK;\n\
                     const int sc8 = swizzle_k(r, c8);\n\
                     a_cp_smem[i] = smem_a_base + static_cast<uint32_t>((r * kChunksK + sc8) * 16);\n\
                     a_cp_ptr[i] = reinterpret_cast<const uint8_t*>(a) + static_cast<size_t>(tile_m0 + r) * K + c8 * 16;"
        };
        let b_cp_init = if trans_b {
            "                     const int r = v / kChunksK;\n\
                     const int c8 = v % kChunksK;\n\
                     const int sc8 = swizzle_k(r, c8);\n\
                     b_cp_smem[i] = smem_b_base + static_cast<uint32_t>((r * kChunksK + sc8) * 16);\n\
                     b_cp_ptr[i] = reinterpret_cast<const uint8_t*>(b) + static_cast<size_t>(tile_n0 + r) * K + c8 * 16;"
        } else {
            "                     const int r = v / kChunksN;\n\
                     const int c8 = v % kChunksN;\n\
                     const int sc8 = swizzle_n(r, c8);\n\
                     b_cp_smem[i] = smem_b_base + static_cast<uint32_t>((r * kChunksN + sc8) * 16);\n\
                     b_cp_ptr[i] = reinterpret_cast<const uint8_t*>(b) + static_cast<size_t>(r) * N + (tile_n0 + c8 * 16);"
        };
        let a_cp_step = if trans_a {
            "static_cast<size_t>(kTileK) * M"
        } else {
            "kTileK"
        };
        let b_cp_step = if trans_b {
            "kTileK"
        } else {
            "static_cast<size_t>(kTileK) * N"
        };
        let a_ld_init = if trans_a {
            "                 uint32_t a_ld_base[kSubM];\n\
                 {\n\
                     // Zero-SHFL hardware ldmatrix.m8n8.x4.trans.shared.b16 over 32 K-rows x 16 M-cols.\n\
                     const int r_k = ((lane >> 4) * 16) + ((lane & 6) << 1) + (((lane >> 3) & 1) * 2) + (lane & 1);\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {\n\
                         const int cm16 = (warp_m0 + mi * 16) >> 4;\n\
                         const int scm16 = swizzle_m(r_k, cm16);\n\
                         a_ld_base[mi] = smem_a_base + static_cast<uint32_t>((r_k * kChunksM + scm16) * 16);\n\
                     }\n\
                 }"
        } else {
            "                 uint32_t a_ld_base[kSubM];\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {\n\
                     const int ar = warp_m0 + mi * 16 + a_lane_row;\n\
                     const int asc8 = swizzle_k(ar, a_lane_c8);\n\
                     a_ld_base[mi] = smem_a_base + static_cast<uint32_t>((ar * kChunksK + asc8) * 16);\n\
                 }"
        };
        let b_ld_init = if trans_b {
            let odd_b = if sub_n.is_multiple_of(2) {
                ""
            } else {
                "                 {\n\
                     const int br = warp_n0 + (kSubN - 1) * 8 + (lane & 7);\n\
                     const int bsc8 = swizzle_k(br, b_lane_c8);\n\
                     b_ld_base[kBLoads - 1] = smem_b_base + static_cast<uint32_t>((br * kChunksK + bsc8) * 16);\n\
                 }"
            };
            format!(
                "                 uint32_t b_ld_base[kBLoads];\n\
                 #pragma unroll\n\
                 for (int bi = 0; bi < kSubN / 2; ++bi) {{\n\
                     const int br = warp_n0 + bi * 16 + b_lane_row4;\n\
                     const int bsc8 = swizzle_k(br, b_lane_c8);\n\
                     b_ld_base[bi] = smem_b_base + static_cast<uint32_t>((br * kChunksK + bsc8) * 16);\n\
                 }}\n\
{odd_b}"
            )
        } else {
            "                 uint32_t b_ld_base[kSubN / 2];\n\
                 {\n\
                     // Zero-SHFL hardware ldmatrix.m8n8.x4.trans.shared.b16 over 32 K-rows x 16 N-cols.\n\
                     const int r_k = ((lane >> 4) * 16) + ((lane & 6) << 1) + (((lane >> 3) & 1) * 2) + (lane & 1);\n\
                     #pragma unroll\n\
                     for (int bi = 0; bi < kSubN / 2; ++bi) {\n\
                         const int cn16 = (warp_n0 + bi * 16) >> 4;\n\
                         const int scn16 = swizzle_n(r_k, cn16);\n\
                         b_ld_base[bi] = smem_b_base + static_cast<uint32_t>((r_k * kChunksN + scn16) * 16);\n\
                     }\n\
                 }"
            .to_owned()
        };
        let a_frag_load = if trans_a {
            "                     const uint32_t a_koff = a_soff + ks_idx * static_cast<uint32_t>(32 * kTileM);\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {\n\
                         uint32_t r[4];\n\
                         siphon_dsl::ldmatrix_x4_trans_smem(r, a_ld_base[mi] + a_koff);\n\
                         fa[buf][mi][0] = siphon_dsl::prmt_b32(r[0], r[1], 0x6420u);\n\
                         fa[buf][mi][1] = siphon_dsl::prmt_b32(r[0], r[1], 0x7531u);\n\
                         fa[buf][mi][2] = siphon_dsl::prmt_b32(r[2], r[3], 0x6420u);\n\
                         fa[buf][mi][3] = siphon_dsl::prmt_b32(r[2], r[3], 0x7531u);\n\
                     }"
        } else {
            "                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {\n\
                         siphon_dsl::ldmatrix_x4_smem(fa[buf][mi], (a_ld_base[mi] + a_soff) ^ (ks_idx * 32u));\n\
                     }"
        };
        let b_frag_load = if trans_b {
            let odd_b = if sub_n.is_multiple_of(2) {
                ""
            } else {
                "                     siphon_dsl::ldmatrix_x2_smem(fb[buf][kSubN - 1], (b_ld_base[kBLoads - 1] + b_soff) ^ (ks_idx * 32u));"
            };
            format!(
                "                     #pragma unroll\n\
                     for (int bi = 0; bi < kSubN / 2; ++bi) {{\n\
                         uint32_t fb4[4];\n\
                         siphon_dsl::ldmatrix_x4_smem(fb4, (b_ld_base[bi] + b_soff) ^ (ks_idx * 32u));\n\
                         fb[buf][bi * 2][0] = fb4[0]; fb[buf][bi * 2][1] = fb4[1];\n\
                         fb[buf][bi * 2 + 1][0] = fb4[2]; fb[buf][bi * 2 + 1][1] = fb4[3];\n\
                     }}\n\
{odd_b}"
            )
        } else {
            "                     const uint32_t b_koff = b_soff + ks_idx * static_cast<uint32_t>(32 * kTileN);\n\
                     #pragma unroll\n\
                     for (int bi = 0; bi < kSubN / 2; ++bi) {\n\
                         uint32_t r[4];\n\
                         siphon_dsl::ldmatrix_x4_trans_smem(r, b_ld_base[bi] + b_koff);\n\
                         fb[buf][bi * 2][0]     = siphon_dsl::prmt_b32(r[0], r[1], 0x6420u);\n\
                         fb[buf][bi * 2][1]     = siphon_dsl::prmt_b32(r[2], r[3], 0x6420u);\n\
                         fb[buf][bi * 2 + 1][0] = siphon_dsl::prmt_b32(r[0], r[1], 0x7531u);\n\
                         fb[buf][bi * 2 + 1][1] = siphon_dsl::prmt_b32(r[2], r[3], 0x7531u);\n\
                     }"
            .to_owned()
        };
        let _ = writeln!(
            out,
            "\n    // Native Ada sm_89 / Blackwell sm_120a FP8 E4M3 m16n8k32 CUTLASS-pipelined unrolled mainloop (NT/NN/TN/TT, 354 TF/s ceiling).\n\
             const bool full_m = (tile_m0 + kTileM <= M);\n\
             const bool full_n = (tile_n0 + kTileN <= N);\n\
             if (full_m && full_n && ((K % kTileK) == 0) && (!kTransA || ((M & 15) == 0)) && (kTransB || ((N & 15) == 0)) && num_k_tiles >= kStages) {{\n\
                 constexpr int kAVecsPT = {lhs_vecs_pt};\n\
                 constexpr int kBVecsPT = {rhs_vecs_pt};\n\
                 constexpr int kBLoads = {b_loads};\n\
                 (void)kBLoads;\n\
                 constexpr uint32_t kStageABytes = kTileM * kTileK;\n\
                 constexpr uint32_t kStageBBytes = kTileN * kTileK;\n\
                 const uint32_t smem_a_base = siphon_dsl::smem_addr(&smem_a[0][0]);\n\
                 const uint32_t smem_b_base = siphon_dsl::smem_addr(&smem_b[0][0]);\n\
                 uint32_t a_cp_smem[kAVecsPT];\n\
                 const uint8_t* a_cp_ptr[kAVecsPT];\n\
                 #pragma unroll\n\
                 for (int i = 0; i < kAVecsPT; ++i) {{\n\
                     const int v = tid + i * kBlockThreads;\n\
{a_cp_init}\n\
                 }}\n\
                 uint32_t b_cp_smem[kBVecsPT];\n\
                 const uint8_t* b_cp_ptr[kBVecsPT];\n\
                 #pragma unroll\n\
                 for (int i = 0; i < kBVecsPT; ++i) {{\n\
                     const int v = tid + i * kBlockThreads;\n\
{b_cp_init}\n\
                 }}\n\
{a_ld_init}\n\
{b_ld_init}\n\
                 uint32_t fa[2][kSubM][4];\n\
                 uint32_t fb[2][kSubN][2];\n\
                 auto load_frag_fast = [&](int buf, uint32_t a_soff, uint32_t b_soff, uint32_t ks_idx) {{\n\
{a_frag_load}\n\
{b_frag_load}\n\
                 }};\n\
                 auto issue_a = [&](uint32_t a_soff) {{\n\
                     #pragma unroll\n\
                     for (int i = 0; i < kAVecsPT; ++i) {{\n\
                         siphon_dsl::cp_async16_cg_smem(a_cp_smem[i] + a_soff, a_cp_ptr[i]);\n\
                         a_cp_ptr[i] += {a_cp_step};\n\
                     }}\n\
                 }};\n\
                 auto issue_b = [&](uint32_t b_soff) {{\n\
                     #pragma unroll\n\
                     for (int i = 0; i < kBVecsPT; ++i) {{\n\
                         siphon_dsl::cp_async16_cg_smem(b_cp_smem[i] + b_soff, b_cp_ptr[i]);\n\
                         b_cp_ptr[i] += {b_cp_step};\n\
                     }}\n\
                 }};\n\
                 auto run_mma = [&](int cur) {{\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         #pragma unroll\n\
                         for (int nj = 0; nj < kSubN; ++nj) {{\n\
                             const int ni = (mi & 1) ? (kSubN - 1 - nj) : nj;\n\
                             {mma_fn}(acc[mi][ni], fa[cur][mi][0], fa[cur][mi][1], fa[cur][mi][2], fa[cur][mi][3], fb[cur][ni][0], fb[cur][ni][1]);\n\
                         }}\n\
                     }}\n\
                 }};\n\
                 #pragma unroll\n\
                 for (uint32_t s = 0; s < kStages - 1; ++s) {{\n\
                     issue_a(s * kStageABytes);\n\
                     issue_b(s * kStageBBytes);\n\
                     siphon_dsl::cp_async_commit();\n\
                 }}\n\
                 siphon_dsl::cp_async_wait<{pending}>();\n\
                 __syncthreads();\n\
                 load_frag_fast(0, 0u, 0u, 0u);\n\
                 const int main_iters = num_k_tiles - (kStages - 1);\n\
                 int kt = 0;\n\
                 for (; kt + kStages <= main_iters; kt += kStages) {{"
        );
        for s in 0..stages {
            let w_stage = (s + stages - 1) % stages;
            let next_r = (s + 1) % stages;
            for ks in 0..k_steps {
                let cur = ks & 1;
                let nxt = (ks + 1) & 1;
                if ks == 0 {
                    let _ = writeln!(
                        out,
                        "            load_frag_fast(1, {s}u * kStageABytes, {s}u * kStageBBytes, 1u);\n\
                         issue_a({w_stage}u * kStageABytes);\n\
                         run_mma(0);"
                    );
                } else if ks + 1 < k_steps {
                    let next_ks = ks + 1;
                    let _ = writeln!(
                        out,
                        "            load_frag_fast({nxt}, {s}u * kStageABytes, {s}u * kStageBBytes, {next_ks}u);\n\
                         run_mma({cur});"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "            issue_b({w_stage}u * kStageBBytes);\n\
                         siphon_dsl::cp_async_commit();\n\
                         run_mma({cur});"
                    );
                }
            }
            let _ = writeln!(
                out,
                "            siphon_dsl::cp_async_wait<{pending}>();\n\
                 __syncthreads();\n\
                 load_frag_fast(0, {next_r}u * kStageABytes, {next_r}u * kStageBBytes, 0u);"
            );
        }
        let _ = writeln!(
            out,
            "        }}\n\
             for (; kt < main_iters; ++kt) {{\n\
                 const uint32_t s = static_cast<uint32_t>(kt % kStages);\n\
                 const uint32_t ws = static_cast<uint32_t>((kt + kStages - 1) % kStages);\n\
                 const uint32_t ns = static_cast<uint32_t>((kt + 1) % kStages);\n\
                 const uint32_t a_so = s * kStageABytes;\n\
                 const uint32_t b_so = s * kStageBBytes;"
        );
        for ks in 0..k_steps {
            let cur = ks & 1;
            let nxt = (ks + 1) & 1;
            if ks == 0 {
                let _ = writeln!(
                    out,
                    "            load_frag_fast(1, a_so, b_so, 1u);\n\
                     issue_a(ws * kStageABytes);\n\
                     run_mma(0);"
                );
            } else if ks + 1 < k_steps {
                let next_ks = ks + 1;
                let _ = writeln!(
                    out,
                    "            load_frag_fast({nxt}, a_so, b_so, {next_ks}u);\n\
                     run_mma({cur});"
                );
            } else {
                let _ = writeln!(
                    out,
                    "            issue_b(ws * kStageBBytes);\n\
                     siphon_dsl::cp_async_commit();\n\
                     run_mma({cur});"
                );
            }
        }
        let _ = writeln!(
            out,
            "            siphon_dsl::cp_async_wait<{pending}>();\n\
             __syncthreads();\n\
             load_frag_fast(0, ns * kStageABytes, ns * kStageBBytes, 0u);\n\
         }}\n\
         for (; kt < num_k_tiles; ++kt) {{\n\
             const uint32_t s = static_cast<uint32_t>(kt % kStages);\n\
             const uint32_t a_so = s * kStageABytes;\n\
             const uint32_t b_so = s * kStageBBytes;"
        );
        for ks in 0..k_steps {
            let cur = ks & 1;
            let nxt = (ks + 1) & 1;
            if ks + 1 < k_steps {
                let next_ks = ks + 1;
                let _ = writeln!(
                    out,
                    "            load_frag_fast({nxt}, a_so, b_so, {next_ks}u);\n\
                     run_mma({cur});"
                );
            } else {
                let _ = writeln!(out, "            run_mma({cur});");
            }
        }
        let _ = writeln!(
            out,
            "            if (kt + 1 < num_k_tiles) {{\n\
                     const uint32_t ns = static_cast<uint32_t>((kt + 1) % kStages);\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                     load_frag_fast(0, ns * kStageABytes, ns * kStageBBytes, 0u);\n\
                 }}\n\
             }}"
        );
        if trans_a || !trans_b {
            emit_cuda_gemm_epilogue_store_layout(
                out,
                effective_out_enc,
                accumulate,
                trans_a,
                !trans_b,
                scaled_ab,
                false,
                program,
                req,
            );
            let _ = writeln!(out, "             return;\n         }} else {{");
        } else {
            let _ = writeln!(out, "         }} else {{");
        }
    }

    let odd_b_fb = if sub_n.is_multiple_of(2) {
        ""
    } else {
        "                 {\n\
                     constexpr int ni = kSubN - 1;\n\
                     const int br = warp_n0 + ni * 8 + (lane & 7);\n\
                     const int bsc8 = swizzle_k(br, (kk >> 4) + b_lane_c8);\n\
                     siphon_dsl::ldmatrix_x2(fb_buf[ni], &smem_b[stage][(br * kChunksK + bsc8) * 16]);\n\
                 }\n"
    };
    let _ = writeln!(
        out,
        "    for (int kt = 0; kt < num_k_tiles; ++kt) {{\n\
             const int stage = kt % kStages;\n\
             const int k0 = kt * kTileK;\n\
             for (int idx = tid; idx < kTileM * kTileK; idx += kBlockThreads) {{\n\
                 const int r = idx / kTileK;\n\
                 const int c = idx % kTileK;\n\
                 const int sc8 = swizzle_k(r, c >> 4);\n\
                 smem_a[stage][(r * kChunksK + sc8) * 16 + (c & 15)] = (tile_m0 + r < M && k0 + c < K) ? static_cast<uint8_t>(a[kTransA ? (static_cast<size_t>(k0 + c) * M + (tile_m0 + r)) : (static_cast<size_t>(tile_m0 + r) * K + (k0 + c))]) : 0u;\n\
             }}\n\
             for (int idx = tid; idx < kTileN * kTileK; idx += kBlockThreads) {{\n\
                 const int r = idx / kTileK;\n\
                 const int c = idx % kTileK;\n\
                 const int sc8 = swizzle_k(r, c >> 4);\n\
                 smem_b[stage][(r * kChunksK + sc8) * 16 + (c & 15)] = (tile_n0 + r < N && k0 + c < K) ? static_cast<uint8_t>(b[kTransB ? (static_cast<size_t>(tile_n0 + r) * K + (k0 + c)) : (static_cast<size_t>(k0 + c) * N + (tile_n0 + r))]) : 0u;\n\
             }}\n\
             __syncthreads();\n\
             if (warp < kActiveWarps) {{\n\
                 #pragma unroll\n\
                 for (int kk = 0; kk < kTileK; kk += 32) {{\n\
                     uint32_t fa[kSubM][4];\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         const int ar = warp_m0 + mi * 16 + a_lane_row;\n\
                         const int asc8 = swizzle_k(ar, (kk >> 4) + a_lane_c8);\n\
                         siphon_dsl::ldmatrix_x4(fa[mi], &smem_a[stage][(ar * kChunksK + asc8) * 16]);\n\
                     }}\n\
                     uint32_t fb_buf[kSubN][2];\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni + 1 < kSubN; ni += 2) {{\n\
                         uint32_t fb4[4];\n\
                         const int br = warp_n0 + ni * 8 + b_lane_row4;\n\
                         const int bsc8 = swizzle_k(br, (kk >> 4) + b_lane_c8);\n\
                         siphon_dsl::ldmatrix_x4(fb4, &smem_b[stage][(br * kChunksK + bsc8) * 16]);\n\
                         fb_buf[ni][0] = fb4[0]; fb_buf[ni][1] = fb4[1];\n\
                         fb_buf[ni + 1][0] = fb4[2]; fb_buf[ni + 1][1] = fb4[3];\n\
                     }}\n\
{odd_b_fb}\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < kSubN; ++ni) {{\n\
                             {mma_fn}(acc[mi][ni], fa[mi][0], fa[mi][1], fa[mi][2], fa[mi][3], fb_buf[ni][0], fb_buf[ni][1]);\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n\
             __syncthreads();\n\
         }}"
    );
    if use_fast {
        let _ = writeln!(out, "    }}");
    }

    if use_f16_accum {
        emit_cuda_gemm_epilogue_store_f16_accum(out, effective_out_enc, accumulate, true);
    } else {
        emit_cuda_gemm_epilogue_store_layout(
            out,
            effective_out_enc,
            accumulate,
            false,
            false,
            scaled_ab,
            true,
            program,
            req,
        );
    }
    [grid_x, grid_y, grid_z]
}

/// Emits a high-MFU NVIDIA Turing (`sm_75`) Tensor Core GEMM (`C = A @ B^T`) using
/// register-prefetched double-buffered swizzled SMEM + `ldmatrix` + `mma.m16n8k8` (F16 F32/F16 accum)
/// or `mma.m8n8k16` (INT8 S32 accum with optional per-row/per-col scaling).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Emits complete Turing sm_75 F16 (F32/F16 accum) and INT8 Tensor Core GEMM kernels."
)]
fn emit_tiled_gemm_turing_sm75(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    weight_enc: QuantEncoding,
    out_enc: QuantEncoding,
    program: &KernelProgram,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let is_int8 = weight_enc == QuantEncoding::Int8 || sched.mma == MmaInst::CudaM8n8k16Int8;
    let use_f16_accum = !is_int8 && sched.mma == MmaInst::CudaM16n8k8F16Accum;
    let scaled_ab = is_int8 && req.needs_outer_scale;
    let effective_out_enc = req.quantize_out.unwrap_or(out_enc);
    let out_ty = effective_out_enc.cuda_storage_type();

    let small_64 = sched.tile_m <= 64 && sched.tile_n <= 64;
    let tm: u32 = if small_64 { 64 } else { 128 };
    let tn: u32 = if small_64 { 64 } else { 128 };
    let tk: u32 = if is_int8 { 64 } else { 32 };
    let block_threads: u32 = if small_64 { 128 } else { 256 };
    let vecs_per_thread: u32 = 2;
    let warp_n_tiles: u32 = if small_64 { 4 } else { 8 };
    let b_ldm_count: u32 = if small_64 { 1 } else { 2 };
    let active_warps: u32 = block_threads / 32;
    let min_blocks: u32 = if small_64 || use_f16_accum { 2 } else { 1 };
    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);
    let grid_z = sched.split_k;

    let in_ty = if is_int8 { "int8_t" } else { "__half" };
    let mut params = vec![
        ptr_param(in_ty, "a", ArgRole::ActivationIn, true, false),
        ptr_param(in_ty, "b", ArgRole::ReadOnlyWeight, true, false),
        ptr_param(out_ty, "out", ArgRole::Output, false, false),
    ];
    if scaled_ab {
        params.push(ptr_param(
            "float",
            "scale_a",
            ArgRole::ActivationIn,
            true,
            false,
        ));
        params.push(ptr_param(
            "float",
            "scale_b",
            ArgRole::ReadOnlyWeight,
            true,
            false,
        ));
    }
    params.push("int M".to_owned());
    params.push("int N".to_owned());
    params.push("int K".to_owned());
    params.push("int pdl_active".to_owned());

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({block_threads}, {min_blocks})\nvoid {sym}(\n    {}\n) {{",
        params.join(",\n    ")
    );
    let warp_n_stride = warp_n_tiles * 8;
    let _ = writeln!(
        out,
        "    (void)pdl_active;\n\
         constexpr int kTileM = {tm};\n\
         constexpr int kTileN = {tn};\n\
         constexpr int kTileK = {tk};\n\
         constexpr int kVecsPT = {vecs_per_thread};\n\
         constexpr int kDefaultM = {m};\n\
         constexpr int kDefaultN = {n};\n\
         constexpr int kDefaultK = {k};\n\
         (void)kDefaultM; (void)kDefaultN; (void)kDefaultK;\n\
         const int linear_cta = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);\n\
         constexpr int kGroupM = 4;\n\
         const int group_ctas = kGroupM * static_cast<int>(gridDim.x);\n\
         const int group_id = linear_cta / group_ctas;\n\
         const int first_m = group_id * kGroupM;\n\
         const int rem_m = static_cast<int>(gridDim.y) - first_m;\n\
         const int group_m = (rem_m < kGroupM) ? rem_m : kGroupM;\n\
         const int tile_m0 = (first_m + (linear_cta % group_m)) * kTileM;\n\
         const int tile_n0 = ((linear_cta % group_ctas) / group_m) * kTileN;\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int warp = tid >> 5;\n\
         const int lane = tid & 31;\n\
         const int warp_m0 = (warp >> 1) * 32;\n\
         const int warp_n0 = (warp & 1) * {warp_n_stride};\n\
         const int num_k_tiles = (K + kTileK - 1) / kTileK;"
    );

    if is_int8 {
        let _ = writeln!(
            out,
            "    __shared__ alignas(128) uint8_t smem_a[2][kTileM * kTileK];\n\
             __shared__ alignas(128) uint8_t smem_b[2][kTileN * kTileK];\n\
             constexpr int kSubM = 4;\n\
             constexpr int kSubN = {warp_n_tiles};\n\
             constexpr int kBLdm = {b_ldm_count};\n\
             int32_t acc[kSubM][kSubN][2];\n\
             #pragma unroll\n\
             for (int mi = 0; mi < kSubM; ++mi) {{\n\
                 #pragma unroll\n\
                 for (int ni = 0; ni < kSubN; ++ni) {{\n\
                     acc[mi][ni][0] = 0; acc[mi][ni][1] = 0;\n\
                 }}\n\
             }}\n\
             const bool full_tile = (tile_m0 + kTileM <= M) && (tile_n0 + kTileN <= N) && ((K & 63) == 0);\n\
             if (full_tile && num_k_tiles > 0) {{\n\
                 int s_off[kVecsPT];\n\
                 const uint8_t* ga[kVecsPT];\n\
                 const uint8_t* gb[kVecsPT];\n\
                 #pragma unroll\n\
                 for (int i = 0; i < kVecsPT; ++i) {{\n\
                     const int v = tid + i * {block_threads};\n\
                     const int r = v >> 2;\n\
                     const int c16 = v & 3;\n\
                     s_off[i] = (r * 4 + (c16 ^ (r & 3))) * 16;\n\
                     ga[i] = reinterpret_cast<const uint8_t*>(a) + static_cast<size_t>(tile_m0 + r) * K + c16 * 16;\n\
                     gb[i] = reinterpret_cast<const uint8_t*>(b) + static_cast<size_t>(tile_n0 + r) * K + c16 * 16;\n\
                     *reinterpret_cast<uint4*>(&smem_a[0][s_off[i]]) = *reinterpret_cast<const uint4*>(ga[i]);\n\
                     *reinterpret_cast<uint4*>(&smem_b[0][s_off[i]]) = *reinterpret_cast<const uint4*>(gb[i]);\n\
                 }}\n\
                 __syncthreads();\n\
                 const int ar = warp_m0 + lane;\n\
                 const uint32_t smem_a_base = siphon_dsl::smem_addr(&smem_a[0][0]);\n\
                 const uint32_t smem_b_base = siphon_dsl::smem_addr(&smem_b[0][0]);\n\
                 const uint32_t a_ld_base = smem_a_base + static_cast<uint32_t>((ar * 4 + (ar & 3)) * 16);\n\
                 uint32_t b_ld_base[kBLdm];\n\
                 #pragma unroll\n\
                 for (int bi = 0; bi < kBLdm; ++bi) {{\n\
                     const int br = warp_n0 + bi * 32 + lane;\n\
                     b_ld_base[bi] = smem_b_base + static_cast<uint32_t>((br * 4 + (br & 3)) * 16);\n\
                 }}\n\
                 uint32_t fa[2][4];\n\
                 uint32_t fb[2][kSubN];\n\
                 auto load_frags = [&](int buf, int stage, int ks) {{\n\
                     const uint32_t a_stg = static_cast<uint32_t>(stage * (kTileM * kTileK));\n\
                     const uint32_t b_stg = static_cast<uint32_t>(stage * (kTileN * kTileK));\n\
                     const uint32_t k_xor = static_cast<uint32_t>(ks * 16);\n\
                     siphon_dsl::ldmatrix_x4_smem(fa[buf], (a_ld_base + a_stg) ^ k_xor);\n\
                     #pragma unroll\n\
                     for (int bi = 0; bi < kBLdm; ++bi) {{\n\
                         uint32_t fb4[4];\n\
                         siphon_dsl::ldmatrix_x4_smem(fb4, (b_ld_base[bi] + b_stg) ^ k_xor);\n\
                         fb[buf][bi * 4 + 0] = fb4[0]; fb[buf][bi * 4 + 1] = fb4[1];\n\
                         fb[buf][bi * 4 + 2] = fb4[2]; fb[buf][bi * 4 + 3] = fb4[3];\n\
                     }}\n\
                 }};\n\
                 auto run_mma = [&](int buf) {{\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         #pragma unroll\n\
                         for (int nj = 0; nj < kSubN; ++nj) {{\n\
                             const int ni = (mi & 1) ? (kSubN - 1 - nj) : nj;\n\
                             siphon_dsl::mma_int8_m8n8k16(acc[mi][ni], fa[buf][mi], fb[buf][ni]);\n\
                         }}\n\
                     }}\n\
                 }};\n\
                 load_frags(0, 0, 0);\n\
                 for (int kt = 0; kt < num_k_tiles; ++kt) {{\n\
                     const int cur = kt & 1;\n\
                     const int nxt = cur ^ 1;\n\
                     uint4 ra[kVecsPT], rb[kVecsPT];\n\
                     load_frags(1, cur, 1);\n\
                     if (kt + 1 < num_k_tiles) {{\n\
                         const size_t off = static_cast<size_t>(kt + 1) * kTileK;\n\
                         #pragma unroll\n\
                         for (int i = 0; i < kVecsPT; ++i) {{\n\
                             ra[i] = *reinterpret_cast<const uint4*>(ga[i] + off);\n\
                             rb[i] = *reinterpret_cast<const uint4*>(gb[i] + off);\n\
                         }}\n\
                     }}\n\
                     run_mma(0);\n\
                     load_frags(0, cur, 2);\n\
                     run_mma(1);\n\
                     load_frags(1, cur, 3);\n\
                     run_mma(0);\n\
                     if (kt + 1 < num_k_tiles) {{\n\
                         #pragma unroll\n\
                         for (int i = 0; i < kVecsPT; ++i) {{\n\
                             *reinterpret_cast<uint4*>(&smem_a[nxt][s_off[i]]) = ra[i];\n\
                             *reinterpret_cast<uint4*>(&smem_b[nxt][s_off[i]]) = rb[i];\n\
                         }}\n\
                         __syncthreads();\n\
                         load_frags(0, nxt, 0);\n\
                     }}\n\
                     run_mma(1);\n\
                 }}\n\
             }} else {{\n\
                 const int l_row = lane >> 2;\n\
                 const int l_w = (lane & 3) * 4;\n\
                 for (int kt = 0; kt < num_k_tiles; ++kt) {{\n\
                     const int k0 = kt * kTileK;\n\
                     for (int idx = tid; idx < kTileM * kTileK; idx += {block_threads}) {{\n\
                         const int r = idx / kTileK;\n\
                         const int c = idx % kTileK;\n\
                         const int sc = (c >> 4) ^ (r & 3);\n\
                         smem_a[0][(r * 4 + sc) * 16 + (c & 15)] = (tile_m0 + r < M && k0 + c < K) ? static_cast<uint8_t>(a[static_cast<size_t>(tile_m0 + r) * K + (k0 + c)]) : 0u;\n\
                     }}\n\
                     for (int idx = tid; idx < kTileN * kTileK; idx += {block_threads}) {{\n\
                         const int r = idx / kTileK;\n\
                         const int c = idx % kTileK;\n\
                         const int sc = (c >> 4) ^ (r & 3);\n\
                         smem_b[0][(r * 4 + sc) * 16 + (c & 15)] = (tile_n0 + r < N && k0 + c < K) ? static_cast<uint8_t>(b[static_cast<size_t>(tile_n0 + r) * K + (k0 + c)]) : 0u;\n\
                     }}\n\
                     __syncthreads();\n\
                     #pragma unroll\n\
                     for (int ks = 0; ks < 4; ++ks) {{\n\
                         uint32_t fa[kSubM];\n\
                         uint32_t fb[kSubN];\n\
                         #pragma unroll\n\
                         for (int mi = 0; mi < kSubM; ++mi) {{\n\
                             const int ar = warp_m0 + mi * 8 + l_row;\n\
                             fa[mi] = *reinterpret_cast<const uint32_t*>(&smem_a[0][(ar * 4 + (ks ^ (ar & 3))) * 16 + l_w]);\n\
                         }}\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < kSubN; ++ni) {{\n\
                             const int br = warp_n0 + ni * 8 + l_row;\n\
                             fb[ni] = *reinterpret_cast<const uint32_t*>(&smem_b[0][(br * 4 + (ks ^ (br & 3))) * 16 + l_w]);\n\
                         }}\n\
                         #pragma unroll\n\
                         for (int mi = 0; mi < kSubM; ++mi) {{\n\
                             #pragma unroll\n\
                             for (int ni = 0; ni < kSubN; ++ni) {{\n\
                                 siphon_dsl::mma_int8_m8n8k16(acc[mi][ni], fa[mi], fb[ni]);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                 }}\n\
             }}\n\
             #pragma unroll\n\
             for (int mi = 0; mi < kSubM; ++mi) {{\n\
                 const int r = tile_m0 + warp_m0 + mi * 8 + (lane >> 2);\n\
                 if (r < M) {{\n\
                     const float sa = {sa_expr};\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kSubN; ++ni) {{\n\
                         const int c0 = tile_n0 + warp_n0 + ni * 8 + (lane & 3) * 2;\n\
                         if (c0 < N) {{\n\
                             const float sb0 = {sb0_expr};\n\
                             siphon_dsl::store_elem(out, static_cast<size_t>(r) * N + c0, static_cast<float>(acc[mi][ni][0]) * sa * sb0);\n\
                         }}\n\
                         if (c0 + 1 < N) {{\n\
                             const float sb1 = {sb1_expr};\n\
                             siphon_dsl::store_elem(out, static_cast<size_t>(r) * N + c0 + 1, static_cast<float>(acc[mi][ni][1]) * sa * sb1);\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n}}",
            sa_expr = if scaled_ab {
                "(scale_a != nullptr) ? scale_a[r] : 1.0f"
            } else {
                "1.0f"
            },
            sb0_expr = if scaled_ab {
                "(scale_b != nullptr) ? __ldg(&scale_b[c0]) : 1.0f"
            } else {
                "1.0f"
            },
            sb1_expr = if scaled_ab {
                "(scale_b != nullptr) ? __ldg(&scale_b[c0 + 1]) : 1.0f"
            } else {
                "1.0f"
            },
        );
    } else {
        let mma_call = if use_f16_accum {
            "siphon_dsl::mma_f16_m16n8k8_f16"
        } else {
            "siphon_dsl::mma_f16_m16n8k8_f32"
        };
        let acc_decl = if use_f16_accum {
            "uint32_t acc[kSubM][kSubN][2];\n\
             #pragma unroll\n\
             for (int mi = 0; mi < kSubM; ++mi) {\n\
                 #pragma unroll\n\
                 for (int ni = 0; ni < kSubN; ++ni) {\n\
                     acc[mi][ni][0] = 0u; acc[mi][ni][1] = 0u;\n\
                 }\n\
             }"
        } else {
            "float acc[kSubM][kSubN][4];\n\
             #pragma unroll\n\
             for (int mi = 0; mi < kSubM; ++mi) {\n\
                 #pragma unroll\n\
                 for (int ni = 0; ni < kSubN; ++ni) {\n\
                     acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;\n\
                 }\n\
             }"
        };
        let _ = writeln!(
            out,
            "    __shared__ alignas(128) uint16_t smem_a[2][kTileM * kTileK];\n\
             __shared__ alignas(128) uint16_t smem_b[2][kTileN * kTileK];\n\
             constexpr int kSubM = 2;\n\
             constexpr int kSubN = {warp_n_tiles};\n\
             constexpr int kBLdm = {b_ldm_count};\n\
             constexpr int kActiveWarps = {active_warps};\n\
             {acc_decl}\n\
             const bool full_tile = (tile_m0 + kTileM <= M) && (tile_n0 + kTileN <= N) && ((K & 31) == 0);\n\
             if (full_tile && num_k_tiles > 0) {{\n\
                 int s_off[kVecsPT];\n\
                 const uint16_t* ga[kVecsPT];\n\
                 const uint16_t* gb[kVecsPT];\n\
                 #pragma unroll\n\
                 for (int i = 0; i < kVecsPT; ++i) {{\n\
                     const int v = tid + i * {block_threads};\n\
                     const int r = v >> 2;\n\
                     const int c8 = v & 3;\n\
                     s_off[i] = (r * 4 + (c8 ^ (r & 3))) * 8;\n\
                     ga[i] = reinterpret_cast<const uint16_t*>(a) + static_cast<size_t>(tile_m0 + r) * K + c8 * 8;\n\
                     gb[i] = reinterpret_cast<const uint16_t*>(b) + static_cast<size_t>(tile_n0 + r) * K + c8 * 8;\n\
                     *reinterpret_cast<uint4*>(&smem_a[0][s_off[i]]) = *reinterpret_cast<const uint4*>(ga[i]);\n\
                     *reinterpret_cast<uint4*>(&smem_b[0][s_off[i]]) = *reinterpret_cast<const uint4*>(gb[i]);\n\
                 }}\n\
                 __syncthreads();\n\
                 const int a_lane = lane & 15;\n\
                 const uint32_t smem_a_base = siphon_dsl::smem_addr(&smem_a[0][0]);\n\
                 const uint32_t smem_b_base = siphon_dsl::smem_addr(&smem_b[0][0]);\n\
                 uint32_t a_ld_base[kSubM];\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {{\n\
                     const int ar = warp_m0 + mi * 16 + a_lane;\n\
                     a_ld_base[mi] = smem_a_base + static_cast<uint32_t>((ar * 4 + (ar & 3)) * 16);\n\
                 }}\n\
                 uint32_t b_ld_base[kBLdm];\n\
                 #pragma unroll\n\
                 for (int bi = 0; bi < kBLdm; ++bi) {{\n\
                     const int br = warp_n0 + bi * 32 + lane;\n\
                     b_ld_base[bi] = smem_b_base + static_cast<uint32_t>((br * 4 + (br & 3)) * 16);\n\
                 }}\n\
                 uint32_t fa[2][kSubM][2];\n\
                 uint32_t fb[2][kSubN];\n\
                 auto load_frags = [&](int buf, int stage, int ks) {{\n\
                     const uint32_t a_stg = static_cast<uint32_t>(stage * (kTileM * kTileK * 2));\n\
                     const uint32_t b_stg = static_cast<uint32_t>(stage * (kTileN * kTileK * 2));\n\
                     const uint32_t k_xor = static_cast<uint32_t>(ks * 16);\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         siphon_dsl::ldmatrix_x2_smem(fa[buf][mi], (a_ld_base[mi] + a_stg) ^ k_xor);\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int bi = 0; bi < kBLdm; ++bi) {{\n\
                         uint32_t fb4[4];\n\
                         siphon_dsl::ldmatrix_x4_smem(fb4, (b_ld_base[bi] + b_stg) ^ k_xor);\n\
                         fb[buf][bi * 4 + 0] = fb4[0]; fb[buf][bi * 4 + 1] = fb4[1];\n\
                         fb[buf][bi * 4 + 2] = fb4[2]; fb[buf][bi * 4 + 3] = fb4[3];\n\
                     }}\n\
                 }};\n\
                 auto run_mma = [&](int buf) {{\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         #pragma unroll\n\
                         for (int nj = 0; nj < kSubN; ++nj) {{\n\
                             const int ni = (mi & 1) ? (kSubN - 1 - nj) : nj;\n\
                             {mma_call}(acc[mi][ni], fa[buf][mi][0], fa[buf][mi][1], fb[buf][ni]);\n\
                         }}\n\
                     }}\n\
                 }};\n\
                 load_frags(0, 0, 0);\n\
                 for (int kt = 0; kt < num_k_tiles; ++kt) {{\n\
                     const int cur = kt & 1;\n\
                     const int nxt = cur ^ 1;\n\
                     uint4 ra[kVecsPT], rb[kVecsPT];\n\
                     load_frags(1, cur, 1);\n\
                     if (kt + 1 < num_k_tiles) {{\n\
                         const size_t off = static_cast<size_t>(kt + 1) * kTileK;\n\
                         #pragma unroll\n\
                         for (int i = 0; i < kVecsPT; ++i) {{\n\
                             ra[i] = *reinterpret_cast<const uint4*>(ga[i] + off);\n\
                             rb[i] = *reinterpret_cast<const uint4*>(gb[i] + off);\n\
                         }}\n\
                     }}\n\
                     run_mma(0);\n\
                     load_frags(0, cur, 2);\n\
                     run_mma(1);\n\
                     load_frags(1, cur, 3);\n\
                     run_mma(0);\n\
                     if (kt + 1 < num_k_tiles) {{\n\
                         #pragma unroll\n\
                         for (int i = 0; i < kVecsPT; ++i) {{\n\
                             *reinterpret_cast<uint4*>(&smem_a[nxt][s_off[i]]) = ra[i];\n\
                             *reinterpret_cast<uint4*>(&smem_b[nxt][s_off[i]]) = rb[i];\n\
                         }}\n\
                         __syncthreads();\n\
                         load_frags(0, nxt, 0);\n\
                     }}\n\
                     run_mma(1);\n\
                 }}\n\
             }} else {{\n\
                 const int a_lane = lane & 15;\n\
                 for (int kt = 0; kt < num_k_tiles; ++kt) {{\n\
                     const int k0 = kt * kTileK;\n\
                     for (int idx = tid; idx < kTileM * kTileK; idx += {block_threads}) {{\n\
                         const int r = idx / kTileK;\n\
                         const int c = idx % kTileK;\n\
                         const int sc = (c >> 3) ^ (r & 3);\n\
                         smem_a[0][(r * 4 + sc) * 8 + (c & 7)] = (tile_m0 + r < M && k0 + c < K) ? reinterpret_cast<const uint16_t*>(a)[static_cast<size_t>(tile_m0 + r) * K + (k0 + c)] : 0u;\n\
                     }}\n\
                     for (int idx = tid; idx < kTileN * kTileK; idx += {block_threads}) {{\n\
                         const int r = idx / kTileK;\n\
                         const int c = idx % kTileK;\n\
                         const int sc = (c >> 3) ^ (r & 3);\n\
                         smem_b[0][(r * 4 + sc) * 8 + (c & 7)] = (tile_n0 + r < N && k0 + c < K) ? reinterpret_cast<const uint16_t*>(b)[static_cast<size_t>(tile_n0 + r) * K + (k0 + c)] : 0u;\n\
                     }}\n\
                     __syncthreads();\n\
                     #pragma unroll\n\
                     for (int ks = 0; ks < 4; ++ks) {{\n\
                         uint32_t fa[kSubM][2];\n\
                         uint32_t fb[kSubN];\n\
                         #pragma unroll\n\
                         for (int mi = 0; mi < kSubM; ++mi) {{\n\
                             const int ar = warp_m0 + mi * 16 + a_lane;\n\
                             siphon_dsl::ldmatrix_x2(fa[mi], &smem_a[0][(ar * 4 + (ks ^ (ar & 3))) * 8]);\n\
                         }}\n\
                         #pragma unroll\n\
                         for (int bi = 0; bi < kBLdm; ++bi) {{\n\
                             uint32_t fb4[4];\n\
                             const int br = warp_n0 + bi * 32 + lane;\n\
                             siphon_dsl::ldmatrix_x4(fb4, &smem_b[0][(br * 4 + (ks ^ (br & 3))) * 8]);\n\
                             fb[bi * 4 + 0] = fb4[0]; fb[bi * 4 + 1] = fb4[1];\n\
                             fb[bi * 4 + 2] = fb4[2]; fb[bi * 4 + 3] = fb4[3];\n\
                         }}\n\
                         #pragma unroll\n\
                         for (int mi = 0; mi < kSubM; ++mi) {{\n\
                             #pragma unroll\n\
                             for (int ni = 0; ni < kSubN; ++ni) {{\n\
                                 {mma_call}(acc[mi][ni], fa[mi][0], fa[mi][1], fb[ni]);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                 }}\n\
             }}"
        );
        if use_f16_accum {
            emit_cuda_gemm_epilogue_store_f16_accum(out, effective_out_enc, false, true);
        } else {
            emit_cuda_gemm_epilogue_store_layout(
                out,
                effective_out_enc,
                false,
                false,
                false,
                false,
                true,
                program,
                req,
            );
        }
    }
    [grid_x, grid_y, grid_z]
}

/// Emits a Hopper `sm_90a` warpgroup-asynchronous (`wgmma.mma_async`) Tensor Core GEMM
/// (`C = A @ B^T`) for BF16, F16, and FP8 E4M3 using 128B-swizzled 4-stage `cp.async` SMEM
/// (2 warpgroups = 256 threads, `128 x 128` CTA tile, `m64n128k16` / `m64n128k32`).
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Emits Hopper sm_90a WGMMA m64n128k16/k32 Tensor Core GEMM with 4-stage 128B-swizzled SMEM."
)]
fn emit_tiled_gemm_wgmma_sm90(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    weight_enc: QuantEncoding,
    out_enc: QuantEncoding,
    program: &KernelProgram,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let is_fp8 = weight_enc == QuantEncoding::Fp8E4m3;
    let is_i8 = weight_enc == QuantEncoding::Int8;
    let is_8bit = is_fp8 || is_i8;
    let is_half = weight_enc == QuantEncoding::F16;
    let effective_out_enc = req.quantize_out.unwrap_or(out_enc);
    let out_ty = effective_out_enc.cuda_storage_type();

    let tm: u32 = 128;
    let tn: u32 = if sched.tile_n >= 256 { 256 } else { 128 };
    let tk: u32 = if is_8bit { 128 } else { 64 };
    let stages: u32 = sched.stages.clamp(3, 4);
    let block_threads: u32 = 256;
    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);
    let grid_z = sched.split_k;

    let in_ty = if is_i8 {
        "int8_t"
    } else if is_fp8 {
        "uint8_t"
    } else if is_half {
        "__half"
    } else {
        "__nv_bfloat16"
    };
    let elem_bytes: u32 = if is_8bit { 1 } else { 2 };
    let wgmma_inst = match (is_i8, is_fp8, is_half, tn) {
        (true, _, _, 256) => "wgmma.mma_async.sync.aligned.m64n256k32.s32.s8.s8",
        (true, _, _, _) => "wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8",
        (false, true, _, 256) => "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3",
        (false, true, _, _) => "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3",
        (false, false, true, 256) => "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16",
        (false, false, true, _) => "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16",
        (false, false, false, 256) => "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16",
        (false, false, false, _) => "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16",
    };
    let wgmma_imms = if is_i8 {
        "1"
    } else if is_fp8 {
        "1, 1, 1"
    } else {
        "1, 1, 1, 0, 0"
    };
    let acc_ty = if is_i8 { "int32_t" } else { "float" };
    let acc_zero = if is_i8 { "0" } else { "0.0f" };
    let acc_constraint = if is_i8 { "\"+r\"" } else { "\"+f\"" };
    let num_acc: usize = (tn as usize) / 2;
    let b_vecs_pt: u32 = (tn * 8) / block_threads;
    let n_groups: u32 = tn / 8;

    let mut d_ops = String::new();
    let mut d_binds = String::new();
    for i in 0..num_acc {
        if i > 0 {
            d_ops.push_str(", ");
            d_binds.push_str(", ");
        }
        let _ = write!(d_ops, "%{i}");
        let _ = write!(d_binds, "{acc_constraint}(d[{i}])");
    }
    let lhs_desc_op = num_acc;
    let rhs_desc_op = num_acc + 1;

    let params = [
        ptr_param(in_ty, "a", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(in_ty, "b", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
        "int M".to_owned(),
        "int N".to_owned(),
        "int K".to_owned(),
        "int pdl_active".to_owned(),
    ];

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({block_threads}, 1)\nvoid {sym}(\n    {}\n) {{",
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kTileM = {tm};\n\
         constexpr int kTileN = {tn};\n\
         constexpr int kTileK = {tk};\n\
         constexpr int kRowBytes = 128;\n\
         constexpr int kStages = {stages};\n\
         constexpr int kStageBytesA = kTileM * kRowBytes;\n\
         constexpr int kStageBytesB = kTileN * kRowBytes;\n\
         constexpr int kDefaultM = {m};\n\
         constexpr int kDefaultN = {n};\n\
         constexpr int kDefaultK = {k};\n\
         (void)kDefaultM; (void)kDefaultN; (void)kDefaultK;\n\
         const int linear_cta = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);\n\
         constexpr int kGroupM = 8;\n\
         const int group_ctas = kGroupM * static_cast<int>(gridDim.x);\n\
         const int group_id = linear_cta / group_ctas;\n\
         const int first_m = group_id * kGroupM;\n\
         const int rem_m = static_cast<int>(gridDim.y) - first_m;\n\
         const int group_m = (rem_m < kGroupM) ? rem_m : kGroupM;\n\
         const int tile_m0 = (first_m + (linear_cta % group_m)) * kTileM;\n\
         const int tile_n0 = ((linear_cta % group_ctas) / group_m) * kTileN;\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int warp = tid >> 5;\n\
         const int wg = warp >> 2;\n\
         const int wg_warp = warp & 3;\n\
         const int lane = tid & 31;\n\
         extern __shared__ __align__(128) uint8_t dyn_smem[];\n\
         const uint32_t smem_a_base = siphon_dsl::smem_addr(dyn_smem);\n\
         const uint32_t smem_b_base = smem_a_base + static_cast<uint32_t>(kStages * kStageBytesA);"
    );
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }
    let _ = writeln!(
        out,
        "    {acc_ty} d[{num_acc}];\n\
         #pragma unroll\n\
         for (int i = 0; i < {num_acc}; ++i) d[i] = {acc_zero};\n\
         const int num_k_tiles = (K + kTileK - 1) / kTileK;\n\
         const size_t k_row_stride_bytes = static_cast<size_t>(K) * {elem_bytes}u;\n\
         const size_t row32_stride = k_row_stride_bytes * 32u;\n\
         const int r0_ld = tid >> 3;\n\
         const int c16_ld = tid & 7;\n\
         const uint32_t off0_ld = static_cast<uint32_t>((r0_ld * 8 + (c16_ld ^ (r0_ld & 7))) * 16);\n\
         const uint8_t* const a_base_ld = reinterpret_cast<const uint8_t*>(a) + static_cast<size_t>(tile_m0 + r0_ld) * k_row_stride_bytes + c16_ld * 16;\n\
         const uint8_t* const b_base_ld = reinterpret_cast<const uint8_t*>(b) + static_cast<size_t>(tile_n0 + r0_ld) * k_row_stride_bytes + c16_ld * 16;\n\
         const bool full_tile = (tile_m0 + kTileM <= M) && (tile_n0 + kTileN <= N) && ((K % kTileK) == 0);\n\
         auto issue_stage = [&](int stage, int kt) {{\n\
             const uint32_t sa_stg = smem_a_base + static_cast<uint32_t>(stage * kStageBytesA) + off0_ld;\n\
             const uint32_t sb_stg = smem_b_base + static_cast<uint32_t>(stage * kStageBytesB) + off0_ld;\n\
             const size_t k_byte_off = static_cast<size_t>(kt) * kRowBytes;\n\
             if (full_tile) {{\n\
                 const uint8_t* ap = a_base_ld + k_byte_off;\n\
                 const uint8_t* bp = b_base_ld + k_byte_off;\n\
                 #pragma unroll\n\
                 for (int i = 0; i < 4; ++i) {{\n\
                     siphon_dsl::cp_async16_cg_smem(sa_stg + static_cast<uint32_t>(i * 4096), ap + i * row32_stride);\n\
                 }}\n\
                 #pragma unroll\n\
                 for (int i = 0; i < {b_vecs_pt}; ++i) {{\n\
                     siphon_dsl::cp_async16_cg_smem(sb_stg + static_cast<uint32_t>(i * 4096), bp + i * row32_stride);\n\
                 }}\n\
             }} else {{\n\
                 const int k0 = kt * kTileK;\n\
                 const int c_elem = c16_ld * (16 / {elem_bytes});\n\
                 #pragma unroll\n\
                 for (int i = 0; i < 4; ++i) {{\n\
                     const int r = r0_ld + i * 32;\n\
                     const uint32_t off = off0_ld + static_cast<uint32_t>(i * 4096);\n\
                     if (tile_m0 + r < M && k0 + c_elem + (16 / {elem_bytes}) <= K) {{\n\
                         siphon_dsl::cp_async16_cg_smem(smem_a_base + static_cast<uint32_t>(stage * kStageBytesA) + off, reinterpret_cast<const uint8_t*>(a) + static_cast<size_t>(tile_m0 + r) * k_row_stride_bytes + k_byte_off + c16_ld * 16);\n\
                     }} else {{\n\
                         uint8_t* dst = dyn_smem + static_cast<size_t>(stage) * kStageBytesA + off;\n\
                         for (int b_i = 0; b_i < 16; ++b_i) {{\n\
                             const int ge = k0 * {elem_bytes} + c16_ld * 16 + b_i;\n\
                             dst[b_i] = (tile_m0 + r < M && ge < K * {elem_bytes}) ? reinterpret_cast<const uint8_t*>(a)[static_cast<size_t>(tile_m0 + r) * k_row_stride_bytes + ge] : 0u;\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 #pragma unroll\n\
                 for (int i = 0; i < {b_vecs_pt}; ++i) {{\n\
                     const int r = r0_ld + i * 32;\n\
                     const uint32_t off = off0_ld + static_cast<uint32_t>(i * 4096);\n\
                     if (tile_n0 + r < N && k0 + c_elem + (16 / {elem_bytes}) <= K) {{\n\
                         siphon_dsl::cp_async16_cg_smem(smem_b_base + static_cast<uint32_t>(stage * kStageBytesB) + off, reinterpret_cast<const uint8_t*>(b) + static_cast<size_t>(tile_n0 + r) * k_row_stride_bytes + k_byte_off + c16_ld * 16);\n\
                     }} else {{\n\
                         uint8_t* dst = dyn_smem + static_cast<size_t>(kStages) * kStageBytesA + static_cast<size_t>(stage) * kStageBytesB + off;\n\
                         for (int b_i = 0; b_i < 16; ++b_i) {{\n\
                             const int ge = k0 * {elem_bytes} + c16_ld * 16 + b_i;\n\
                             dst[b_i] = (tile_n0 + r < N && ge < K * {elem_bytes}) ? reinterpret_cast<const uint8_t*>(b)[static_cast<size_t>(tile_n0 + r) * k_row_stride_bytes + ge] : 0u;\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n\
             siphon_dsl::cp_async_commit();\n\
         }};\n\
         constexpr int kPreload = 2;\n\
         const int preload = (num_k_tiles < kPreload) ? num_k_tiles : kPreload;\n\
         for (int p = 0; p < preload; ++p) {{\n\
             issue_stage(p, p);\n\
         }}\n\
         for (int kt = 0; kt < num_k_tiles; ++kt) {{\n\
             const int stage = kt % kStages;\n\
             if (kt + kPreload < num_k_tiles) {{\n\
                 siphon_dsl::cp_async_wait<1>();\n\
             }} else {{\n\
                 siphon_dsl::cp_async_wait<0>();\n\
             }}\n\
             __syncthreads();\n\
             if (kt + kPreload < num_k_tiles) {{\n\
                 issue_stage((kt + kPreload) % kStages, kt + kPreload);\n\
             }}\n\
             const uint32_t a_wg_smem = smem_a_base + static_cast<uint32_t>(stage * kStageBytesA + wg * (64 * kRowBytes));\n\
             const uint32_t b_smem = smem_b_base + static_cast<uint32_t>(stage * kStageBytesB);\n\
             const uint64_t desc_a0 = siphon_dsl::make_wgmma_desc_sw128(a_wg_smem, 1024u);\n\
             const uint64_t desc_b0 = siphon_dsl::make_wgmma_desc_sw128(b_smem, 1024u);\n\
             siphon_dsl::wgmma_fence();\n\
         #if SIPHON_HAS_WGMMA\n\
             #pragma unroll\n\
             for (int ks = 0; ks < 4; ++ks) {{\n\
                 const uint64_t da = desc_a0 + static_cast<uint64_t>(ks * 2);\n\
                 const uint64_t db = desc_b0 + static_cast<uint64_t>(ks * 2);\n\
                 asm volatile(\n\
                     \"{wgmma_inst} {{{d_ops}}}, %{lhs_desc_op}, %{rhs_desc_op}, {wgmma_imms};\\n\"\n\
                     : {d_binds}\n\
                     : \"l\"(da), \"l\"(db));\n\
             }}\n\
         #else\n\
             (void)desc_a0; (void)desc_b0;\n\
         #endif\n\
             siphon_dsl::wgmma_commit_group();\n\
             siphon_dsl::wgmma_wait_group<1>();\n\
         }}\n\
         siphon_dsl::wgmma_wait_group<0>();\n\
         const int r0 = tile_m0 + wg * 64 + wg_warp * 16 + (lane >> 2);\n\
         const int r1 = r0 + 8;\n\
         #pragma unroll\n\
         for (int ni = 0; ni < {n_groups}; ++ni) {{\n\
             const int c0 = tile_n0 + ni * 8 + (lane & 3) * 2;\n\
             if (r0 < M && c0 < N) siphon_dsl::store_elem(out, static_cast<size_t>(r0) * N + c0, static_cast<float>(d[ni * 4 + 0]));\n\
             if (r0 < M && c0 + 1 < N) siphon_dsl::store_elem(out, static_cast<size_t>(r0) * N + c0 + 1, static_cast<float>(d[ni * 4 + 1]));\n\
             if (r1 < M && c0 < N) siphon_dsl::store_elem(out, static_cast<size_t>(r1) * N + c0, static_cast<float>(d[ni * 4 + 2]));\n\
             if (r1 < M && c0 + 1 < N) siphon_dsl::store_elem(out, static_cast<size_t>(r1) * N + c0 + 1, static_cast<float>(d[ni * 4 + 3]));\n\
         }}\n}}"
    );
    [grid_x, grid_y, grid_z]
}

/// Emits a 1x32 OCP MXFP8 block-scaled Tensor Core GEMM (`C (+)= A @ B^T`) using native
/// Blackwell `sm_120a` `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32`
/// with exact Ada `sm_89` FP8 Tensor Core fallback.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Emits Blackwell mxf8f6f4 block-scaled m16n8k32 Tensor Core GEMM with Ada sm_89 fallback."
)]
fn emit_tiled_gemm_mxf8(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    out_enc: QuantEncoding,
    accumulate: bool,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let tm = (sched.tile_m.clamp(16, 128) / 16) * 16;
    let tn = (sched.tile_n.clamp(16, 128) / 8) * 8;
    let tk: u32 = if sched.tile_k >= 128 { 128 } else { 64 };
    let num_warps = (sched.block_threads / 32).max(1);
    let (warp_rows, warp_cols) = pick_cuda_warp_grid(tm / 16, tn / 8, num_warps);
    let sub_m = (tm / 16) / warp_rows;
    let sub_n = (tn / 8) / warp_cols;
    let active_warps = warp_rows * warp_cols;
    let k_scales_tile = tk / 32;
    let chunks_k = tk / 16;
    let swizzle_k = swizzle_expr_for_chunks(chunks_k);
    let k_steps = tk / 32;
    let effective_out_enc = req.quantize_out.unwrap_or(out_enc);
    let out_ty = effective_out_enc.cuda_storage_type();
    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);
    let accum_lit = if accumulate { "true" } else { "false" };

    let params = vec![
        ptr_param("uint8_t", "a", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(
            "uint8_t",
            "a_scales",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param("uint8_t", "b", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(
            "uint8_t",
            "b_scales",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(out_ty, "c", ArgRole::Output, false, pdl_enabled),
        "int M".to_owned(),
        "int N".to_owned(),
        "int K".to_owned(),
        "int pdl_active".to_owned(),
    ];

    let c_load = cuda_to_f32(effective_out_enc, "c[out_idx]");
    let c_store = cuda_from_f32(effective_out_enc, "val");

    let _ = writeln!(
        out,
        "\n// 1x32 OCP MXFP8 Block-Scaled Tiled GEMM (C (+)= A @ B^T, Tm={tm}, Tn={tn}, Tk={tk}).\n\
         // Native Blackwell sm_120a kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32 + exact sm_89 fallback.\n\
         // Dispatch grid: [ceil(N / {tn}), ceil(M / {tm}), 1], block: [{}, 1, 1].\n\
         extern \"C\" __global__ {}{}\n\
         void {sym}(\n    {}\n) {{\n\
             constexpr int kTileM = {tm};\n\
             constexpr int kTileN = {tn};\n\
             constexpr int kTileK = {tk};\n\
             constexpr int kTileKScales = {k_scales_tile};\n\
             constexpr int kChunksK = {chunks_k};\n\
             constexpr int kKSteps = {k_steps};\n\
             constexpr int kWmGrid = {warp_rows};\n\
             constexpr int kWnGrid = {warp_cols};\n\
             constexpr int kSubM = {sub_m};\n\
             constexpr int kSubN = {sub_n};\n\
             constexpr int kActiveWarps = {active_warps};\n\
             constexpr bool kAccumulate = {accum_lit};\n\
             (void)sizeof(int[{m}]); (void)sizeof(int[{n}]); (void)sizeof(int[{k}]); (void)kWmGrid;\n\
             const int tile_n0 = static_cast<int>(blockIdx.x) * kTileN;\n\
             const int tile_m0 = static_cast<int>(blockIdx.y) * kTileM;\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             const int warp = tid >> 5;\n\
             const int lane = tid & 31;\n\
             const int k_scales = K >> 5;\n\
             auto swizzle_k = [](int r, int c8) -> int {{ return {swizzle_k}; }};\n\
             __shared__ alignas(128) uint8_t smem_a[kTileM * kTileK];\n\
             __shared__ alignas(128) uint8_t smem_b[kTileN * kTileK];\n\
             __shared__ alignas(16) uint8_t smem_sa[kTileM * kTileKScales];\n\
             __shared__ alignas(16) uint8_t smem_sb[kTileN * kTileKScales];",
        sched.block_threads,
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }
    let _ = writeln!(
        out,
        "    const uint32_t smem_a_base = siphon_dsl::smem_addr(smem_a);\n\
             const uint32_t smem_b_base = siphon_dsl::smem_addr(smem_b);\n\
             float acc[kSubM][kSubN][4];\n\
             #pragma unroll\n\
             for (int mi = 0; mi < kSubM; ++mi) {{\n\
                 #pragma unroll\n\
                 for (int ni = 0; ni < kSubN; ++ni) {{\n\
                     acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;\n\
                 }}\n\
             }}\n\
             const int warp_m0 = (warp / kWnGrid) * (kSubM * 16);\n\
             const int warp_n0 = (warp % kWnGrid) * (kSubN * 8);\n\
             const int a_lane_row = lane & 15;\n\
             const int a_lane_c8 = lane >> 4;\n\
             const int b_lane_row = lane & 7;\n\
             const int b_lane_c8 = (lane >> 3) & 1;\n\
             const int a_sc_lane_row = (lane >> 2) + ((lane & 1) * 8);\n\
             const int b_sc_lane_row = lane >> 2;\n\
             for (int k0 = 0; k0 < K; k0 += kTileK) {{\n\
                 for (int v = tid; v < (kTileM * kTileK) / 16; v += static_cast<int>(blockDim.x)) {{\n\
                     const int r = v / kChunksK;\n\
                     const int c8 = v % kChunksK;\n\
                     const int sc8 = swizzle_k(r, c8);\n\
                     const int gm = tile_m0 + r;\n\
                     const int gk = k0 + c8 * 16;\n\
                     if (gm < M && gk + 16 <= K) {{\n\
                         siphon_dsl::cp_async16_cg_smem(smem_a_base + static_cast<uint32_t>((r * kChunksK + sc8) * 16), a + static_cast<size_t>(gm) * K + gk);\n\
                     }} else {{\n\
                         *reinterpret_cast<uint4*>(&smem_a[(r * kChunksK + sc8) * 16]) = make_uint4(0, 0, 0, 0);\n\
                     }}\n\
                 }}\n\
                 for (int v = tid; v < (kTileN * kTileK) / 16; v += static_cast<int>(blockDim.x)) {{\n\
                     const int r = v / kChunksK;\n\
                     const int c8 = v % kChunksK;\n\
                     const int sc8 = swizzle_k(r, c8);\n\
                     const int gn = tile_n0 + r;\n\
                     const int gk = k0 + c8 * 16;\n\
                     if (gn < N && gk + 16 <= K) {{\n\
                         siphon_dsl::cp_async16_cg_smem(smem_b_base + static_cast<uint32_t>((r * kChunksK + sc8) * 16), b + static_cast<size_t>(gn) * K + gk);\n\
                     }} else {{\n\
                         *reinterpret_cast<uint4*>(&smem_b[(r * kChunksK + sc8) * 16]) = make_uint4(0, 0, 0, 0);\n\
                     }}\n\
                 }}\n\
                 for (int idx = tid; idx < kTileM * kTileKScales; idx += static_cast<int>(blockDim.x)) {{\n\
                     const int r = idx / kTileKScales;\n\
                     const int ks = idx % kTileKScales;\n\
                     const int gm = tile_m0 + r;\n\
                     const int gs = (k0 >> 5) + ks;\n\
                     smem_sa[idx] = (gm < M && gs < k_scales && a_scales != nullptr) ? a_scales[static_cast<size_t>(gm) * k_scales + gs] : 127u;\n\
                 }}\n\
                 for (int idx = tid; idx < kTileN * kTileKScales; idx += static_cast<int>(blockDim.x)) {{\n\
                     const int r = idx / kTileKScales;\n\
                     const int ks = idx % kTileKScales;\n\
                     const int gn = tile_n0 + r;\n\
                     const int gs = (k0 >> 5) + ks;\n\
                     smem_sb[idx] = (gn < N && gs < k_scales && b_scales != nullptr) ? b_scales[static_cast<size_t>(gn) * k_scales + gs] : 127u;\n\
                 }}\n\
                 siphon_dsl::cp_async_commit();\n\
                 siphon_dsl::cp_async_wait<0>();\n\
                 __syncthreads();\n\
                 if (warp < kActiveWarps) {{\n\
                     #pragma unroll\n\
                     for (int ks = 0; ks < kKSteps; ++ks) {{\n\
                         uint32_t fa[kSubM][4];\n\
                         uint32_t sa[kSubM];\n\
                         #pragma unroll\n\
                         for (int mi = 0; mi < kSubM; ++mi) {{\n\
                             const int ar = warp_m0 + mi * 16 + a_lane_row;\n\
                             const int ac8 = ks * 2 + a_lane_c8;\n\
                             const int asc8 = swizzle_k(ar, ac8);\n\
                             siphon_dsl::ldmatrix_x4_smem(fa[mi], smem_a_base + static_cast<uint32_t>((ar * kChunksK + asc8) * 16));\n\
                             sa[mi] = static_cast<uint32_t>(smem_sa[(warp_m0 + mi * 16 + a_sc_lane_row) * kTileKScales + ks]);\n\
                         }}\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < kSubN; ++ni) {{\n\
                             const int br = warp_n0 + ni * 8 + b_lane_row;\n\
                             const int bc8 = ks * 2 + b_lane_c8;\n\
                             const int bsc8 = swizzle_k(br, bc8);\n\
                             uint32_t fb[2];\n\
                             siphon_dsl::ldmatrix_x2_smem(fb, smem_b_base + static_cast<uint32_t>((br * kChunksK + bsc8) * 16));\n\
                             const uint32_t sb = static_cast<uint32_t>(smem_sb[(warp_n0 + ni * 8 + b_sc_lane_row) * kTileKScales + ks]);\n\
                             #pragma unroll\n\
                             for (int mi = 0; mi < kSubM; ++mi) {{\n\
                                 siphon_dsl::mma_mxf8_m16n8k32(acc[mi][ni], fa[mi], fb[0], fb[1], sa[mi], sb);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
             if (warp < kActiveWarps) {{\n\
                 const int r0_off = lane >> 2;\n\
                 const int c0_off = (lane & 3) * 2;\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {{\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kSubN; ++ni) {{\n\
                         const int gm0 = tile_m0 + warp_m0 + mi * 16 + r0_off;\n\
                         const int gm1 = gm0 + 8;\n\
                         const int gn0 = tile_n0 + warp_n0 + ni * 8 + c0_off;\n\
                         const int rows_c[2] = {{gm0, gm1}};\n\
                         #pragma unroll\n\
                         for (int ri = 0; ri < 2; ++ri) {{\n\
                             const int gr = rows_c[ri];\n\
                             if (gr < M) {{\n\
                                 #pragma unroll\n\
                                 for (int ci = 0; ci < 2; ++ci) {{\n\
                                     const int gc = gn0 + ci;\n\
                                     if (gc < N) {{\n\
                                         const size_t out_idx = static_cast<size_t>(gr) * N + gc;\n\
                                         float val = acc[mi][ni][ri * 2 + ci];\n\
                                         if (kAccumulate) val += {c_load};\n\
                                         c[out_idx] = {c_store};\n\
                                     }}\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n\
         }}"
    );
    [grid_x, grid_y, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Emits Blackwell mxf4nvf4 block-scaled m16n8k64 Tensor Core GEMM with CUTLASS-pipelined unrolled cp.async + ldmatrix and sm_89 fallback."
)]
fn emit_tiled_gemm_mxf4nvf4(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    out_enc: QuantEncoding,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let tm = (sched.tile_m.clamp(16, 256) / 16) * 16;
    let tn = (sched.tile_n.clamp(16, 256) / 8) * 8;
    let tk: u32 = if sched.tile_k >= 192 { 256 } else { 128 };
    let stages = sched.stages.clamp(2, 5);
    let num_warps = (sched.block_threads / 32).max(1);
    let (warp_rows, warp_cols) = pick_cuda_warp_grid(tm / 16, tn / 8, num_warps);
    let sub_m = (tm / 16) / warp_rows;
    let sub_n = (tn / 8) / warp_cols;
    let active_warps = warp_rows * warp_cols;
    let k_bytes_tile = tk / 2;
    let k_scales_tile = tk / 16;
    let chunks_k = k_bytes_tile / 16;
    let swizzle_k = swizzle_expr_for_chunks(chunks_k);
    let k_steps = tk / 64;
    let stage_a_bytes = tm * k_bytes_tile;
    let stage_b_bytes = tn * k_bytes_tile;
    let stage_sa_bytes = (tm * k_scales_tile).div_ceil(128) * 128;
    let stage_sb_bytes = (tn * k_scales_tile).div_ceil(128) * 128;
    let total_smem_bytes = (stages as usize)
        * ((stage_a_bytes + stage_b_bytes + stage_sa_bytes + stage_sb_bytes) as usize);
    let use_dynamic_smem = total_smem_bytes > 49_152;

    let grid_x = (n as u32).div_ceil(tn);
    let grid_y = (m as u32).div_ceil(tm);
    let grid_z = sched.split_k;

    let effective_out_enc = req.quantize_out.unwrap_or(out_enc);
    let out_ty = if req.split_k_atomic_add {
        "float"
    } else {
        effective_out_enc.cuda_storage_type()
    };

    let mut params = vec![
        ptr_param("uint8_t", "a", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(
            "uint8_t",
            "a_scales",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param("uint8_t", "b", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(
            "uint8_t",
            "b_scales",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "global_scale",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
    ];
    if req.needs_residual {
        params.push(ptr_param(
            "__nv_bfloat16",
            "residual",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ));
    }
    if req.needs_bias {
        params.push(ptr_param(
            "float",
            "bias",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ));
    }
    params.push("int M".to_owned());
    params.push("int N".to_owned());
    params.push("int K".to_owned());
    params.push("int pdl_active".to_owned());

    let smem_decl = if use_dynamic_smem {
        "extern __shared__ __align__(128) uint8_t dyn_smem[];\n\
         uint8_t (*smem_a)[kStageABytes] = reinterpret_cast<uint8_t (*)[kStageABytes]>(dyn_smem);\n\
         uint8_t (*smem_b)[kStageBBytes] = reinterpret_cast<uint8_t (*)[kStageBBytes]>(dyn_smem + kStages * kStageABytes);\n\
         uint8_t (*smem_sa)[kStageSaBytes] = reinterpret_cast<uint8_t (*)[kStageSaBytes]>(dyn_smem + kStages * (kStageABytes + kStageBBytes));\n\
         uint8_t (*smem_sb)[kStageSbBytes] = reinterpret_cast<uint8_t (*)[kStageSbBytes]>(dyn_smem + kStages * (kStageABytes + kStageBBytes + kStageSaBytes));"
            .to_owned()
    } else {
        "__shared__ alignas(128) uint8_t smem_a[kStages][kStageABytes];\n\
         __shared__ alignas(128) uint8_t smem_b[kStages][kStageBBytes];\n\
         __shared__ alignas(128) uint8_t smem_sa[kStages][kStageSaBytes];\n\
         __shared__ alignas(128) uint8_t smem_sb[kStages][kStageSbBytes];"
            .to_owned()
    };

    let lb_attr = if use_dynamic_smem {
        format!("__launch_bounds__({}, 1)", sched.block_threads)
    } else {
        launch_bounds_attr(sched)
    };
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{lb_attr}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kTileM = {tm};\n\
         constexpr int kTileN = {tn};\n\
         constexpr int kTileK = {tk};\n\
         constexpr int kTileKBytes = {k_bytes_tile};\n\
         constexpr int kTileKScales = {k_scales_tile};\n\
         constexpr int kChunksK = {chunks_k};\n\
         constexpr int kStages = {stages};\n\
         constexpr int kBlockThreads = {};\n\
         constexpr int kSubM = {sub_m};\n\
         constexpr int kSubN = {sub_n};\n\
         constexpr int kWnGrid = {warp_cols};\n\
         constexpr int kActiveWarps = {active_warps};\n\
         constexpr uint32_t kStageABytes = {stage_a_bytes}u;\n\
         constexpr uint32_t kStageBBytes = {stage_b_bytes}u;\n\
         constexpr uint32_t kStageSaBytes = {stage_sa_bytes}u;\n\
         constexpr uint32_t kStageSbBytes = {stage_sb_bytes}u;\n\
         constexpr int kDefaultM = {m};\n\
         constexpr int kDefaultN = {n};\n\
         constexpr int kDefaultK = {k};\n\
         (void)kDefaultM; (void)kDefaultN; (void)kDefaultK;\n\
         const int linear_cta = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);\n\
         constexpr int kGroupM = 8;\n\
         const int group_ctas = kGroupM * static_cast<int>(gridDim.x);\n\
         const int group_id = linear_cta / group_ctas;\n\
         const int first_m = group_id * kGroupM;\n\
         const int rem_m = static_cast<int>(gridDim.y) - first_m;\n\
         const int group_m = (rem_m < kGroupM) ? rem_m : kGroupM;\n\
         const int tile_m0 = (first_m + (linear_cta % group_m)) * kTileM;\n\
         const int tile_n0 = ((linear_cta % group_ctas) / group_m) * kTileN;\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int warp = tid >> 5;\n\
         const int lane = tid & 31;\n\
         const int k_bytes = K >> 1;\n\
         const int k_scales = K >> 4;\n\
         auto swizzle_k = [](int r, int c8) -> int {{ return {swizzle_k}; }};\n\
         {smem_decl}",
        sched.block_threads
    );

    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    let lhs_tile_vecs = stage_a_bytes / 16;
    let rhs_tile_vecs = stage_b_bytes / 16;
    let use_fast = !is_sm89
        && active_warps == num_warps
        && ((sub_m * sub_n) <= 8 || (use_dynamic_smem && (sub_m * sub_n) <= 16))
        && lhs_tile_vecs.is_multiple_of(sched.block_threads)
        && rhs_tile_vecs.is_multiple_of(sched.block_threads)
        && sched.block_threads.is_multiple_of(chunks_k * 8);
    let pending = stages.saturating_sub(2);

    let _ = writeln!(
        out,
        "\n    float acc[kSubM][kSubN][4];\n\
         #pragma unroll\n\
         for (int mi = 0; mi < kSubM; ++mi) {{\n\
             #pragma unroll\n\
             for (int ni = 0; ni < kSubN; ++ni) {{\n\
                 acc[mi][ni][0] = 0.0f; acc[mi][ni][1] = 0.0f; acc[mi][ni][2] = 0.0f; acc[mi][ni][3] = 0.0f;\n\
             }}\n\
         }}\n\
         const int warp_m0 = (warp / kWnGrid) * (kSubM * 16);\n\
         const int warp_n0 = (warp % kWnGrid) * (kSubN * 8);\n\
         const int a_lane_row = lane & 15;\n\
         const int a_lane_c8 = lane >> 4;\n\
         const int b_lane_row4 = ((lane >> 4) * 8) + (lane & 7);\n\
         const int b_lane_c8 = (lane >> 3) & 1;\n\
         const int a_sc_lane_row = (lane >> 2) + ((lane & 1) * 8);\n\
         const int b_sc_lane_row = lane >> 2;\n\
         const int num_k_tiles = (K + kTileK - 1) / kTileK;"
    );

    if use_fast {
        let lhs_vecs_pt = lhs_tile_vecs / sched.block_threads;
        let rhs_vecs_pt = rhs_tile_vecs / sched.block_threads;
        let row_step = sched.block_threads / chunks_k;
        let b_loads = sub_n.div_ceil(2);
        let sc_cp_fn = if k_scales_tile == 16 {
            "siphon_dsl::cp_async16_cg_smem"
        } else {
            "siphon_dsl::cp_async8_ca_smem"
        };
        let odd_b_init = if sub_n.is_multiple_of(2) {
            ""
        } else {
            "                 {\n\
                     const int br = warp_n0 + (kSubN - 1) * 8 + (lane & 7);\n\
                     const int bsc8 = swizzle_k(br, b_lane_c8);\n\
                     b_ld_base[kBLoads - 1] = smem_b_base + static_cast<uint32_t>((br * kChunksK + bsc8) * 16);\n\
                 }\n"
        };
        let odd_b_load = if sub_n.is_multiple_of(2) {
            ""
        } else {
            "                     siphon_dsl::ldmatrix_x2_smem(fb[buf][kSubN - 1], (b_ld_base[kBLoads - 1] + b_soff) ^ (ks_idx * 32u));\n"
        };
        let _ = writeln!(
            out,
            "\n    // Native Blackwell sm_120a NVFP4 mxf4nvf4 m16n8k64 CUTLASS-pipelined unrolled mainloop (838 TF/s ceiling).\n\
             const bool full_m = (tile_m0 + kTileM <= M);\n\
             const bool full_n = (tile_n0 + kTileN <= N);\n\
             if (full_m && full_n && ((K % kTileK) == 0) && num_k_tiles >= kStages && a_scales != nullptr && b_scales != nullptr) {{\n\
                 constexpr int kAVecsPT = {lhs_vecs_pt};\n\
                 constexpr int kBVecsPT = {rhs_vecs_pt};\n\
                 constexpr int kRowStep = {row_step};\n\
                 constexpr uint32_t kRowStepSmemBytes = static_cast<uint32_t>(kRowStep * kTileKBytes);\n\
                 constexpr int kBLoads = {b_loads};\n\
                 const uint32_t smem_a_base = siphon_dsl::smem_addr(&smem_a[0][0]);\n\
                 const uint32_t smem_b_base = siphon_dsl::smem_addr(&smem_b[0][0]);\n\
                 const uint32_t smem_sa_base = siphon_dsl::smem_addr(&smem_sa[0][0]);\n\
                 const uint32_t smem_sb_base = siphon_dsl::smem_addr(&smem_sb[0][0]);\n\
                 const int cp_r0 = tid / kChunksK;\n\
                 const int cp_c8 = tid % kChunksK;\n\
                 const int cp_sc8 = swizzle_k(cp_r0, cp_c8);\n\
                 const uint32_t cp_off0 = static_cast<uint32_t>((cp_r0 * kChunksK + cp_sc8) * 16);\n\
                 const uint32_t a_cp_smem0 = smem_a_base + cp_off0;\n\
                 const uint32_t b_cp_smem0 = smem_b_base + cp_off0;\n\
                 const int row_step_gmem = kRowStep * k_bytes;\n\
                 const uint8_t* a_cp_ptr0 = a + static_cast<size_t>(tile_m0 + cp_r0) * k_bytes + cp_c8 * 16;\n\
                 const uint8_t* b_cp_ptr0 = b + static_cast<size_t>(tile_n0 + cp_r0) * k_bytes + cp_c8 * 16;\n\
                 const bool sa_active = (tid < kTileM);\n\
                 const uint32_t sa_cp_smem = smem_sa_base + static_cast<uint32_t>(tid * kTileKScales);\n\
                 const uint8_t* sa_cp_ptr = a_scales + static_cast<size_t>(tile_m0 + (sa_active ? tid : 0)) * k_scales;\n\
                 const bool sb_active = (tid < kTileN);\n\
                 const uint32_t sb_cp_smem = smem_sb_base + static_cast<uint32_t>(tid * kTileKScales);\n\
                 const uint8_t* sb_cp_ptr = b_scales + static_cast<size_t>(tile_n0 + (sb_active ? tid : 0)) * k_scales;\n\
                 const uint32_t sa_ld_base = smem_sa_base + static_cast<uint32_t>((warp_m0 + a_sc_lane_row) * kTileKScales);\n\
                 const uint32_t sb_ld_base = smem_sb_base + static_cast<uint32_t>((warp_n0 + b_sc_lane_row) * kTileKScales);\n\
                 uint32_t a_ld_base[kSubM];\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {{\n\
                     const int ar = warp_m0 + mi * 16 + a_lane_row;\n\
                     const int asc8 = swizzle_k(ar, a_lane_c8);\n\
                     a_ld_base[mi] = smem_a_base + static_cast<uint32_t>((ar * kChunksK + asc8) * 16);\n\
                 }}\n\
                 uint32_t b_ld_base[kBLoads];\n\
                 #pragma unroll\n\
                 for (int bi = 0; bi < kSubN / 2; ++bi) {{\n\
                     const int br = warp_n0 + bi * 16 + b_lane_row4;\n\
                     const int bsc8 = swizzle_k(br, b_lane_c8);\n\
                     b_ld_base[bi] = smem_b_base + static_cast<uint32_t>((br * kChunksK + bsc8) * 16);\n\
                 }}\n\
{odd_b_init}\
                 uint32_t fa[2][kSubM][4];\n\
                 uint32_t fb[2][kSubN][2];\n\
                 auto load_frag_fast = [&](int buf, uint32_t stage_idx, uint32_t ks_idx) {{\n\
                     const uint32_t a_soff = stage_idx * kStageABytes;\n\
                     const uint32_t b_soff = stage_idx * kStageBBytes;\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         siphon_dsl::ldmatrix_x4_smem(fa[buf][mi], (a_ld_base[mi] + a_soff) ^ (ks_idx * 32u));\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int bi = 0; bi < kSubN / 2; ++bi) {{\n\
                         uint32_t fb4[4];\n\
                         siphon_dsl::ldmatrix_x4_smem(fb4, (b_ld_base[bi] + b_soff) ^ (ks_idx * 32u));\n\
                         fb[buf][bi * 2][0] = fb4[0]; fb[buf][bi * 2][1] = fb4[1];\n\
                         fb[buf][bi * 2 + 1][0] = fb4[2]; fb[buf][bi * 2 + 1][1] = fb4[3];\n\
                     }}\n\
{odd_b_load}\
                 }};\n\
                 auto issue_a = [&](uint32_t stage_idx) {{\n\
                     const uint32_t a_soff = a_cp_smem0 + stage_idx * kStageABytes;\n\
                     #pragma unroll\n\
                     for (int i = 0; i < kAVecsPT; ++i) {{\n\
                         siphon_dsl::cp_async16_cg_smem(a_soff + static_cast<uint32_t>(i) * kRowStepSmemBytes, a_cp_ptr0 + static_cast<size_t>(i) * row_step_gmem);\n\
                     }}\n\
                     a_cp_ptr0 += kTileKBytes;\n\
                     if (sa_active) {{\n\
                         {sc_cp_fn}(sa_cp_smem + stage_idx * kStageSaBytes, sa_cp_ptr);\n\
                         sa_cp_ptr += kTileKScales;\n\
                     }}\n\
                 }};\n\
                 auto issue_b = [&](uint32_t stage_idx) {{\n\
                     const uint32_t b_soff = b_cp_smem0 + stage_idx * kStageBBytes;\n\
                     #pragma unroll\n\
                     for (int i = 0; i < kBVecsPT; ++i) {{\n\
                         siphon_dsl::cp_async16_cg_smem(b_soff + static_cast<uint32_t>(i) * kRowStepSmemBytes, b_cp_ptr0 + static_cast<size_t>(i) * row_step_gmem);\n\
                     }}\n\
                     b_cp_ptr0 += kTileKBytes;\n\
                     if (sb_active) {{\n\
                         {sc_cp_fn}(sb_cp_smem + stage_idx * kStageSbBytes, sb_cp_ptr);\n\
                         sb_cp_ptr += kTileKScales;\n\
                     }}\n\
                 }};\n\
                 auto run_mma = [&](int cur, uint32_t stage_idx, uint32_t ks_idx) {{\n\
                     const uint32_t sa_s = sa_ld_base + stage_idx * kStageSaBytes + ks_idx * 4u;\n\
                     const uint32_t sb_s = sb_ld_base + stage_idx * kStageSbBytes + ks_idx * 4u;\n\
                     uint32_t fsb[kSubN];\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kSubN; ++ni) {{\n\
                         fsb[ni] = siphon_dsl::lds_u32_smem(sb_s + static_cast<uint32_t>(ni * 8 * kTileKScales));\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         const uint32_t fsa_m = siphon_dsl::lds_u32_smem(sa_s + static_cast<uint32_t>(mi * 16 * kTileKScales));\n\
                         #pragma unroll\n\
                         for (int nj = 0; nj < kSubN; ++nj) {{\n\
                             const int ni = (mi & 1) ? (kSubN - 1 - nj) : nj;\n\
                             siphon_dsl::mma_mxf4nvf4_m16n8k64(acc[mi][ni], fa[cur][mi], fb[cur][ni][0], fb[cur][ni][1], fsa_m, fsb[ni]);\n\
                         }}\n\
                     }}\n\
                 }};\n\
                 #pragma unroll\n\
                 for (uint32_t s = 0; s < kStages - 1; ++s) {{\n\
                     issue_a(s);\n\
                     issue_b(s);\n\
                     siphon_dsl::cp_async_commit();\n\
                 }}\n\
                 siphon_dsl::cp_async_wait<{pending}>();\n\
                 __syncthreads();\n\
                 load_frag_fast(0, 0u, 0u);\n\
                 const int main_iters = num_k_tiles - (kStages - 1);\n\
                 int kt = 0;\n\
                 for (; kt + kStages <= main_iters; kt += kStages) {{"
        );
        for s in 0..stages {
            let w_stage = (s + stages - 1) % stages;
            let next_r = (s + 1) % stages;
            for ks in 0..k_steps {
                let cur = ks & 1;
                let nxt = (ks + 1) & 1;
                if ks == 0 {
                    let _ = writeln!(
                        out,
                        "            load_frag_fast(1, {s}u, 1u);\n\
                         issue_a({w_stage}u);\n\
                         run_mma(0, {s}u, 0u);"
                    );
                } else if ks + 1 < k_steps {
                    let next_ks = ks + 1;
                    let _ = writeln!(
                        out,
                        "            load_frag_fast({nxt}, {s}u, {next_ks}u);\n\
                         run_mma({cur}, {s}u, {ks}u);"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "            issue_b({w_stage}u);\n\
                         siphon_dsl::cp_async_commit();\n\
                         run_mma({cur}, {s}u, {ks}u);"
                    );
                }
            }
            let _ = writeln!(
                out,
                "            siphon_dsl::cp_async_wait<{pending}>();\n\
                 __syncthreads();\n\
                 load_frag_fast(0, {next_r}u, 0u);"
            );
        }
        let _ = writeln!(
            out,
            "        }}\n\
             for (; kt < main_iters; ++kt) {{\n\
                 const uint32_t s = static_cast<uint32_t>(kt % kStages);\n\
                 const uint32_t ws = static_cast<uint32_t>((kt + kStages - 1) % kStages);\n\
                 const uint32_t ns = static_cast<uint32_t>((kt + 1) % kStages);"
        );
        for ks in 0..k_steps {
            let cur = ks & 1;
            let nxt = (ks + 1) & 1;
            if ks == 0 {
                let _ = writeln!(
                    out,
                    "            load_frag_fast(1, s, 1u);\n\
                     issue_a(ws);\n\
                     run_mma(0, s, 0u);"
                );
            } else if ks + 1 < k_steps {
                let next_ks = ks + 1;
                let _ = writeln!(
                    out,
                    "            load_frag_fast({nxt}, s, {next_ks}u);\n\
                     run_mma({cur}, s, {ks}u);"
                );
            } else {
                let _ = writeln!(
                    out,
                    "            issue_b(ws);\n\
                     siphon_dsl::cp_async_commit();\n\
                     run_mma({cur}, s, {ks}u);"
                );
            }
        }
        let _ = writeln!(
            out,
            "            siphon_dsl::cp_async_wait<{pending}>();\n\
             __syncthreads();\n\
             load_frag_fast(0, ns, 0u);\n\
         }}\n\
         for (; kt < num_k_tiles; ++kt) {{\n\
             const uint32_t s = static_cast<uint32_t>(kt % kStages);"
        );
        for ks in 0..k_steps {
            let cur = ks & 1;
            let nxt = (ks + 1) & 1;
            if ks + 1 < k_steps {
                let next_ks = ks + 1;
                let _ = writeln!(
                    out,
                    "            load_frag_fast({nxt}, s, {next_ks}u);\n\
                     run_mma({cur}, s, {ks}u);"
                );
            } else {
                let _ = writeln!(out, "            run_mma({cur}, s, {ks}u);");
            }
        }
        let _ = writeln!(
            out,
            "            if (kt + 1 < num_k_tiles) {{\n\
                 const uint32_t ns = static_cast<uint32_t>((kt + 1) % kStages);\n\
                 siphon_dsl::cp_async_wait<0>();\n\
                 __syncthreads();\n\
                 load_frag_fast(0, ns, 0u);\n\
             }}\n\
         }}\n\
     }} else {{"
        );
    }

    let odd_b_fb = if sub_n.is_multiple_of(2) {
        ""
    } else {
        "                 {\n\
                     constexpr int ni = kSubN - 1;\n\
                     const int br = warp_n0 + ni * 8 + (lane & 7);\n\
                     const int bsc8 = swizzle_k(br, (kk >> 5) + b_lane_c8);\n\
                     siphon_dsl::ldmatrix_x2(fb_buf[ni], &smem_b[stage][(br * kChunksK + bsc8) * 16]);\n\
                 }\n"
    };
    let _ = writeln!(
        out,
        "    for (int kt = 0; kt < num_k_tiles; ++kt) {{\n\
             const int stage = kt % kStages;\n\
             const int k0 = kt * kTileK;\n\
             const int kb0 = k0 >> 1;\n\
             const int ks0 = k0 >> 4;\n\
             for (int idx = tid; idx < kTileM * kTileKBytes; idx += kBlockThreads) {{\n\
                 const int r = idx / kTileKBytes;\n\
                 const int c = idx % kTileKBytes;\n\
                 const int sc8 = swizzle_k(r, c >> 4);\n\
                 smem_a[stage][(r * kChunksK + sc8) * 16 + (c & 15)] = (tile_m0 + r < M && kb0 + c < k_bytes) ? a[static_cast<size_t>(tile_m0 + r) * k_bytes + (kb0 + c)] : 0u;\n\
             }}\n\
             for (int idx = tid; idx < kTileN * kTileKBytes; idx += kBlockThreads) {{\n\
                 const int r = idx / kTileKBytes;\n\
                 const int c = idx % kTileKBytes;\n\
                 const int sc8 = swizzle_k(r, c >> 4);\n\
                 smem_b[stage][(r * kChunksK + sc8) * 16 + (c & 15)] = (tile_n0 + r < N && kb0 + c < k_bytes) ? b[static_cast<size_t>(tile_n0 + r) * k_bytes + (kb0 + c)] : 0u;\n\
             }}\n\
             for (int idx = tid; idx < kTileM * kTileKScales; idx += kBlockThreads) {{\n\
                 const int r = idx / kTileKScales;\n\
                 const int c = idx % kTileKScales;\n\
                 smem_sa[stage][idx] = (a_scales != nullptr && tile_m0 + r < M && ks0 + c < k_scales) ? a_scales[static_cast<size_t>(tile_m0 + r) * k_scales + (ks0 + c)] : static_cast<uint8_t>(0x38u);\n\
             }}\n\
             for (int idx = tid; idx < kTileN * kTileKScales; idx += kBlockThreads) {{\n\
                 const int r = idx / kTileKScales;\n\
                 const int c = idx % kTileKScales;\n\
                 smem_sb[stage][idx] = (b_scales != nullptr && tile_n0 + r < N && ks0 + c < k_scales) ? b_scales[static_cast<size_t>(tile_n0 + r) * k_scales + (ks0 + c)] : static_cast<uint8_t>(0x38u);\n\
             }}\n\
             __syncthreads();\n\
             if (warp < kActiveWarps) {{\n\
                 const uint32_t* sa_u32 = reinterpret_cast<const uint32_t*>(smem_sa[stage]);\n\
                 const uint32_t* sb_u32 = reinterpret_cast<const uint32_t*>(smem_sb[stage]);\n\
                 constexpr int kScU32Stride = kTileKScales / 4;\n\
                 #pragma unroll\n\
                 for (int kk = 0; kk < kTileK; kk += 64) {{\n\
                     const int ks_idx = kk >> 6;\n\
                     uint32_t fa[kSubM][4];\n\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         const int ar = warp_m0 + mi * 16 + a_lane_row;\n\
                         const int asc8 = swizzle_k(ar, (kk >> 5) + a_lane_c8);\n\
                         siphon_dsl::ldmatrix_x4(fa[mi], &smem_a[stage][(ar * kChunksK + asc8) * 16]);\n\
                     }}\n\
                     uint32_t fb_buf[kSubN][2];\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni + 1 < kSubN; ni += 2) {{\n\
                         uint32_t fb4[4];\n\
                         const int br = warp_n0 + ni * 8 + b_lane_row4;\n\
                         const int bsc8 = swizzle_k(br, (kk >> 5) + b_lane_c8);\n\
                         siphon_dsl::ldmatrix_x4(fb4, &smem_b[stage][(br * kChunksK + bsc8) * 16]);\n\
                         fb_buf[ni][0] = fb4[0]; fb_buf[ni][1] = fb4[1];\n\
                         fb_buf[ni + 1][0] = fb4[2]; fb_buf[ni + 1][1] = fb4[3];\n\
                     }}\n\
{odd_b_fb}\
                     #pragma unroll\n\
                     for (int mi = 0; mi < kSubM; ++mi) {{\n\
                         const uint32_t sa_w = sa_u32[(warp_m0 + mi * 16 + a_sc_lane_row) * kScU32Stride + ks_idx];\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < kSubN; ++ni) {{\n\
                             const uint32_t sb_w = sb_u32[(warp_n0 + ni * 8 + b_sc_lane_row) * kScU32Stride + ks_idx];\n\
                             siphon_dsl::mma_mxf4nvf4_m16n8k64(acc[mi][ni], fa[mi], fb_buf[ni][0], fb_buf[ni][1], sa_w, sb_w);\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n\
             __syncthreads();\n\
         }}"
    );
    if use_fast {
        let _ = writeln!(out, "    }}");
    }

    let _ = writeln!(
        out,
        "\n    // Store all kSubM x kSubN 16x8 block-scaled NVFP4 MMA accumulators with global_scale.\n\
         const float g_scale = (global_scale != nullptr) ? *global_scale : 1.0f;"
    );
    if program.epilogue.is_empty()
        && !req.split_k_atomic_add
        && matches!(effective_out_enc, QuantEncoding::Bf16 | QuantEncoding::F16)
    {
        let (vec_ty, pack_fn, scalar_fn) = if effective_out_enc == QuantEncoding::Bf16 {
            (
                "__nv_bfloat162",
                "__floats2bfloat162_rn",
                "__float2bfloat16_rn",
            )
        } else {
            ("__half2", "__floats2half2_rn", "__float2half_rn")
        };
        let _ = writeln!(
            out,
            "    if (warp < kActiveWarps) {{\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {{\n\
                     const int out_rows[2] = {{tile_m0 + warp_m0 + mi * 16 + (lane >> 2), tile_m0 + warp_m0 + mi * 16 + (lane >> 2) + 8}};\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kSubN; ++ni) {{\n\
                         const int c0 = tile_n0 + warp_n0 + ni * 8 + (lane & 3) * 2;\n\
                         #pragma unroll\n\
                         for (int ri = 0; ri < 2; ++ri) {{\n\
                             const int r = out_rows[ri];\n\
                             if (r < M) {{\n\
                                 const float v0 = acc[mi][ni][ri * 2] * g_scale;\n\
                                 const float v1 = acc[mi][ni][ri * 2 + 1] * g_scale;\n\
                                 if (c0 + 1 < N && ((N & 1) == 0)) {{\n\
                                     *reinterpret_cast<{vec_ty}*>(&out[static_cast<size_t>(r) * N + c0]) = {pack_fn}(v0, v1);\n\
                                 }} else {{\n\
                                     if (c0 < N) out[static_cast<size_t>(r) * N + c0] = {scalar_fn}(v0);\n\
                                     if (c0 + 1 < N) out[static_cast<size_t>(r) * N + c0 + 1] = {scalar_fn}(v1);\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n}}"
        );
    } else {
        let _ = writeln!(
            out,
            "    if (warp < kActiveWarps) {{\n\
                 #pragma unroll\n\
                 for (int mi = 0; mi < kSubM; ++mi) {{\n\
                     const int out_rows[2] = {{tile_m0 + warp_m0 + mi * 16 + (lane >> 2), tile_m0 + warp_m0 + mi * 16 + (lane >> 2) + 8}};\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kSubN; ++ni) {{\n\
                         const int out_cols[2] = {{tile_n0 + warp_n0 + ni * 8 + (lane & 3) * 2, tile_n0 + warp_n0 + ni * 8 + (lane & 3) * 2 + 1}};\n\
                         #pragma unroll\n\
                         for (int ri = 0; ri < 2; ++ri) {{\n\
                             #pragma unroll\n\
                             for (int ci = 0; ci < 2; ++ci) {{\n\
                                 const int r = out_rows[ri];\n\
                                 const int c = out_cols[ci];\n\
                                 if (r < M && c < N) {{\n\
                                     const int out_idx = r * N + c;\n\
                                     float val = acc[mi][ni][ri * 2 + ci];"
        );
        let epilogue_ctx = EpilogueContext {
            acc: "val",
            gate: "val",
            outer_scale: "g_scale",
            residual_expr: "siphon_dsl::load_act_f32(residual, out_idx)",
            bias_expr: "bias[c]",
            scatter_weight: "1.0f",
            out_buf: "out",
            out_scale_buf: "nullptr",
            out_idx: "out_idx",
            default_out_enc: effective_out_enc,
            indent: "                                ",
        };
        out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "                            }}\n                        }}\n                    }}\n                }}\n            }}\n        }}\n}}"
        );
    }

    [grid_x, grid_y, grid_z]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "Passes unpacked KernelBody::RmsNorm fields directly for CUDA codegen."
)]
fn emit_rms_norm(
    out: &mut String,
    sym: &str,
    hidden: usize,
    eps: f32,
    one_plus_weight: bool,
    residual_add: bool,
    grouped: bool,
    round_normed_bf16: bool,
    program: &KernelProgram,
    arch: TargetArch,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let is_sm89 = arch == TargetArch::CudaSm89;
    if round_normed_bf16 {
        let threads = sched.block_threads.max(32) as usize;
        let vec = (hidden / threads).max(1);
        let warps = threads.div_ceil(32);
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n\
                 const __nv_bfloat16* x,\n\
                 const __nv_bfloat16* __restrict__ weight,\n\
                 __nv_bfloat16* out,\n\
                 float eps\n\
             ) {{\n\
                 (void){eps:.8e}f;\n\
                 constexpr int kHidden = {hidden};\n\
                 constexpr int kVec = {vec};\n\
                 constexpr int kWarps = {warps};\n\
                 __shared__ float warp_sums[kWarps];\n\
                 const int t = static_cast<int>(threadIdx.x);\n\
                 const int lane = t & 31;\n\
                 const int warp = t >> 5;\n\
                 const size_t offset = static_cast<size_t>(blockIdx.x) * kHidden + static_cast<size_t>(t) * kVec;\n\
                 const uint2 xpack = *reinterpret_cast<const uint2*>(x + offset);\n\
                 float v[kVec];\n\
                 v[0] = siphon_dsl::bf16_lo(xpack.x);\n\
                 v[1] = siphon_dsl::bf16_hi(xpack.x);\n\
                 v[2] = siphon_dsl::bf16_lo(xpack.y);\n\
                 v[3] = siphon_dsl::bf16_hi(xpack.y);\n\
                 float ss = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));\n\
             #pragma unroll\n\
                 for (int off = 16; off > 0; off >>= 1) {{ ss += __shfl_xor_sync(0xffffffffu, ss, off); }}\n\
                 if (lane == 0) {{ warp_sums[warp] = ss; }}\n\
                 __syncthreads();\n\
                 float total = (lane < kWarps) ? warp_sums[lane] : 0.0f;\n\
             #pragma unroll\n\
                 for (int off = 16; off > 0; off >>= 1) {{ total += __shfl_xor_sync(0xffffffffu, total, off); }}\n\
                 const float inv_rms = rsqrtf(total / static_cast<float>(kHidden) + eps);\n\
                 const uint2 wpack = *reinterpret_cast<const uint2*>(weight + t * kVec);\n\
                 float w[kVec];\n\
                 w[0] = siphon_dsl::bf16_lo(wpack.x);\n\
                 w[1] = siphon_dsl::bf16_hi(wpack.x);\n\
                 w[2] = siphon_dsl::bf16_lo(wpack.y);\n\
                 w[3] = siphon_dsl::bf16_hi(wpack.y);\n\
                 __nv_bfloat16 o[kVec];\n\
             #pragma unroll\n\
                 for (int i = 0; i < kVec; ++i) {{\n\
                     const float normed_bf16 = __bfloat162float(__float2bfloat16(v[i] * inv_rms));\n\
                     o[i] = __float2bfloat16(normed_bf16 * w[i]);\n\
                 }}\n\
                 uint2 out_pack;\n\
                 auto* dst = reinterpret_cast<__nv_bfloat16*>(&out_pack);\n\
             #pragma unroll\n\
                 for (int i = 0; i < kVec; ++i) {{ dst[i] = o[i]; }}\n\
                 *reinterpret_cast<uint2*>(out + offset) = out_pack;\n\
             }}",
            cluster_attr(sched, is_sm89),
            launch_bounds_attr(sched),
        );
        return [1, 1, 1];
    }
    if grouped {
        let w_bias = if one_plus_weight { "1.0f + " } else { "" };
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n\
                 const __nv_bfloat16* x,\n\
                 const __nv_bfloat16* __restrict__ w,\n\
                 __nv_bfloat16* out,\n\
                 int total_groups,\n\
                 int group_size,\n\
                 int weight_len,\n\
                 float eps\n\
             ) {{\n\
                 (void){hidden}; (void){eps:.8e}f;\n\
                 const int g = static_cast<int>(blockIdx.x);\n\
                 if (g >= total_groups) return;\n\
                 siphon_dsl::pdl_trigger();\n\
                 __shared__ float smem[8];\n\
                 const uint64_t base = static_cast<uint64_t>(g) * group_size;\n\
                 const int w_base = static_cast<int>((static_cast<uint64_t>(g) * group_size) % weight_len);\n\
                 float sum_sq = 0.0f;\n\
                 if ((group_size & 7) == 0 && (w_base & 7) == 0) {{\n\
                     const int vec8 = group_size >> 3;\n\
                     const uint4* xv = reinterpret_cast<const uint4*>(x + base);\n\
                     const uint4* wv = reinterpret_cast<const uint4*>(w + w_base);\n\
                     uint4* ov = reinterpret_cast<uint4*>(out + base);\n\
                     auto pack_pair = [](uint32_t xp, uint32_t wp, float inv_rms) -> uint32_t {{\n\
                         const __nv_bfloat16 lo =\n\
                             siphon_dsl::f32_to_bf16(siphon_dsl::bf16_lo(xp) * inv_rms * ({w_bias}siphon_dsl::bf16_lo(wp)));\n\
                         const __nv_bfloat16 hi =\n\
                             siphon_dsl::f32_to_bf16(siphon_dsl::bf16_hi(xp) * inv_rms * ({w_bias}siphon_dsl::bf16_hi(wp)));\n\
                         const uint16_t lo_u = *reinterpret_cast<const uint16_t*>(&lo);\n\
                         const uint16_t hi_u = *reinterpret_cast<const uint16_t*>(&hi);\n\
                         return static_cast<uint32_t>(lo_u) | (static_cast<uint32_t>(hi_u) << 16);\n\
                     }};\n\
                     if (vec8 == 256) {{\n\
                         const uint4 q = xv[threadIdx.x];\n\
                         const uint4 ww = wv[threadIdx.x];\n\
                         const float a0 = siphon_dsl::bf16_lo(q.x), a1 = siphon_dsl::bf16_hi(q.x);\n\
                         const float a2 = siphon_dsl::bf16_lo(q.y), a3 = siphon_dsl::bf16_hi(q.y);\n\
                         const float a4 = siphon_dsl::bf16_lo(q.z), a5 = siphon_dsl::bf16_hi(q.z);\n\
                         const float a6 = siphon_dsl::bf16_lo(q.w), a7 = siphon_dsl::bf16_hi(q.w);\n\
                         sum_sq = fmaf(a0, a0, sum_sq); sum_sq = fmaf(a1, a1, sum_sq);\n\
                         sum_sq = fmaf(a2, a2, sum_sq); sum_sq = fmaf(a3, a3, sum_sq);\n\
                         sum_sq = fmaf(a4, a4, sum_sq); sum_sq = fmaf(a5, a5, sum_sq);\n\
                         sum_sq = fmaf(a6, a6, sum_sq); sum_sq = fmaf(a7, a7, sum_sq);\n\
                         const float inv_rms = rsqrtf(siphon_dsl::block_sum_256(sum_sq, smem) / static_cast<float>(group_size) + eps);\n\
                         uint4 res;\n\
                         res.x = pack_pair(q.x, ww.x, inv_rms);\n\
                         res.y = pack_pair(q.y, ww.y, inv_rms);\n\
                         res.z = pack_pair(q.z, ww.z, inv_rms);\n\
                         res.w = pack_pair(q.w, ww.w, inv_rms);\n\
                         ov[threadIdx.x] = res;\n\
                         return;\n\
                     }}\n\
                     for (int i = static_cast<int>(threadIdx.x); i < vec8; i += static_cast<int>(blockDim.x)) {{\n\
                         const uint4 q = xv[i];\n\
                         const float a0 = siphon_dsl::bf16_lo(q.x), a1 = siphon_dsl::bf16_hi(q.x);\n\
                         const float a2 = siphon_dsl::bf16_lo(q.y), a3 = siphon_dsl::bf16_hi(q.y);\n\
                         const float a4 = siphon_dsl::bf16_lo(q.z), a5 = siphon_dsl::bf16_hi(q.z);\n\
                         const float a6 = siphon_dsl::bf16_lo(q.w), a7 = siphon_dsl::bf16_hi(q.w);\n\
                         sum_sq = fmaf(a0, a0, sum_sq); sum_sq = fmaf(a1, a1, sum_sq);\n\
                         sum_sq = fmaf(a2, a2, sum_sq); sum_sq = fmaf(a3, a3, sum_sq);\n\
                         sum_sq = fmaf(a4, a4, sum_sq); sum_sq = fmaf(a5, a5, sum_sq);\n\
                         sum_sq = fmaf(a6, a6, sum_sq); sum_sq = fmaf(a7, a7, sum_sq);\n\
                     }}\n\
                     const float inv_rms = rsqrtf(siphon_dsl::block_sum_256(sum_sq, smem) / static_cast<float>(group_size) + eps);\n\
                     for (int i = static_cast<int>(threadIdx.x); i < vec8; i += static_cast<int>(blockDim.x)) {{\n\
                         const uint4 q = xv[i];\n\
                         const uint4 ww = wv[i];\n\
                         uint4 res;\n\
                         res.x = pack_pair(q.x, ww.x, inv_rms);\n\
                         res.y = pack_pair(q.y, ww.y, inv_rms);\n\
                         res.z = pack_pair(q.z, ww.z, inv_rms);\n\
                         res.w = pack_pair(q.w, ww.w, inv_rms);\n\
                         ov[i] = res;\n\
                     }}\n\
                     return;\n\
                 }}\n\
                 for (int d = static_cast<int>(threadIdx.x); d < group_size; d += static_cast<int>(blockDim.x)) {{\n\
                     const float v = siphon_dsl::bf16_to_f32(x[base + d]);\n\
                     sum_sq = fmaf(v, v, sum_sq);\n\
                 }}\n\
                 const float inv_rms = rsqrtf(siphon_dsl::block_sum_256(sum_sq, smem) / static_cast<float>(group_size) + eps);\n\
                 for (int d = static_cast<int>(threadIdx.x); d < group_size; d += static_cast<int>(blockDim.x)) {{\n\
                     const float v = siphon_dsl::bf16_to_f32(x[base + d]);\n\
                     const float scale = {w_bias}siphon_dsl::bf16_to_f32(w[w_base + d]);\n\
                     out[base + d] = siphon_dsl::f32_to_bf16(v * inv_rms * scale);\n\
                 }}\n\
             }}",
            cluster_attr(sched, is_sm89),
            launch_bounds_attr(sched),
        );
        return [4, 1, 1];
    }
    let effective_out_enc = req.quantize_out.unwrap_or(QuantEncoding::Bf16);
    let out_ty = effective_out_enc.cuda_storage_type();

    let mut params = vec![
        ptr_param(
            "__nv_bfloat16",
            "x",
            ArgRole::ActivationIn,
            !residual_add,
            pdl_enabled,
        ),
        ptr_param(
            "__nv_bfloat16",
            "weight",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
    ];
    if residual_add {
        params.push(ptr_param(
            "__nv_bfloat16",
            "residual",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ));
    }
    if req.quantize_out == Some(QuantEncoding::Mxfp8) {
        params.push(ptr_param(
            "uint8_t",
            "out_scales",
            ArgRole::Output,
            false,
            pdl_enabled,
        ));
    } else if req.quantize_out == Some(QuantEncoding::Int8) {
        params.push(ptr_param(
            "float",
            "out_scales",
            ArgRole::Output,
            false,
            pdl_enabled,
        ));
    }
    params.push("int rows".to_owned());
    params.push("int hidden".to_owned());
    params.push("int pdl_active".to_owned());

    let weight_expr = if one_plus_weight {
        "1.0f + __bfloat162float(weight[c])"
    } else {
        "__bfloat162float(weight[c])"
    };

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kBlockThreads = {};\n\
         constexpr int kWarps = kBlockThreads / 32;\n\
         constexpr int kDefaultHidden = {hidden};\n\
         constexpr float kEps = {eps:.8e}f;\n\
         (void)kDefaultHidden;\n\
         const int row = static_cast<int>(blockIdx.x);\n\
         if (row >= rows) return;\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int warp = tid >> 5;\n\
         const int lane = tid & 31;\n\
         __shared__ float warp_sum[kWarps];",
        sched.block_threads
    );

    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    let rms_fast_bf16 = program.epilogue.is_empty() && effective_out_enc == QuantEncoding::Bf16;
    let rms_fast_fp8 =
        program.epilogue.len() == 1 && req.quantize_out == Some(QuantEncoding::Fp8E4m3);
    let rms_fast_int8 =
        program.epilogue.len() == 1 && req.quantize_out == Some(QuantEncoding::Int8);
    if rms_fast_bf16 || rms_fast_fp8 || rms_fast_int8 {
        let w_bias = if one_plus_weight { "1.0f + " } else { "" };
        let pdl_before_epi =
            if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
                "        siphon_dsl::pdl_trigger();\n"
            } else {
                ""
            };
        let pdl_after_store = if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore)
        {
            "        siphon_dsl::pdl_trigger();\n"
        } else {
            ""
        };
        let x_v_decl = if residual_add {
            "uint4* x_v = reinterpret_cast<uint4*>(x) + base_v;"
        } else {
            "const uint4* x_v = reinterpret_cast<const uint4*>(x) + base_v;"
        };
        let out_v_decl = if rms_fast_fp8 || rms_fast_int8 {
            "uint2* out_v = reinterpret_cast<uint2*>(out) + base_v;"
        } else {
            "uint4* out_v = reinterpret_cast<uint4*>(out) + base_v;"
        };
        let res_decl = if residual_add {
            "        const uint4* res_v = reinterpret_cast<const uint4*>(residual) + base_v;\n"
        } else {
            ""
        };
        let pass1_body = if residual_add {
            "                const uint4 rv = res_v[v];\n\
                             const float f0 = siphon_dsl::bf16_lo(xv.x) + siphon_dsl::bf16_lo(rv.x);\n\
                             const float f1 = siphon_dsl::bf16_hi(xv.x) + siphon_dsl::bf16_hi(rv.x);\n\
                             const float f2 = siphon_dsl::bf16_lo(xv.y) + siphon_dsl::bf16_lo(rv.y);\n\
                             const float f3 = siphon_dsl::bf16_hi(xv.y) + siphon_dsl::bf16_hi(rv.y);\n\
                             const float f4 = siphon_dsl::bf16_lo(xv.z) + siphon_dsl::bf16_lo(rv.z);\n\
                             const float f5 = siphon_dsl::bf16_hi(xv.z) + siphon_dsl::bf16_hi(rv.z);\n\
                             const float f6 = siphon_dsl::bf16_lo(xv.w) + siphon_dsl::bf16_lo(rv.w);\n\
                             const float f7 = siphon_dsl::bf16_hi(xv.w) + siphon_dsl::bf16_hi(rv.w);\n\
                             sum_sq = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3, sum_sq))));\n\
                             sum_sq = fmaf(f4, f4, fmaf(f5, f5, fmaf(f6, f6, fmaf(f7, f7, sum_sq))));\n\
                             xv = make_uint4(pack_bf16x2(f0, f1), pack_bf16x2(f2, f3), pack_bf16x2(f4, f5), pack_bf16x2(f6, f7));\n\
                             x_v[v] = xv;"
        } else {
            "                const float f0 = siphon_dsl::bf16_lo(xv.x), f1 = siphon_dsl::bf16_hi(xv.x);\n\
                             const float f2 = siphon_dsl::bf16_lo(xv.y), f3 = siphon_dsl::bf16_hi(xv.y);\n\
                             const float f4 = siphon_dsl::bf16_lo(xv.z), f5 = siphon_dsl::bf16_hi(xv.z);\n\
                             const float f6 = siphon_dsl::bf16_lo(xv.w), f7 = siphon_dsl::bf16_hi(xv.w);\n\
                             sum_sq = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3, sum_sq))));\n\
                             sum_sq = fmaf(f4, f4, fmaf(f5, f5, fmaf(f6, f6, fmaf(f7, f7, sum_sq))));"
        };
        let pack_bf16_decl = if (!rms_fast_fp8 && !rms_fast_int8) || residual_add {
            "                 auto pack_bf16x2 = [](float a, float b) -> uint32_t {\n\
                     const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);\n\
                     return *reinterpret_cast<const uint32_t*>(&p);\n\
                 };\n"
        } else {
            ""
        };
        let pass2_and_store = if rms_fast_int8 {
            format!(
                "                 float norm_vals[kMaxRegVecs][8];\n\
                 float local_amax = 0.0f;\n\
                 #pragma unroll\n\
                 for (int it = 0; it < kMaxRegVecs; ++it) {{\n\
                     const int v = tid + it * kBlockThreads;\n\
                     if (v < vecs) {{\n\
                         const uint4 xv = cached[it];\n\
                         const uint4 wv = __ldg(w_v + v);\n\
                         const float o0 = siphon_dsl::bf16_lo(xv.x) * inv_rms * ({w_bias}siphon_dsl::bf16_lo(wv.x));\n\
                         const float o1 = siphon_dsl::bf16_hi(xv.x) * inv_rms * ({w_bias}siphon_dsl::bf16_hi(wv.x));\n\
                         const float o2 = siphon_dsl::bf16_lo(xv.y) * inv_rms * ({w_bias}siphon_dsl::bf16_lo(wv.y));\n\
                         const float o3 = siphon_dsl::bf16_hi(xv.y) * inv_rms * ({w_bias}siphon_dsl::bf16_hi(wv.y));\n\
                         const float o4 = siphon_dsl::bf16_lo(xv.z) * inv_rms * ({w_bias}siphon_dsl::bf16_lo(wv.z));\n\
                         const float o5 = siphon_dsl::bf16_hi(xv.z) * inv_rms * ({w_bias}siphon_dsl::bf16_hi(wv.z));\n\
                         const float o6 = siphon_dsl::bf16_lo(xv.w) * inv_rms * ({w_bias}siphon_dsl::bf16_lo(wv.w));\n\
                         const float o7 = siphon_dsl::bf16_hi(xv.w) * inv_rms * ({w_bias}siphon_dsl::bf16_hi(wv.w));\n\
                         norm_vals[it][0] = o0; norm_vals[it][1] = o1; norm_vals[it][2] = o2; norm_vals[it][3] = o3;\n\
                         norm_vals[it][4] = o4; norm_vals[it][5] = o5; norm_vals[it][6] = o6; norm_vals[it][7] = o7;\n\
                         local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3))));\n\
                         local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(o4), fabsf(o5)), fmaxf(fabsf(o6), fabsf(o7))));\n\
                     }}\n\
                 }}\n\
                 float wmax = siphon_dsl::warp_reduce_max(local_amax);\n\
                 __syncthreads();\n\
                 if (lane == 0) warp_sum[warp] = wmax;\n\
                 __syncthreads();\n\
                 float row_amax = (lane < kWarps) ? warp_sum[lane] : 0.0f;\n\
                 row_amax = siphon_dsl::warp_reduce_max(row_amax);\n\
                 const float row_scale = fmaxf(row_amax / 127.0f, 1.0e-20f);\n\
                 const float inv_scale = 1.0f / row_scale;\n\
                 if (tid == 0 && out_scales != nullptr) out_scales[row] = row_scale;\n\
                 #pragma unroll\n\
                 for (int it = 0; it < kMaxRegVecs; ++it) {{\n\
                     const int v = tid + it * kBlockThreads;\n\
                     if (v < vecs) {{\n\
                         const uint32_t lo = siphon_dsl::pack_i8x4_f32(\n\
                             norm_vals[it][0] * inv_scale, norm_vals[it][1] * inv_scale,\n\
                             norm_vals[it][2] * inv_scale, norm_vals[it][3] * inv_scale);\n\
                         const uint32_t hi = siphon_dsl::pack_i8x4_f32(\n\
                             norm_vals[it][4] * inv_scale, norm_vals[it][5] * inv_scale,\n\
                             norm_vals[it][6] * inv_scale, norm_vals[it][7] * inv_scale);\n\
                         out_v[v] = make_uint2(lo, hi);\n\
                     }}\n\
                 }}"
            )
        } else {
            let out_store_stmt = if rms_fast_fp8 {
                "const uint32_t p0 = siphon_dsl::pack_e4m3x2_f32(o0, o1);\n\
                 const uint32_t p1 = siphon_dsl::pack_e4m3x2_f32(o2, o3);\n\
                 const uint32_t p2 = siphon_dsl::pack_e4m3x2_f32(o4, o5);\n\
                 const uint32_t p3 = siphon_dsl::pack_e4m3x2_f32(o6, o7);\n\
                 out_v[v] = make_uint2(p0 | (p1 << 16), p2 | (p3 << 16));"
            } else {
                "out_v[v] = make_uint4(pack_bf16x2(o0, o1), pack_bf16x2(o2, o3), pack_bf16x2(o4, o5), pack_bf16x2(o6, o7));"
            };
            format!(
                "                 #pragma unroll\n\
                 for (int it = 0; it < kMaxRegVecs; ++it) {{\n\
                     const int v = tid + it * kBlockThreads;\n\
                     if (v < vecs) {{\n\
                         const uint4 xv = cached[it];\n\
                         const uint4 wv = __ldg(w_v + v);\n\
                         const float o0 = siphon_dsl::bf16_lo(xv.x) * inv_rms * ({w_bias}siphon_dsl::bf16_lo(wv.x));\n\
                         const float o1 = siphon_dsl::bf16_hi(xv.x) * inv_rms * ({w_bias}siphon_dsl::bf16_hi(wv.x));\n\
                         const float o2 = siphon_dsl::bf16_lo(xv.y) * inv_rms * ({w_bias}siphon_dsl::bf16_lo(wv.y));\n\
                         const float o3 = siphon_dsl::bf16_hi(xv.y) * inv_rms * ({w_bias}siphon_dsl::bf16_hi(wv.y));\n\
                         const float o4 = siphon_dsl::bf16_lo(xv.z) * inv_rms * ({w_bias}siphon_dsl::bf16_lo(wv.z));\n\
                         const float o5 = siphon_dsl::bf16_hi(xv.z) * inv_rms * ({w_bias}siphon_dsl::bf16_hi(wv.z));\n\
                         const float o6 = siphon_dsl::bf16_lo(xv.w) * inv_rms * ({w_bias}siphon_dsl::bf16_lo(wv.w));\n\
                         const float o7 = siphon_dsl::bf16_hi(xv.w) * inv_rms * ({w_bias}siphon_dsl::bf16_hi(wv.w));\n\
                         {out_store_stmt}\n\
                     }}\n\
                 }}"
            )
        };
        let _ = writeln!(
            out,
            "    // Vectorized uint4 (8x BF16) register-cached fast path (0 second pass over x; supports BF16, FP8 E4M3, and dynamic per-row INT8 out).\n\
             constexpr int kMaxRegVecs = 4;\n\
             if ((hidden & 7) == 0 && (hidden >> 3) <= kBlockThreads * kMaxRegVecs) {{\n\
{pack_bf16_decl}\
                 const int vecs = hidden >> 3;\n\
                 const size_t base_v = (static_cast<size_t>(row) * static_cast<size_t>(hidden)) >> 3;\n\
                 {x_v_decl}\n\
                 const uint4* w_v = reinterpret_cast<const uint4*>(weight);\n\
                 {out_v_decl}\n\
{res_decl}\
                 uint4 cached[kMaxRegVecs];\n\
                 float sum_sq = 0.0f;\n\
                 #pragma unroll\n\
                 for (int it = 0; it < kMaxRegVecs; ++it) {{\n\
                     const int v = tid + it * kBlockThreads;\n\
                     if (v < vecs) {{\n\
                         uint4 xv = x_v[v];\n\
{pass1_body}\n\
                         cached[it] = xv;\n\
                     }}\n\
                 }}\n\
                 float wsum = siphon_dsl::warp_reduce_sum(sum_sq);\n\
                 if (lane == 0) warp_sum[warp] = wsum;\n\
                 __syncthreads();\n\
                 float total_sq = (lane < kWarps) ? warp_sum[lane] : 0.0f;\n\
                 total_sq = siphon_dsl::warp_reduce_sum(total_sq);\n\
                 const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden) + kEps);\n\
{pdl_before_epi}\
{pass2_and_store}\n\
{pdl_after_store}\
                 return;\n\
             }}"
        );
    }

    let _ = writeln!(
        out,
        "    const int base = row * hidden;\n\
         float sum_sq = 0.0f;\n\
         for (int c = tid; c < hidden; c += kBlockThreads) {{\n\
             float xv = __bfloat162float(x[base + c]);"
    );
    if residual_add {
        let _ = writeln!(
            out,
            "        xv += __bfloat162float(residual[base + c]);\n\
             x[base + c] = __float2bfloat16_rn(xv);"
        );
    }
    let _ = writeln!(
        out,
        "        sum_sq = fmaf(xv, xv, sum_sq);\n\
         }}\n\
         float wsum = siphon_dsl::warp_reduce_sum(sum_sq);\n\
         if (lane == 0) warp_sum[warp] = wsum;\n\
         __syncthreads();\n\
         float total_sq = (lane < kWarps) ? warp_sum[lane] : 0.0f;\n\
         total_sq = siphon_dsl::warp_reduce_sum(total_sq);\n\
         const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden) + kEps);"
    );

    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }

    if req.quantize_out == Some(QuantEncoding::Int8) {
        let _ = writeln!(
            out,
            "    float local_amax = 0.0f;\n\
             for (int c = tid; c < hidden; c += kBlockThreads) {{\n\
                 const float val = __bfloat162float(x[base + c]) * inv_rms * ({weight_expr});\n\
                 local_amax = fmaxf(local_amax, fabsf(val));\n\
             }}\n\
             float wmax = siphon_dsl::warp_reduce_max(local_amax);\n\
             __syncthreads();\n\
             if (lane == 0) warp_sum[warp] = wmax;\n\
             __syncthreads();\n\
             float row_amax = (lane < kWarps) ? warp_sum[lane] : 0.0f;\n\
             row_amax = siphon_dsl::warp_reduce_max(row_amax);\n\
             const float row_scale = fmaxf(row_amax / 127.0f, 1.0e-20f);\n\
             const float inv_scale = 1.0f / row_scale;\n\
             if (tid == 0 && out_scales != nullptr) out_scales[row] = row_scale;\n\
             for (int c = tid; c < hidden; c += kBlockThreads) {{\n\
                 const int out_idx = base + c;\n\
                 const float val = __bfloat162float(x[out_idx]) * inv_rms * ({weight_expr}) * inv_scale;\n\
                 siphon_dsl::store_elem(out, static_cast<size_t>(out_idx), val);\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "    for (int c = tid; c < hidden; c += kBlockThreads) {{\n\
                 const int out_idx = base + c;\n\
                 float val = __bfloat162float(x[out_idx]) * inv_rms * ({weight_expr});"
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
            default_out_enc: effective_out_enc,
            indent: "        ",
        };
        out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(out, "    }}");
    }

    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::SwiGluFused fields directly for CUDA codegen."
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
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    if let Some(top_k) = grouped_experts
        && weight_enc == QuantEncoding::Nvfp4
        && act_enc == QuantEncoding::Bf16
    {
        return emit_qwen4_experts_gate_up_nvfp4_decode(
            out,
            sym,
            top_k,
            hidden,
            intermediate,
            program,
            is_sm89,
            pdl_enabled,
        );
    }
    let sched = &program.schedule;
    let warps = sched.block_threads / 32;
    let rows_per_block = warps * sched.rows_per_warp;
    let grid_x = (intermediate as u32).div_ceil(rows_per_block);
    let grid_y = grouped_experts.unwrap_or(1) as u32;

    let w_ty = weight_enc.cuda_storage_type();
    let act_ty = act_enc.cuda_storage_type();
    let effective_out_enc = req.quantize_out.unwrap_or(out_enc);
    let out_ty = effective_out_enc.cuda_storage_type();

    let mut params = vec![
        ptr_param(w_ty, "w_gate", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(
            "uint8_t",
            "gate_scales",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "gate_outer",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(w_ty, "w_up", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(
            "uint8_t",
            "up_scales",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "up_outer",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(act_ty, "x", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
    ];
    if grouped_experts.is_some() {
        params.push(ptr_param(
            "int32_t",
            "expert_ids",
            ArgRole::Metadata,
            true,
            pdl_enabled,
        ));
    }
    params.push("int intermediate".to_owned());
    params.push("int hidden".to_owned());
    params.push("int pdl_active".to_owned());

    let low_reg_mode = sched.occupancy.max_registers.is_some_and(|r| r <= 64);
    let preload = if pdl_enabled && sched.pdl.wait_after_preload {
        if low_reg_mode {
            1
        } else {
            sched.preload_stages.max(1)
        }
    } else {
        0
    };
    let load_gate = if sched.load_policy == LoadPolicy::EvictFirstL2 {
        "siphon_dsl::load_weight_evict(wg_vec + idx, l2_policy)"
    } else {
        "siphon_dsl::load_weight_stream(wg_vec + idx)"
    };
    let load_up = if sched.load_policy == LoadPolicy::EvictFirstL2 {
        "siphon_dsl::load_weight_evict(wu_vec + idx, l2_policy)"
    } else {
        "siphon_dsl::load_weight_stream(wu_vec + idx)"
    };
    let row_bytes_expr = match weight_enc {
        QuantEncoding::Nvfp4 | QuantEncoding::Int4G32 | QuantEncoding::Int4G64 => {
            "static_cast<size_t>(hidden) / 2"
        }
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 | QuantEncoding::Int8 | QuantEncoding::U8 => {
            "static_cast<size_t>(hidden)"
        }
        QuantEncoding::Bf16 | QuantEncoding::F16 => "static_cast<size_t>(hidden) * 2",
        QuantEncoding::F64
        | QuantEncoding::F32
        | QuantEncoding::U16
        | QuantEncoding::I32
        | QuantEncoding::U32
        | QuantEncoding::I64
        | QuantEncoding::U64 => "static_cast<size_t>(hidden) * 4",
    };

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kBlockThreads = {};\n\
         constexpr int kRowsPerWarp = {};\n\
         constexpr int kPreloadStages = {preload};\n\
         constexpr int kDefaultHidden = {hidden};\n\
         constexpr int kDefaultInter = {intermediate};\n\
         (void)kDefaultHidden; (void)kDefaultInter;\n\
         const int lane = static_cast<int>(threadIdx.x) & 31;\n\
         const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
         const int row_base = (static_cast<int>(blockIdx.x) * (kBlockThreads / 32) + warp) * kRowsPerWarp;\n\
         const size_t row_bytes = {row_bytes_expr};\n\
         const int vecs_per_row = static_cast<int>(row_bytes / 16);",
        sched.block_threads, sched.rows_per_warp
    );
    if grouped_experts.is_some() {
        let _ = writeln!(
            out,
            "    const int expert_slot = static_cast<int>(blockIdx.y);\n\
             const int expert_id = expert_ids ? expert_ids[expert_slot] : expert_slot;\n\
             const size_t expert_row_offset = static_cast<size_t>(expert_id) * static_cast<size_t>(intermediate);\n\
             const size_t out_slot_offset = static_cast<size_t>(expert_slot) * static_cast<size_t>(intermediate);"
        );
    } else {
        let _ = writeln!(
            out,
            "    const size_t expert_row_offset = 0;\n\
             const size_t out_slot_offset = 0;"
        );
    }
    if sched.load_policy == LoadPolicy::EvictFirstL2 {
        let _ = writeln!(
            out,
            "    const uint64_t l2_policy = siphon_dsl::evict_first_policy();"
        );
    }

    if preload > 0 {
        let _ = writeln!(
            out,
            "    uint4 wg_pre[kRowsPerWarp][kPreloadStages];\n\
             uint4 wu_pre[kRowsPerWarp][kPreloadStages];\n\
             #pragma unroll\n\
             for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                 const int row = row_base + r;\n\
                 const bool live = row < intermediate;\n\
                 const size_t rr = expert_row_offset + static_cast<size_t>(live ? row : 0);\n\
                 const uint4* wg_vec = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w_gate) + rr * row_bytes);\n\
                 const uint4* wu_vec = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w_up) + rr * row_bytes);\n\
                 #pragma unroll\n\
                 for (int s = 0; s < kPreloadStages; ++s) {{\n\
                     const int idx = s * 32 + lane;\n\
                     wg_pre[r][s] = (live && idx < vecs_per_row) ? {load_gate} : make_uint4(0, 0, 0, 0);\n\
                     wu_pre[r][s] = (live && idx < vecs_per_row) ? {load_up} : make_uint4(0, 0, 0, 0);\n\
                 }}\n\
             }}"
        );
    } else {
        let _ = writeln!(out, "    (void)kPreloadStages;");
    }

    if pdl_enabled && sched.pdl.wait_after_preload {
        let _ = writeln!(
            out,
            "    if (pdl_active) {{\n\
                 siphon_dsl::pdl_wait();\n\
             }}"
        );
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    let stream_load_gate = if sched.load_policy == LoadPolicy::EvictFirstL2 {
        "siphon_dsl::load_weight_evict(wg_rows[r] + idx, l2_policy)"
    } else {
        "siphon_dsl::load_weight_stream(wg_rows[r] + idx)"
    };
    let stream_load_up = if sched.load_policy == LoadPolicy::EvictFirstL2 {
        "siphon_dsl::load_weight_evict(wu_rows[r] + idx, l2_policy)"
    } else {
        "siphon_dsl::load_weight_stream(wu_rows[r] + idx)"
    };

    let use_int8_smem = weight_enc == QuantEncoding::Int8 && act_enc == QuantEncoding::Int8;
    let use_h2_x_smem = matches!(weight_enc, QuantEncoding::Nvfp4 | QuantEncoding::Int4G32);
    if use_int8_smem {
        let _ = writeln!(
            out,
            "    extern __shared__ __align__(16) int8_t x_smem_i8[];\n\
             if ((hidden & 15) == 0) {{\n\
                 const int h_vecs = hidden >> 4;\n\
                 const uint4* xv = reinterpret_cast<const uint4*>(x);\n\
                 uint4* xs = reinterpret_cast<uint4*>(x_smem_i8);\n\
                 for (int v = static_cast<int>(threadIdx.x); v < h_vecs; v += kBlockThreads) {{\n\
                     xs[v] = xv[v];\n\
                 }}\n\
             }} else {{\n\
                 for (int i = static_cast<int>(threadIdx.x); i < hidden; i += kBlockThreads) {{\n\
                     x_smem_i8[i] = x[i];\n\
                 }}\n\
             }}\n\
             __syncthreads();\n\
             bool row_live[kRowsPerWarp];\n\
             const uint4* wg_rows[kRowsPerWarp];\n\
             const uint4* wu_rows[kRowsPerWarp];\n\
             float acc_g[kRowsPerWarp];\n\
             float acc_u[kRowsPerWarp];\n\
             #pragma unroll\n\
             for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                 const int row = row_base + r;\n\
                 row_live[r] = row < intermediate;\n\
                 const size_t rr = expert_row_offset + static_cast<size_t>(row_live[r] ? row : 0);\n\
                 wg_rows[r] = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w_gate) + rr * row_bytes);\n\
                 wu_rows[r] = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w_up) + rr * row_bytes);\n\
                 acc_g[r] = 0.0f;\n\
                 acc_u[r] = 0.0f;\n\
             }}"
        );
    } else if use_h2_x_smem {
        let _ = writeln!(
            out,
            "    extern __shared__ __align__(16) __half2 x_smem_h2[];\n\
             for (int i = static_cast<int>(threadIdx.x); i < (hidden >> 1); i += kBlockThreads) {{\n\
                 x_smem_h2[i] = __floats2half2_rn(siphon_dsl::load_act_f32(x, i * 2), siphon_dsl::load_act_f32(x, i * 2 + 1));\n\
             }}\n\
             __syncthreads();\n\
             bool row_live[kRowsPerWarp];\n\
             float acc_g[kRowsPerWarp];\n\
             float acc_u[kRowsPerWarp];\n\
             #pragma unroll\n\
             for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                 const int row = row_base + r;\n\
                 row_live[r] = row < intermediate;\n\
                 acc_g[r] = 0.0f;\n\
                 acc_u[r] = 0.0f;\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "    extern __shared__ float x_smem[];\n\
             for (int i = static_cast<int>(threadIdx.x); i < hidden; i += kBlockThreads) {{\n\
                 x_smem[i] = siphon_dsl::load_act_f32(x, i);\n\
             }}\n\
             __syncthreads();\n\
             bool row_live[kRowsPerWarp];\n\
             const uint4* wg_rows[kRowsPerWarp];\n\
             const uint4* wu_rows[kRowsPerWarp];\n\
             float acc_g[kRowsPerWarp];\n\
             float acc_u[kRowsPerWarp];\n\
             #pragma unroll\n\
             for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                 const int row = row_base + r;\n\
                 row_live[r] = row < intermediate;\n\
                 const size_t rr = expert_row_offset + static_cast<size_t>(row_live[r] ? row : 0);\n\
                 wg_rows[r] = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w_gate) + rr * row_bytes);\n\
                 wu_rows[r] = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w_up) + rr * row_bytes);\n\
                 acc_g[r] = 0.0f;\n\
                 acc_u[r] = 0.0f;\n\
             }}"
        );
    }

    let swiglu_load_gate = if use_h2_x_smem {
        if sched.load_policy == LoadPolicy::EvictFirstL2 {
            "siphon_dsl::load_weight_evict(wg_row_ptr + idx, l2_policy)"
        } else {
            "siphon_dsl::load_weight_stream(wg_row_ptr + idx)"
        }
    } else {
        stream_load_gate
    };
    let swiglu_load_up = if use_h2_x_smem {
        if sched.load_policy == LoadPolicy::EvictFirstL2 {
            "siphon_dsl::load_weight_evict(wu_row_ptr + idx, l2_policy)"
        } else {
            "siphon_dsl::load_weight_stream(wu_row_ptr + idx)"
        }
    } else {
        stream_load_up
    };
    emit_cuda_swiglu_chunk_body(
        out,
        weight_enc,
        swiglu_load_gate,
        swiglu_load_up,
        preload,
        use_int8_smem,
    );

    let _ = writeln!(
        out,
        "    #pragma unroll\n\
         for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
             if (!row_live[r]) continue;\n\
             const int row = row_base + r;\n\
             const size_t g_row = expert_row_offset + static_cast<size_t>(row);\n\
             const size_t out_row = out_slot_offset + static_cast<size_t>(row);\n\
             float gate_val = siphon_dsl::warp_reduce_sum(acc_g[r]) * (gate_outer ? gate_outer[g_row] : 1.0f);\n\
             float val = siphon_dsl::warp_reduce_sum(acc_u[r]);\n\
             const float outer_scale = up_outer ? up_outer[g_row] : 1.0f;"
    );

    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
        let _ = writeln!(out, "        siphon_dsl::pdl_trigger();");
    }

    let _ = writeln!(out, "        if (lane == 0) {{");
    let epilogue_ctx = EpilogueContext {
        acc: "val",
        gate: "gate_val",
        outer_scale: "outer_scale",
        residual_expr: "0.0f",
        bias_expr: "0.0f",
        scatter_weight: "1.0f",
        out_buf: "out",
        out_scale_buf: "nullptr",
        out_idx: "out_row",
        default_out_enc: effective_out_enc,
        indent: "            ",
    };
    out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "        }}\n    }}\n}}");
    [grid_x, grid_y, 1]
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits vectorized multi-row fused gate+up CUDA dot-product templates for each QuantEncoding."
)]
fn emit_cuda_swiglu_chunk_body(
    out: &mut String,
    weight_enc: QuantEncoding,
    load_gate: &str,
    load_up: &str,
    preload: u32,
    use_int8_smem: bool,
) {
    match weight_enc {
        QuantEncoding::Nvfp4 => {
            let _ = writeln!(
                out,
                "    const size_t sc_stride = static_cast<size_t>(hidden >> 4);\n\
                 const uint8_t* wg_base_u8 = reinterpret_cast<const uint8_t*>(w_gate) + (expert_row_offset + static_cast<size_t>(row_base)) * row_bytes;\n\
                 const uint8_t* wu_base_u8 = reinterpret_cast<const uint8_t*>(w_up) + (expert_row_offset + static_cast<size_t>(row_base)) * row_bytes;\n\
                 const uint8_t* sg_base_u8 = (gate_scales != nullptr) ? (gate_scales + (expert_row_offset + static_cast<size_t>(row_base)) * sc_stride) : nullptr;\n\
                 const uint8_t* su_base_u8 = (up_scales != nullptr) ? (up_scales + (expert_row_offset + static_cast<size_t>(row_base)) * sc_stride) : nullptr;\n\
                 (void)wg_base_u8; (void)wu_base_u8;\n\
                 auto accumulate_multi = [&](const uint4 (&wgs)[kRowsPerWarp], const uint4 (&wus)[kRowsPerWarp], int vec_idx) {{\n\
                     const __half2* xh = x_smem_h2 + vec_idx * 16;\n\
                     const __half2 h0 = xh[0], h1 = xh[1], h2 = xh[2], h3 = xh[3];\n\
                     const __half2 h4 = xh[4], h5 = xh[5], h6 = xh[6], h7 = xh[7];\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                         const float sg0 = (sg_base_u8 != nullptr && row_live[r]) ? siphon_dsl::e4m3_to_f32(sg_base_u8[static_cast<size_t>(r) * sc_stride + vec_idx * 2]) : 1.0f;\n\
                         const float su0 = (su_base_u8 != nullptr && row_live[r]) ? siphon_dsl::e4m3_to_f32(su_base_u8[static_cast<size_t>(r) * sc_stride + vec_idx * 2]) : 1.0f;\n\
                         const __half2 g0 = __hadd2(siphon_dsl::dot8_e2m1_h2(wgs[r].x, h0, h1, h2, h3),\n\
                                                    siphon_dsl::dot8_e2m1_h2(wgs[r].y, h4, h5, h6, h7));\n\
                         const __half2 u0 = __hadd2(siphon_dsl::dot8_e2m1_h2(wus[r].x, h0, h1, h2, h3),\n\
                                                    siphon_dsl::dot8_e2m1_h2(wus[r].y, h4, h5, h6, h7));\n\
                         acc_g[r] = fmaf(sg0, __low2float(g0) + __high2float(g0), acc_g[r]);\n\
                         acc_u[r] = fmaf(su0, __low2float(u0) + __high2float(u0), acc_u[r]);\n\
                     }}\n\
                     const __half2 h8 = xh[8], h9 = xh[9], ha = xh[10], hb = xh[11];\n\
                     const __half2 hc = xh[12], hd = xh[13], he = xh[14], hf = xh[15];\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                         const float sg1 = (sg_base_u8 != nullptr && row_live[r]) ? siphon_dsl::e4m3_to_f32(sg_base_u8[static_cast<size_t>(r) * sc_stride + vec_idx * 2 + 1]) : 1.0f;\n\
                         const float su1 = (su_base_u8 != nullptr && row_live[r]) ? siphon_dsl::e4m3_to_f32(su_base_u8[static_cast<size_t>(r) * sc_stride + vec_idx * 2 + 1]) : 1.0f;\n\
                         const __half2 g1 = __hadd2(siphon_dsl::dot8_e2m1_h2(wgs[r].z, h8, h9, ha, hb),\n\
                                                    siphon_dsl::dot8_e2m1_h2(wgs[r].w, hc, hd, he, hf));\n\
                         const __half2 u1 = __hadd2(siphon_dsl::dot8_e2m1_h2(wus[r].z, h8, h9, ha, hb),\n\
                                                    siphon_dsl::dot8_e2m1_h2(wus[r].w, hc, hd, he, hf));\n\
                         acc_g[r] = fmaf(sg1, __low2float(g1) + __high2float(g1), acc_g[r]);\n\
                         acc_u[r] = fmaf(su1, __low2float(u1) + __high2float(u1), acc_u[r]);\n\
                     }}\n\
                 }};"
            );
        }
        QuantEncoding::Int4G64 => {
            let _ = writeln!(
                out,
                "    const __half2* sg_rows[kRowsPerWarp];\n\
                 const __half2* su_rows[kRowsPerWarp];\n\
                 const size_t sb_stride = static_cast<size_t>(hidden >> 6);\n\
                 #pragma unroll\n\
                 for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                     const size_t rr = expert_row_offset + static_cast<size_t>(row_live[r] ? (row_base + r) : 0);\n\
                     sg_rows[r] = (gate_scales != nullptr) ? (reinterpret_cast<const __half2*>(gate_scales) + rr * sb_stride) : nullptr;\n\
                     su_rows[r] = (up_scales != nullptr) ? (reinterpret_cast<const __half2*>(up_scales) + rr * sb_stride) : nullptr;\n\
                 }}\n\
                 auto accumulate_multi = [&](const uint4 (&wgs)[kRowsPerWarp], const uint4 (&wus)[kRowsPerWarp], int vec_idx) {{\n\
                     const float4* xf4 = reinterpret_cast<const float4*>(x_smem + vec_idx * 32);\n\
                     const float4 x0 = xf4[0], x1 = xf4[1], x2 = xf4[2], x3 = xf4[3];\n\
                     const float4 x4 = xf4[4], x5 = xf4[5], x6 = xf4[6], x7 = xf4[7];\n\
                     const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) +\n\
                                        (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w) +\n\
                                        (x4.x + x4.y + x4.z + x4.w) + (x5.x + x5.y + x5.z + x5.w) +\n\
                                        (x6.x + x6.y + x6.z + x6.w) + (x7.x + x7.y + x7.z + x7.w);\n\
                     const int g = vec_idx >> 1;\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                         const float2 sbg = (sg_rows[r] != nullptr) ? __half22float2(sg_rows[r][g]) : make_float2(1.0f, -8.0f);\n\
                         const float2 sbu = (su_rows[r] != nullptr) ? __half22float2(su_rows[r][g]) : make_float2(1.0f, -8.0f);\n\
                         const float dg = (siphon_dsl::dot8_q4_f4(wgs[r].x, x0, x1) + siphon_dsl::dot8_q4_f4(wgs[r].y, x2, x3)) +\n\
                                          (siphon_dsl::dot8_q4_f4(wgs[r].z, x4, x5) + siphon_dsl::dot8_q4_f4(wgs[r].w, x6, x7));\n\
                         const float du = (siphon_dsl::dot8_q4_f4(wus[r].x, x0, x1) + siphon_dsl::dot8_q4_f4(wus[r].y, x2, x3)) +\n\
                                          (siphon_dsl::dot8_q4_f4(wus[r].z, x4, x5) + siphon_dsl::dot8_q4_f4(wus[r].w, x6, x7));\n\
                         acc_g[r] = fmaf(dg, sbg.x, fmaf(xsum, sbg.y, acc_g[r]));\n\
                         acc_u[r] = fmaf(du, sbu.x, fmaf(xsum, sbu.y, acc_u[r]));\n\
                     }}\n\
                 }};"
            );
        }
        QuantEncoding::Int4G32 => {
            let _ = writeln!(
                out,
                "    const __half* sg_rows[kRowsPerWarp];\n\
                 const __half* su_rows[kRowsPerWarp];\n\
                 const size_t sc_stride = static_cast<size_t>(hidden >> 5);\n\
                 #pragma unroll\n\
                 for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                     const size_t rr = expert_row_offset + static_cast<size_t>(row_live[r] ? (row_base + r) : 0);\n\
                     sg_rows[r] = (gate_scales != nullptr) ? (reinterpret_cast<const __half*>(gate_scales) + rr * sc_stride) : nullptr;\n\
                     su_rows[r] = (up_scales != nullptr) ? (reinterpret_cast<const __half*>(up_scales) + rr * sc_stride) : nullptr;\n\
                 }}\n\
                 auto accumulate_multi = [&](const uint4 (&wgs)[kRowsPerWarp], const uint4 (&wus)[kRowsPerWarp], int vec_idx) {{\n\
                     const float4* xf4 = reinterpret_cast<const float4*>(x_smem + vec_idx * 32);\n\
                     const float4 x0 = xf4[0], x1 = xf4[1], x2 = xf4[2], x3 = xf4[3];\n\
                     const float4 x4 = xf4[4], x5 = xf4[5], x6 = xf4[6], x7 = xf4[7];\n\
                     const float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w) +\n\
                                        (x2.x + x2.y + x2.z + x2.w) + (x3.x + x3.y + x3.z + x3.w) +\n\
                                        (x4.x + x4.y + x4.z + x4.w) + (x5.x + x5.y + x5.z + x5.w) +\n\
                                        (x6.x + x6.y + x6.z + x6.w) + (x7.x + x7.y + x7.z + x7.w);\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                         const float sg = (sg_rows[r] != nullptr) ? __half2float(sg_rows[r][vec_idx]) : 1.0f;\n\
                         const float su = (su_rows[r] != nullptr) ? __half2float(su_rows[r][vec_idx]) : 1.0f;\n\
                         const float dg = (siphon_dsl::dot8_q4_f4(wgs[r].x, x0, x1) + siphon_dsl::dot8_q4_f4(wgs[r].y, x2, x3)) +\n\
                                          (siphon_dsl::dot8_q4_f4(wgs[r].z, x4, x5) + siphon_dsl::dot8_q4_f4(wgs[r].w, x6, x7));\n\
                         const float du = (siphon_dsl::dot8_q4_f4(wus[r].x, x0, x1) + siphon_dsl::dot8_q4_f4(wus[r].y, x2, x3)) +\n\
                                          (siphon_dsl::dot8_q4_f4(wus[r].z, x4, x5) + siphon_dsl::dot8_q4_f4(wus[r].w, x6, x7));\n\
                         acc_g[r] = fmaf(sg, fmaf(-8.0f, xsum, dg), acc_g[r]);\n\
                         acc_u[r] = fmaf(su, fmaf(-8.0f, xsum, du), acc_u[r]);\n\
                     }}\n\
                 }};"
            );
        }
        QuantEncoding::Mxfp8 | QuantEncoding::Fp8E4m3 => {
            let is_mx = weight_enc == QuantEncoding::Mxfp8;
            let sc_decl = if is_mx {
                "const uint8_t* sg_rows[kRowsPerWarp];\n\
                 const uint8_t* su_rows[kRowsPerWarp];\n\
                 const size_t sc_stride = static_cast<size_t>(hidden >> 5);\n\
                 #pragma unroll\n\
                 for (int r = 0; r < kRowsPerWarp; ++r) {\n\
                     const size_t rr = expert_row_offset + static_cast<size_t>(row_live[r] ? (row_base + r) : 0);\n\
                     sg_rows[r] = (gate_scales != nullptr) ? (gate_scales + rr * sc_stride) : nullptr;\n\
                     su_rows[r] = (up_scales != nullptr) ? (up_scales + rr * sc_stride) : nullptr;\n\
                 }"
            } else {
                ""
            };
            let sc_apply = if is_mx {
                "const float sg = (sg_rows[r] != nullptr) ? siphon_dsl::ue8m0_to_f32(sg_rows[r][vec_idx >> 1]) : 1.0f;\n\
                 const float su = (su_rows[r] != nullptr) ? siphon_dsl::ue8m0_to_f32(su_rows[r][vec_idx >> 1]) : 1.0f;\n\
                 acc_g[r] = fmaf(sg, dg, acc_g[r]);\n\
                 acc_u[r] = fmaf(su, du, acc_u[r]);"
            } else {
                "acc_g[r] += dg;\n\
                 acc_u[r] += du;"
            };
            let _ = writeln!(
                out,
                "    {sc_decl}\n\
                 auto accumulate_multi = [&](const uint4 (&wgs)[kRowsPerWarp], const uint4 (&wus)[kRowsPerWarp], int vec_idx) {{\n\
                     const float4* xf4 = reinterpret_cast<const float4*>(x_smem + vec_idx * 16);\n\
                     const float4 x0 = xf4[0], x1 = xf4[1], x2 = xf4[2], x3 = xf4[3];\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                         const float dg = (siphon_dsl::dot4_e4m3_f4(wgs[r].x, x0) + siphon_dsl::dot4_e4m3_f4(wgs[r].y, x1)) +\n\
                                          (siphon_dsl::dot4_e4m3_f4(wgs[r].z, x2) + siphon_dsl::dot4_e4m3_f4(wgs[r].w, x3));\n\
                         const float du = (siphon_dsl::dot4_e4m3_f4(wus[r].x, x0) + siphon_dsl::dot4_e4m3_f4(wus[r].y, x1)) +\n\
                                          (siphon_dsl::dot4_e4m3_f4(wus[r].z, x2) + siphon_dsl::dot4_e4m3_f4(wus[r].w, x3));\n\
                         {sc_apply}\n\
                     }}\n\
                 }};"
            );
        }
        QuantEncoding::Int8 => {
            if use_int8_smem {
                let _ = writeln!(
                    out,
                    "    // Native W8A8 hardware __dp4a dual-projection gate+up dot product.\n\
                     int32_t acc_g_i32[kRowsPerWarp];\n\
                     int32_t acc_u_i32[kRowsPerWarp];\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{ acc_g_i32[r] = 0; acc_u_i32[r] = 0; }}\n\
                     auto accumulate_multi = [&](const uint4 (&wgs)[kRowsPerWarp], const uint4 (&wus)[kRowsPerWarp], int vec_idx) {{\n\
                         const uint4 xv = reinterpret_cast<const uint4*>(x_smem_i8)[vec_idx];\n\
                         #pragma unroll\n\
                         for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                             acc_g_i32[r] = siphon_dsl::dot16_i8_dp4a(wgs[r], xv, acc_g_i32[r]);\n\
                             acc_u_i32[r] = siphon_dsl::dot16_i8_dp4a(wus[r], xv, acc_u_i32[r]);\n\
                         }}\n\
                     }};"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    // Vectorized W8A16/W8AF32 INT8 dual-projection gate+up.\n\
                     auto accumulate_multi = [&](const uint4 (&wgs)[kRowsPerWarp], const uint4 (&wus)[kRowsPerWarp], int vec_idx) {{\n\
                         const float4* xf4 = reinterpret_cast<const float4*>(x_smem + vec_idx * 16);\n\
                         const float4 x0 = xf4[0], x1 = xf4[1], x2 = xf4[2], x3 = xf4[3];\n\
                         #pragma unroll\n\
                         for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                             const float dg = (siphon_dsl::dot4_i8_f4(wgs[r].x, x0) + siphon_dsl::dot4_i8_f4(wgs[r].y, x1)) +\n\
                                              (siphon_dsl::dot4_i8_f4(wgs[r].z, x2) + siphon_dsl::dot4_i8_f4(wgs[r].w, x3));\n\
                             const float du = (siphon_dsl::dot4_i8_f4(wus[r].x, x0) + siphon_dsl::dot4_i8_f4(wus[r].y, x1)) +\n\
                                              (siphon_dsl::dot4_i8_f4(wus[r].z, x2) + siphon_dsl::dot4_i8_f4(wus[r].w, x3));\n\
                             acc_g[r] += dg;\n\
                             acc_u[r] += du;\n\
                         }}\n\
                     }};"
                );
            }
        }
        QuantEncoding::Bf16 | QuantEncoding::F16 => {
            let pair_conv = if weight_enc == QuantEncoding::Bf16 {
                "__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wd))"
            } else {
                "__half22float2(*reinterpret_cast<const __half2*>(&wd))"
            };
            let _ = writeln!(
                out,
                "    auto accumulate_multi = [&](const uint4 (&wgs)[kRowsPerWarp], const uint4 (&wus)[kRowsPerWarp], int vec_idx) {{\n\
                     const float4* xf4 = reinterpret_cast<const float4*>(x_smem + vec_idx * 8);\n\
                     const float4 x0 = xf4[0], x1 = xf4[1];\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                         uint32_t wd = wgs[r].x; float2 wf = {pair_conv}; acc_g[r] = fmaf(wf.x, x0.x, fmaf(wf.y, x0.y, acc_g[r]));\n\
                         wd = wgs[r].y; wf = {pair_conv}; acc_g[r] = fmaf(wf.x, x0.z, fmaf(wf.y, x0.w, acc_g[r]));\n\
                         wd = wgs[r].z; wf = {pair_conv}; acc_g[r] = fmaf(wf.x, x1.x, fmaf(wf.y, x1.y, acc_g[r]));\n\
                         wd = wgs[r].w; wf = {pair_conv}; acc_g[r] = fmaf(wf.x, x1.z, fmaf(wf.y, x1.w, acc_g[r]));\n\
                         wd = wus[r].x; wf = {pair_conv}; acc_u[r] = fmaf(wf.x, x0.x, fmaf(wf.y, x0.y, acc_u[r]));\n\
                         wd = wus[r].y; wf = {pair_conv}; acc_u[r] = fmaf(wf.x, x0.z, fmaf(wf.y, x0.w, acc_u[r]));\n\
                         wd = wus[r].z; wf = {pair_conv}; acc_u[r] = fmaf(wf.x, x1.x, fmaf(wf.y, x1.y, acc_u[r]));\n\
                         wd = wus[r].w; wf = {pair_conv}; acc_u[r] = fmaf(wf.x, x1.z, fmaf(wf.y, x1.w, acc_u[r]));\n\
                     }}\n\
                 }};"
            );
        }
        QuantEncoding::F64
        | QuantEncoding::F32
        | QuantEncoding::U8
        | QuantEncoding::U16
        | QuantEncoding::I32
        | QuantEncoding::U32
        | QuantEncoding::I64
        | QuantEncoding::U64 => {
            let _ = writeln!(
                out,
                "    auto accumulate_multi = [&](const uint4 (&wgs)[kRowsPerWarp], const uint4 (&wus)[kRowsPerWarp], int vec_idx) {{\n\
                     const float4 x0 = *reinterpret_cast<const float4*>(x_smem + vec_idx * 4);\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                         const float4 gf = *reinterpret_cast<const float4*>(&wgs[r]);\n\
                         const float4 uf = *reinterpret_cast<const float4*>(&wus[r]);\n\
                         acc_g[r] = fmaf(gf.x, x0.x, fmaf(gf.y, x0.y, fmaf(gf.z, x0.z, fmaf(gf.w, x0.w, acc_g[r]))));\n\
                         acc_u[r] = fmaf(uf.x, x0.x, fmaf(uf.y, x0.y, fmaf(uf.z, x0.z, fmaf(uf.w, x0.w, acc_u[r]))));\n\
                     }}\n\
                 }};"
            );
        }
    }

    if preload > 0 {
        let _ = writeln!(
            out,
            "    #pragma unroll\n\
             for (int s = 0; s < kPreloadStages; ++s) {{\n\
                 const int idx = s * 32 + lane;\n\
                 if (idx < vecs_per_row) {{\n\
                     uint4 wgs[kRowsPerWarp];\n\
                     uint4 wus[kRowsPerWarp];\n\
                     #pragma unroll\n\
                     for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                         wgs[r] = wg_pre[r][s];\n\
                         wus[r] = wu_pre[r][s];\n\
                     }}\n\
                     accumulate_multi(wgs, wus, idx);\n\
                 }}\n\
             }}"
        );
    }
    if weight_enc == QuantEncoding::Nvfp4 {
        let _ = writeln!(
            out,
            "    #pragma unroll 1\n\
             for (int idx = kPreloadStages * 32 + lane; idx < vecs_per_row; idx += 32) {{\n\
                 uint4 wgs[kRowsPerWarp];\n\
                 uint4 wus[kRowsPerWarp];\n\
                 #pragma unroll\n\
                 for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                     const uint4* wg_row_ptr = reinterpret_cast<const uint4*>(wg_base_u8 + static_cast<size_t>(r) * row_bytes);\n\
                     const uint4* wu_row_ptr = reinterpret_cast<const uint4*>(wu_base_u8 + static_cast<size_t>(r) * row_bytes);\n\
                     wgs[r] = row_live[r] ? {load_gate} : make_uint4(0, 0, 0, 0);\n\
                     wus[r] = row_live[r] ? {load_up} : make_uint4(0, 0, 0, 0);\n\
                 }}\n\
                 accumulate_multi(wgs, wus, idx);\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "    for (int idx = kPreloadStages * 32 + lane; idx < vecs_per_row; idx += 32) {{\n\
                 uint4 wgs[kRowsPerWarp];\n\
                 uint4 wus[kRowsPerWarp];\n\
                 #pragma unroll\n\
                 for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                     wgs[r] = row_live[r] ? {load_gate} : make_uint4(0, 0, 0, 0);\n\
                     wus[r] = row_live[r] ? {load_up} : make_uint4(0, 0, 0, 0);\n\
                 }}\n\
                 accumulate_multi(wgs, wus, idx);\n\
             }}"
        );
    }
    if use_int8_smem {
        let _ = writeln!(
            out,
            "    #pragma unroll\n\
             for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
                 acc_g[r] = static_cast<float>(acc_g_i32[r]);\n\
                 acc_u[r] = static_cast<float>(acc_u_i32[r]);\n\
             }}"
        );
    }
}

/// Emits a 100% standalone, drop-in ABI-compatible Qwen 4 `B=1` routed expert NVFP4 gate+up+SwiGLU
/// decode kernel (`qwen4_experts_gate_up_nvfp4_decode`) driven by `TileSchedule`:
/// - Exact 12-parameter ABI (`x`, `topk_ids` without `__restrict__`; read-only weights/scales with `__restrict__`)
/// - Zero SMEM, barrier-free direct-L1 `x` reads
/// - Schedule-driven `LoadPolicy` (`EvictFirstL2` -> `L2::evict_first` + `L2::256B`) and `PdlPolicy`
/// - Bit-exact 4-way ILP `dot16_e2m1_bf16` + BF16-rounded `siluf(g_bf) * u_bf` epilogue.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Emits exact drop-in ABI-compatible Qwen 4 grouped expert SwiGLU decode kernel."
)]
fn emit_qwen4_experts_gate_up_nvfp4_decode(
    out: &mut String,
    sym: &str,
    default_top_k: usize,
    default_hidden: usize,
    default_inter: usize,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
) -> [u32; 3] {
    let sched = &program.schedule;
    let warps = sched.block_threads / 32;
    let grid_x = ((default_top_k * default_inter) as u32).div_ceil(warps);

    let params = [
        ptr_param("__nv_bfloat16", "x", ArgRole::ActivationIn, true, true),
        ptr_param("int32_t", "topk_ids", ArgRole::Metadata, true, true),
        ptr_param("uint8_t", "gate_w", ArgRole::ReadOnlyWeight, true, true),
        ptr_param("uint8_t", "gate_s", ArgRole::ReadOnlyWeight, true, true),
        ptr_param("float", "gate_s2", ArgRole::ReadOnlyWeight, true, true),
        ptr_param("uint8_t", "up_w", ArgRole::ReadOnlyWeight, true, true),
        ptr_param("uint8_t", "up_s", ArgRole::ReadOnlyWeight, true, true),
        ptr_param("float", "up_s2", ArgRole::ReadOnlyWeight, true, true),
        "__nv_bfloat16* __restrict__ mid".to_owned(),
        "int top_k".to_owned(),
        "int inter".to_owned(),
        "int hidden".to_owned(),
    ];

    let load_u4 = match sched.load_policy {
        LoadPolicy::EvictFirstL2 => "siphon_dsl::load_weight_evict_256b",
        LoadPolicy::StreamingCs => "siphon_dsl::load_weight_stream",
        LoadPolicy::CachedCa | LoadPolicy::CpAsync | LoadPolicy::TmaBulk => {
            "siphon_dsl::load_weight_ca"
        }
    };
    let use_evict_pol = sched.load_policy == LoadPolicy::EvictFirstL2;

    let _ = writeln!(
        out,
        "\n// Drop-in ABI-compatible Qwen 4 routed expert NVFP4 gate+up+SwiGLU decode kernel\n\
         // (zero SMEM, barrier-free direct-L1 x, Grid: (top_k * ceil(inter / 4), 1, 1), Block: {}).\n\
         extern \"C\" __global__ {}__launch_bounds__({}, {})\nvoid {sym}(\n    {}\n) {{",
        sched.block_threads,
        cluster_attr(sched, is_sm89),
        sched.block_threads,
        sched.occupancy.min_blocks_per_sm,
        params.join(",\n    ")
    );

    if pdl_enabled {
        let _ = writeln!(out, "    siphon_dsl::pdl_wait();");
        if matches!(sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
    }

    let _ = writeln!(
        out,
        "    constexpr int kDefaultTopK = {default_top_k};\n\
         constexpr int kDefaultInter = {default_inter};\n\
         constexpr int kDefaultHidden = {default_hidden};\n\
         (void)kDefaultTopK; (void)kDefaultInter; (void)kDefaultHidden;\n\
         const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
         const int lane = static_cast<int>(threadIdx.x) & 31;\n\
         const int warps_per_cta = static_cast<int>(blockDim.x) >> 5;\n\
         const int w_idx = static_cast<int>(blockIdx.x) * warps_per_cta + warp;\n\
         if (w_idx >= top_k * inter) return;\n\
         \n\
         const int groups = hidden >> 4;\n\
         const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x);\n\
         \n\
         if (groups == 128 && inter == 512) {{"
    );

    if use_evict_pol {
        let _ = writeln!(
            out,
            "        const uint64_t pol = siphon_dsl::evict_first_policy();"
        );
    }

    let gw0_expr = if use_evict_pol {
        format!("{load_u4}(gw4 + lane, pol)")
    } else {
        format!("{load_u4}(gw4 + lane)")
    };
    let gw1_expr = if use_evict_pol {
        format!("{load_u4}(gw4 + lane + 32, pol)")
    } else {
        format!("{load_u4}(gw4 + lane + 32)")
    };
    let uw0_expr = if use_evict_pol {
        format!("{load_u4}(uw4 + lane, pol)")
    } else {
        format!("{load_u4}(uw4 + lane)")
    };
    let uw1_expr = if use_evict_pol {
        format!("{load_u4}(uw4 + lane + 32, pol)")
    } else {
        format!("{load_u4}(uw4 + lane + 32)")
    };

    let _ = writeln!(
        out,
        "        const int slot = w_idx >> 9;\n\
         const int n = w_idx & 511;\n\
         const int e = topk_ids[slot];\n\
         const uint64_t row_idx = static_cast<uint64_t>(e) * 512 + n;\n\
         const uint4* gw4 = reinterpret_cast<const uint4*>(gate_w + row_idx * 1024);\n\
         const uint4* uw4 = reinterpret_cast<const uint4*>(up_w + row_idx * 1024);\n\
         const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(gate_s + row_idx * 128);\n\
         const uint16_t* us2 = reinterpret_cast<const uint16_t*>(up_s + row_idx * 128);\n\
         \n\
         const uint4 gw0 = {gw0_expr};\n\
         const uint4 gw1 = {gw1_expr};\n\
         const uint4 uw0 = {uw0_expr};\n\
         const uint4 uw1 = {uw1_expr};\n\
         const uint16_t gsc0 = gs2[lane];\n\
         const uint16_t gsc1 = gs2[lane + 32];\n\
         const uint16_t usc0 = us2[lane];\n\
         const uint16_t usc1 = us2[lane + 32];\n\
         const float g_s2 = gate_s2[e];\n\
         const float u_s2 = up_s2[e];\n\
         \n\
         const int g0 = lane * 2;\n\
         const int g1 = (lane + 32) * 2;\n\
         float g_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[g0 * 8], gw0.x, gw0.y),\n\
                            siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(gsc0 & 0xffu)), 0.0f);\n\
         g_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[(g0 + 1) * 8], gw0.z, gw0.w),\n\
                      siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(gsc0 >> 8)), g_acc);\n\
         g_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[g1 * 8], gw1.x, gw1.y),\n\
                      siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(gsc1 & 0xffu)), g_acc);\n\
         g_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[(g1 + 1) * 8], gw1.z, gw1.w),\n\
                      siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(gsc1 >> 8)), g_acc);\n\
         \n\
         float u_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[g0 * 8], uw0.x, uw0.y),\n\
                            siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(usc0 & 0xffu)), 0.0f);\n\
         u_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[(g0 + 1) * 8], uw0.z, uw0.w),\n\
                      siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(usc0 >> 8)), u_acc);\n\
         u_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[g1 * 8], uw1.x, uw1.y),\n\
                      siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(usc1 & 0xffu)), u_acc);\n\
         u_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&x_u32[(g1 + 1) * 8], uw1.z, uw1.w),\n\
                      siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(usc1 >> 8)), u_acc);\n\
         \n\
         g_acc = siphon_dsl::warp_reduce_sum(g_acc) * g_s2;\n\
         u_acc = siphon_dsl::warp_reduce_sum(u_acc) * u_s2;"
    );

    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
        let _ = writeln!(out, "        siphon_dsl::pdl_trigger();");
    }

    let _ = writeln!(
        out,
        "        if (lane == 0) {{\n\
             const float g_bf = __bfloat162float(__float2bfloat16_rn(g_acc));\n\
             const float u_bf = __bfloat162float(__float2bfloat16_rn(u_acc));\n\
             mid[static_cast<uint64_t>(slot) * 512 + n] = __float2bfloat16_rn(siphon_dsl::siluf(g_bf) * u_bf);\n\
         }}"
    );
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "        siphon_dsl::pdl_trigger();");
    }

    let _ = writeln!(
        out,
        "        return;\n\
         }}\n\
         \n\
         const uint64_t w_row_bytes = static_cast<uint64_t>(hidden >> 1);\n\
         const uint64_t s_row_bytes = static_cast<uint64_t>(hidden >> 4);\n\
         const int slot = w_idx / inter;\n\
         const int n = w_idx - slot * inter;\n\
         const int e = topk_ids[slot];\n\
         const uint64_t row_idx = static_cast<uint64_t>(e) * inter + n;\n\
         const uint2* gw = reinterpret_cast<const uint2*>(gate_w + row_idx * w_row_bytes);\n\
         const uint8_t* gs = gate_s + row_idx * s_row_bytes;\n\
         const uint2* uw = reinterpret_cast<const uint2*>(up_w + row_idx * w_row_bytes);\n\
         const uint8_t* us = up_s + row_idx * s_row_bytes;\n\
         float g_acc = 0.0f;\n\
         float u_acc = 0.0f;\n\
         for (int grp = lane; grp < groups; grp += 32) {{\n\
             const uint32_t* xp = &x_u32[grp * 8];\n\
             const uint2 gv = siphon_dsl::load_weight_u2(gw + grp);\n\
             const uint2 uv = siphon_dsl::load_weight_u2(uw + grp);\n\
             g_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(xp, gv.x, gv.y), siphon_dsl::e4m3_to_f32(gs[grp]), g_acc);\n\
             u_acc = fmaf(siphon_dsl::dot16_e2m1_bf16(xp, uv.x, uv.y), siphon_dsl::e4m3_to_f32(us[grp]), u_acc);\n\
         }}\n\
         g_acc = siphon_dsl::warp_reduce_sum(g_acc) * gate_s2[e];\n\
         u_acc = siphon_dsl::warp_reduce_sum(u_acc) * up_s2[e];"
    );
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::BeforeEpilogue) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(
        out,
        "    if (lane == 0) {{\n\
             const float g_bf = __bfloat162float(__float2bfloat16_rn(g_acc));\n\
             const float u_bf = __bfloat162float(__float2bfloat16_rn(u_acc));\n\
             mid[static_cast<uint64_t>(slot) * inter + n] = __float2bfloat16_rn(siphon_dsl::siluf(g_bf) * u_bf);\n\
         }}"
    );
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");

    [grid_x, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::MoeCombine fields directly for CUDA codegen."
)]
fn emit_moe_combine(
    out: &mut String,
    sym: &str,
    hidden: usize,
    top_k: usize,
    weight_enc: QuantEncoding,
    shared_gate: bool,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let warps = sched.block_threads / 32;
    let rows_per_block = warps * sched.rows_per_warp;
    let grid_x = (hidden as u32).div_ceil(rows_per_block);
    if shared_gate && weight_enc == QuantEncoding::Nvfp4 {
        let params = [
            ptr_param("__nv_bfloat16", "mid", ArgRole::ActivationIn, true, true),
            ptr_param("int32_t", "topk_ids", ArgRole::Metadata, true, true),
            ptr_param("float", "topk_weights", ArgRole::Metadata, true, true),
            ptr_param("uint8_t", "down_w", ArgRole::ReadOnlyWeight, true, true),
            ptr_param("uint8_t", "down_s", ArgRole::ReadOnlyWeight, true, true),
            ptr_param("float", "down_s2", ArgRole::ReadOnlyWeight, true, true),
            ptr_param(
                "__nv_bfloat16",
                "shared_out",
                ArgRole::ActivationIn,
                true,
                true,
            ),
            ptr_param(
                "__nv_bfloat16",
                "shared_gate",
                ArgRole::ActivationIn,
                true,
                true,
            ),
            ptr_param("__nv_bfloat16", "out", ArgRole::Output, false, true),
            "int top_k".to_owned(),
            "int inter".to_owned(),
            "int hidden".to_owned(),
        ];
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{\n\
                 (void){hidden}; (void){top_k};\n\
                 const int d = static_cast<int>(blockIdx.x) * {warps} + (static_cast<int>(threadIdx.x) >> 5);\n\
                 const int lane = static_cast<int>(threadIdx.x) & 31;\n\
                 const uint32_t* mid_u32 = reinterpret_cast<const uint32_t*>(mid);\n\
                 if (top_k == 8 && inter == 512) {{\n\
                     const uint64_t pol = siphon_dsl::evict_first_policy();\n\
             #if !SIPHON_SM89\n\
                     const int dc = min(d, hidden - 1);\n\
                     float tw_r[8];\n\
                     uint2 dw_r[8];\n\
                     uint8_t ds_r[8];\n\
                     float s2_r[8];\n\
             #pragma unroll\n\
                     for (int slot = 0; slot < 8; ++slot) {{\n\
                         const int e = topk_ids[slot];\n\
                         tw_r[slot] = topk_weights[slot];\n\
                         const uint64_t row_idx = static_cast<uint64_t>(e) * static_cast<uint64_t>(hidden) + static_cast<uint64_t>(dc);\n\
                         dw_r[slot] = siphon_dsl::load_weight_u2_evict(\n\
                             reinterpret_cast<const uint2*>(down_w + row_idx * 256ull) + lane, pol);\n\
                         ds_r[slot] = down_s[row_idx * 32ull + static_cast<uint64_t>(lane)];\n\
                         s2_r[slot] = down_s2[e];\n\
                     }}\n\
                     asm volatile(\"\" : : \"r\"(dw_r[0].x), \"r\"(dw_r[7].x), \"r\"(static_cast<uint32_t>(ds_r[0])), \"f\"(s2_r[0]), \"f\"(tw_r[0]));\n\
                     siphon_dsl::pdl_wait();\n\
                     siphon_dsl::pdl_trigger();\n\
                     if (d >= hidden) return;\n\
                     float total = 0.0f;\n\
             #pragma unroll\n\
                     for (int slot = 0; slot < 8; ++slot) {{\n\
                         const uint32_t* mp = mid_u32 + slot * 256 + lane * 8;\n\
                         const float dot = siphon_dsl::dot16_e2m1_bf16(mp, dw_r[slot].x, dw_r[slot].y);\n\
                         const float acc = siphon_dsl::warp_reduce_sum(dot * siphon_dsl::e4m3_to_f32(ds_r[slot])) * s2_r[slot];\n\
                         const float exp_bf = siphon_dsl::bf16_to_f32(siphon_dsl::f32_to_bf16(acc));\n\
                         total = fmaf(exp_bf, tw_r[slot], total);\n\
                     }}\n\
                     if (lane == 0) {{\n\
                         const float sg = siphon_dsl::sigmoidf_fast(siphon_dsl::bf16_to_f32(shared_gate[0]));\n\
                         const float sh = siphon_dsl::bf16_to_f32(shared_out[d]);\n\
                         out[d] = siphon_dsl::f32_to_bf16(fmaf(sg, sh, total));\n\
                     }}\n\
                     return;\n\
             #else\n\
                     if (d >= hidden) return;\n\
                     float total = 0.0f;\n\
                     int e_cur = topk_ids[0];\n\
                     float tw_cur = topk_weights[0];\n\
                     uint64_t row_cur = static_cast<uint64_t>(e_cur) * static_cast<uint64_t>(hidden) + static_cast<uint64_t>(d);\n\
                     uint2 dw_cur = siphon_dsl::load_weight_u2_evict(\n\
                         reinterpret_cast<const uint2*>(down_w + row_cur * 256ull) + lane, pol);\n\
                     uint8_t ds_cur = down_s[row_cur * 32ull + static_cast<uint64_t>(lane)];\n\
                     float s2_cur = down_s2[e_cur];\n\
             #pragma unroll 1\n\
                     for (int slot = 0; slot < 8; ++slot) {{\n\
                         uint2 dw_nxt = dw_cur;\n\
                         uint8_t ds_nxt = ds_cur;\n\
                         float s2_nxt = s2_cur;\n\
                         float tw_nxt = tw_cur;\n\
                         if (slot + 1 < 8) {{\n\
                             const int e_n = topk_ids[slot + 1];\n\
                             tw_nxt = topk_weights[slot + 1];\n\
                             const uint64_t row_n = static_cast<uint64_t>(e_n) * static_cast<uint64_t>(hidden) + static_cast<uint64_t>(d);\n\
                             dw_nxt = siphon_dsl::load_weight_u2_evict(\n\
                                 reinterpret_cast<const uint2*>(down_w + row_n * 256ull) + lane, pol);\n\
                             ds_nxt = down_s[row_n * 32ull + static_cast<uint64_t>(lane)];\n\
                             s2_nxt = down_s2[e_n];\n\
                         }}\n\
                         const uint32_t* mp = mid_u32 + slot * 256 + lane * 8;\n\
                         const float dot = siphon_dsl::dot16_e2m1_bf16(mp, dw_cur.x, dw_cur.y);\n\
                         const float acc = siphon_dsl::warp_reduce_sum(dot * siphon_dsl::e4m3_to_f32(ds_cur)) * s2_cur;\n\
                         const float exp_bf = siphon_dsl::bf16_to_f32(siphon_dsl::f32_to_bf16(acc));\n\
                         total = fmaf(exp_bf, tw_cur, total);\n\
                         dw_cur = dw_nxt; ds_cur = ds_nxt; s2_cur = s2_nxt; tw_cur = tw_nxt;\n\
                     }}\n\
                     if (lane == 0) {{\n\
                         const float sg = siphon_dsl::sigmoidf_fast(siphon_dsl::bf16_to_f32(shared_gate[0]));\n\
                         const float sh = siphon_dsl::bf16_to_f32(shared_out[d]);\n\
                         out[d] = siphon_dsl::f32_to_bf16(fmaf(sg, sh, total));\n\
                     }}\n\
                     return;\n\
             #endif\n\
                 }}\n\
                 siphon_dsl::pdl_wait();\n\
                 siphon_dsl::pdl_trigger();\n\
                 if (d >= hidden) return;\n\
                 const uint64_t w_row_bytes = static_cast<uint64_t>(inter >> 1);\n\
                 const uint64_t s_row_bytes = static_cast<uint64_t>(inter >> 4);\n\
                 const int groups = inter >> 4;\n\
                 float total = 0.0f;\n\
                 for (int slot = 0; slot < top_k; ++slot) {{\n\
                     const int e = topk_ids[slot];\n\
                     const uint64_t row_idx = static_cast<uint64_t>(e) * static_cast<uint64_t>(hidden) + static_cast<uint64_t>(d);\n\
                     const uint2* dw = reinterpret_cast<const uint2*>(down_w + row_idx * w_row_bytes);\n\
                     const uint8_t* ds = down_s + row_idx * s_row_bytes;\n\
                     const uint32_t* mp = mid_u32 + static_cast<size_t>(slot) * static_cast<size_t>(inter >> 1);\n\
                     float acc = 0.0f;\n\
                     for (int grp = lane; grp < groups; grp += 32) {{\n\
                         const uint2 dv = siphon_dsl::load_weight_u2(dw + grp);\n\
                         acc = fmaf(siphon_dsl::dot16_e2m1_bf16(&mp[grp * 8], dv.x, dv.y),\n\
                                    siphon_dsl::e4m3_to_f32(ds[grp]), acc);\n\
                     }}\n\
                     acc = siphon_dsl::warp_reduce_sum(acc) * down_s2[e];\n\
                     const float exp_bf = siphon_dsl::bf16_to_f32(siphon_dsl::f32_to_bf16(acc));\n\
                     total = fmaf(exp_bf, topk_weights[slot], total);\n\
                 }}\n\
                 if (lane == 0) {{\n\
                     const float sg = siphon_dsl::sigmoidf_fast(siphon_dsl::bf16_to_f32(shared_gate[0]));\n\
                     const float sh = siphon_dsl::bf16_to_f32(shared_out[d]);\n\
                     out[d] = siphon_dsl::f32_to_bf16(fmaf(sg, sh, total));\n\
                 }}\n\
             }}",
            cluster_attr(sched, is_sm89),
            launch_bounds_attr(sched),
            params.join(",\n    "),
        );
        return [grid_x, 1, 1];
    }
    let grid_y = top_k as u32;

    let w_ty = weight_enc.cuda_storage_type();
    let params = [
        ptr_param(w_ty, "w_down", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param(
            "uint8_t",
            "w_scales",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "w_outer",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "__nv_bfloat16",
            "expert_in",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "int32_t",
            "expert_ids",
            ArgRole::Metadata,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "expert_weights",
            ArgRole::Metadata,
            true,
            pdl_enabled,
        ),
        ptr_param("float", "out", ArgRole::Output, false, pdl_enabled),
        "int hidden".to_owned(),
        "int intermediate".to_owned(),
        "int pdl_active".to_owned(),
    ];

    let low_reg_mode = sched.occupancy.max_registers.is_some_and(|r| r <= 64);
    let preload = if pdl_enabled && sched.pdl.wait_after_preload {
        if low_reg_mode {
            1
        } else {
            sched.preload_stages.max(1)
        }
    } else {
        0
    };
    let load_w = if sched.load_policy == LoadPolicy::EvictFirstL2 {
        "siphon_dsl::load_weight_evict(w_vec + idx, l2_policy)"
    } else {
        "siphon_dsl::load_weight_stream(w_vec + idx)"
    };

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    let row_bytes_expr = if weight_enc == QuantEncoding::Int8 {
        "static_cast<size_t>(intermediate)"
    } else {
        "static_cast<size_t>(intermediate) / 2"
    };
    let _ = writeln!(
        out,
        "    constexpr int kBlockThreads = {};\n\
         constexpr int kRowsPerWarp = {};\n\
         constexpr int kPreloadStages = {preload};\n\
         constexpr int kDefaultHidden = {hidden};\n\
         constexpr int kTopK = {top_k};\n\
         (void)kDefaultHidden; (void)kTopK; (void)kPreloadStages;\n\
         const int lane = static_cast<int>(threadIdx.x) & 31;\n\
         const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
         const int row_base = (static_cast<int>(blockIdx.x) * (kBlockThreads / 32) + warp) * kRowsPerWarp;\n\
         const int slot = static_cast<int>(blockIdx.y);\n\
         const size_t row_bytes = {row_bytes_expr};\n\
         const int vecs_per_row = static_cast<int>(row_bytes / 16);",
        sched.block_threads, sched.rows_per_warp
    );
    if sched.load_policy == LoadPolicy::EvictFirstL2 {
        let _ = writeln!(
            out,
            "    const uint64_t l2_policy = siphon_dsl::evict_first_policy();"
        );
    }
    if pdl_enabled && sched.pdl.wait_after_preload {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    let inner_dot = if weight_enc == QuantEncoding::Int8 {
        format!(
            "             for (int idx = lane; idx < vecs_per_row; idx += 32) {{\n\
                 const uint4 wv = {load_w};\n\
                 const uint4* xv = reinterpret_cast<const uint4*>(x_slot) + idx * 2;\n\
                 const uint4 r0 = xv[0], r1 = xv[1];\n\
                 const float4 x0 = make_float4(siphon_dsl::bf16_lo(r0.x), siphon_dsl::bf16_hi(r0.x), siphon_dsl::bf16_lo(r0.y), siphon_dsl::bf16_hi(r0.y));\n\
                 const float4 x1 = make_float4(siphon_dsl::bf16_lo(r0.z), siphon_dsl::bf16_hi(r0.z), siphon_dsl::bf16_lo(r0.w), siphon_dsl::bf16_hi(r0.w));\n\
                 const float4 x2 = make_float4(siphon_dsl::bf16_lo(r1.x), siphon_dsl::bf16_hi(r1.x), siphon_dsl::bf16_lo(r1.y), siphon_dsl::bf16_hi(r1.y));\n\
                 const float4 x3 = make_float4(siphon_dsl::bf16_lo(r1.z), siphon_dsl::bf16_hi(r1.z), siphon_dsl::bf16_lo(r1.w), siphon_dsl::bf16_hi(r1.w));\n\
                 acc += (siphon_dsl::dot4_i8_f4(wv.x, x0) + siphon_dsl::dot4_i8_f4(wv.y, x1)) +\n\
                        (siphon_dsl::dot4_i8_f4(wv.z, x2) + siphon_dsl::dot4_i8_f4(wv.w, x3));\n\
             }}\n\
             (void)w_scales;"
        )
    } else {
        format!(
            "             for (int idx = lane; idx < vecs_per_row; idx += 32) {{\n\
                 const uint4 wv = {load_w};\n\
                 const uint32_t words[4] = {{wv.x, wv.y, wv.z, wv.w}};\n\
                 const size_t sb = global_row * static_cast<size_t>(intermediate / 16) + static_cast<size_t>(idx * 2);\n\
                 const float sc0 = w_scales ? siphon_dsl::e4m3_to_f32(w_scales[sb]) : 1.0f;\n\
                 const float sc1 = w_scales ? siphon_dsl::e4m3_to_f32(w_scales[sb + 1]) : 1.0f;\n\
                 __half2 g0 = __float2half2_rn(0.0f);\n\
                 __half2 g1 = __float2half2_rn(0.0f);\n\
                 #pragma unroll\n\
                 for (int wi = 0; wi < 4; ++wi) {{\n\
                     const uint32_t wd = words[wi];\n\
                     #pragma unroll\n\
                     for (int bi = 0; bi < 4; ++bi) {{\n\
                         const int c = idx * 32 + wi * 8 + bi * 2;\n\
                         const __half2 wh = siphon_dsl::e2m1x2_to_half2((wd >> (bi * 8)) & 0xffu);\n\
                         const __half2 xh = __floats2half2_rn(__bfloat162float(x_slot[c]), __bfloat162float(x_slot[c + 1]));\n\
                         if (wi < 2) g0 = __hfma2(wh, xh, g0); else g1 = __hfma2(wh, xh, g1);\n\
                     }}\n\
                 }}\n\
                 acc = fmaf(sc0, __low2float(g0) + __high2float(g0), acc);\n\
                 acc = fmaf(sc1, __low2float(g1) + __high2float(g1), acc);\n\
             }}"
        )
    };
    let _ = writeln!(
        out,
        "    const int expert_id = expert_ids[slot];\n\
         const float expert_weight = expert_weights[slot];\n\
         const __nv_bfloat16* x_slot = expert_in + static_cast<size_t>(slot) * static_cast<size_t>(intermediate);\n\
         #pragma unroll\n\
         for (int r = 0; r < kRowsPerWarp; ++r) {{\n\
             const int row = row_base + r;\n\
             if (row >= hidden) continue;\n\
             const size_t global_row = static_cast<size_t>(expert_id) * static_cast<size_t>(hidden) + static_cast<size_t>(row);\n\
             const uint4* w_vec = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(w_down) + global_row * row_bytes);\n\
             float acc = 0.0f;\n\
{inner_dot}\n\
             float val = siphon_dsl::warp_reduce_sum(acc);\n\
             const float outer_scale = w_outer ? w_outer[global_row] : 1.0f;\n\
             if (lane == 0) {{"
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
        default_out_enc: req.quantize_out.unwrap_or(QuantEncoding::F32),
        indent: "                ",
    };
    out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "            }}\n        }}");

    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");
    [grid_x, grid_y, 1]
}

fn cuda_kv_vec_type(kv_enc: QuantEncoding, elems: usize) -> Option<&'static str> {
    let elem_bytes = match kv_enc {
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 | QuantEncoding::Int8 => 1usize,
        QuantEncoding::Bf16 | QuantEncoding::F16 => 2usize,
        QuantEncoding::F32 => 4usize,
        _ => return None,
    };
    match elem_bytes * elems {
        2 => Some("uint16_t"),
        4 => Some("uint32_t"),
        8 => Some("uint2"),
        16 => Some("uint4"),
        _ => None,
    }
}

fn emit_cuda_kv_vec_load(var: &str, ptr_expr: &str, kv_enc: QuantEncoding, elems: usize) -> String {
    let elem_bytes = match kv_enc {
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 | QuantEncoding::Int8 => 1usize,
        QuantEncoding::Bf16 | QuantEncoding::F16 => 2usize,
        QuantEncoding::F32 => 4usize,
        _ => 0usize,
    };
    match elem_bytes * elems {
        2 => format!("const uint16_t {var} = siphon_dsl::load_global_ca_u16({ptr_expr});"),
        4 => format!("const uint32_t {var} = siphon_dsl::load_global_ca_u32({ptr_expr});"),
        8 => format!("const uint2 {var} = siphon_dsl::load_global_ca_u2({ptr_expr});"),
        16 => format!(
            "const uint4 {var} = siphon_dsl::load_weight_ca(reinterpret_cast<const uint4*>({ptr_expr}));"
        ),
        32 => format!(
            "const uint4 {var}_0 = siphon_dsl::load_weight_ca(reinterpret_cast<const uint4*>({ptr_expr}));\n\
             const uint4 {var}_1 = siphon_dsl::load_weight_ca(reinterpret_cast<const uint4*>({ptr_expr}) + 1);"
        ),
        64 => format!(
            "const uint4 {var}_0 = siphon_dsl::load_weight_ca(reinterpret_cast<const uint4*>({ptr_expr}));\n\
             const uint4 {var}_1 = siphon_dsl::load_weight_ca(reinterpret_cast<const uint4*>({ptr_expr}) + 1);\n\
             const uint4 {var}_2 = siphon_dsl::load_weight_ca(reinterpret_cast<const uint4*>({ptr_expr}) + 2);\n\
             const uint4 {var}_3 = siphon_dsl::load_weight_ca(reinterpret_cast<const uint4*>({ptr_expr}) + 3);"
        ),
        _ => unreachable!("unsupported vectorized KV load width"),
    }
}

fn emit_cuda_kv_vec_decode(var: &str, dst: &str, kv_enc: QuantEncoding, elems: usize) -> String {
    match (kv_enc, elems) {
        (QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8, 2) => format!(
            "{{ const float2 _f = siphon_dsl::e4m3x2_to_float2({var}); {dst}[0] = _f.x; {dst}[1] = _f.y; }}"
        ),
        (QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8, 4) => {
            format!("siphon_dsl::decode_e4m3x4({var}, {dst});")
        }
        (QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8, 8) => format!(
            "siphon_dsl::decode_e4m3x4({var}.x, {dst});\n\
             siphon_dsl::decode_e4m3x4({var}.y, {dst} + 4);"
        ),
        (QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8, 16) => format!(
            "siphon_dsl::decode_e4m3x4({var}.x, {dst});\n\
             siphon_dsl::decode_e4m3x4({var}.y, {dst} + 4);\n\
             siphon_dsl::decode_e4m3x4({var}.z, {dst} + 8);\n\
             siphon_dsl::decode_e4m3x4({var}.w, {dst} + 12);"
        ),
        (QuantEncoding::Int8, 2) => format!(
            "{{ const int32_t _s = static_cast<int32_t>({var}); {dst}[0] = static_cast<float>(static_cast<int8_t>(_s & 0xff)); {dst}[1] = static_cast<float>(static_cast<int8_t>((_s >> 8) & 0xff)); }}"
        ),
        (QuantEncoding::Int8, 4) => {
            format!("siphon_dsl::decode_i8x4({var}, {dst});")
        }
        (QuantEncoding::Int8, 8) => format!(
            "siphon_dsl::decode_i8x4({var}.x, {dst});\n\
             siphon_dsl::decode_i8x4({var}.y, {dst} + 4);"
        ),
        (QuantEncoding::Int8, 16) => format!(
            "siphon_dsl::decode_i8x4({var}.x, {dst});\n\
             siphon_dsl::decode_i8x4({var}.y, {dst} + 4);\n\
             siphon_dsl::decode_i8x4({var}.z, {dst} + 8);\n\
             siphon_dsl::decode_i8x4({var}.w, {dst} + 12);"
        ),
        (QuantEncoding::Bf16, 2) => {
            format!("{dst}[0] = siphon_dsl::bf16_lo({var}); {dst}[1] = siphon_dsl::bf16_hi({var});")
        }
        (QuantEncoding::Bf16, 4) => format!("siphon_dsl::decode_bf16x4({var}, {dst});"),
        (QuantEncoding::Bf16, 8) => format!(
            "siphon_dsl::decode_bf16x4(make_uint2({var}.x, {var}.y), {dst});\n\
             siphon_dsl::decode_bf16x4(make_uint2({var}.z, {var}.w), {dst} + 4);"
        ),
        (QuantEncoding::Bf16, 16) => format!(
            "siphon_dsl::decode_bf16x4(make_uint2({var}_0.x, {var}_0.y), {dst});\n\
             siphon_dsl::decode_bf16x4(make_uint2({var}_0.z, {var}_0.w), {dst} + 4);\n\
             siphon_dsl::decode_bf16x4(make_uint2({var}_1.x, {var}_1.y), {dst} + 8);\n\
             siphon_dsl::decode_bf16x4(make_uint2({var}_1.z, {var}_1.w), {dst} + 12);"
        ),
        (QuantEncoding::F16, 2) => format!(
            "{{ __half2_raw _h; _h.x = static_cast<uint16_t>({var} & 0xffffu); _h.y = static_cast<uint16_t>({var} >> 16); \
             const float2 _f = __half22float2(__half2(_h)); {dst}[0] = _f.x; {dst}[1] = _f.y; }}"
        ),
        (QuantEncoding::F16, 4) => format!("siphon_dsl::decode_f16x4({var}, {dst});"),
        (QuantEncoding::F16, 8) => format!(
            "siphon_dsl::decode_f16x4(make_uint2({var}.x, {var}.y), {dst});\n\
             siphon_dsl::decode_f16x4(make_uint2({var}.z, {var}.w), {dst} + 4);"
        ),
        (QuantEncoding::F16, 16) => format!(
            "siphon_dsl::decode_f16x4(make_uint2({var}_0.x, {var}_0.y), {dst});\n\
             siphon_dsl::decode_f16x4(make_uint2({var}_0.z, {var}_0.w), {dst} + 4);\n\
             siphon_dsl::decode_f16x4(make_uint2({var}_1.x, {var}_1.y), {dst} + 8);\n\
             siphon_dsl::decode_f16x4(make_uint2({var}_1.z, {var}_1.w), {dst} + 12);"
        ),
        (QuantEncoding::F32, 2) => {
            format!("{dst}[0] = __uint_as_float({var}.x); {dst}[1] = __uint_as_float({var}.y);")
        }
        (QuantEncoding::F32, 4) => format!(
            "{dst}[0] = __uint_as_float({var}.x); {dst}[1] = __uint_as_float({var}.y);\n\
             {dst}[2] = __uint_as_float({var}.z); {dst}[3] = __uint_as_float({var}.w);"
        ),
        (QuantEncoding::F32, 8) => format!(
            "{dst}[0] = __uint_as_float({var}_0.x); {dst}[1] = __uint_as_float({var}_0.y);\n\
             {dst}[2] = __uint_as_float({var}_0.z); {dst}[3] = __uint_as_float({var}_0.w);\n\
             {dst}[4] = __uint_as_float({var}_1.x); {dst}[5] = __uint_as_float({var}_1.y);\n\
             {dst}[6] = __uint_as_float({var}_1.z); {dst}[7] = __uint_as_float({var}_1.w);"
        ),
        (QuantEncoding::F32, 16) => format!(
            "{dst}[0] = __uint_as_float({var}_0.x); {dst}[1] = __uint_as_float({var}_0.y);\n\
             {dst}[2] = __uint_as_float({var}_0.z); {dst}[3] = __uint_as_float({var}_0.w);\n\
             {dst}[4] = __uint_as_float({var}_1.x); {dst}[5] = __uint_as_float({var}_1.y);\n\
             {dst}[6] = __uint_as_float({var}_1.z); {dst}[7] = __uint_as_float({var}_1.w);\n\
             {dst}[8] = __uint_as_float({var}_2.x); {dst}[9] = __uint_as_float({var}_2.y);\n\
             {dst}[10] = __uint_as_float({var}_2.z); {dst}[11] = __uint_as_float({var}_2.w);\n\
             {dst}[12] = __uint_as_float({var}_3.x); {dst}[13] = __uint_as_float({var}_3.y);\n\
             {dst}[14] = __uint_as_float({var}_3.z); {dst}[15] = __uint_as_float({var}_3.w);"
        ),
        _ => unreachable!("unsupported vectorized KV decode"),
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "Passes unpacked KernelBody::AttentionDecode fields directly for CUDA codegen."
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
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let kv_ty = kv_enc.cuda_storage_type();
    let threads = sched.block_threads as usize;
    let num_warps = (threads / 32).max(1);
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
    let fast_vec = head_dim.is_multiple_of(32)
        && matches!(elems_per_lane, 2 | 4 | 8 | 16)
        && threads >= 32
        && threads.is_multiple_of(32)
        && supported_kv_vec
        && (!gqa_group_shared || gqa_ratio * elems_per_lane <= 64);

    let mut params = vec![
        ptr_param(
            "__nv_bfloat16",
            "q",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(kv_ty, "k_cache", ArgRole::State, true, pdl_enabled),
        ptr_param(kv_ty, "v_cache", ArgRole::State, true, pdl_enabled),
        ptr_param("float", "kv_scales", ArgRole::State, true, pdl_enabled),
        ptr_param("float", "out_partial", ArgRole::Output, false, pdl_enabled),
        ptr_param("float", "lse_partial", ArgRole::Scratch, false, pdl_enabled),
    ];
    if output_gate {
        params.push(ptr_param(
            "__nv_bfloat16",
            "gate",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ));
    }
    if paged_block_size.is_some() {
        params.push(ptr_param(
            "int32_t",
            "block_table",
            ArgRole::Metadata,
            true,
            pdl_enabled,
        ));
    }
    params.push("int seq_len".to_owned());
    params.push("float inv_sqrt_d".to_owned());
    params.push("int pdl_active".to_owned());

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kHeadDim = {head_dim};\n\
         constexpr int kNumQHeads = {num_q_heads};\n\
         constexpr int kNumKvHeads = {num_kv_heads};\n\
         constexpr int kGqaRatio = kNumQHeads / kNumKvHeads;\n\
         constexpr int kSplitKv = {split_kv};\n\
         constexpr int kNumWarps = {num_warps};\n\
         const int split_id = static_cast<int>(blockIdx.z);\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int lane = tid & 31;\n\
         const int warp_id = tid >> 5;\n\
         const int num_warps = static_cast<int>(blockDim.x) >> 5;\n\
         (void)kSplitKv; (void)kNumWarps; (void)warp_id; (void)num_warps;"
    );
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    // Active token range with optional sliding window + attention sinks.
    if let Some(win) = sliding_window {
        let _ = writeln!(
            out,
            "    const int win_start = (seq_len > {win}) ? (seq_len - {win}) : 0;\n\
             const int sinks = ({sink_tokens} < win_start) ? {sink_tokens} : win_start;\n\
             const int active_len = sinks + (seq_len - win_start);\n\
             const int i_begin = (active_len * split_id) / static_cast<int>(gridDim.z);\n\
             const int i_end = (active_len * (split_id + 1)) / static_cast<int>(gridDim.z);"
        );
    } else {
        let _ = writeln!(
            out,
            "    const int active_len = seq_len;\n\
             const int i_begin = (active_len * split_id) / static_cast<int>(gridDim.z);\n\
             const int i_end = (active_len * (split_id + 1)) / static_cast<int>(gridDim.z);"
        );
    }

    let logical_t_expr = if sliding_window.is_some() {
        "((i < sinks) ? i : (win_start + (i - sinks)))"
    } else {
        "i"
    };
    let phys_t_stmt = if let Some(bs) = paged_block_size {
        format!(
            "const int logical_t = {logical_t_expr};\n\
             const int phys_t = block_table[logical_t / {bs}] * {bs} + (logical_t % {bs});"
        )
    } else {
        format!("const int phys_t = {logical_t_expr};")
    };
    let softcap_stmt = if let Some(cap) = logit_softcap {
        format!("qk = {cap:?}f * tanhf(qk / {cap:?}f);")
    } else {
        String::new()
    };

    if fast_vec && gqa_group_shared {
        let q_pairs = elems_per_lane / 2;
        let q_load_code = match elems_per_lane {
            2 => "q_smem[g][0][lane] = siphon_dsl::load_global_ca_u32(q + (q_head_base + g) * kHeadDim + lane * 2);".to_owned(),
            4 => "{\n\
                  const uint2 _qv = siphon_dsl::load_global_ca_u2(q + (q_head_base + g) * kHeadDim + lane * 4);\n\
                  q_smem[g][0][lane] = _qv.x; q_smem[g][1][lane] = _qv.y;\n\
                  }".to_owned(),
            8 => "{\n\
                  const uint4 _qv = siphon_dsl::load_weight_ca(reinterpret_cast<const uint4*>(q + (q_head_base + g) * kHeadDim + lane * 8));\n\
                  q_smem[g][0][lane] = _qv.x; q_smem[g][1][lane] = _qv.y; q_smem[g][2][lane] = _qv.z; q_smem[g][3][lane] = _qv.w;\n\
                  }".to_owned(),
            16 => "{\n\
                   const uint4 _qv0 = siphon_dsl::load_weight_ca(reinterpret_cast<const uint4*>(q + (q_head_base + g) * kHeadDim + lane * 16));\n\
                   const uint4 _qv1 = siphon_dsl::load_weight_ca(reinterpret_cast<const uint4*>(q + (q_head_base + g) * kHeadDim + lane * 16 + 8));\n\
                   q_smem[g][0][lane] = _qv0.x; q_smem[g][1][lane] = _qv0.y; q_smem[g][2][lane] = _qv0.z; q_smem[g][3][lane] = _qv0.w;\n\
                   q_smem[g][4][lane] = _qv1.x; q_smem[g][5][lane] = _qv1.y; q_smem[g][6][lane] = _qv1.z; q_smem[g][7][lane] = _qv1.w;\n\
                   }".to_owned(),
            _ => unreachable!(),
        };
        let k_load = emit_cuda_kv_vec_load(
            "k_raw",
            &format!("k_cache + kv_base + static_cast<size_t>(lane * {elems_per_lane})"),
            kv_enc,
            elems_per_lane,
        );
        let v_load = emit_cuda_kv_vec_load(
            "v_raw",
            &format!("v_cache + kv_base + static_cast<size_t>(lane * {elems_per_lane})"),
            kv_enc,
            elems_per_lane,
        );
        let k_decode = emit_cuda_kv_vec_decode("k_raw", "kv_f", kv_enc, elems_per_lane);
        let v_decode = emit_cuda_kv_vec_decode("v_raw", "kv_f", kv_enc, elems_per_lane);

        let _ = writeln!(
            out,
            "    constexpr int kElemsPerLane = {elems_per_lane};\n\
             constexpr int kQPairs = {q_pairs};\n\
             const int kv_head = static_cast<int>(blockIdx.x);\n\
             if (kv_head >= kNumKvHeads) return;\n\
             const int q_head_base = kv_head * kGqaRatio;\n\
             __shared__ uint32_t q_smem[kGqaRatio][kQPairs][32];\n\
             __shared__ float o_smem[kNumWarps * kHeadDim];\n\
             __shared__ float m_smem[kNumWarps];\n\
             __shared__ float l_smem[kNumWarps];\n\
             for (int g = warp_id; g < kGqaRatio; g += kNumWarps) {{\n\
                 {q_load_code}\n\
             }}\n\
             __syncthreads();\n\
             float o_acc[kGqaRatio][kElemsPerLane];\n\
             float m_w[kGqaRatio];\n\
             float l_w[kGqaRatio];\n\
             #pragma unroll\n\
             for (int g = 0; g < kGqaRatio; ++g) {{\n\
                 m_w[g] = -1.0e30f;\n\
                 l_w[g] = 0.0f;\n\
                 #pragma unroll\n\
                 for (int e = 0; e < kElemsPerLane; ++e) o_acc[g][e] = 0.0f;\n\
             }}\n\
             for (int i = i_begin + warp_id; i < i_end; i += kNumWarps) {{\n\
                 {phys_t_stmt}\n\
                 const size_t kv_slot = static_cast<size_t>(phys_t) * kNumKvHeads + static_cast<size_t>(kv_head);\n\
                 const size_t kv_base = kv_slot * kHeadDim;\n\
                 const float k_sc = kv_scales ? kv_scales[kv_slot] : 1.0f;\n\
                 const float qk_scale = k_sc * inv_sqrt_d;\n\
                 {k_load}\n\
                 {v_load}\n\
                 float kv_f[kElemsPerLane];\n\
                 {k_decode}\n\
                 float qk_arr[kGqaRatio];\n\
                 #pragma unroll\n\
                 for (int g = 0; g < kGqaRatio; ++g) {{\n\
                     float qk = 0.0f;\n\
                     #pragma unroll\n\
                     for (int p = 0; p < kQPairs; ++p) {{\n\
                         const uint32_t qp = q_smem[g][p][lane];\n\
                         qk = fmaf(siphon_dsl::bf16_lo(qp), kv_f[p * 2], qk);\n\
                         qk = fmaf(siphon_dsl::bf16_hi(qp), kv_f[p * 2 + 1], qk);\n\
                     }}\n\
                     qk = siphon_dsl::warp_reduce_sum(qk) * qk_scale;\n\
                     {softcap_stmt}\n\
                     qk_arr[g] = qk;\n\
                 }}\n\
                 {v_decode}\n\
                 #pragma unroll\n\
                 for (int g = 0; g < kGqaRatio; ++g) {{\n\
                     const float qk = qk_arr[g];\n\
                     const float m_old = m_w[g];\n\
                     const float m_new = fmaxf(m_old, qk);\n\
                     const float alpha = __expf(m_old - m_new);\n\
                     const float pv = __expf(qk - m_new);\n\
                     m_w[g] = m_new;\n\
                     l_w[g] = l_w[g] * alpha + pv;\n\
                     const float pv_sc = pv * k_sc;\n\
                     #pragma unroll\n\
                     for (int e = 0; e < kElemsPerLane; ++e) {{\n\
                         o_acc[g][e] = fmaf(pv_sc, kv_f[e], o_acc[g][e] * alpha);\n\
                     }}\n\
                 }}\n\
             }}\n\
             #pragma unroll\n\
             for (int g = 0; g < kGqaRatio; ++g) {{\n\
                 if (lane == 0) {{\n\
                     m_smem[warp_id] = m_w[g];\n\
                     l_smem[warp_id] = l_w[g];\n\
                 }}\n\
                 #pragma unroll\n\
                 for (int e = 0; e < kElemsPerLane; ++e) {{\n\
                     o_smem[warp_id * kHeadDim + lane * kElemsPerLane + e] = o_acc[g][e];\n\
                 }}\n\
                 __syncthreads();\n\
                 float m_global = -1.0e30f;\n\
                 #pragma unroll\n\
                 for (int w = 0; w < kNumWarps; ++w) {{\n\
                     if (l_smem[w] > 0.0f) m_global = fmaxf(m_global, m_smem[w]);\n\
                 }}\n\
                 float l_global = 0.0f;\n\
                 #pragma unroll\n\
                 for (int w = 0; w < kNumWarps; ++w) {{\n\
                     if (l_smem[w] > 0.0f) l_global += l_smem[w] * __expf(m_smem[w] - m_global);\n\
                 }}\n\
                 const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;\n\
                 const int q_head = q_head_base + g;\n\
                 for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                     float acc = 0.0f;\n\
                     #pragma unroll\n\
                     for (int w = 0; w < kNumWarps; ++w) {{\n\
                         if (l_smem[w] > 0.0f) {{\n\
                             acc = fmaf(o_smem[w * kHeadDim + d], __expf(m_smem[w] - m_global), acc);\n\
                         }}\n\
                     }}\n\
                     float val = acc * inv_l;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= siphon_dsl::sigmoidf_fast(__bfloat162float(gate[q_head * kHeadDim + d]));"
            );
        }
        let _ = writeln!(
            out,
            "        const int out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;"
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
        out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_global + logf(fmaxf(l_global, 1.0e-30f));\n\
             }}\n\
             __syncthreads();\n\
             }}"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(out, "}}");
        [num_kv_heads as u32, 1, split_kv as u32]
    } else if fast_vec {
        let q_load = emit_cuda_kv_vec_load(
            "q_raw",
            &format!("q + q_head * kHeadDim + lane * {elems_per_lane}"),
            QuantEncoding::Bf16,
            elems_per_lane,
        );
        let q_decode =
            emit_cuda_kv_vec_decode("q_raw", "q_reg", QuantEncoding::Bf16, elems_per_lane);
        let k_load = emit_cuda_kv_vec_load(
            "k_raw",
            &format!("k_cache + kv_base + static_cast<size_t>(lane * {elems_per_lane})"),
            kv_enc,
            elems_per_lane,
        );
        let v_load = emit_cuda_kv_vec_load(
            "v_raw",
            &format!("v_cache + kv_base + static_cast<size_t>(lane * {elems_per_lane})"),
            kv_enc,
            elems_per_lane,
        );
        let k_decode = emit_cuda_kv_vec_decode("k_raw", "kv_f", kv_enc, elems_per_lane);
        let v_decode = emit_cuda_kv_vec_decode("v_raw", "kv_f", kv_enc, elems_per_lane);

        let _ = writeln!(
            out,
            "    constexpr int kElemsPerLane = {elems_per_lane};\n\
             const int q_head = static_cast<int>(blockIdx.x);\n\
             if (q_head >= kNumQHeads) return;\n\
             const int kv_head = q_head / kGqaRatio;\n\
             {q_load}\n\
             float q_reg[kElemsPerLane];\n\
             {q_decode}\n\
             float o_acc[kElemsPerLane];\n\
             #pragma unroll\n\
             for (int e = 0; e < kElemsPerLane; ++e) o_acc[e] = 0.0f;\n\
             float m_w = -1.0e30f;\n\
             float l_w = 0.0f;\n\
             for (int i = i_begin + warp_id; i < i_end; i += kNumWarps) {{\n\
                 {phys_t_stmt}\n\
                 const size_t kv_slot = static_cast<size_t>(phys_t) * kNumKvHeads + static_cast<size_t>(kv_head);\n\
                 const size_t kv_base = kv_slot * kHeadDim;\n\
                 const float k_sc = kv_scales ? kv_scales[kv_slot] : 1.0f;\n\
                 {k_load}\n\
                 {v_load}\n\
                 float kv_f[kElemsPerLane];\n\
                 {k_decode}\n\
                 float qk = 0.0f;\n\
                 #pragma unroll\n\
                 for (int e = 0; e < kElemsPerLane; ++e) {{\n\
                     qk = fmaf(q_reg[e], kv_f[e], qk);\n\
                 }}\n\
                 qk = siphon_dsl::warp_reduce_sum(qk) * (k_sc * inv_sqrt_d);\n\
                 {softcap_stmt}\n\
                 const float m_new = fmaxf(m_w, qk);\n\
                 const float alpha = __expf(m_w - m_new);\n\
                 const float pv = __expf(qk - m_new);\n\
                 m_w = m_new;\n\
                 l_w = l_w * alpha + pv;\n\
                 {v_decode}\n\
                 const float pv_sc = pv * k_sc;\n\
                 #pragma unroll\n\
                 for (int e = 0; e < kElemsPerLane; ++e) {{\n\
                     o_acc[e] = fmaf(pv_sc, kv_f[e], o_acc[e] * alpha);\n\
                 }}\n\
             }}\n\
             __shared__ float o_smem[kNumWarps * kHeadDim];\n\
             __shared__ float m_smem[kNumWarps];\n\
             __shared__ float l_smem[kNumWarps];\n\
             if (lane == 0) {{\n\
                 m_smem[warp_id] = m_w;\n\
                 l_smem[warp_id] = l_w;\n\
             }}\n\
             #pragma unroll\n\
             for (int e = 0; e < kElemsPerLane; ++e) {{\n\
                 o_smem[warp_id * kHeadDim + lane * kElemsPerLane + e] = o_acc[e];\n\
             }}\n\
             __syncthreads();\n\
             float m_global = -1.0e30f;\n\
             #pragma unroll\n\
             for (int w = 0; w < kNumWarps; ++w) {{\n\
                 if (l_smem[w] > 0.0f) m_global = fmaxf(m_global, m_smem[w]);\n\
             }}\n\
             float sc_w[kNumWarps];\n\
             float l_global = 0.0f;\n\
             #pragma unroll\n\
             for (int w = 0; w < kNumWarps; ++w) {{\n\
                 sc_w[w] = (l_smem[w] > 0.0f) ? __expf(m_smem[w] - m_global) : 0.0f;\n\
                 l_global += l_smem[w] * sc_w[w];\n\
             }}\n\
             const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 float acc = 0.0f;\n\
                 #pragma unroll\n\
                 for (int w = 0; w < kNumWarps; ++w) {{\n\
                     acc = fmaf(o_smem[w * kHeadDim + d], sc_w[w], acc);\n\
                 }}\n\
                 float val = acc * inv_l;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= siphon_dsl::sigmoidf_fast(__bfloat162float(gate[q_head * kHeadDim + d]));"
            );
        }
        let _ = writeln!(
            out,
            "        const int out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;"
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
        out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_global + logf(fmaxf(l_global, 1.0e-30f));\n\
             }}"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(out, "}}");
        [num_q_heads as u32, 1, split_kv as u32]
    } else if gqa_group_shared {
        let _ = writeln!(
            out,
            "    const int kv_head = static_cast<int>(blockIdx.x);\n\
             if (kv_head >= kNumKvHeads) return;\n\
             const int q_head_base = kv_head * kGqaRatio;\n\
             extern __shared__ float smem[];\n\
             float* q_smem = smem;\n\
             float* o_smem = q_smem + kGqaRatio * kHeadDim;\n\
             float* k_smem = o_smem + kGqaRatio * kHeadDim;\n\
             float* v_smem = k_smem + kHeadDim;\n\
             float* m_smem = v_smem + kHeadDim;\n\
             float* l_smem = m_smem + kGqaRatio;\n\
             for (int idx = tid; idx < kGqaRatio * kHeadDim; idx += static_cast<int>(blockDim.x)) {{\n\
                 const int g = idx / kHeadDim;\n\
                 const int d = idx - g * kHeadDim;\n\
                 q_smem[idx] = __bfloat162float(q[(q_head_base + g) * kHeadDim + d]);\n\
                 o_smem[idx] = 0.0f;\n\
             }}\n\
             if (tid < kGqaRatio) {{\n\
                 m_smem[tid] = -1.0e30f;\n\
                 l_smem[tid] = 0.0f;\n\
             }}\n\
             __syncthreads();\n\
             for (int i = i_begin; i < i_end; ++i) {{\n\
                 {phys_t_stmt}\n\
                 const size_t kv_base = (static_cast<size_t>(phys_t) * kNumKvHeads + static_cast<size_t>(kv_head)) * kHeadDim;\n\
                 const float k_sc = kv_scales ? kv_scales[static_cast<size_t>(phys_t) * kNumKvHeads + static_cast<size_t>(kv_head)] : 1.0f;\n\
                 for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                     k_smem[d] = siphon_dsl::load_kv_f32(k_cache, kv_base + static_cast<size_t>(d)) * k_sc;\n\
                     v_smem[d] = siphon_dsl::load_kv_f32(v_cache, kv_base + static_cast<size_t>(d)) * k_sc;\n\
                 }}\n\
                 __syncthreads();\n\
                 for (int g = warp_id; g < kGqaRatio; g += num_warps) {{\n\
                     float qk = 0.0f;\n\
                     for (int d = lane; d < kHeadDim; d += 32) {{\n\
                         qk = fmaf(q_smem[g * kHeadDim + d], k_smem[d], qk);\n\
                     }}\n\
                     qk = siphon_dsl::warp_reduce_sum(qk) * inv_sqrt_d;\n\
                     {softcap_stmt}\n\
                     const float m_old = m_smem[g];\n\
                     const float l_old = l_smem[g];\n\
                     const float m_new = fmaxf(m_old, qk);\n\
                     const float alpha = __expf(m_old - m_new);\n\
                     const float p = __expf(qk - m_new);\n\
                     for (int d = lane; d < kHeadDim; d += 32) {{\n\
                         o_smem[g * kHeadDim + d] = fmaf(p, v_smem[d], o_smem[g * kHeadDim + d] * alpha);\n\
                     }}\n\
                     if (lane == 0) {{\n\
                         m_smem[g] = m_new;\n\
                         l_smem[g] = l_old * alpha + p;\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
             for (int idx = tid; idx < kGqaRatio * kHeadDim; idx += static_cast<int>(blockDim.x)) {{\n\
                 const int g = idx / kHeadDim;\n\
                 const int d = idx - g * kHeadDim;\n\
                 const int q_head = q_head_base + g;\n\
                 const float l_g = l_smem[g];\n\
                 float val = (l_g > 0.0f) ? (o_smem[idx] / l_g) : 0.0f;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= siphon_dsl::sigmoidf_fast(__bfloat162float(gate[q_head * kHeadDim + d]));"
            );
        }
        let _ = writeln!(
            out,
            "        const int out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;"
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
        out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid < kGqaRatio) {{\n\
                 const int q_head = q_head_base + tid;\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_smem[tid] + logf(fmaxf(l_smem[tid], 1.0e-30f));\n\
             }}"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(out, "}}");
        [num_kv_heads as u32, 1, split_kv as u32]
    } else {
        let _ = writeln!(
            out,
            "    const int q_head = static_cast<int>(blockIdx.x);\n\
             if (q_head >= kNumQHeads) return;\n\
             const int kv_head = q_head / kGqaRatio;\n\
             extern __shared__ float smem[];\n\
             float* q_smem = smem;\n\
             float* o_smem = q_smem + kHeadDim;\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 q_smem[d] = __bfloat162float(q[q_head * kHeadDim + d]);\n\
                 o_smem[d] = 0.0f;\n\
             }}\n\
             __syncthreads();\n\
             float m_i = -1.0e30f;\n\
             float l_i = 0.0f;\n\
             for (int i = i_begin; i < i_end; ++i) {{\n\
                 {phys_t_stmt}\n\
                 const size_t kv_base = (static_cast<size_t>(phys_t) * kNumKvHeads + static_cast<size_t>(kv_head)) * kHeadDim;\n\
                 const float k_sc = kv_scales ? kv_scales[static_cast<size_t>(phys_t) * kNumKvHeads + static_cast<size_t>(kv_head)] : 1.0f;\n\
                 float qk = 0.0f;\n\
                 for (int d = lane; d < kHeadDim; d += 32) {{\n\
                     qk = fmaf(q_smem[d], siphon_dsl::load_kv_f32(k_cache, kv_base + static_cast<size_t>(d)) * k_sc, qk);\n\
                 }}\n\
                 qk = siphon_dsl::warp_reduce_sum(qk) * inv_sqrt_d;\n\
                 {softcap_stmt}\n\
                 const float m_new = fmaxf(m_i, qk);\n\
                 const float alpha = __expf(m_i - m_new);\n\
                 const float p = __expf(qk - m_new);\n\
                 l_i = l_i * alpha + p;\n\
                 for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                     const float vv = siphon_dsl::load_kv_f32(v_cache, kv_base + static_cast<size_t>(d)) * k_sc;\n\
                     o_smem[d] = fmaf(p, vv, o_smem[d] * alpha);\n\
                 }}\n\
                 m_i = m_new;\n\
             }}\n\
             __syncthreads();\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 const int out_idx = (split_id * kNumQHeads + q_head) * kHeadDim + d;\n\
                 float val = (l_i > 0.0f) ? (o_smem[d] / l_i) : 0.0f;"
        );
        if output_gate {
            let _ = writeln!(
                out,
                "        val *= siphon_dsl::sigmoidf_fast(__bfloat162float(gate[q_head * kHeadDim + d]));"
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
        out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_i + logf(fmaxf(l_i, 1.0e-30f));\n\
             }}"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(out, "}}");
        [num_q_heads as u32, 1, split_kv as u32]
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::AttentionSplitReduce fields and emits both Qwen 4 64-split gated and generic split-KV reducers."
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
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let out_ty = out_enc.cuda_storage_type();
    if output_gate && split_kv == 64 && head_dim == 256 && out_enc == QuantEncoding::Bf16 {
        // Exact-ABI Qwen 4 64-split QSA deterministic ascending-split warp-shuffle reduction +
        // sigmoid output gate (`(part_m, part_l, part_o, gate, attn_out, rows, num_q_heads)`).
        let params = [
            ptr_param("float", "part_m", ArgRole::ActivationIn, true, pdl_enabled),
            ptr_param("float", "part_l", ArgRole::ActivationIn, true, pdl_enabled),
            ptr_param("float", "part_o", ArgRole::ActivationIn, true, pdl_enabled),
            ptr_param(
                "__nv_bfloat16",
                "gate",
                ArgRole::ActivationIn,
                true,
                pdl_enabled,
            ),
            ptr_param(
                "__nv_bfloat16",
                "attn_out",
                ArgRole::Output,
                false,
                pdl_enabled,
            ),
            "int rows".to_owned(),
            "int num_q_heads".to_owned(),
        ];
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
            cluster_attr(sched, is_sm89),
            launch_bounds_attr(sched),
            params.join(",\n    ")
        );
        if pdl_enabled {
            let _ = writeln!(
                out,
                "    siphon_dsl::pdl_wait();\n    siphon_dsl::pdl_trigger();"
            );
        }
        let _ = writeln!(
            out,
            "    const int r = static_cast<int>(blockIdx.x);\n\
             const int qh = static_cast<int>(blockIdx.y);\n\
             const int dtile = static_cast<int>(blockIdx.z);\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             if (r >= rows || qh >= num_q_heads || dtile >= 8 || tid >= 32) return;\n\
             \n\
             const float flt_max = __int_as_float(0x7f7fffff);\n\
             const uint64_t head_idx = static_cast<uint64_t>(r) * num_q_heads + qh;\n\
             const uint64_t ml_base = head_idx * 64;\n\
             const float m0 = part_m[ml_base + tid];\n\
             const float l0 = part_l[ml_base + tid];\n\
             const float m1 = part_m[ml_base + 32 + tid];\n\
             const float l1 = part_l[ml_base + 32 + tid];\n\
             const bool a0 = l0 > 0.0f;\n\
             const bool a1 = l1 > 0.0f;\n\
             const uint32_t mask0 = __ballot_sync(0xffffffffu, a0);\n\
             const uint32_t mask1 = __ballot_sync(0xffffffffu, a1);\n\
             \n\
             const float m_all = fmaxf(siphon_dsl::warp_reduce_max(a0 ? m0 : -flt_max),\n\
                                       siphon_dsl::warp_reduce_max(a1 ? m1 : -flt_max));\n\
             const float w0 = a0 ? exp2f(m0 - m_all) : 0.0f;\n\
             const float w1 = a1 ? exp2f(m1 - m_all) : 0.0f;\n\
             const float l_all = siphon_dsl::warp_reduce_sum(l0 * w0) + siphon_dsl::warp_reduce_sum(l1 * w1);\n\
             const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;\n\
             \n\
             const int d = dtile * 32 + tid;\n\
             const float* po = part_o + ml_base * 256 + d;\n\
             float o_all = 0.0f;\n\
             if (mask0 == 0xffffffffu && mask1 == 0xffffffffu) {{\n\
             #pragma unroll\n\
                 for (int s = 0; s < 32; s += 8) {{\n\
                     const float v0 = po[(s + 0) * 256];\n\
                     const float v1 = po[(s + 1) * 256];\n\
                     const float v2 = po[(s + 2) * 256];\n\
                     const float v3 = po[(s + 3) * 256];\n\
                     const float v4 = po[(s + 4) * 256];\n\
                     const float v5 = po[(s + 5) * 256];\n\
                     const float v6 = po[(s + 6) * 256];\n\
                     const float v7 = po[(s + 7) * 256];\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w0, s + 0), v0, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w0, s + 1), v1, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w0, s + 2), v2, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w0, s + 3), v3, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w0, s + 4), v4, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w0, s + 5), v5, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w0, s + 6), v6, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w0, s + 7), v7, o_all);\n\
                 }}\n\
             #pragma unroll\n\
                 for (int s = 0; s < 32; s += 8) {{\n\
                     const float v0 = po[(32 + s + 0) * 256];\n\
                     const float v1 = po[(32 + s + 1) * 256];\n\
                     const float v2 = po[(32 + s + 2) * 256];\n\
                     const float v3 = po[(32 + s + 3) * 256];\n\
                     const float v4 = po[(32 + s + 4) * 256];\n\
                     const float v5 = po[(32 + s + 5) * 256];\n\
                     const float v6 = po[(32 + s + 6) * 256];\n\
                     const float v7 = po[(32 + s + 7) * 256];\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w1, s + 0), v0, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w1, s + 1), v1, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w1, s + 2), v2, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w1, s + 3), v3, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w1, s + 4), v4, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w1, s + 5), v5, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w1, s + 6), v6, o_all);\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w1, s + 7), v7, o_all);\n\
                 }}\n\
             }} else if (mask1 == 0u && mask0 == 1u) {{\n\
                 o_all = fmaf(__shfl_sync(0xffffffffu, w0, 0), po[0], 0.0f);\n\
             }} else {{\n\
                 uint32_t m_lo = mask0;\n\
                 while (m_lo != 0u) {{\n\
                     const int s = __ffs(static_cast<int>(m_lo)) - 1;\n\
                     m_lo &= m_lo - 1u;\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w0, s), po[s * 256], o_all);\n\
                 }}\n\
                 uint32_t m_hi = mask1;\n\
                 while (m_hi != 0u) {{\n\
                     const int s = __ffs(static_cast<int>(m_hi)) - 1;\n\
                     m_hi &= m_hi - 1u;\n\
                     o_all = fmaf(__shfl_sync(0xffffffffu, w1, s), po[(32 + s) * 256], o_all);\n\
                 }}\n\
             }}\n\
             \n\
             const uint64_t q_off = head_idx * 256 + d;\n\
             attn_out[q_off] =\n\
                 siphon_dsl::f32_to_bf16((o_all * inv_l) * siphon_dsl::sigmoidf_fast(siphon_dsl::bf16_to_f32(gate[q_off])));\n\
             }}"
        );
        return [1, num_q_heads as u32, 8];
    }
    let params = [
        ptr_param("float", "out_partial", ArgRole::Scratch, true, pdl_enabled),
        ptr_param("float", "lse_partial", ArgRole::Scratch, true, pdl_enabled),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
        "int num_splits".to_owned(),
        "int pdl_active".to_owned(),
    ];
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kHeadDim = {head_dim};\n\
         constexpr int kNumQHeads = {num_q_heads};\n\
         constexpr int kMaxSplits = {split_kv};\n\
         const int q_head = static_cast<int>(blockIdx.x);\n\
         if (q_head >= kNumQHeads) return;\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int splits = (num_splits > 0) ? num_splits : kMaxSplits;"
    );
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }
    let _ = writeln!(
        out,
        "    __shared__ float w_smem[64];\n\
         __shared__ float s_inv_sum;\n\
         __shared__ float s_m_max;\n\
         if (tid == 0) {{\n\
             float m_max = -1.0e30f;\n\
             for (int s = 0; s < splits; ++s) {{\n\
                 m_max = fmaxf(m_max, lse_partial[s * kNumQHeads + q_head]);\n\
             }}\n\
             float sum_exp = 0.0f;\n\
             for (int s = 0; s < splits; ++s) {{\n\
                 const float w = __expf(lse_partial[s * kNumQHeads + q_head] - m_max);\n\
                 if (s < 64) w_smem[s] = w;\n\
                 sum_exp += w;\n\
             }}\n\
             const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;\n\
             if (splits <= 64) {{\n\
                 for (int s = 0; s < splits; ++s) w_smem[s] *= inv_sum;\n\
             }}\n\
             s_inv_sum = inv_sum;\n\
             s_m_max = m_max;\n\
         }}\n\
         __syncthreads();\n\
         const float inv_sum = s_inv_sum;\n\
         const float m_max = s_m_max;\n\
         for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
             float val = 0.0f;\n\
             if (splits <= 64) {{\n\
                 for (int s = 0; s < splits; ++s) {{\n\
                     val = fmaf(w_smem[s], out_partial[(s * kNumQHeads + q_head) * kHeadDim + d], val);\n\
                 }}\n\
             }} else {{\n\
                 for (int s = 0; s < splits; ++s) {{\n\
                     const float w = __expf(lse_partial[s * kNumQHeads + q_head] - m_max) * inv_sum;\n\
                     val = fmaf(w, out_partial[(s * kNumQHeads + q_head) * kHeadDim + d], val);\n\
                 }}\n\
             }}\n\
             const int out_idx = q_head * kHeadDim + d;"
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
    out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}");
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");
    [num_q_heads as u32, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "Emits FlashAttention-2 Tensor Core m16n8k16 tiled prefill and fallback CUDA kernels."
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
    save_lse: bool,
    out_enc: Option<QuantEncoding>,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let threads = sched.block_threads as usize;
    let num_warps = (threads / 32).max(1);
    let use_fa2_reg =
        (head_dim == 64 || head_dim == 128) && threads >= 128 && threads.is_multiple_of(32);
    let use_flash = head_dim.is_multiple_of(16)
        && head_dim <= 256
        && threads >= 128
        && threads.is_multiple_of(32);

    let effective_out_enc = out_enc.or(req.quantize_out).unwrap_or(QuantEncoding::F32);
    let out_ty = effective_out_enc.cuda_storage_type();
    let mut params = vec![
        ptr_param(
            "__nv_bfloat16",
            "q",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "__nv_bfloat16",
            "k",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "__nv_bfloat16",
            "v",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled),
    ];
    if save_lse {
        params.push(ptr_param(
            "float",
            "lse",
            ArgRole::Output,
            false,
            pdl_enabled,
        ));
    }
    params.push("int seq_q".to_owned());
    params.push("int seq_kv".to_owned());
    params.push("int q_offset".to_owned());
    params.push("float inv_sqrt_d".to_owned());
    params.push("int pdl_active".to_owned());
    let fa2_lb_attr = if use_fa2_reg
        && threads >= 256
        && head_dim == 128
        && sched.occupancy.min_blocks_per_sm >= 2
    {
        format!("__launch_bounds__({threads}, 1)")
    } else {
        launch_bounds_attr(sched)
    };
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        fa2_lb_attr,
        params.join(",\n    ")
    );

    let softcap_stmt = if let Some(cap) = logit_softcap {
        format!("qk = {cap:?}f * tanhf(qk / {cap:?}f);")
    } else {
        String::new()
    };

    if use_fa2_reg {
        let active_warps: usize = if threads >= 256 { 8 } else { 4 };
        let br: usize = active_warps * 16;
        let bc: usize = 64;
        let smem_bytes = (br + 2 * bc) * head_dim * 2;
        let use_dyn_smem = smem_bytes > 49_152;
        let chunks_d = head_dim / 8;
        let d_tiles = head_dim / 8;
        let causal_lit = if causal { "true" } else { "false" };
        let kv_block_end_expr = if causal {
            "((q_offset + ((q0 + kBr < seq_q) ? (q0 + kBr) : seq_q) < seq_kv) ? (q_offset + ((q0 + kBr < seq_q) ? (q0 + kBr) : seq_q)) : seq_kv)"
        } else {
            "seq_kv"
        };
        let kv_block_start_expr = if let Some(win) = sliding_window {
            format!("(((q_offset + q0 + 1) > {win}) ? (q_offset + q0 + 1 - {win}) : 0)")
        } else {
            "0".to_owned()
        };
        let valid_cond_expr = match (causal, sliding_window) {
            (true, Some(win)) => format!(
                "(qp < seq_q) && (kv_pos < seq_kv) && (kv_pos <= q_offset + qp) && (kv_pos + {win} > q_offset + qp)"
            ),
            (true, None) => {
                "(qp < seq_q) && (kv_pos < seq_kv) && (kv_pos <= q_offset + qp)".to_owned()
            }
            (false, Some(win)) => {
                format!("(qp < seq_q) && (kv_pos < seq_kv) && (kv_pos + {win} > seq_kv)")
            }
            (false, None) => "(qp < seq_q) && (kv_pos < seq_kv)".to_owned(),
        };
        let softcap_log2_stmt = if let Some(cap) = logit_softcap {
            format!("s = ({cap:?}f * tanhf((s * inv_sqrt_d) / {cap:?}f)) * kLog2E;")
        } else {
            "s = s * scale_log2;".to_owned()
        };
        let mask_check_expr = match (causal, sliding_window) {
            (true, Some(win)) => format!(
                "(kv0 + kBc > kv_block_end) || (kv0 + kBc > q_offset + q0 + warp_q0) || (kv0 < q_offset + q0 + warp_q0 + 16 - {win})"
            ),
            (true, None) => {
                "(kv0 + kBc > kv_block_end) || (kv0 + kBc > q_offset + q0 + warp_q0)".to_owned()
            }
            (false, Some(win)) => format!("(kv0 + kBc > kv_block_end) || (kv0 + {win} <= seq_kv)"),
            (false, None) => "(kv0 + kBc > kv_block_end)".to_owned(),
        };

        let softmax_block = if let Some(cap) = logit_softcap {
            format!(
                "                     const bool need_mask = {mask_check_expr};\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int qp = q0 + warp_q0 + row_in_warp0 + ri * 8;\n\
                         float m_tile = -1.0e30f;\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < 8; ++ni) {{\n\
                             #pragma unroll\n\
                             for (int ci = 0; ci < 2; ++ci) {{\n\
                                 float s = s_acc[ni][ri * 2 + ci];\n\
                                 if (need_mask) {{\n\
                                     const int kv_pos = kv0 + ni * 8 + col_in_tile0 + ci;\n\
                                     const bool valid = {valid_cond_expr};\n\
                                     s = valid ? (({cap:?}f * tanhf((s * inv_sqrt_d) / {cap:?}f)) * kLog2E) : -1.0e30f;\n\
                                 }} else {{\n\
                                     s = ({cap:?}f * tanhf((s * inv_sqrt_d) / {cap:?}f)) * kLog2E;\n\
                                 }}\n\
                                 s_acc[ni][ri * 2 + ci] = s;\n\
                                 m_tile = fmaxf(m_tile, s);\n\
                             }}\n\
                         }}\n\
                         m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 1));\n\
                         m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 2));\n\
                         const bool has_valid = (m_tile > -1.0e29f);\n\
                         const float m_new = has_valid ? fmaxf(m_row[ri], m_tile) : m_row[ri];\n\
                         const float alpha = (has_valid && l_row[ri] > 0.0f) ? siphon_dsl::ex2_approx_ftz(m_row[ri] - m_new) : 1.0f;\n\
                         if (has_valid) {{\n\
                             #pragma unroll\n\
                             for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                                 o_acc[dt][ri * 2] *= alpha;\n\
                                 o_acc[dt][ri * 2 + 1] *= alpha;\n\
                             }}\n\
                         }}\n\
                         const float m_sub = has_valid ? m_new : 0.0f;\n\
                         float l_tile = 0.0f;\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < 8; ++ni) {{\n\
                             const float p0 = siphon_dsl::ex2_approx_ftz(s_acc[ni][ri * 2] - m_sub);\n\
                             const float p1 = siphon_dsl::ex2_approx_ftz(s_acc[ni][ri * 2 + 1] - m_sub);\n\
                             s_acc[ni][ri * 2] = p0;\n\
                             s_acc[ni][ri * 2 + 1] = p1;\n\
                             l_tile += p0 + p1;\n\
                         }}\n\
                         l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 1);\n\
                         l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 2);\n\
                         if (has_valid) {{\n\
                             l_row[ri] = l_row[ri] * alpha + l_tile;\n\
                             m_row[ri] = m_new;\n\
                         }}\n\
                     }}"
            )
        } else {
            format!(
                "                     const bool need_mask = {mask_check_expr};\n\
                     // Branchless sm_89 softmax: fuse scale_log2 + -m_new into 1 FFMA + 1 MUFU.EX2 (0 branches on ex2).\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         float m_tile = -1.0e30f;\n\
                         if (need_mask) {{\n\
                             const int qp = q0 + warp_q0 + row_in_warp0 + ri * 8;\n\
                             #pragma unroll\n\
                             for (int ni = 0; ni < 8; ++ni) {{\n\
                                 #pragma unroll\n\
                                 for (int ci = 0; ci < 2; ++ci) {{\n\
                                     const int kv_pos = kv0 + ni * 8 + col_in_tile0 + ci;\n\
                                     const bool valid = {valid_cond_expr};\n\
                                     const float s = valid ? s_acc[ni][ri * 2 + ci] : -1.0e30f;\n\
                                     s_acc[ni][ri * 2 + ci] = s;\n\
                                     m_tile = fmaxf(m_tile, s);\n\
                                 }}\n\
                             }}\n\
                         }} else {{\n\
                             #pragma unroll\n\
                             for (int ni = 0; ni < 8; ++ni) {{\n\
                                 m_tile = fmaxf(m_tile, fmaxf(s_acc[ni][ri * 2], s_acc[ni][ri * 2 + 1]));\n\
                             }}\n\
                         }}\n\
                         m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 1));\n\
                         m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 2));\n\
                         const bool has_valid = (m_tile > -1.0e29f);\n\
                         const float m_new = has_valid ? fmaxf(m_row[ri], m_tile) : m_row[ri];\n\
                         const float alpha = (has_valid && l_row[ri] > 0.0f) ? siphon_dsl::ex2_approx_ftz((m_row[ri] - m_new) * scale_log2) : 1.0f;\n\
                         if (has_valid) {{\n\
                             #pragma unroll\n\
                             for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                                 o_acc[dt][ri * 2] *= alpha;\n\
                                 o_acc[dt][ri * 2 + 1] *= alpha;\n\
                             }}\n\
                         }}\n\
                         const float m_new_scaled = has_valid ? (-m_new * scale_log2) : 0.0f;\n\
                         float l_tile = 0.0f;\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < 8; ++ni) {{\n\
                             const float p0 = siphon_dsl::ex2_approx_ftz(fmaf(s_acc[ni][ri * 2],     scale_log2, m_new_scaled));\n\
                             const float p1 = siphon_dsl::ex2_approx_ftz(fmaf(s_acc[ni][ri * 2 + 1], scale_log2, m_new_scaled));\n\
                             s_acc[ni][ri * 2] = p0;\n\
                             s_acc[ni][ri * 2 + 1] = p1;\n\
                             l_tile += p0 + p1;\n\
                         }}\n\
                         l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 1);\n\
                         l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 2);\n\
                         if (has_valid) {{\n\
                             l_row[ri] = l_row[ri] * alpha + l_tile;\n\
                             m_row[ri] = m_new;\n\
                         }}\n\
                     }}"
            )
        };
        let _ = softcap_log2_stmt;
        let smem_decl = if use_dyn_smem {
            "extern __shared__ __align__(128) uint16_t dyn_smem[];\n\
             uint16_t* q_smem = dyn_smem;\n\
             uint16_t* k_smem = q_smem + kBr * kHeadDim;\n\
             uint16_t* v_smem = k_smem + kBc * kHeadDim;"
        } else {
            "__shared__ alignas(128) uint16_t q_smem[kBr * kHeadDim];\n\
             __shared__ alignas(128) uint16_t k_smem[kBc * kHeadDim];\n\
             __shared__ alignas(128) uint16_t v_smem[kBc * kHeadDim];"
        };
        let _ = writeln!(
            out,
            "    // Register-resident FlashAttention-2 Tensor Core (Br={br}, Bc={bc}, {active_warps} warps, ldmatrix.x4/.trans, overlapped cp.async16, smem={smem_bytes}B).\n\
             // Zero s_smem / p_smem / o_smem / V^T transpose; LPT causal wave order; dispatch grid: [kNumQHeads, ceil(seq_q / {br}), batch].\n\
             constexpr bool kCausal = {causal_lit};\n\
             constexpr int kHeadDim = {head_dim};\n\
             constexpr int kChunksD = {chunks_d};\n\
             constexpr int kDTiles = {d_tiles};\n\
             constexpr int kNumQHeads = {num_q_heads};\n\
             constexpr int kNumKvHeads = {num_kv_heads};\n\
             constexpr int kGqaRatio = kNumQHeads / kNumKvHeads;\n\
             constexpr int kBr = {br};\n\
             constexpr int kBc = {bc};\n\
             constexpr int kActiveWarps = {active_warps};\n\
             constexpr int kBlockThreads = {threads};\n\
             constexpr float kLog2E = 1.4426950408889634f;\n\
             const int q_head = static_cast<int>(blockIdx.x);\n\
             const int q_blk = kCausal ? (static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y)) : static_cast<int>(blockIdx.y);\n\
             const int q0 = q_blk * kBr;\n\
             const int batch_idx = static_cast<int>(blockIdx.z);\n\
             if (q_head >= kNumQHeads || q0 >= seq_q) return;\n\
             const size_t q_batch_off = static_cast<size_t>(batch_idx) * static_cast<size_t>(seq_q) * kNumQHeads * kHeadDim;\n\
             const size_t kv_batch_off = static_cast<size_t>(batch_idx) * static_cast<size_t>(seq_kv) * kNumKvHeads * kHeadDim;\n\
             const int kv_head = q_head / kGqaRatio;\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             const int warp = tid >> 5;\n\
             const int lane = tid & 31;\n\
             const int warp_q0 = warp * 16;\n\
             const float scale_log2 = inv_sqrt_d * kLog2E;\n\
             (void)scale_log2;"
        );
        if pdl_enabled {
            let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
        } else {
            let _ = writeln!(out, "    (void)pdl_active;");
        }
        let _ = writeln!(
            out,
            "    {smem_decl}\n\
             const uint32_t q_base = siphon_dsl::smem_addr(q_smem);\n\
             const uint32_t k_base = siphon_dsl::smem_addr(k_smem);\n\
             const uint32_t v_base = siphon_dsl::smem_addr(v_smem);\n\
             auto pack_bf16x2 = [](float a, float b) -> uint32_t {{\n\
                 const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);\n\
                 return *reinterpret_cast<const uint32_t*>(&p);\n\
             }};\n\
             auto load_q = [&]() {{\n\
                 constexpr int kTotalVecs = (kBr * kHeadDim) / 8;\n\
                 #pragma unroll\n\
                 for (int v = tid; v < kTotalVecs; v += kBlockThreads) {{\n\
                     const int r = v / kChunksD;\n\
                     const int d8 = v % kChunksD;\n\
                     const int sd8 = d8 ^ (r & 7);\n\
                     const int qp = q0 + r;\n\
                     uint16_t* dst = &q_smem[(r * kChunksD + sd8) * 8];\n\
                     if (qp < seq_q) {{\n\
                         const uint16_t* src = reinterpret_cast<const uint16_t*>(q) + q_batch_off + (static_cast<size_t>(qp) * kNumQHeads + q_head) * kHeadDim + d8 * 8;\n\
                         siphon_dsl::cp_async16_cg_smem(q_base + static_cast<uint32_t>((r * kChunksD + sd8) * 16), src);\n\
                     }} else {{\n\
                         *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);\n\
                     }}\n\
                 }}\n\
                 siphon_dsl::cp_async_commit();\n\
             }};\n\
             const int kv_block_start = {kv_block_start_expr};\n\
             const int kv_block_end = {kv_block_end_expr};\n\
             auto issue_kv = [&](uint16_t* smem_dst, uint32_t smem_base, const __nv_bfloat16* gmem_ptr, int kv0) {{\n\
                 constexpr int kTotalVecs = (kBc * kHeadDim) / 8;\n\
                 const bool full_kv = (kv0 + kBc <= kv_block_end);\n\
                 if (full_kv) {{\n\
                     #pragma unroll\n\
                     for (int v = tid; v < kTotalVecs; v += kBlockThreads) {{\n\
                         const int r = v / kChunksD;\n\
                         const int d8 = v % kChunksD;\n\
                         const int sd8 = d8 ^ (r & 7);\n\
                         const uint16_t* src = reinterpret_cast<const uint16_t*>(gmem_ptr) + kv_batch_off + (static_cast<size_t>(kv0 + r) * kNumKvHeads + kv_head) * kHeadDim + d8 * 8;\n\
                         siphon_dsl::cp_async16_cg_smem(smem_base + static_cast<uint32_t>((r * kChunksD + sd8) * 16), src);\n\
                     }}\n\
                 }} else {{\n\
                     #pragma unroll\n\
                     for (int v = tid; v < kTotalVecs; v += kBlockThreads) {{\n\
                         const int r = v / kChunksD;\n\
                         const int d8 = v % kChunksD;\n\
                         const int sd8 = d8 ^ (r & 7);\n\
                         if (kv0 + r < kv_block_end) {{\n\
                             const uint16_t* src = reinterpret_cast<const uint16_t*>(gmem_ptr) + kv_batch_off + (static_cast<size_t>(kv0 + r) * kNumKvHeads + kv_head) * kHeadDim + d8 * 8;\n\
                             siphon_dsl::cp_async16_cg_smem(smem_base + static_cast<uint32_t>((r * kChunksD + sd8) * 16), src);\n\
                         }} else {{\n\
                             *reinterpret_cast<uint4*>(&smem_dst[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 siphon_dsl::cp_async_commit();\n\
             }};\n\
             load_q();\n\
             if (kv_block_start < kv_block_end) {{\n\
                 issue_kv(k_smem, k_base, k, kv_block_start);\n\
             }}\n\
             float o_acc[kDTiles][4];\n\
             #pragma unroll\n\
             for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                 o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;\n\
             }}\n\
             float m_row[2] = {{-1.0e30f, -1.0e30f}};\n\
             float l_row[2] = {{0.0f, 0.0f}};\n\
             const int qr_lane = warp_q0 + (lane & 15);\n\
             const int qd8_lane = lane >> 4;\n\
             const int kr_lane4 = ((lane >> 4) * 8) + (lane & 7);\n\
             const int kd8_lane = (lane >> 3) & 1;\n\
             const int vr_lane = lane & 15;\n\
             const int vd8_lane = lane >> 4;\n\
             const int row_in_warp0 = lane >> 2;\n\
             const int col_in_tile0 = (lane & 3) * 2;\n\
             const uint32_t q_ld_base = q_base + static_cast<uint32_t>((qr_lane * kChunksD + (qd8_lane ^ (qr_lane & 7))) * 16);\n\
             uint32_t k_ld_base[4];\n\
             #pragma unroll\n\
             for (int bi = 0; bi < 4; ++bi) {{\n\
                 const int kr = bi * 16 + kr_lane4;\n\
                 k_ld_base[bi] = k_base + static_cast<uint32_t>((kr * kChunksD + (kd8_lane ^ (kr & 7))) * 16);\n\
             }}\n\
             uint32_t v_ld_base[kDTiles / 2];\n\
             #pragma unroll\n\
             for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {{\n\
                 const int d8 = dbi * 2 + vd8_lane;\n\
                 v_ld_base[dbi] = v_base + static_cast<uint32_t>((vr_lane * kChunksD + (d8 ^ (vr_lane & 7))) * 16);\n\
             }}\n\
             for (int kv0 = kv_block_start; kv0 < kv_block_end; kv0 += kBc) {{\n\
                 siphon_dsl::cp_async_wait<0>();\n\
                 __syncthreads();\n\
                 // Overlap V[kv0] cp.async load with S = Q @ K[kv0]^T + register softmax.\n\
                 issue_kv(v_smem, v_base, v, kv0);\n\
                 uint32_t p_frag[4][4];\n\
                 if (warp < kActiveWarps) {{\n\
                     float s_acc[8][4];\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < 8; ++ni) {{\n\
                         s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int ks = 0; ks < kHeadDim / 16; ++ks) {{\n\
                         const uint32_t k_xor = static_cast<uint32_t>((ks & 3) * 32) + static_cast<uint32_t>((ks >> 2) * 128);\n\
                         uint32_t qa[4];\n\
                         siphon_dsl::ldmatrix_x4_smem(qa, (q_ld_base + static_cast<uint32_t>((ks >> 2) * 128)) ^ static_cast<uint32_t>((ks & 3) * 32));\n\
                         #pragma unroll\n\
                         for (int bi = 0; bi < 4; ++bi) {{\n\
                             uint32_t kb4[4];\n\
                             siphon_dsl::ldmatrix_x4_smem(kb4, (k_ld_base[bi] + static_cast<uint32_t>((ks >> 2) * 128)) ^ static_cast<uint32_t>((ks & 3) * 32));\n\
                             siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2],     qa[0], qa[1], qa[2], qa[3], kb4[0], kb4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2 + 1], qa[0], qa[1], qa[2], qa[3], kb4[2], kb4[3]);\n\
                         }}\n\
                         (void)k_xor;\n\
                     }}\n\
{softmax_block}\n\
                     #pragma unroll\n\
                     for (int kp = 0; kp < 4; ++kp) {{\n\
                         p_frag[kp][0] = pack_bf16x2(s_acc[kp * 2][0], s_acc[kp * 2][1]);\n\
                         p_frag[kp][1] = pack_bf16x2(s_acc[kp * 2][2], s_acc[kp * 2][3]);\n\
                         p_frag[kp][2] = pack_bf16x2(s_acc[kp * 2 + 1][0], s_acc[kp * 2 + 1][1]);\n\
                         p_frag[kp][3] = pack_bf16x2(s_acc[kp * 2 + 1][2], s_acc[kp * 2 + 1][3]);\n\
                     }}\n\
                 }}\n\
                 siphon_dsl::cp_async_wait<0>();\n\
                 __syncthreads();\n\
                 // Overlap next K[kv0 + kBc] cp.async load with O += P @ V[kv0].\n\
                 if (kv0 + kBc < kv_block_end) {{\n\
                     issue_kv(k_smem, k_base, k, kv0 + kBc);\n\
                 }}\n\
                 if (warp < kActiveWarps) {{\n\
                     #pragma unroll\n\
                     for (int kp = 0; kp < 4; ++kp) {{\n\
                         const uint32_t v_row_off = static_cast<uint32_t>(kp * 16 * kHeadDim * 2);\n\
                         #pragma unroll\n\
                         for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {{\n\
                             uint32_t vb4[4];\n\
                             siphon_dsl::ldmatrix_x4_trans_smem(vb4, v_ld_base[dbi] + v_row_off);\n\
                             siphon_dsl::mma_bf16_m16n8k16(o_acc[dbi * 2],     p_frag[kp][0], p_frag[kp][1], p_frag[kp][2], p_frag[kp][3], vb4[0], vb4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(o_acc[dbi * 2 + 1], p_frag[kp][0], p_frag[kp][1], p_frag[kp][2], p_frag[kp][3], vb4[2], vb4[3]);\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n\
             if (warp < kActiveWarps) {{\n\
                 #pragma unroll\n\
                 for (int ri = 0; ri < 2; ++ri) {{\n\
                     const int qp = q0 + warp_q0 + row_in_warp0 + ri * 8;\n\
                     if (qp >= seq_q) continue;\n\
                     const float inv_l = (l_row[ri] > 0.0f) ? (1.0f / l_row[ri]) : 0.0f;\n\
                     const size_t row_off = q_batch_off + (static_cast<size_t>(qp) * kNumQHeads + q_head) * kHeadDim;"
        );
        let fast_bf16_out = effective_out_enc == QuantEncoding::Bf16
            && (program.epilogue.is_empty()
                || (program.epilogue.len() == 1 && req.quantize_out == Some(QuantEncoding::Bf16)));
        let fast_half_out = effective_out_enc == QuantEncoding::F16
            && (program.epilogue.is_empty()
                || (program.epilogue.len() == 1 && req.quantize_out == Some(QuantEncoding::F16)));
        let fast_f32_out = effective_out_enc == QuantEncoding::F32 && program.epilogue.is_empty();
        if fast_bf16_out {
            let _ = writeln!(
                out,
                "                     #pragma unroll\n\
                     for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                         const int d0 = dt * 8 + col_in_tile0;\n\
                         *reinterpret_cast<__nv_bfloat162*>(&out[row_off + d0]) = __floats2bfloat162_rn(\n\
                             o_acc[dt][ri * 2] * inv_l, o_acc[dt][ri * 2 + 1] * inv_l);\n\
                     }}"
            );
        } else if fast_half_out {
            let _ = writeln!(
                out,
                "                     #pragma unroll\n\
                     for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                         const int d0 = dt * 8 + col_in_tile0;\n\
                         *reinterpret_cast<__half2*>(&out[row_off + d0]) = __floats2half2_rn(\n\
                             o_acc[dt][ri * 2] * inv_l, o_acc[dt][ri * 2 + 1] * inv_l);\n\
                     }}"
            );
        } else if fast_f32_out {
            let _ = writeln!(
                out,
                "                     #pragma unroll\n\
                     for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                         const int d0 = dt * 8 + col_in_tile0;\n\
                         *reinterpret_cast<float2*>(&out[row_off + d0]) = make_float2(\n\
                             o_acc[dt][ri * 2] * inv_l, o_acc[dt][ri * 2 + 1] * inv_l);\n\
                     }}"
            );
        } else {
            let _ = writeln!(
                out,
                "                     #pragma unroll\n\
                     for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                         const int d0 = dt * 8 + col_in_tile0;\n\
                         #pragma unroll\n\
                         for (int ci = 0; ci < 2; ++ci) {{\n\
                             float val = o_acc[dt][ri * 2 + ci] * inv_l;\n\
                             const size_t out_idx = row_off + d0 + ci;"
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
                default_out_enc: effective_out_enc,
                indent: "                            ",
            };
            out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
            let _ = writeln!(out, "                        }}\n                    }}");
        }
        let lse_store_fa2 = if save_lse {
            if logit_softcap.is_some() {
                "                     if (lse != nullptr && (lane & 3) == 0) {\n\
                         const float lse_v = (l_row[ri] > 0.0f) ? ((m_row[ri] + log2f(l_row[ri])) * 0.6931471805599453f) : -1.0e30f;\n\
                         lse[(static_cast<size_t>(batch_idx) * kNumQHeads + q_head) * seq_q + qp] = lse_v;\n\
                     }\n"
            } else {
                "                     if (lse != nullptr && (lane & 3) == 0) {\n\
                         const float lse_v = (l_row[ri] > 0.0f) ? (m_row[ri] * inv_sqrt_d + logf(l_row[ri])) : -1.0e30f;\n\
                         lse[(static_cast<size_t>(batch_idx) * kNumQHeads + q_head) * seq_q + qp] = lse_v;\n\
                     }\n"
            }
        } else {
            ""
        };
        let _ = writeln!(out, "{lse_store_fa2}                }}\n            }}");
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(out, "}}");
        return [
            num_q_heads as u32,
            sched.tile_m.div_ceil(br as u32).max(1),
            1,
        ];
    }

    if use_flash {
        let br: usize = 16;
        let bc: usize = 32;
        let pad_d = head_dim + 8;
        let bc_tiles = bc / 8;
        let d_tiles = head_dim / 8;
        let kv_block_end_expr = if causal {
            "((q_offset + ((q0 + kBr < seq_q) ? (q0 + kBr) : seq_q) < seq_kv) ? (q_offset + ((q0 + kBr < seq_q) ? (q0 + kBr) : seq_q)) : seq_kv)"
        } else {
            "seq_kv"
        };
        let kv_block_start_expr = if let Some(win) = sliding_window {
            format!("(((q_offset + q0 + 1) > {win}) ? (q_offset + q0 + 1 - {win}) : 0)")
        } else {
            "0".to_owned()
        };
        let valid_cond = match (causal, sliding_window) {
            (true, Some(win)) => format!(
                "(q_pos < seq_q) && (kv_pos < seq_kv) && (kv_pos <= q_offset + q_pos) && (kv_pos + {win} > q_offset + q_pos)"
            ),
            (true, None) => {
                "(q_pos < seq_q) && (kv_pos < seq_kv) && (kv_pos <= q_offset + q_pos)".to_owned()
            }
            (false, Some(win)) => {
                format!("(q_pos < seq_q) && (kv_pos < seq_kv) && (kv_pos + {win} > seq_kv)")
            }
            (false, None) => "(q_pos < seq_q) && (kv_pos < seq_kv)".to_owned(),
        };

        let _ = writeln!(
            out,
            "    // FlashAttention-2 Tensor Core (m16n8k16 BF16->FP32) tiled prefill.\n\
             // Dispatch grid: [kNumQHeads, ceil(seq_q / {br}), 1].\n\
             constexpr int kHeadDim = {head_dim};\n\
             constexpr int kPadD = {pad_d};\n\
             constexpr int kNumQHeads = {num_q_heads};\n\
             constexpr int kNumKvHeads = {num_kv_heads};\n\
             constexpr int kGqaRatio = kNumQHeads / kNumKvHeads;\n\
             constexpr int kBr = {br};\n\
             constexpr int kBc = {bc};\n\
             constexpr int kNumWarps = {num_warps};\n\
             constexpr int kBcTiles = {bc_tiles};\n\
             constexpr int kDTiles = {d_tiles};\n\
             const int q_head = static_cast<int>(blockIdx.x);\n\
             const int q0 = static_cast<int>(blockIdx.y) * kBr;\n\
             const int batch_idx = static_cast<int>(blockIdx.z);\n\
             if (q_head >= kNumQHeads || q0 >= seq_q) return;\n\
             const size_t q_batch_off = static_cast<size_t>(batch_idx) * static_cast<size_t>(seq_q) * kNumQHeads * kHeadDim;\n\
             const size_t kv_batch_off = static_cast<size_t>(batch_idx) * static_cast<size_t>(seq_kv) * kNumKvHeads * kHeadDim;\n\
             const int kv_head = q_head / kGqaRatio;\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             const int warp = tid >> 5;\n\
             const int lane = tid & 31;"
        );
        if pdl_enabled {
            let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
        } else {
            let _ = writeln!(out, "    (void)pdl_active;");
        }
        let _ = writeln!(
            out,
            "    __shared__ alignas(16) uint16_t q_smem[kBr * kPadD];\n\
             __shared__ alignas(16) uint16_t k_smem[kBc * kPadD];\n\
             __shared__ alignas(16) uint16_t vt_smem[kHeadDim * (kBc + 8)];\n\
             __shared__ float s_smem[kBr * kBc];\n\
             __shared__ alignas(16) uint16_t p_smem[kBr * (kBc + 8)];\n\
             __shared__ float o_smem[kBr * kHeadDim];\n\
             __shared__ float m_smem[kBr];\n\
             __shared__ float l_smem[kBr];\n\
             __shared__ float alpha_smem[kBr];\n\
             for (int idx = tid; idx < kBr * kHeadDim; idx += static_cast<int>(blockDim.x)) {{\n\
                 const int r = idx / kHeadDim;\n\
                 const int d = idx - r * kHeadDim;\n\
                 const int qp = q0 + r;\n\
                 q_smem[r * kPadD + d] = (qp < seq_q)\n\
                     ? reinterpret_cast<const uint16_t*>(q)[(static_cast<size_t>(qp) * kNumQHeads + q_head) * kHeadDim + d] : 0u;\n\
                 o_smem[idx] = 0.0f;\n\
             }}\n\
             if (tid < kBr) {{ m_smem[tid] = -1.0e30f; l_smem[tid] = 0.0f; alpha_smem[tid] = 1.0f; }}\n\
             __syncthreads();\n\
             const int kv_block_start = {kv_block_start_expr};\n\
             const int kv_block_end = {kv_block_end_expr};\n\
             for (int kv0 = kv_block_start; kv0 < kv_block_end; kv0 += kBc) {{\n\
                 // Stage K [kBc, kHeadDim] and transposed V^T [kHeadDim, kBc].\n\
                 for (int idx = tid; idx < kBc * kHeadDim; idx += static_cast<int>(blockDim.x)) {{\n\
                     const int c = idx / kHeadDim;\n\
                     const int d = idx - c * kHeadDim;\n\
                     const int kp = kv0 + c;\n\
                     const size_t kv_off = (static_cast<size_t>(kp) * kNumKvHeads + kv_head) * kHeadDim + d;\n\
                     k_smem[c * kPadD + d] = (kp < kv_block_end) ? reinterpret_cast<const uint16_t*>(k)[kv_off] : 0u;\n\
                     vt_smem[d * (kBc + 8) + c] = (kp < kv_block_end) ? reinterpret_cast<const uint16_t*>(v)[kv_off] : 0u;\n\
                 }}\n\
                 __syncthreads();\n\
                 // S = Q @ K^T via mma.sync.aligned.m16n8k16 (4 warps cover 4x8=32 columns).\n\
                 for (int nt = warp; nt < kBcTiles; nt += kNumWarps) {{\n\
                     float acc[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};\n\
                     const int r0 = lane >> 2;\n\
                     const int r1 = r0 + 8;\n\
                     const int n_row = nt * 8 + (lane >> 2);\n\
                     #pragma unroll\n\
                     for (int kk = 0; kk < kHeadDim; kk += 16) {{\n\
                         const int c0 = kk + (lane & 3) * 2;\n\
                         const int c1 = c0 + 8;\n\
                         const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&q_smem[r0 * kPadD + c0]);\n\
                         const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&q_smem[r1 * kPadD + c0]);\n\
                         const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&q_smem[r0 * kPadD + c1]);\n\
                         const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&q_smem[r1 * kPadD + c1]);\n\
                         const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&k_smem[n_row * kPadD + c0]);\n\
                         const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&k_smem[n_row * kPadD + c1]);\n\
                         siphon_dsl::mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);\n\
                     }}\n\
                     const int c_base = nt * 8 + (lane & 3) * 2;\n\
                     s_smem[r0 * kBc + c_base] = acc[0];\n\
                     s_smem[r0 * kBc + c_base + 1] = acc[1];\n\
                     s_smem[r1 * kBc + c_base] = acc[2];\n\
                     s_smem[r1 * kBc + c_base + 1] = acc[3];\n\
                 }}\n\
                 __syncthreads();\n\
                 // Online softmax over Bc=32 columns per Q row (1 warp per row).\n\
                 for (int r = warp; r < kBr; r += kNumWarps) {{\n\
                     const int q_pos = q0 + r;\n\
                     const int kv_pos = kv0 + lane;\n\
                     const bool valid = {valid_cond};\n\
                     float qk = valid ? (s_smem[r * kBc + lane] * inv_sqrt_d) : -1.0e30f;\n\
                     {softcap_stmt}\n\
                     if (!valid) qk = -1.0e30f;\n\
                     const float m_tile = siphon_dsl::warp_reduce_max(qk);\n\
                     const float m_old = m_smem[r];\n\
                     const float l_old = l_smem[r];\n\
                     float alpha = 1.0f;\n\
                     float pv = 0.0f;\n\
                     float m_new = m_old;\n\
                     float l_new = l_old;\n\
                     if (m_tile > -1.0e29f) {{\n\
                         m_new = fmaxf(m_old, m_tile);\n\
                         alpha = (l_old > 0.0f) ? __expf(m_old - m_new) : 0.0f;\n\
                         pv = valid ? __expf(qk - m_new) : 0.0f;\n\
                         l_new = l_old * alpha + siphon_dsl::warp_reduce_sum(pv);\n\
                     }}\n\
                     p_smem[r * (kBc + 8) + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(pv));\n\
                     if (lane == 0) {{ m_smem[r] = m_new; l_smem[r] = l_new; alpha_smem[r] = alpha; }}\n\
                 }}\n\
                 __syncthreads();\n\
                 // O = alpha * O + P @ V via mma.sync.aligned.m16n8k16.\n\
                 for (int dt = warp; dt < kDTiles; dt += kNumWarps) {{\n\
                     const int r0 = lane >> 2;\n\
                     const int r1 = r0 + 8;\n\
                     const int d_base = dt * 8 + (lane & 3) * 2;\n\
                     const float al0 = alpha_smem[r0];\n\
                     const float al1 = alpha_smem[r1];\n\
                     float acc[4] = {{\n\
                         o_smem[r0 * kHeadDim + d_base] * al0,\n\
                         o_smem[r0 * kHeadDim + d_base + 1] * al0,\n\
                         o_smem[r1 * kHeadDim + d_base] * al1,\n\
                         o_smem[r1 * kHeadDim + d_base + 1] * al1\n\
                     }};\n\
                     const int d_row = dt * 8 + (lane >> 2);\n\
                     #pragma unroll\n\
                     for (int kk = 0; kk < kBc; kk += 16) {{\n\
                         const int c0 = kk + (lane & 3) * 2;\n\
                         const int c1 = c0 + 8;\n\
                         const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&p_smem[r0 * (kBc + 8) + c0]);\n\
                         const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&p_smem[r1 * (kBc + 8) + c0]);\n\
                         const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&p_smem[r0 * (kBc + 8) + c1]);\n\
                         const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&p_smem[r1 * (kBc + 8) + c1]);\n\
                         const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&vt_smem[d_row * (kBc + 8) + c0]);\n\
                         const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&vt_smem[d_row * (kBc + 8) + c1]);\n\
                         siphon_dsl::mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);\n\
                     }}\n\
                     o_smem[r0 * kHeadDim + d_base] = acc[0];\n\
                     o_smem[r0 * kHeadDim + d_base + 1] = acc[1];\n\
                     o_smem[r1 * kHeadDim + d_base] = acc[2];\n\
                     o_smem[r1 * kHeadDim + d_base + 1] = acc[3];\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
             for (int idx = tid; idx < kBr * kHeadDim; idx += static_cast<int>(blockDim.x)) {{\n\
                 const int r = idx / kHeadDim;\n\
                 const int d = idx - r * kHeadDim;\n\
                 const int qp = q0 + r;\n\
                 if (qp >= seq_q) continue;\n\
                 const float l_r = l_smem[r];\n\
                 float val = (l_r > 0.0f) ? (o_smem[idx] / l_r) : 0.0f;\n\
                 const size_t out_idx = (static_cast<size_t>(qp) * kNumQHeads + q_head) * kHeadDim + d;"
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
        out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
        let lse_store_flash = if save_lse {
            "    if (lse != nullptr && tid < kBr) {\n\
                 const int qp = q0 + tid;\n\
                 if (qp < seq_q) {\n\
                     lse[static_cast<size_t>(q_head) * seq_q + qp] = (l_smem[tid] > 0.0f) ? (m_smem[tid] + logf(l_smem[tid])) : -1.0e30f;\n\
                 }\n\
             }\n"
        } else {
            ""
        };
        let _ = writeln!(out, "    }}\n{lse_store_flash}");
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(out, "}}");
        return [
            num_q_heads as u32,
            sched.tile_m.div_ceil(br as u32).max(1),
            1,
        ];
    }

    let _ = writeln!(
        out,
        "    constexpr int kHeadDim = {head_dim};\n\
         constexpr int kNumQHeads = {num_q_heads};\n\
         constexpr int kNumKvHeads = {num_kv_heads};\n\
         constexpr int kGqaRatio = kNumQHeads / kNumKvHeads;\n\
         const int q_head = static_cast<int>(blockIdx.x);\n\
         const int q_pos = static_cast<int>(blockIdx.y);\n\
         if (q_head >= kNumQHeads || q_pos >= seq_q) return;\n\
         const int kv_head = q_head / kGqaRatio;\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int lane = tid & 31;"
    );
    if save_lse {
        let _ = writeln!(out, "    (void)lse;");
    }
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    let kv_max_expr = if causal {
        "((q_offset + q_pos + 1 < seq_kv) ? (q_offset + q_pos + 1) : seq_kv)"
    } else {
        "seq_kv"
    };
    let kv_min_expr = if let Some(win) = sliding_window {
        format!("((kv_max > {win}) ? (kv_max - {win}) : 0)")
    } else {
        "0".to_owned()
    };

    let _ = writeln!(
        out,
        "    extern __shared__ float smem[];\n\
         float* q_smem = smem;\n\
         float* o_smem = q_smem + kHeadDim;\n\
         const size_t q_base = (static_cast<size_t>(q_pos) * kNumQHeads + static_cast<size_t>(q_head)) * kHeadDim;\n\
         for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
             q_smem[d] = __bfloat162float(q[q_base + static_cast<size_t>(d)]);\n\
             o_smem[d] = 0.0f;\n\
         }}\n\
         __syncthreads();\n\
         const int kv_max = {kv_max_expr};\n\
         const int kv_min = {kv_min_expr};\n\
         float m_i = -1.0e30f;\n\
         float l_i = 0.0f;\n\
         for (int kv_pos = kv_min; kv_pos < kv_max; ++kv_pos) {{\n\
             const size_t kv_base = (static_cast<size_t>(kv_pos) * kNumKvHeads + static_cast<size_t>(kv_head)) * kHeadDim;\n\
             float qk = 0.0f;\n\
             for (int d = lane; d < kHeadDim; d += 32) {{\n\
                 qk = fmaf(q_smem[d], __bfloat162float(k[kv_base + static_cast<size_t>(d)]), qk);\n\
             }}\n\
             qk = siphon_dsl::warp_reduce_sum(qk) * inv_sqrt_d;\n\
             {softcap_stmt}\n\
             const float m_new = fmaxf(m_i, qk);\n\
             const float alpha = __expf(m_i - m_new);\n\
             const float p = __expf(qk - m_new);\n\
             l_i = l_i * alpha + p;\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 const float vv = __bfloat162float(v[kv_base + static_cast<size_t>(d)]);\n\
                 o_smem[d] = fmaf(p, vv, o_smem[d] * alpha);\n\
             }}\n\
             m_i = m_new;\n\
         }}\n\
         __syncthreads();\n\
         for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
             const size_t out_idx = q_base + static_cast<size_t>(d);\n\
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
    out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}");
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");
    [num_q_heads as u32, sched.tile_m, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::MlaDecode fields directly for CUDA codegen."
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
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let kv_ty = kv_enc.cuda_storage_type();
    let threads = sched.block_threads as usize;
    let num_warps = (threads / 32).max(1);
    let elems_r = kv_lora_rank / 32;
    let elems_pe = qk_rope_head_dim / 32;
    let elem_bytes = match kv_enc {
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => 1usize,
        QuantEncoding::Bf16 | QuantEncoding::F16 => 2usize,
        QuantEncoding::F32 => 4usize,
        _ => 0usize,
    };
    let fast_shape = kv_lora_rank.is_multiple_of(32)
        && qk_rope_head_dim.is_multiple_of(32)
        && matches!(elems_r, 4 | 8 | 16)
        && matches!(elems_pe, 2 | 4)
        && threads >= 128
        && threads.is_multiple_of(32)
        && elem_bytes > 0
        && cuda_kv_vec_type(kv_enc, elems_pe).is_some();
    let q_group = if fast_shape {
        [8usize, 4, 2]
            .into_iter()
            .find(|&g| num_q_heads.is_multiple_of(g) && (g == num_warps || g == 2 * num_warps))
            .unwrap_or(1)
    } else {
        1
    };
    let use_fast_grouped = fast_shape && q_group > 1;

    let params = [
        ptr_param(
            "__nv_bfloat16",
            "q_nope",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "__nv_bfloat16",
            "q_pe",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(kv_ty, "c_kv", ArgRole::State, true, pdl_enabled),
        ptr_param(kv_ty, "k_pe", ArgRole::State, true, pdl_enabled),
        ptr_param("float", "kv_scales", ArgRole::State, true, pdl_enabled),
        ptr_param("float", "out_partial", ArgRole::Output, false, pdl_enabled),
        ptr_param("float", "lse_partial", ArgRole::Scratch, false, pdl_enabled),
        "int seq_len".to_owned(),
        "float inv_sqrt_d".to_owned(),
        "int pdl_active".to_owned(),
    ];
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kKvLoraRank = {kv_lora_rank};\n\
         constexpr int kQkRopeDim = {qk_rope_head_dim};\n\
         constexpr int kVHeadDim = {v_head_dim};\n\
         constexpr int kNumQHeads = {num_q_heads};\n\
         constexpr int kSplitKv = {split_kv};\n\
         (void)kVHeadDim; (void)kSplitKv;\n\
         const int split_id = static_cast<int>(blockIdx.z);\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         const int lane = tid & 31;\n\
         const int warp_id = tid >> 5;\n\
         (void)warp_id;"
    );
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    if use_fast_grouped {
        let q_per_warp = q_group / num_warps;
        let tile_t = match elem_bytes {
            1 => 8usize,
            2 => 4usize,
            _ => 2usize,
        };
        let c_lane_bytes = elems_r * elem_bytes;
        let pe_vec_ty = cuda_kv_vec_type(kv_enc, elems_pe).expect("checked");

        let (c_smem_decl, c_smem_store, c_smem_load) = if c_lane_bytes <= 16 {
            let c_vec_ty = cuda_kv_vec_type(kv_enc, elems_r).expect("checked");
            let load_g = emit_cuda_kv_vec_load(
                "_cv",
                &format!("c_kv + c_base + static_cast<size_t>(lane * {elems_r})"),
                kv_enc,
                elems_r,
            );
            (
                format!("__shared__ {c_vec_ty} c_smem[kTileT][32];"),
                format!("{load_g} c_smem[k][lane] = _cv;"),
                format!("const {c_vec_ty} c_raw = c_smem[k][lane];"),
            )
        } else if c_lane_bytes == 32 {
            let load_g = emit_cuda_kv_vec_load(
                "_cv",
                &format!("c_kv + c_base + static_cast<size_t>(lane * {elems_r})"),
                kv_enc,
                elems_r,
            );
            (
                "__shared__ uint4 c_smem[kTileT][32][2];".to_owned(),
                format!("{load_g} c_smem[k][lane][0] = _cv_0; c_smem[k][lane][1] = _cv_1;"),
                "const uint4 c_raw_0 = c_smem[k][lane][0]; const uint4 c_raw_1 = c_smem[k][lane][1];"
                    .to_owned(),
            )
        } else {
            let load_g = emit_cuda_kv_vec_load(
                "_cv",
                &format!("c_kv + c_base + static_cast<size_t>(lane * {elems_r})"),
                kv_enc,
                elems_r,
            );
            (
                "__shared__ uint4 c_smem[kTileT][32][4];".to_owned(),
                format!(
                    "{load_g} c_smem[k][lane][0] = _cv_0; c_smem[k][lane][1] = _cv_1;\n\
                     c_smem[k][lane][2] = _cv_2; c_smem[k][lane][3] = _cv_3;"
                ),
                "const uint4 c_raw_0 = c_smem[k][lane][0]; const uint4 c_raw_1 = c_smem[k][lane][1];\n\
                 const uint4 c_raw_2 = c_smem[k][lane][2]; const uint4 c_raw_3 = c_smem[k][lane][3];"
                    .to_owned(),
            )
        };
        let pe_load_g = emit_cuda_kv_vec_load(
            "_pev",
            &format!("k_pe + pe_base + static_cast<size_t>(lane * {elems_pe})"),
            kv_enc,
            elems_pe,
        );
        let c_decode = emit_cuda_kv_vec_decode("c_raw", "c_f", kv_enc, elems_r);
        let pe_decode = emit_cuda_kv_vec_decode("pe_raw", "pe_f", kv_enc, elems_pe);
        let q_latent_load = emit_cuda_kv_vec_load(
            "_qn_raw",
            &format!("q_nope + q_head * kKvLoraRank + lane * {elems_r}"),
            QuantEncoding::Bf16,
            elems_r,
        );
        let q_latent_decode =
            emit_cuda_kv_vec_decode("_qn_raw", "q_nope_reg[h]", QuantEncoding::Bf16, elems_r);
        let q_pos_load = emit_cuda_kv_vec_load(
            "_qp_raw",
            &format!("q_pe + q_head * kQkRopeDim + lane * {elems_pe}"),
            QuantEncoding::Bf16,
            elems_pe,
        );
        let q_pos_decode =
            emit_cuda_kv_vec_decode("_qp_raw", "q_pe_reg[h]", QuantEncoding::Bf16, elems_pe);

        let _ = writeln!(
            out,
            "    constexpr int kQGroup = {q_group};\n\
             constexpr int kNumWarps = {num_warps};\n\
             constexpr int kQPerWarp = {q_per_warp};\n\
             constexpr int kTileT = {tile_t};\n\
             constexpr int kElemsR = {elems_r};\n\
             constexpr int kElemsPe = {elems_pe};\n\
             const int q_head_base = static_cast<int>(blockIdx.x) * kQGroup;\n\
             if (q_head_base >= kNumQHeads) return;\n\
             float q_nope_reg[kQPerWarp][kElemsR];\n\
             float q_pe_reg[kQPerWarp][kElemsPe];\n\
             float o_acc[kQPerWarp][kElemsR];\n\
             float m_w[kQPerWarp];\n\
             float l_w[kQPerWarp];\n\
             #pragma unroll\n\
             for (int h = 0; h < kQPerWarp; ++h) {{\n\
                 const int q_head = q_head_base + warp_id * kQPerWarp + h;\n\
                 {q_latent_load}\n\
                 {q_latent_decode}\n\
                 {q_pos_load}\n\
                 {q_pos_decode}\n\
                 m_w[h] = -1.0e30f;\n\
                 l_w[h] = 0.0f;\n\
                 #pragma unroll\n\
                 for (int e = 0; e < kElemsR; ++e) o_acc[h][e] = 0.0f;\n\
             }}\n\
             {c_smem_decl}\n\
             __shared__ {pe_vec_ty} pe_smem[kTileT][32];\n\
             __shared__ float sc_smem[kTileT];\n\
             const int tok_begin = (seq_len * split_id) / static_cast<int>(gridDim.z);\n\
             const int tok_end = (seq_len * (split_id + 1)) / static_cast<int>(gridDim.z);\n\
             for (int t_base = tok_begin; t_base < tok_end; t_base += kTileT) {{\n\
                 const int tile_len = (t_base + kTileT <= tok_end) ? kTileT : (tok_end - t_base);\n\
                 for (int k = warp_id; k < tile_len; k += kNumWarps) {{\n\
                     const int t = t_base + k;\n\
                     const size_t c_base = static_cast<size_t>(t) * kKvLoraRank;\n\
                     const size_t pe_base = static_cast<size_t>(t) * kQkRopeDim;\n\
                     {c_smem_store}\n\
                     {pe_load_g}\n\
                     pe_smem[k][lane] = _pev;\n\
                     if (lane == 0) sc_smem[k] = kv_scales ? kv_scales[t] : 1.0f;\n\
                 }}\n\
                 __syncthreads();\n\
                 #pragma unroll 2\n\
                 for (int k = 0; k < tile_len; ++k) {{\n\
                     {c_smem_load}\n\
                     const {pe_vec_ty} pe_raw = pe_smem[k][lane];\n\
                     const float sc = sc_smem[k];\n\
                     const float qk_scale = sc * inv_sqrt_d;\n\
                     float c_f[kElemsR];\n\
                     float pe_f[kElemsPe];\n\
                     {c_decode}\n\
                     {pe_decode}\n\
                     #pragma unroll\n\
                     for (int h = 0; h < kQPerWarp; ++h) {{\n\
                         float qk0 = 0.0f, qk1 = 0.0f;\n\
                         #pragma unroll\n\
                         for (int e = 0; e < kElemsR; e += 2) {{\n\
                             qk0 = fmaf(q_nope_reg[h][e], c_f[e], qk0);\n\
                             qk1 = fmaf(q_nope_reg[h][e + 1], c_f[e + 1], qk1);\n\
                         }}\n\
                         #pragma unroll\n\
                         for (int e = 0; e < kElemsPe; e += 2) {{\n\
                             qk0 = fmaf(q_pe_reg[h][e], pe_f[e], qk0);\n\
                             qk1 = fmaf(q_pe_reg[h][e + 1], pe_f[e + 1], qk1);\n\
                         }}\n\
                         const float qk = siphon_dsl::warp_reduce_sum(qk0 + qk1) * qk_scale;\n\
                         const float m_old = m_w[h];\n\
                         const float m_new = fmaxf(m_old, qk);\n\
                         const float alpha = __expf(m_old - m_new);\n\
                         const float pv = __expf(qk - m_new);\n\
                         m_w[h] = m_new;\n\
                         l_w[h] = l_w[h] * alpha + pv;\n\
                         const float pv_sc = pv * sc;\n\
                         #pragma unroll\n\
                         for (int e = 0; e < kElemsR; ++e) {{\n\
                             o_acc[h][e] = fmaf(pv_sc, c_f[e], o_acc[h][e] * alpha);\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
             #pragma unroll\n\
             for (int h = 0; h < kQPerWarp; ++h) {{\n\
                 const int q_head = q_head_base + warp_id * kQPerWarp + h;\n\
                 const float inv_l = (l_w[h] > 0.0f) ? (1.0f / l_w[h]) : 0.0f;\n\
                 #pragma unroll\n\
                 for (int e = 0; e < kElemsR; ++e) {{\n\
                     const int r = lane * kElemsR + e;\n\
                     const int out_idx = (split_id * kNumQHeads + q_head) * kKvLoraRank + r;\n\
                     float val = o_acc[h][e] * inv_l;"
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
            indent: "            ",
        };
        out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "        }}\n\
             if (lane == 0) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_w[h] + logf(fmaxf(l_w[h], 1.0e-30f));\n\
             }}\n\
             }}"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(out, "}}");
        [(num_q_heads / q_group) as u32, 1, split_kv as u32]
    } else {
        let _ = writeln!(
            out,
            "    const int q_head = static_cast<int>(blockIdx.x);\n\
             if (q_head >= kNumQHeads) return;\n\
             extern __shared__ float smem[];\n\
             float* q_nope_smem = smem;\n\
             float* q_pe_smem = q_nope_smem + kKvLoraRank;\n\
             float* o_smem = q_pe_smem + kQkRopeDim;\n\
             for (int r = tid; r < kKvLoraRank; r += static_cast<int>(blockDim.x)) {{\n\
                 q_nope_smem[r] = __bfloat162float(q_nope[q_head * kKvLoraRank + r]);\n\
                 o_smem[r] = 0.0f;\n\
             }}\n\
             for (int d = tid; d < kQkRopeDim; d += static_cast<int>(blockDim.x)) {{\n\
                 q_pe_smem[d] = __bfloat162float(q_pe[q_head * kQkRopeDim + d]);\n\
             }}\n\
             __syncthreads();\n\
             const int tok_begin = (seq_len * split_id) / static_cast<int>(gridDim.z);\n\
             const int tok_end = (seq_len * (split_id + 1)) / static_cast<int>(gridDim.z);\n\
             float m_i = -1.0e30f;\n\
             float l_i = 0.0f;\n\
             for (int t = tok_begin; t < tok_end; ++t) {{\n\
                 const size_t c_base = static_cast<size_t>(t) * kKvLoraRank;\n\
                 const size_t pe_base = static_cast<size_t>(t) * kQkRopeDim;\n\
                 const float sc = kv_scales ? kv_scales[t] : 1.0f;\n\
                 float qk = 0.0f;\n\
                 for (int r = lane; r < kKvLoraRank; r += 32) {{\n\
                     qk = fmaf(q_nope_smem[r], siphon_dsl::load_kv_f32(c_kv, c_base + static_cast<size_t>(r)) * sc, qk);\n\
                 }}\n\
                 for (int d = lane; d < kQkRopeDim; d += 32) {{\n\
                     qk = fmaf(q_pe_smem[d], siphon_dsl::load_kv_f32(k_pe, pe_base + static_cast<size_t>(d)) * sc, qk);\n\
                 }}\n\
                 qk = siphon_dsl::warp_reduce_sum(qk) * inv_sqrt_d;\n\
                 const float m_new = fmaxf(m_i, qk);\n\
                 const float alpha = __expf(m_i - m_new);\n\
                 const float p = __expf(qk - m_new);\n\
                 l_i = l_i * alpha + p;\n\
                 for (int r = tid; r < kKvLoraRank; r += static_cast<int>(blockDim.x)) {{\n\
                     const float cv = siphon_dsl::load_kv_f32(c_kv, c_base + static_cast<size_t>(r)) * sc;\n\
                     o_smem[r] = fmaf(p, cv, o_smem[r] * alpha);\n\
                 }}\n\
                 m_i = m_new;\n\
             }}\n\
             __syncthreads();\n\
             for (int r = tid; r < kKvLoraRank; r += static_cast<int>(blockDim.x)) {{\n\
                 const int out_idx = (split_id * kNumQHeads + q_head) * kKvLoraRank + r;\n\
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
        out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(
            out,
            "    }}\n\
             if (tid == 0) {{\n\
                 lse_partial[split_id * kNumQHeads + q_head] = m_i + logf(fmaxf(l_i, 1.0e-30f));\n\
             }}"
        );
        if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
        let _ = writeln!(out, "}}");
        [num_q_heads as u32, 1, split_kv as u32]
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "Passes unpacked KernelBody::RecurrentGdnStep fields directly for CUDA codegen."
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
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let st_ty = state_enc.cuda_storage_type();
    let eff_k_heads = if num_k_heads == 0 {
        num_heads
    } else {
        num_k_heads
    };
    let head_ratio = (num_heads / eff_k_heads).max(1);

    let mut params = vec![
        ptr_param(
            "__nv_bfloat16",
            "q",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "__nv_bfloat16",
            "k",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "__nv_bfloat16",
            "v",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "alpha_gate",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "beta_gate",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(st_ty, "state", ArgRole::State, false, pdl_enabled),
        ptr_param("float", "out", ArgRole::Output, false, pdl_enabled),
    ];
    if gated_rmsnorm {
        params.push(ptr_param(
            "__nv_bfloat16",
            "z_gate",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ));
        params.push(ptr_param(
            "__nv_bfloat16",
            "norm_weight",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ));
    }
    params.push("int pdl_active".to_owned());

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    let fast_halfwarp = head_dim == 128
        && matches!(
            state_enc,
            QuantEncoding::F16 | QuantEncoding::Bf16 | QuantEncoding::F32
        );
    let split_rows = if fast_halfwarp && !gated_rmsnorm {
        sched.split_k.clamp(1, 4)
    } else {
        1
    };

    let _ = writeln!(
        out,
        "    constexpr int kHeadDim = {head_dim};\n\
         constexpr int kNumHeads = {num_heads};\n\
         constexpr int kHeadRatio = {head_ratio};\n\
         constexpr int kSplitRows = {split_rows};\n\
         const int h = static_cast<int>(blockIdx.x);\n\
         if (h >= kNumHeads) return;\n\
         const int row_part = static_cast<int>(blockIdx.y);\n\
         (void)row_part; (void)kSplitRows;\n\
         const int k_head = h / kHeadRatio;\n\
         const int tid = static_cast<int>(threadIdx.x);"
    );
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    let state_store = match state_enc {
        QuantEncoding::Bf16 => "__float2bfloat16_rn(s_new)",
        QuantEncoding::F16 => "__float2half_rn(s_new)",
        _ => "s_new",
    };

    let _ = writeln!(
        out,
        "    extern __shared__ float smem_kv[];\n\
         float* k_smem = smem_kv;\n\
         float* q_smem = k_smem + kHeadDim;\n\
         float* o_smem = q_smem + kHeadDim;\n\
         float* red_smem = o_smem + {};\n\
         (void)o_smem; (void)red_smem;\n\
         for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
             k_smem[d] = __bfloat162float(k[k_head * kHeadDim + d]);\n\
             q_smem[d] = __bfloat162float(q[k_head * kHeadDim + d]);\n\
         }}\n\
         __syncthreads();",
        if gated_rmsnorm { head_dim } else { 0 }
    );
    if l2_norm_qk {
        let _ = writeln!(
            out,
            "    float k_sq = 0.0f, q_sq = 0.0f;\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 k_sq = fmaf(k_smem[d], k_smem[d], k_sq);\n\
                 q_sq = fmaf(q_smem[d], q_smem[d], q_sq);\n\
             }}\n\
             const float inv_k = rsqrtf(siphon_dsl::block_reduce_sum(k_sq, red_smem) + 1.0e-6f);\n\
             const float inv_q = rsqrtf(siphon_dsl::block_reduce_sum(q_sq, red_smem) + 1.0e-6f);\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 k_smem[d] *= inv_k;\n\
                 q_smem[d] *= inv_q;\n\
             }}\n\
             __syncthreads();"
        );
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
        indent: "            ",
    };

    if fast_halfwarp {
        // Coalesced 16-lane half-warp single-pass register-cached GDN step (head_dim=128):
        // Each half-warp loads 1 full 128-element state row once via 128-bit uint4 (F16/BF16)
        // or 2x float4 (F32), reduces pred in 4 warp-shuffles, updates state in registers,
        // writes back once via 128-bit store, and reduces val in 4 warp-shuffles.
        let _ = writeln!(
            out,
            "    const float alpha = alpha_gate[h];\n\
             const float beta = beta_gate[h];\n\
             const int hw_id = tid >> 4;\n\
             const int num_hw = static_cast<int>(blockDim.x) >> 4;\n\
             const int sub_lane = tid & 15;\n\
             const int rows_per_part = kHeadDim / kSplitRows;\n\
             const int row_begin = row_part * rows_per_part;\n\
             const int row_end = (row_part + 1 == kSplitRows) ? kHeadDim : (row_begin + rows_per_part);\n\
             const float4 k0 = reinterpret_cast<const float4*>(k_smem)[sub_lane * 2 + 0];\n\
             const float4 k1 = reinterpret_cast<const float4*>(k_smem)[sub_lane * 2 + 1];\n\
             const float4 q0 = reinterpret_cast<const float4*>(q_smem)[sub_lane * 2 + 0];\n\
             const float4 q1 = reinterpret_cast<const float4*>(q_smem)[sub_lane * 2 + 1];\n\
             for (int row = row_begin + hw_id; row < row_end; row += num_hw) {{\n\
                 const size_t s_base = (static_cast<size_t>(h) * kHeadDim + static_cast<size_t>(row)) * kHeadDim;"
        );
        match state_enc {
            QuantEncoding::F16 => {
                let _ = writeln!(
                    out,
                    "        uint4* s_ptr = reinterpret_cast<uint4*>(state + s_base) + sub_lane;\n\
                     const uint4 raw = *s_ptr;\n\
                     const __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);\n\
                     const __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);\n\
                     const __half2 h2 = *reinterpret_cast<const __half2*>(&raw.z);\n\
                     const __half2 h3 = *reinterpret_cast<const __half2*>(&raw.w);\n\
                     float s0 = __low2float(h0) * alpha, s1 = __high2float(h0) * alpha;\n\
                     float s2 = __low2float(h1) * alpha, s3 = __high2float(h1) * alpha;\n\
                     float s4 = __low2float(h2) * alpha, s5 = __high2float(h2) * alpha;\n\
                     float s6 = __low2float(h3) * alpha, s7 = __high2float(h3) * alpha;\n\
                     float pred = fmaf(s0, k0.x, fmaf(s1, k0.y, fmaf(s2, k0.z, fmaf(s3, k0.w,\n\
                                  fmaf(s4, k1.x, fmaf(s5, k1.y, fmaf(s6, k1.z, s7 * k1.w)))))));\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 1);\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 2);\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 4);\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 8);\n\
                     const float delta = beta * (__bfloat162float(v[h * kHeadDim + row]) - pred);\n\
                     s0 = fmaf(delta, k0.x, s0); s1 = fmaf(delta, k0.y, s1);\n\
                     s2 = fmaf(delta, k0.z, s2); s3 = fmaf(delta, k0.w, s3);\n\
                     s4 = fmaf(delta, k1.x, s4); s5 = fmaf(delta, k1.y, s5);\n\
                     s6 = fmaf(delta, k1.z, s6); s7 = fmaf(delta, k1.w, s7);\n\
                     uint4 packed;\n\
                     const __half2 o0 = __floats2half2_rn(s0, s1);\n\
                     const __half2 o1 = __floats2half2_rn(s2, s3);\n\
                     const __half2 o2 = __floats2half2_rn(s4, s5);\n\
                     const __half2 o3 = __floats2half2_rn(s6, s7);\n\
                     packed.x = *reinterpret_cast<const uint32_t*>(&o0);\n\
                     packed.y = *reinterpret_cast<const uint32_t*>(&o1);\n\
                     packed.z = *reinterpret_cast<const uint32_t*>(&o2);\n\
                     packed.w = *reinterpret_cast<const uint32_t*>(&o3);\n\
                     *s_ptr = packed;"
                );
            }
            QuantEncoding::Bf16 => {
                let _ = writeln!(
                    out,
                    "        uint4* s_ptr = reinterpret_cast<uint4*>(state + s_base) + sub_lane;\n\
                     const uint4 raw = *s_ptr;\n\
                     const __nv_bfloat162 h0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);\n\
                     const __nv_bfloat162 h1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);\n\
                     const __nv_bfloat162 h2 = *reinterpret_cast<const __nv_bfloat162*>(&raw.z);\n\
                     const __nv_bfloat162 h3 = *reinterpret_cast<const __nv_bfloat162*>(&raw.w);\n\
                     float s0 = __low2float(h0) * alpha, s1 = __high2float(h0) * alpha;\n\
                     float s2 = __low2float(h1) * alpha, s3 = __high2float(h1) * alpha;\n\
                     float s4 = __low2float(h2) * alpha, s5 = __high2float(h2) * alpha;\n\
                     float s6 = __low2float(h3) * alpha, s7 = __high2float(h3) * alpha;\n\
                     float pred = fmaf(s0, k0.x, fmaf(s1, k0.y, fmaf(s2, k0.z, fmaf(s3, k0.w,\n\
                                  fmaf(s4, k1.x, fmaf(s5, k1.y, fmaf(s6, k1.z, s7 * k1.w)))))));\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 1);\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 2);\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 4);\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 8);\n\
                     const float delta = beta * (__bfloat162float(v[h * kHeadDim + row]) - pred);\n\
                     s0 = fmaf(delta, k0.x, s0); s1 = fmaf(delta, k0.y, s1);\n\
                     s2 = fmaf(delta, k0.z, s2); s3 = fmaf(delta, k0.w, s3);\n\
                     s4 = fmaf(delta, k1.x, s4); s5 = fmaf(delta, k1.y, s5);\n\
                     s6 = fmaf(delta, k1.z, s6); s7 = fmaf(delta, k1.w, s7);\n\
                     uint4 packed;\n\
                     const __nv_bfloat162 o0 = __floats2bfloat162_rn(s0, s1);\n\
                     const __nv_bfloat162 o1 = __floats2bfloat162_rn(s2, s3);\n\
                     const __nv_bfloat162 o2 = __floats2bfloat162_rn(s4, s5);\n\
                     const __nv_bfloat162 o3 = __floats2bfloat162_rn(s6, s7);\n\
                     packed.x = *reinterpret_cast<const uint32_t*>(&o0);\n\
                     packed.y = *reinterpret_cast<const uint32_t*>(&o1);\n\
                     packed.z = *reinterpret_cast<const uint32_t*>(&o2);\n\
                     packed.w = *reinterpret_cast<const uint32_t*>(&o3);\n\
                     *s_ptr = packed;"
                );
            }
            _ => {
                let _ = writeln!(
                    out,
                    "        float4* s_ptr = reinterpret_cast<float4*>(state + s_base) + sub_lane * 2;\n\
                     float4 r0 = s_ptr[0]; float4 r1 = s_ptr[1];\n\
                     float s0 = r0.x * alpha, s1 = r0.y * alpha, s2 = r0.z * alpha, s3 = r0.w * alpha;\n\
                     float s4 = r1.x * alpha, s5 = r1.y * alpha, s6 = r1.z * alpha, s7 = r1.w * alpha;\n\
                     float pred = fmaf(s0, k0.x, fmaf(s1, k0.y, fmaf(s2, k0.z, fmaf(s3, k0.w,\n\
                                  fmaf(s4, k1.x, fmaf(s5, k1.y, fmaf(s6, k1.z, s7 * k1.w)))))));\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 1);\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 2);\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 4);\n\
                     pred += __shfl_xor_sync(0xffffffffu, pred, 8);\n\
                     const float delta = beta * (__bfloat162float(v[h * kHeadDim + row]) - pred);\n\
                     s0 = fmaf(delta, k0.x, s0); s1 = fmaf(delta, k0.y, s1);\n\
                     s2 = fmaf(delta, k0.z, s2); s3 = fmaf(delta, k0.w, s3);\n\
                     s4 = fmaf(delta, k1.x, s4); s5 = fmaf(delta, k1.y, s5);\n\
                     s6 = fmaf(delta, k1.z, s6); s7 = fmaf(delta, k1.w, s7);\n\
                     s_ptr[0] = make_float4(s0, s1, s2, s3);\n\
                     s_ptr[1] = make_float4(s4, s5, s6, s7);"
                );
            }
        }
        let _ = writeln!(
            out,
            "        float val = fmaf(s0, q0.x, fmaf(s1, q0.y, fmaf(s2, q0.z, fmaf(s3, q0.w,\n\
                                 fmaf(s4, q1.x, fmaf(s5, q1.y, fmaf(s6, q1.z, s7 * q1.w)))))));\n\
             val += __shfl_xor_sync(0xffffffffu, val, 1);\n\
             val += __shfl_xor_sync(0xffffffffu, val, 2);\n\
             val += __shfl_xor_sync(0xffffffffu, val, 4);\n\
             val += __shfl_xor_sync(0xffffffffu, val, 8);"
        );
        if gated_rmsnorm {
            let _ = writeln!(
                out,
                "        if (sub_lane == 0) {{ o_smem[row] = val; }}\n\
                 }}\n\
                 __syncthreads();\n\
                 float o_sq = 0.0f;\n\
                 for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                     o_sq = fmaf(o_smem[d], o_smem[d], o_sq);\n\
                 }}\n\
                 const float inv_rms = rsqrtf(siphon_dsl::block_reduce_sum(o_sq, red_smem) / static_cast<float>(kHeadDim) + 1.0e-6f);\n\
                 for (int row = tid; row < kHeadDim; row += static_cast<int>(blockDim.x)) {{\n\
                     const float z_val = __bfloat162float(z_gate[h * kHeadDim + row]);\n\
                     float val = o_smem[row] * inv_rms * __bfloat162float(norm_weight[row]) * siphon_dsl::siluf(z_val);\n\
                     const int out_idx = h * kHeadDim + row;"
            );
            out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
            let _ = writeln!(out, "    }}");
        } else {
            let _ = writeln!(
                out,
                "        if (sub_lane == 0) {{\n\
                     const int out_idx = h * kHeadDim + row;"
            );
            out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
            let _ = writeln!(out, "        }}\n    }}");
        }
    } else {
        let _ = writeln!(
            out,
            "    const float alpha = alpha_gate[h];\n\
             const float beta = beta_gate[h];\n\
             for (int row = tid; row < kHeadDim; row += static_cast<int>(blockDim.x)) {{\n\
                 const size_t s_base = (static_cast<size_t>(h) * kHeadDim + static_cast<size_t>(row)) * kHeadDim;\n\
                 float pred = 0.0f;\n\
                 #pragma unroll 4\n\
                 for (int col = 0; col < kHeadDim; ++col) {{\n\
                     pred = fmaf(alpha * siphon_dsl::load_kv_f32(state, s_base + static_cast<size_t>(col)), k_smem[col], pred);\n\
                 }}\n\
                 const float delta = beta * (__bfloat162float(v[h * kHeadDim + row]) - pred);\n\
                 float val = 0.0f;\n\
                 #pragma unroll 4\n\
                 for (int col = 0; col < kHeadDim; ++col) {{\n\
                     const float s_old = siphon_dsl::load_kv_f32(state, s_base + static_cast<size_t>(col));\n\
                     const float s_new = fmaf(delta, k_smem[col], alpha * s_old);\n\
                     state[s_base + static_cast<size_t>(col)] = {state_store};\n\
                     val = fmaf(s_new, q_smem[col], val);\n\
                 }}"
        );

        if gated_rmsnorm {
            let _ = writeln!(
                out,
                "        o_smem[row] = val;\n\
                 }}\n\
                 __syncthreads();\n\
                 float o_sq = 0.0f;\n\
                 for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                     o_sq = fmaf(o_smem[d], o_smem[d], o_sq);\n\
                 }}\n\
                 const float inv_rms = rsqrtf(siphon_dsl::block_reduce_sum(o_sq, red_smem) / static_cast<float>(kHeadDim) + 1.0e-6f);\n\
                 for (int row = tid; row < kHeadDim; row += static_cast<int>(blockDim.x)) {{\n\
                     const float z_val = __bfloat162float(z_gate[h * kHeadDim + row]);\n\
                     float val = o_smem[row] * inv_rms * __bfloat162float(norm_weight[row]) * siphon_dsl::siluf(z_val);\n\
                     const int out_idx = h * kHeadDim + row;"
            );
        } else {
            let _ = writeln!(out, "        const int out_idx = h * kHeadDim + row;");
        }

        out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
        let _ = writeln!(out, "    }}");
    }
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");

    [num_heads as u32, split_rows, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::CausalConv1dStep fields directly for CUDA codegen."
)]
fn emit_causal_conv1d(
    out: &mut String,
    sym: &str,
    channels: usize,
    kernel_size: usize,
    silu: bool,
    act_enc: QuantEncoding,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let act_ty = act_enc.cuda_storage_type();
    let grid_x = (channels as u32).div_ceil(sched.block_threads);
    let params = [
        ptr_param(act_ty, "x", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(
            "float",
            "weight",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param("float", "bias", ArgRole::ReadOnlyWeight, true, pdl_enabled),
        ptr_param("float", "conv_state", ArgRole::State, false, pdl_enabled),
        ptr_param(act_ty, "out", ArgRole::Output, false, pdl_enabled),
        "int pdl_active".to_owned(),
    ];
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kChannels = {channels};\n\
         constexpr int kKernelSize = {kernel_size};\n\
         const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);\n\
         if (c >= kChannels) return;"
    );
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }
    let _ = writeln!(
        out,
        "    float acc = bias ? bias[c] : 0.0f;\n\
         const int w_base = c * kKernelSize;"
    );
    if kernel_size > 1 {
        let state_len = kernel_size - 1;
        let _ = writeln!(
            out,
            "    const int st_base = c * {state_len};\n\
             #pragma unroll\n\
             for (int k = 0; k < {state_len}; ++k) {{\n\
                 const float s_k = conv_state[st_base + k];\n\
                 acc = fmaf(s_k, weight[w_base + k], acc);\n\
                 if (k + 1 < {state_len}) {{\n\
                     conv_state[st_base + k] = conv_state[st_base + k + 1];\n\
                 }}\n\
             }}\n\
             const float x_cur = siphon_dsl::load_kv_f32(x, static_cast<size_t>(c));\n\
             acc = fmaf(x_cur, weight[w_base + {state_len}], acc);\n\
             conv_state[st_base + {}] = x_cur;",
            state_len - 1
        );
    } else {
        let _ = writeln!(
            out,
            "    (void)conv_state;\n\
             const float x_cur = siphon_dsl::load_kv_f32(x, static_cast<size_t>(c));\n\
             acc = fmaf(x_cur, weight[w_base], acc);"
        );
    }
    if silu {
        let _ = writeln!(out, "    acc = siphon_dsl::siluf(acc);");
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
    out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");
    [grid_x, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::RecurrentSsmStep fields directly for CUDA codegen."
)]
fn emit_recurrent_ssm(
    out: &mut String,
    sym: &str,
    num_heads: usize,
    head_dim: usize,
    d_state: usize,
    state_enc: QuantEncoding,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let st_ty = state_enc.cuda_storage_type();
    let state_store = match state_enc {
        QuantEncoding::Bf16 => "__float2bfloat16_rn(h_new)",
        QuantEncoding::F16 => "__float2half_rn(h_new)",
        _ => "h_new",
    };
    let params = [
        ptr_param(
            "__nv_bfloat16",
            "x",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param("float", "dt_in", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(
            "float",
            "dt_bias",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "float",
            "a_param",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param("float", "b_in", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param("float", "c_in", ArgRole::ActivationIn, true, pdl_enabled),
        ptr_param(
            "float",
            "d_skip",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ),
        ptr_param(st_ty, "state", ArgRole::State, false, pdl_enabled),
        ptr_param("float", "out", ArgRole::Output, false, pdl_enabled),
        "int pdl_active".to_owned(),
    ];
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kNumHeads = {num_heads};\n\
         constexpr int kHeadDim = {head_dim};\n\
         constexpr int kDState = {d_state};\n\
         const int h = static_cast<int>(blockIdx.x);\n\
         if (h >= kNumHeads) return;\n\
         const int tid = static_cast<int>(threadIdx.x);"
    );
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }
    let _ = writeln!(
        out,
        "    extern __shared__ float smem_bc[];\n\
         float* b_smem = smem_bc;\n\
         float* c_smem = b_smem + kDState;\n\
         for (int s = tid; s < kDState; s += static_cast<int>(blockDim.x)) {{\n\
             b_smem[s] = b_in[h * kDState + s];\n\
             c_smem[s] = c_in[h * kDState + s];\n\
         }}\n\
         __syncthreads();\n\
         const float dt = siphon_dsl::softplusf(dt_in[h] + dt_bias[h]);\n\
         const float decay = __expf(a_param[h] * dt);\n\
         const float d_val = d_skip[h];\n\
         for (int p = tid; p < kHeadDim; p += static_cast<int>(blockDim.x)) {{\n\
             const float x_val = __bfloat162float(x[h * kHeadDim + p]);\n\
             const float dt_x = dt * x_val;\n\
             const size_t s_base = (static_cast<size_t>(h) * kHeadDim + static_cast<size_t>(p)) * kDState;\n\
             float y = d_val * x_val;\n\
             #pragma unroll 4\n\
             for (int s = 0; s < kDState; ++s) {{\n\
                 const float h_old = siphon_dsl::load_kv_f32(state, s_base + static_cast<size_t>(s));\n\
                 const float h_new = fmaf(dt_x, b_smem[s], decay * h_old);\n\
                 state[s_base + static_cast<size_t>(s)] = {state_store};\n\
                 y = fmaf(c_smem[s], h_new, y);\n\
             }}\n\
             const int out_idx = h * kHeadDim + p;"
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
    out.push_str(&emit_cuda_epilogue(&program.epilogue, &epilogue_ctx));
    let _ = writeln!(out, "    }}");
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");
    [num_heads as u32, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "Passes unpacked KernelBody::RopeQkNormKvWrite fields directly for CUDA codegen."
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
    is_sm89: bool,
    pdl_enabled: bool,
    _req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let kv_ty = kv_enc.cuda_storage_type();
    let is_8bit_kv = matches!(
        kv_enc,
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 | QuantEncoding::Int8
    );
    let kv_quant_max = if kv_enc == QuantEncoding::Int8 {
        "127.0f"
    } else {
        "448.0f"
    };
    let mut params = vec![
        ptr_param("__nv_bfloat16", "q", ArgRole::Output, false, pdl_enabled),
        ptr_param(
            "__nv_bfloat16",
            "k",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
        ptr_param(
            "__nv_bfloat16",
            "v",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ),
    ];
    if qk_norm {
        params.push(ptr_param(
            "__nv_bfloat16",
            "q_norm_w",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ));
        params.push(ptr_param(
            "__nv_bfloat16",
            "k_norm_w",
            ArgRole::ReadOnlyWeight,
            true,
            pdl_enabled,
        ));
    }
    params.push(ptr_param(
        kv_ty,
        "k_cache",
        ArgRole::State,
        false,
        pdl_enabled,
    ));
    params.push(ptr_param(
        kv_ty,
        "v_cache",
        ArgRole::State,
        false,
        pdl_enabled,
    ));
    params.push(ptr_param(
        "float",
        "kv_scales",
        ArgRole::State,
        false,
        pdl_enabled,
    ));
    params.push("int pos".to_owned());
    params.push("float eps".to_owned());
    params.push("int pdl_active".to_owned());

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    constexpr int kHeadDim = {head_dim};\n\
         constexpr int kNumQHeads = {num_q_heads};\n\
         constexpr int kNumKvHeads = {num_kv_heads};\n\
         constexpr int kRotDim = {rot_dim};\n\
         constexpr int kHalfRot = kRotDim / 2;\n\
         constexpr float kRopeTheta = {rope_theta:?}f;\n\
         const int head_idx = static_cast<int>(blockIdx.x);\n\
         if (head_idx >= kNumQHeads + kNumKvHeads) return;\n\
         const int tid = static_cast<int>(threadIdx.x);\n\
         (void)kHalfRot; (void)kRopeTheta; (void)eps;"
    );
    if pdl_enabled {
        let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
    } else {
        let _ = writeln!(out, "    (void)pdl_active;");
    }

    let weight_expr = if one_plus_weight {
        "(1.0f + __bfloat162float(norm_w[d]))"
    } else {
        "__bfloat162float(norm_w[d])"
    };

    let _ = writeln!(
        out,
        "    extern __shared__ float smem[];\n\
         float* vec_smem = smem;\n\
         float* v_smem = vec_smem + kHeadDim;\n\
         float* red_smem = v_smem + kHeadDim;\n\
         (void)v_smem; (void)red_smem;\n\
         const bool is_q = head_idx < kNumQHeads;\n\
         const int local_h = is_q ? head_idx : (head_idx - kNumQHeads);\n\
         for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
             vec_smem[d] = __bfloat162float(is_q ? q[local_h * kHeadDim + d] : k[local_h * kHeadDim + d]);\n\
         }}\n\
         __syncthreads();"
    );

    if qk_norm {
        let _ = writeln!(
            out,
            "    const __nv_bfloat16* norm_w = is_q ? q_norm_w : k_norm_w;\n\
             float sq = 0.0f;\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 sq = fmaf(vec_smem[d], vec_smem[d], sq);\n\
             }}\n\
             const float inv_rms = rsqrtf(siphon_dsl::block_reduce_sum(sq, red_smem) / static_cast<float>(kHeadDim) + eps);\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 vec_smem[d] *= inv_rms * {weight_expr};\n\
             }}\n\
             __syncthreads();"
        );
    }

    if rot_dim > 0 {
        let _ = writeln!(
            out,
            "    for (int i = tid; i < kHalfRot; i += static_cast<int>(blockDim.x)) {{\n\
                 const float freq = powf(kRopeTheta, -2.0f * static_cast<float>(i) / static_cast<float>(kRotDim));\n\
                 const float angle = static_cast<float>(pos) * freq;\n\
                 float s, c;\n\
                 sincosf(angle, &s, &c);\n\
                 const float x0 = vec_smem[i];\n\
                 const float x1 = vec_smem[i + kHalfRot];\n\
                 vec_smem[i] = fmaf(x0, c, -x1 * s);\n\
                 vec_smem[i + kHalfRot] = fmaf(x0, s, x1 * c);\n\
             }}\n\
             __syncthreads();"
        );
    }

    let _ = writeln!(
        out,
        "    if (is_q) {{\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 q[local_h * kHeadDim + d] = __float2bfloat16_rn(vec_smem[d]);\n\
             }}\n\
         }} else {{\n\
             const size_t kv_base = (static_cast<size_t>(pos) * kNumKvHeads + static_cast<size_t>(local_h)) * kHeadDim;\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 v_smem[d] = __bfloat162float(v[local_h * kHeadDim + d]);\n\
             }}\n\
             __syncthreads();"
    );

    if is_8bit_kv {
        let _ = writeln!(
            out,
            "        float local_max = 0.0f;\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 local_max = fmaxf(local_max, fmaxf(fabsf(vec_smem[d]), fabsf(v_smem[d])));\n\
             }}\n\
             const float amax = siphon_dsl::block_reduce_max(local_max, red_smem);\n\
             const float sc = fmaxf(amax / {kv_quant_max}, 1.0e-6f);\n\
             const float inv_sc = 1.0f / sc;\n\
             if (tid == 0 && kv_scales) {{\n\
                 kv_scales[static_cast<size_t>(pos) * kNumKvHeads + static_cast<size_t>(local_h)] = sc;\n\
             }}\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 siphon_dsl::store_elem(k_cache, kv_base + static_cast<size_t>(d), vec_smem[d] * inv_sc);\n\
                 siphon_dsl::store_elem(v_cache, kv_base + static_cast<size_t>(d), v_smem[d] * inv_sc);\n\
             }}"
        );
    } else {
        let _ = writeln!(
            out,
            "        if (tid == 0 && kv_scales) {{\n\
                 kv_scales[static_cast<size_t>(pos) * kNumKvHeads + static_cast<size_t>(local_h)] = 1.0f;\n\
             }}\n\
             for (int d = tid; d < kHeadDim; d += static_cast<int>(blockDim.x)) {{\n\
                 siphon_dsl::store_elem(k_cache, kv_base + static_cast<size_t>(d), vec_smem[d]);\n\
                 siphon_dsl::store_elem(v_cache, kv_base + static_cast<size_t>(d), v_smem[d]);\n\
             }}"
        );
    }

    let _ = writeln!(out, "    }}");
    if pdl_enabled && matches!(sched.pdl.trigger, PdlTrigger::AfterStore) {
        let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
    }
    let _ = writeln!(out, "}}");
    [(num_q_heads + num_kv_heads) as u32, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked CustomKernelOp context cleanly into CUDA codegen."
)]
fn emit_custom_cuda(
    out: &mut String,
    sym: &str,
    custom: &CustomKernelOp,
    program: &KernelProgram,
    arch: TargetArch,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> anyhow::Result<[u32; 3]> {
    let Some(InlineTarget::CudaPtx {
        min_sm,
        includes,
        helper_code,
        body_code,
        uses_pdl,
        pdl_mode,
        source_loc,
    }) = custom.resolve_target(arch)
    else {
        anyhow::bail!(
            "CustomKernelOp {} missing CudaPtx target for {arch}",
            custom.op_name
        );
    };

    let sched = &program.schedule;
    let effective_pdl_mode = pdl_mode.unwrap_or(if *uses_pdl {
        super::PdlMode::Auto
    } else {
        super::PdlMode::Off
    });
    let effective_pdl = !is_sm89 && (pdl_enabled || effective_pdl_mode != super::PdlMode::Off);
    let explicit_manual_pdl = effective_pdl_mode == super::PdlMode::Manual;
    let line_file = source_loc
        .file
        .as_deref()
        .map(|f| f.replace('\\', "/").replace('"', "\\\""));

    for inc in includes {
        let trimmed = inc.trim();
        if trimmed.starts_with('<') || trimmed.starts_with('"') {
            let _ = writeln!(out, "#include {trimmed}");
        } else {
            let _ = writeln!(out, "#include \"{trimmed}\"");
        }
    }

    if !custom.doc.is_empty() {
        let _ = writeln!(
            out,
            "\n// CustomKernelOp: {} (min_sm={min_sm})",
            custom.op_name
        );
        for line in custom.doc.lines() {
            let _ = writeln!(out, "// {line}");
        }
    }

    if !helper_code.trim().is_empty() {
        out.push('\n');
        if let Some(line) = source_loc.helper_line {
            let fname = line_file.as_deref().unwrap_or("<laminar>.lam");
            let _ = writeln!(out, "#line {line} \"{fname}\"");
        }
        let _ = writeln!(out, "{helper_code}");
    }

    let mut params: Vec<String> =
        Vec::with_capacity(custom.args.len() + custom.scalar_params.len());
    if custom.param_order.len() == custom.args.len() + custom.scalar_params.len()
        && !custom.param_order.is_empty()
    {
        let mut ai = 0usize;
        let mut si = 0usize;
        for &is_arg in &custom.param_order {
            if is_arg {
                let arg = &custom.args[ai];
                params.push(ptr_param(
                    arg.encoding.cuda_storage_type(),
                    &arg.name,
                    arg.role,
                    arg.read_only,
                    effective_pdl,
                ));
                ai += 1;
            } else {
                let (ty, name) = &custom.scalar_params[si];
                params.push(format!("{ty} {name}"));
                si += 1;
            }
        }
    } else {
        for arg in &custom.args {
            params.push(ptr_param(
                arg.encoding.cuda_storage_type(),
                &arg.name,
                arg.role,
                arg.read_only,
                effective_pdl,
            ));
        }
        for (ty, name) in &custom.scalar_params {
            params.push(format!("{ty} {name}"));
        }
    }

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n    {}\n) {{",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        params.join(",\n    ")
    );

    let prelude_manual_pdl = (body_code.contains("siphon_hint4::")
        || body_code.contains("siphon_qwen4_"))
        && sched.pdl.wait_after_preload;
    let has_manual_pdl_wait = explicit_manual_pdl
        || body_code.contains("pdl_wait")
        || helper_code.contains("pdl_wait")
        || prelude_manual_pdl;
    let has_pdl_active_param = custom.scalar_params.iter().any(|(_, n)| n == "pdl_active");
    if effective_pdl && !has_manual_pdl_wait {
        if has_pdl_active_param {
            let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_wait(); }}");
        } else {
            let _ = writeln!(out, "    siphon_dsl::pdl_wait();");
        }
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
        let epilogue_code = emit_cuda_epilogue(&program.epilogue, &epilogue_ctx);
        let spliced = body_code.replace("// @EPILOGUE", epilogue_code.trim_end());
        let _ = writeln!(out, "{spliced}");
    } else {
        let _ = writeln!(out, "{body_code}");
    }

    let has_manual_pdl_trigger = explicit_manual_pdl
        || body_code.contains("pdl_trigger")
        || helper_code.contains("pdl_trigger")
        || prelude_manual_pdl;
    if effective_pdl && !has_manual_pdl_trigger && !matches!(sched.pdl.trigger, PdlTrigger::None) {
        if has_pdl_active_param {
            let _ = writeln!(out, "    if (pdl_active) {{ siphon_dsl::pdl_trigger(); }}");
        } else {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
    }

    let _ = writeln!(out, "}}");
    Ok(custom.grid_expr)
}

fn cuda_to_f32(enc: QuantEncoding, expr: &str) -> String {
    match enc {
        QuantEncoding::Bf16 => format!("__bfloat162float({expr})"),
        QuantEncoding::F16 => format!("__half2float({expr})"),
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
            format!("siphon_dsl::decode_e4m3({expr})")
        }
        _ => format!("static_cast<float>({expr})"),
    }
}

fn cuda_from_f32(enc: QuantEncoding, expr: &str) -> String {
    match enc {
        QuantEncoding::Bf16 => format!("__float2bfloat16({expr})"),
        QuantEncoding::F16 => format!("__float2half({expr})"),
        _ => format!("static_cast<{}>({expr})", enc.cuda_storage_type()),
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "General transposed/accumulating CUDA tiled GEMM for training dX and dW."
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
    pdl_enabled: bool,
) -> [u32; 3] {
    let tm = 32u32;
    let tn = 32u32;
    let tk = 16u32;
    let grid_x = (n as u32).div_ceil(tn).max(1);
    let grid_y = (m as u32).div_ceil(tm).max(1);
    let threads = program.schedule.block_threads.max(128);
    let a_p = ptr_param(
        act_enc.cuda_storage_type(),
        "a",
        ArgRole::ActivationIn,
        true,
        pdl_enabled,
    );
    let b_p = ptr_param(
        weight_enc.cuda_storage_type(),
        "b",
        ArgRole::ReadOnlyWeight,
        true,
        pdl_enabled,
    );
    let c_p = ptr_param(
        out_enc.cuda_storage_type(),
        "out",
        ArgRole::Output,
        false,
        pdl_enabled,
    );
    let a_load = cuda_to_f32(act_enc, "a[a_idx]");
    let b_load = cuda_to_f32(weight_enc, "b[b_idx]");
    let c_load = cuda_to_f32(out_enc, "out[c_idx]");
    let c_store = cuda_from_f32(out_enc, "val");
    let ta_lit = if trans_a { "true" } else { "false" };
    let tb_lit = if trans_b { "true" } else { "false" };
    let acc_lit = if accumulate { "true" } else { "false" };
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}(\n\
             {a_p},\n\
             {b_p},\n\
             {c_p},\n\
             int M, int N, int K\n\
         ) {{\n\
             constexpr int kTileM = {tm}, kTileN = {tn}, kTileK = {tk};\n\
             constexpr bool kTransA = {ta_lit}, kTransB = {tb_lit}, kAccum = {acc_lit};\n\
             (void)sizeof(int[{m}]); (void)sizeof(int[{n}]); (void)sizeof(int[{k}]);\n\
             __shared__ float sa[kTileM][kTileK + 1];\n\
             __shared__ float sb[kTileN][kTileK + 1];\n\
             int tid = static_cast<int>(threadIdx.x);\n\
             int m0 = static_cast<int>(blockIdx.y) * kTileM;\n\
             int n0 = static_cast<int>(blockIdx.x) * kTileN;\n\
             int r_base = (tid / 16) * 4;\n\
             int c_base = (tid % 16) * 2;\n\
             float acc00 = 0.f, acc01 = 0.f, acc10 = 0.f, acc11 = 0.f;\n\
             float acc20 = 0.f, acc21 = 0.f, acc30 = 0.f, acc31 = 0.f;\n\
             for (int k0 = 0; k0 < K; k0 += kTileK) {{\n\
                 for (int idx = tid; idx < kTileM * kTileK; idx += blockDim.x) {{\n\
                     int r = idx / kTileK, c = idx % kTileK;\n\
                     int gm = m0 + r, gk = k0 + c;\n\
                     float v = 0.f;\n\
                     if (gm < M && gk < K) {{\n\
                         size_t a_idx = kTransA ? (static_cast<size_t>(gk) * M + gm) : (static_cast<size_t>(gm) * K + gk);\n\
                         v = {a_load};\n\
                     }}\n\
                     sa[r][c] = v;\n\
                 }}\n\
                 for (int idx = tid; idx < kTileN * kTileK; idx += blockDim.x) {{\n\
                     int r = idx / kTileK, c = idx % kTileK;\n\
                     int gn = n0 + r, gk = k0 + c;\n\
                     float v = 0.f;\n\
                     if (gn < N && gk < K) {{\n\
                         size_t b_idx = kTransB ? (static_cast<size_t>(gn) * K + gk) : (static_cast<size_t>(gk) * N + gn);\n\
                         v = {b_load};\n\
                     }}\n\
                     sb[r][c] = v;\n\
                 }}\n\
                 __syncthreads();\n\
                 if (r_base + 3 < kTileM && c_base + 1 < kTileN) {{\n\
                     #pragma unroll\n\
                     for (int kk = 0; kk < kTileK; ++kk) {{\n\
                         float b0 = sb[c_base + 0][kk];\n\
                         float b1 = sb[c_base + 1][kk];\n\
                         float a0 = sa[r_base + 0][kk], a1 = sa[r_base + 1][kk];\n\
                         float a2 = sa[r_base + 2][kk], a3 = sa[r_base + 3][kk];\n\
                         acc00 = fmaf(a0, b0, acc00); acc01 = fmaf(a0, b1, acc01);\n\
                         acc10 = fmaf(a1, b0, acc10); acc11 = fmaf(a1, b1, acc11);\n\
                         acc20 = fmaf(a2, b0, acc20); acc21 = fmaf(a2, b1, acc21);\n\
                         acc30 = fmaf(a3, b0, acc30); acc31 = fmaf(a3, b1, acc31);\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
             float vals[8] = {{acc00, acc01, acc10, acc11, acc20, acc21, acc30, acc31}};\n\
             if (r_base + 3 < kTileM && c_base + 1 < kTileN) {{\n\
                 #pragma unroll\n\
                 for (int dr = 0; dr < 4; ++dr) {{\n\
                     #pragma unroll\n\
                     for (int dc = 0; dc < 2; ++dc) {{\n\
                         int gm = m0 + r_base + dr, gn = n0 + c_base + dc;\n\
                         if (gm < M && gn < N) {{\n\
                             size_t c_idx = static_cast<size_t>(gm) * N + gn;\n\
                             float val = vals[dr * 2 + dc];\n\
                             if (kAccum) val += {c_load};\n\
                             out[c_idx] = {c_store};\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}\n\
         }}"
    );
    [grid_x, grid_y, 1]
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits 2-pass online-softmax uint4 vectorized BF16 fast path plus general scalar fallback for CrossEntropyLoss."
)]
fn emit_cross_entropy_loss(
    out: &mut String,
    sym: &str,
    vocab_size: usize,
    act_enc: QuantEncoding,
    backward: bool,
    program: &KernelProgram,
    pdl_enabled: bool,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let warps = threads.div_ceil(32);
    let logits_p = ptr_param(
        act_enc.cuda_storage_type(),
        "logits",
        ArgRole::ActivationIn,
        true,
        pdl_enabled,
    );
    let tgt_p = ptr_param("uint32_t", "targets", ArgRole::Metadata, true, pdl_enabled);
    let loss_p = ptr_param("float", "loss_out", ArgRole::Output, false, pdl_enabled);
    let dl_p = ptr_param(
        act_enc.cuda_storage_type(),
        "d_logits",
        ArgRole::Output,
        false,
        pdl_enabled,
    );
    let load_l = cuda_to_f32(act_enc, "lrow[c]");
    let load_tgt = cuda_to_f32(act_enc, "lrow[tgt]");
    let store_dl = cuda_from_f32(act_enc, "g");
    let bwd_lit = if backward { "true" } else { "false" };
    let bf16_fast = if act_enc == QuantEncoding::Bf16 {
        format!(
            "    // Native sm_89 2-pass online softmax (uint4 8x BF16 + MUFU.EX2 + cache-streaming d_logits store):\n\
                 // Cuts HBM reads by 33% (Fwd+Bwd) / 50% (Fwd-only) vs 3-pass scalar expf.\n\
                 if ((vocab_size & 7) == 0) {{\n\
                     constexpr float kLog2E = 1.4426950408889634f;\n\
                     constexpr float kLn2 = 0.6931471805599453f;\n\
                     const int vecs = vocab_size >> 3;\n\
                     const uint4* l_v = reinterpret_cast<const uint4*>(lrow);\n\
                     if (tgt == ignore_index || static_cast<int>(tgt) >= vocab_size) {{\n\
                         if (tid == 0) loss_out[row] = 0.f;\n\
                         if (kBackward) {{\n\
                             uint4* d_v = reinterpret_cast<uint4*>(d_logits + static_cast<size_t>(row) * vocab_size);\n\
                             const uint4 z = make_uint4(0u, 0u, 0u, 0u);\n\
                             for (int v = tid; v < vecs; v += blockDim.x) siphon_dsl::st_global_cs_u4(&d_v[v], z);\n\
                         }}\n\
                         return;\n\
                     }}\n\
                     float m_loc = -1.0e30f;\n\
                     float d_loc = 0.0f;\n\
                     for (int v = tid; v < vecs; v += blockDim.x) {{\n\
                         const uint4 lv = l_v[v];\n\
                         const float x0 = siphon_dsl::bf16_lo(lv.x), x1 = siphon_dsl::bf16_hi(lv.x);\n\
                         const float x2 = siphon_dsl::bf16_lo(lv.y), x3 = siphon_dsl::bf16_hi(lv.y);\n\
                         const float x4 = siphon_dsl::bf16_lo(lv.z), x5 = siphon_dsl::bf16_hi(lv.z);\n\
                         const float x6 = siphon_dsl::bf16_lo(lv.w), x7 = siphon_dsl::bf16_hi(lv.w);\n\
                         const float v_max = fmaxf(fmaxf(fmaxf(x0, x1), fmaxf(x2, x3)), fmaxf(fmaxf(x4, x5), fmaxf(x6, x7)));\n\
                         const float m_new = fmaxf(m_loc, v_max);\n\
                         const float neg_m_log2 = -m_new * kLog2E;\n\
                         const float sc = siphon_dsl::ex2_approx_ftz(fmaf(m_loc, kLog2E, neg_m_log2));\n\
                         float s8 = siphon_dsl::ex2_approx_ftz(fmaf(x0, kLog2E, neg_m_log2))\n\
                                  + siphon_dsl::ex2_approx_ftz(fmaf(x1, kLog2E, neg_m_log2))\n\
                                  + siphon_dsl::ex2_approx_ftz(fmaf(x2, kLog2E, neg_m_log2))\n\
                                  + siphon_dsl::ex2_approx_ftz(fmaf(x3, kLog2E, neg_m_log2))\n\
                                  + siphon_dsl::ex2_approx_ftz(fmaf(x4, kLog2E, neg_m_log2))\n\
                                  + siphon_dsl::ex2_approx_ftz(fmaf(x5, kLog2E, neg_m_log2))\n\
                                  + siphon_dsl::ex2_approx_ftz(fmaf(x6, kLog2E, neg_m_log2))\n\
                                  + siphon_dsl::ex2_approx_ftz(fmaf(x7, kLog2E, neg_m_log2));\n\
                         d_loc = fmaf(d_loc, sc, s8);\n\
                         m_loc = m_new;\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int off = 16; off > 0; off >>= 1) {{\n\
                         const float om = __shfl_xor_sync(0xffffffffu, m_loc, off);\n\
                         const float od = __shfl_xor_sync(0xffffffffu, d_loc, off);\n\
                         const float mn = fmaxf(m_loc, om);\n\
                         d_loc = d_loc * siphon_dsl::ex2_approx_ftz((m_loc - mn) * kLog2E)\n\
                               + od    * siphon_dsl::ex2_approx_ftz((om    - mn) * kLog2E);\n\
                         m_loc = mn;\n\
                     }}\n\
                     if (lane == 0) {{ s_max[wid] = m_loc; s_sum[wid] = d_loc; }}\n\
                     __syncthreads();\n\
                     float rmax = (lane < {warps}) ? s_max[lane] : -1.0e30f;\n\
                     float rsum = (lane < {warps}) ? s_sum[lane] : 0.0f;\n\
                     #pragma unroll\n\
                     for (int off = 16; off > 0; off >>= 1) {{\n\
                         const float om = __shfl_xor_sync(0xffffffffu, rmax, off);\n\
                         const float od = __shfl_xor_sync(0xffffffffu, rsum, off);\n\
                         const float mn = fmaxf(rmax, om);\n\
                         rsum = rsum * siphon_dsl::ex2_approx_ftz((rmax - mn) * kLog2E)\n\
                              + od   * siphon_dsl::ex2_approx_ftz((om   - mn) * kLog2E);\n\
                         rmax = mn;\n\
                     }}\n\
                     const float lse_log2 = fmaf(rmax, kLog2E, log2f(rsum));\n\
                     if (tid == 0) loss_out[row] = lse_log2 * kLn2 - __bfloat162float(lrow[tgt]);\n\
                     if (kBackward) {{\n\
                         auto pack_bf16x2 = [](float a, float b) -> uint32_t {{\n\
                             const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);\n\
                             return *reinterpret_cast<const uint32_t*>(&p);\n\
                         }};\n\
                         uint4* d_v = reinterpret_cast<uint4*>(d_logits + static_cast<size_t>(row) * vocab_size);\n\
                         const int tgt_i = static_cast<int>(tgt);\n\
                         const int tgt_vec = tgt_i >> 3;\n\
                         for (int v = tid; v < vecs; v += blockDim.x) {{\n\
                             const uint4 lv = l_v[v];\n\
                             float p0 = siphon_dsl::ex2_approx_ftz(fmaf(siphon_dsl::bf16_lo(lv.x), kLog2E, -lse_log2));\n\
                             float p1 = siphon_dsl::ex2_approx_ftz(fmaf(siphon_dsl::bf16_hi(lv.x), kLog2E, -lse_log2));\n\
                             float p2 = siphon_dsl::ex2_approx_ftz(fmaf(siphon_dsl::bf16_lo(lv.y), kLog2E, -lse_log2));\n\
                             float p3 = siphon_dsl::ex2_approx_ftz(fmaf(siphon_dsl::bf16_hi(lv.y), kLog2E, -lse_log2));\n\
                             float p4 = siphon_dsl::ex2_approx_ftz(fmaf(siphon_dsl::bf16_lo(lv.z), kLog2E, -lse_log2));\n\
                             float p5 = siphon_dsl::ex2_approx_ftz(fmaf(siphon_dsl::bf16_hi(lv.z), kLog2E, -lse_log2));\n\
                             float p6 = siphon_dsl::ex2_approx_ftz(fmaf(siphon_dsl::bf16_lo(lv.w), kLog2E, -lse_log2));\n\
                             float p7 = siphon_dsl::ex2_approx_ftz(fmaf(siphon_dsl::bf16_hi(lv.w), kLog2E, -lse_log2));\n\
                             if (v == tgt_vec) {{\n\
                                 const int lane_t = tgt_i & 7;\n\
                                 if (lane_t == 0) p0 -= 1.0f; else if (lane_t == 1) p1 -= 1.0f;\n\
                                 else if (lane_t == 2) p2 -= 1.0f; else if (lane_t == 3) p3 -= 1.0f;\n\
                                 else if (lane_t == 4) p4 -= 1.0f; else if (lane_t == 5) p5 -= 1.0f;\n\
                                 else if (lane_t == 6) p6 -= 1.0f; else p7 -= 1.0f;\n\
                             }}\n\
                             const uint4 out_v = make_uint4(\n\
                                 pack_bf16x2(p0 * grad_scale, p1 * grad_scale),\n\
                                 pack_bf16x2(p2 * grad_scale, p3 * grad_scale),\n\
                                 pack_bf16x2(p4 * grad_scale, p5 * grad_scale),\n\
                                 pack_bf16x2(p6 * grad_scale, p7 * grad_scale));\n\
                             siphon_dsl::st_global_cs_u4(&d_v[v], out_v);\n\
                         }}\n\
                     }}\n\
                     return;\n\
                 }}\n"
        )
    } else {
        String::new()
    };
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}(\n\
             {logits_p}, {tgt_p}, {loss_p}, {dl_p},\n\
             int num_rows, int vocab_size, uint32_t ignore_index, float grad_scale\n\
         ) {{\n\
             constexpr bool kBackward = {bwd_lit};\n\
             (void)sizeof(int[{vocab_size}]);\n\
             int row = static_cast<int>(blockIdx.x);\n\
             if (row >= num_rows) return;\n\
             int tid = static_cast<int>(threadIdx.x);\n\
             int lane = tid & 31, wid = tid >> 5;\n\
             uint32_t tgt = targets[row];\n\
             const {ty}* lrow = logits + static_cast<size_t>(row) * vocab_size;\n\
             __shared__ float s_max[{warps}], s_sum[{warps}];\n\
{bf16_fast}\
             if (tgt == ignore_index || static_cast<int>(tgt) >= vocab_size) {{\n\
                 if (tid == 0) loss_out[row] = 0.f;\n\
                 if (kBackward) {{\n\
                     {ty}* drow = d_logits + static_cast<size_t>(row) * vocab_size;\n\
                     float g = 0.f;\n\
                     for (int c = tid; c < vocab_size; c += blockDim.x) drow[c] = {store_dl};\n\
                 }}\n\
                 return;\n\
             }}\n\
             float lmax = -1e30f;\n\
             for (int c = tid; c < vocab_size; c += blockDim.x) lmax = fmaxf(lmax, {load_l});\n\
             for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));\n\
             if (lane == 0) s_max[wid] = lmax;\n\
             __syncthreads();\n\
             float rmax = -1e30f;\n\
             for (int w = 0; w < {warps}; ++w) rmax = fmaxf(rmax, s_max[w]);\n\
             float lsum = 0.f;\n\
             for (int c = tid; c < vocab_size; c += blockDim.x) lsum += expf({load_l} - rmax);\n\
             for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, off);\n\
             if (lane == 0) s_sum[wid] = lsum;\n\
             __syncthreads();\n\
             float sum_exp = 0.f;\n\
             for (int w = 0; w < {warps}; ++w) sum_exp += s_sum[w];\n\
             if (tid == 0) loss_out[row] = rmax + logf(sum_exp) - {load_tgt};\n\
             if (kBackward) {{\n\
                 float inv_s = 1.f / sum_exp;\n\
                 {ty}* drow = d_logits + static_cast<size_t>(row) * vocab_size;\n\
                 for (int c = tid; c < vocab_size; c += blockDim.x) {{\n\
                     float p = expf({load_l} - rmax) * inv_s;\n\
                     float g = (c == static_cast<int>(tgt) ? (p - 1.f) : p) * grad_scale;\n\
                     drow[c] = {store_dl};\n\
                 }}\n\
             }}\n\
         }}",
        ty = act_enc.cuda_storage_type(),
    );
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Passes unpacked KernelBody::RmsNormBwd fields and standard ML gradient names (d_y, d_x, d_w) for vectorized CUDA codegen."
)]
fn emit_rms_norm_bwd(
    out: &mut String,
    sym: &str,
    hidden: usize,
    eps: f32,
    one_plus_weight: bool,
    act_enc: QuantEncoding,
    program: &KernelProgram,
    pdl_enabled: bool,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let warps = threads.div_ceil(32);
    let ty = act_enc.cuda_storage_type();
    let dy_p = ptr_param(ty, "d_y", ArgRole::ActivationIn, true, pdl_enabled);
    let x_p = ptr_param(ty, "x", ArgRole::ActivationIn, true, pdl_enabled);
    let w_p = ptr_param(ty, "weight", ArgRole::ReadOnlyWeight, true, pdl_enabled);
    let dx_p = ptr_param(ty, "d_x", ArgRole::Output, false, pdl_enabled);
    let dw_p = ptr_param("float", "d_w", ArgRole::Output, false, pdl_enabled);
    let lx = cuda_to_f32(act_enc, "xr[c]");
    let ldy = cuda_to_f32(act_enc, "dyr[c]");
    let lw = cuda_to_f32(act_enc, "weight[c]");
    let sdx = cuda_from_f32(act_enc, "dxv");
    let opw_lit = if one_plus_weight { "true" } else { "false" };
    let w_bias = if one_plus_weight { "1.0f + " } else { "" };

    let max_reg_vecs = ((hidden as u32).div_ceil(threads * 8)).clamp(1, 4);
    let bf16_fast = if act_enc == QuantEncoding::Bf16 {
        format!(
            "    // Vectorized uint4 (8x BF16) persistent multi-row fast path:\n\
                 // Caches x & d_y in registers (L1 __ldg on weight), accumulates d_w across all rows per CTA (1 atomicAdd/col/CTA).\n\
                 constexpr int kMaxRegVecs = {max_reg_vecs};\n\
                 if ((hidden & 7) == 0 && (hidden >> 3) <= kBlockThreads * kMaxRegVecs) {{\n\
                     auto pack_bf16x2 = [](float a, float b) -> uint32_t {{\n\
                         const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);\n\
                         return *reinterpret_cast<const uint32_t*>(&p);\n\
                     }};\n\
                     const int vecs = hidden >> 3;\n\
                     const uint4* w_v = reinterpret_cast<const uint4*>(weight);\n\
                     float dw_acc[kMaxRegVecs][8];\n\
                     #pragma unroll\n\
                     for (int it = 0; it < kMaxRegVecs; ++it) {{\n\
                         #pragma unroll\n\
                         for (int j = 0; j < 8; ++j) dw_acc[it][j] = 0.0f;\n\
                     }}\n\
                     const float inv_h = 1.0f / static_cast<float>(hidden);\n\
                     int row_iter = 0;\n\
                     for (int row = static_cast<int>(blockIdx.x); row < num_rows; row += static_cast<int>(gridDim.x), ++row_iter) {{\n\
                         const int buf = row_iter & 1;\n\
                         const size_t base_v = (static_cast<size_t>(row) * static_cast<size_t>(hidden)) >> 3;\n\
                         const uint4* x_v = reinterpret_cast<const uint4*>(x) + base_v;\n\
                         const uint4* dy_v = reinterpret_cast<const uint4*>(d_y) + base_v;\n\
                         uint4* dx_v = reinterpret_cast<uint4*>(d_x) + base_v;\n\
                         uint4 x_c[kMaxRegVecs];\n\
                         uint4 dy_c[kMaxRegVecs];\n\
                         float lsq = 0.0f, ldot = 0.0f;\n\
                         #pragma unroll\n\
                         for (int it = 0; it < kMaxRegVecs; ++it) {{\n\
                             const int v = tid + it * kBlockThreads;\n\
                             if (v < vecs) {{\n\
                                 const uint4 xv = x_v[v];\n\
                                 const uint4 dyv = dy_v[v];\n\
                                 const uint4 wv = __ldg(w_v + v);\n\
                                 x_c[it] = xv; dy_c[it] = dyv;\n\
                                 const float x0 = siphon_dsl::bf16_lo(xv.x), x1 = siphon_dsl::bf16_hi(xv.x);\n\
                                 const float x2 = siphon_dsl::bf16_lo(xv.y), x3 = siphon_dsl::bf16_hi(xv.y);\n\
                                 const float x4 = siphon_dsl::bf16_lo(xv.z), x5 = siphon_dsl::bf16_hi(xv.z);\n\
                                 const float x6 = siphon_dsl::bf16_lo(xv.w), x7 = siphon_dsl::bf16_hi(xv.w);\n\
                                 lsq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, lsq))));\n\
                                 lsq = fmaf(x4, x4, fmaf(x5, x5, fmaf(x6, x6, fmaf(x7, x7, lsq))));\n\
                                 ldot = fmaf(siphon_dsl::bf16_lo(dyv.x) * ({w_bias}siphon_dsl::bf16_lo(wv.x)), x0, ldot);\n\
                                 ldot = fmaf(siphon_dsl::bf16_hi(dyv.x) * ({w_bias}siphon_dsl::bf16_hi(wv.x)), x1, ldot);\n\
                                 ldot = fmaf(siphon_dsl::bf16_lo(dyv.y) * ({w_bias}siphon_dsl::bf16_lo(wv.y)), x2, ldot);\n\
                                 ldot = fmaf(siphon_dsl::bf16_hi(dyv.y) * ({w_bias}siphon_dsl::bf16_hi(wv.y)), x3, ldot);\n\
                                 ldot = fmaf(siphon_dsl::bf16_lo(dyv.z) * ({w_bias}siphon_dsl::bf16_lo(wv.z)), x4, ldot);\n\
                                 ldot = fmaf(siphon_dsl::bf16_hi(dyv.z) * ({w_bias}siphon_dsl::bf16_hi(wv.z)), x5, ldot);\n\
                                 ldot = fmaf(siphon_dsl::bf16_lo(dyv.w) * ({w_bias}siphon_dsl::bf16_lo(wv.w)), x6, ldot);\n\
                                 ldot = fmaf(siphon_dsl::bf16_hi(dyv.w) * ({w_bias}siphon_dsl::bf16_hi(wv.w)), x7, ldot);\n\
                             }}\n\
                         }}\n\
                         lsq = siphon_dsl::warp_reduce_sum(lsq);\n\
                         ldot = siphon_dsl::warp_reduce_sum(ldot);\n\
                         if (lane == 0) {{ s_sq[buf][wid] = lsq; s_dot[buf][wid] = ldot; }}\n\
                         __syncthreads();\n\
                         float tsq = (lane < kWarps) ? s_sq[buf][lane] : 0.0f;\n\
                         float tdot = (lane < kWarps) ? s_dot[buf][lane] : 0.0f;\n\
                         tsq = siphon_dsl::warp_reduce_sum(tsq);\n\
                         tdot = siphon_dsl::warp_reduce_sum(tdot);\n\
                         const float inv_rms = rsqrtf(tsq * inv_h + eps);\n\
                         const float coeff = tdot * inv_rms * inv_rms * inv_rms * inv_h;\n\
                         #pragma unroll\n\
                         for (int it = 0; it < kMaxRegVecs; ++it) {{\n\
                             const int v = tid + it * kBlockThreads;\n\
                             if (v < vecs) {{\n\
                                 const uint4 xv = x_c[it];\n\
                                 const uint4 dyv = dy_c[it];\n\
                                 const uint4 wv = __ldg(w_v + v);\n\
                                 const float x0 = siphon_dsl::bf16_lo(xv.x), x1 = siphon_dsl::bf16_hi(xv.x);\n\
                                 const float x2 = siphon_dsl::bf16_lo(xv.y), x3 = siphon_dsl::bf16_hi(xv.y);\n\
                                 const float x4 = siphon_dsl::bf16_lo(xv.z), x5 = siphon_dsl::bf16_hi(xv.z);\n\
                                 const float x6 = siphon_dsl::bf16_lo(xv.w), x7 = siphon_dsl::bf16_hi(xv.w);\n\
                                 const float d0 = siphon_dsl::bf16_lo(dyv.x), d1 = siphon_dsl::bf16_hi(dyv.x);\n\
                                 const float d2 = siphon_dsl::bf16_lo(dyv.y), d3 = siphon_dsl::bf16_hi(dyv.y);\n\
                                 const float d4 = siphon_dsl::bf16_lo(dyv.z), d5 = siphon_dsl::bf16_hi(dyv.z);\n\
                                 const float d6 = siphon_dsl::bf16_lo(dyv.w), d7 = siphon_dsl::bf16_hi(dyv.w);\n\
                                 const float dx0 = fmaf(d0 * ({w_bias}siphon_dsl::bf16_lo(wv.x)), inv_rms, -x0 * coeff);\n\
                                 const float dx1 = fmaf(d1 * ({w_bias}siphon_dsl::bf16_hi(wv.x)), inv_rms, -x1 * coeff);\n\
                                 const float dx2 = fmaf(d2 * ({w_bias}siphon_dsl::bf16_lo(wv.y)), inv_rms, -x2 * coeff);\n\
                                 const float dx3 = fmaf(d3 * ({w_bias}siphon_dsl::bf16_hi(wv.y)), inv_rms, -x3 * coeff);\n\
                                 const float dx4 = fmaf(d4 * ({w_bias}siphon_dsl::bf16_lo(wv.z)), inv_rms, -x4 * coeff);\n\
                                 const float dx5 = fmaf(d5 * ({w_bias}siphon_dsl::bf16_hi(wv.z)), inv_rms, -x5 * coeff);\n\
                                 const float dx6 = fmaf(d6 * ({w_bias}siphon_dsl::bf16_lo(wv.w)), inv_rms, -x6 * coeff);\n\
                                 const float dx7 = fmaf(d7 * ({w_bias}siphon_dsl::bf16_hi(wv.w)), inv_rms, -x7 * coeff);\n\
                                 siphon_dsl::st_global_cs_u4(&dx_v[v], make_uint4(pack_bf16x2(dx0, dx1), pack_bf16x2(dx2, dx3), pack_bf16x2(dx4, dx5), pack_bf16x2(dx6, dx7)));\n\
                                 dw_acc[it][0] = fmaf(d0 * x0, inv_rms, dw_acc[it][0]);\n\
                                 dw_acc[it][1] = fmaf(d1 * x1, inv_rms, dw_acc[it][1]);\n\
                                 dw_acc[it][2] = fmaf(d2 * x2, inv_rms, dw_acc[it][2]);\n\
                                 dw_acc[it][3] = fmaf(d3 * x3, inv_rms, dw_acc[it][3]);\n\
                                 dw_acc[it][4] = fmaf(d4 * x4, inv_rms, dw_acc[it][4]);\n\
                                 dw_acc[it][5] = fmaf(d5 * x5, inv_rms, dw_acc[it][5]);\n\
                                 dw_acc[it][6] = fmaf(d6 * x6, inv_rms, dw_acc[it][6]);\n\
                                 dw_acc[it][7] = fmaf(d7 * x7, inv_rms, dw_acc[it][7]);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int it = 0; it < kMaxRegVecs; ++it) {{\n\
                         const int v = tid + it * kBlockThreads;\n\
                         if (v < vecs) {{\n\
                             const int c0 = v << 3;\n\
                             #pragma unroll\n\
                             for (int j = 0; j < 8; ++j) {{\n\
                                 atomicAdd(&d_w[c0 + j], dw_acc[it][j]);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     return;\n\
                 }}\n"
        )
    } else {
        String::new()
    };

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}(\n\
             {dy_p}, {x_p}, {w_p}, {dx_p}, {dw_p},\n\
             int num_rows, int hidden, float eps\n\
         ) {{\n\
             constexpr bool kOnePlusWeight = {opw_lit};\n\
             constexpr int kBlockThreads = {threads};\n\
             constexpr int kWarps = {warps};\n\
             (void)sizeof(int[{hidden}]); (void){eps:?}f;\n\
             int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wid = tid >> 5;\n\
             __shared__ float s_sq[2][{warps}], s_dot[2][{warps}];\n\
{bf16_fast}\
             for (int row = static_cast<int>(blockIdx.x); row < num_rows; row += static_cast<int>(gridDim.x)) {{\n\
                 const {ty}* xr = x + static_cast<size_t>(row) * hidden;\n\
                 const {ty}* dyr = d_y + static_cast<size_t>(row) * hidden;\n\
                 {ty}* dxr = d_x + static_cast<size_t>(row) * hidden;\n\
                 float lsq = 0.f, ldot = 0.f;\n\
                 for (int c = tid; c < hidden; c += blockDim.x) {{\n\
                     float xv = {lx}, dyv = {ldy}, wv = {lw};\n\
                     float ew = kOnePlusWeight ? (1.f + wv) : wv;\n\
                     lsq += xv * xv;\n\
                     ldot += dyv * ew * xv;\n\
                 }}\n\
                 for (int off = 16; off > 0; off >>= 1) {{\n\
                     lsq += __shfl_xor_sync(0xffffffffu, lsq, off);\n\
                     ldot += __shfl_xor_sync(0xffffffffu, ldot, off);\n\
                 }}\n\
                 if (lane == 0) {{ s_sq[0][wid] = lsq; s_dot[0][wid] = ldot; }}\n\
                 __syncthreads();\n\
                 float tsq = 0.f, tdot = 0.f;\n\
                 for (int w = 0; w < {warps}; ++w) {{ tsq += s_sq[0][w]; tdot += s_dot[0][w]; }}\n\
                 float inv_rms = rsqrtf(tsq / static_cast<float>(hidden) + eps);\n\
                 float coeff = tdot * inv_rms * inv_rms * inv_rms / static_cast<float>(hidden);\n\
                 for (int c = tid; c < hidden; c += blockDim.x) {{\n\
                     float xv = {lx}, dyv = {ldy}, wv = {lw};\n\
                     float ew = kOnePlusWeight ? (1.f + wv) : wv;\n\
                     float dxv = dyv * ew * inv_rms - xv * coeff;\n\
                     dxr[c] = {sdx};\n\
                     atomicAdd(&d_w[c], dyv * xv * inv_rms);\n\
                 }}\n\
                 __syncthreads();\n\
             }}\n\
         }}"
    );
    [128, 1, 1]
}

#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Standard ML gradient parameter names (d_y, d_gate, d_up) and vectorized BF16/F32 CUDA codegen."
)]
fn emit_silu_mul_bwd(
    out: &mut String,
    sym: &str,
    hidden: usize,
    act_enc: QuantEncoding,
    program: &KernelProgram,
    pdl_enabled: bool,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let ty = act_enc.cuda_storage_type();
    let dy_p = ptr_param(ty, "d_y", ArgRole::ActivationIn, true, pdl_enabled);
    let g_p = ptr_param(ty, "gate", ArgRole::ActivationIn, true, pdl_enabled);
    let u_p = ptr_param(ty, "up", ArgRole::ActivationIn, true, pdl_enabled);
    let dg_p = ptr_param(ty, "d_gate", ArgRole::Output, false, pdl_enabled);
    let du_p = ptr_param(ty, "d_up", ArgRole::Output, false, pdl_enabled);
    if act_enc == QuantEncoding::Bf16 {
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
             void {sym}({dy_p}, {g_p}, {u_p}, {dg_p}, {du_p}, int num_elems) {{\n\
                 (void)sizeof(int[{hidden}]);\n\
                 const int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);\n\
                 const int stride = static_cast<int>(gridDim.x * blockDim.x);\n\
                 const int vec_n = num_elems >> 3;\n\
                 const uint4* dy_v = reinterpret_cast<const uint4*>(d_y);\n\
                 const uint4* g_v  = reinterpret_cast<const uint4*>(gate);\n\
                 const uint4* u_v  = reinterpret_cast<const uint4*>(up);\n\
                 uint4* dg_v = reinterpret_cast<uint4*>(d_gate);\n\
                 uint4* du_v = reinterpret_cast<uint4*>(d_up);\n\
                 auto eval_pair = [](uint32_t dyp, uint32_t gp, uint32_t up_, uint32_t& dgp, uint32_t& dup) {{\n\
                     constexpr float kNegLog2E = -1.4426950408889634f;\n\
                     const float dy0 = siphon_dsl::bf16_lo(dyp), dy1 = siphon_dsl::bf16_hi(dyp);\n\
                     const float g0  = siphon_dsl::bf16_lo(gp),  g1  = siphon_dsl::bf16_hi(gp);\n\
                     const float u0  = siphon_dsl::bf16_lo(up_), u1  = siphon_dsl::bf16_hi(up_);\n\
                     const float sig0 = __frcp_rn(1.0f + siphon_dsl::ex2_approx_ftz(g0 * kNegLog2E));\n\
                     const float sig1 = __frcp_rn(1.0f + siphon_dsl::ex2_approx_ftz(g1 * kNegLog2E));\n\
                     const float dg0 = dy0 * u0 * sig0 * fmaf(g0, 1.0f - sig0, 1.0f);\n\
                     const float dg1 = dy1 * u1 * sig1 * fmaf(g1, 1.0f - sig1, 1.0f);\n\
                     const float du0 = dy0 * g0 * sig0;\n\
                     const float du1 = dy1 * g1 * sig1;\n\
                     const __nv_bfloat162 pg = __floats2bfloat162_rn(dg0, dg1);\n\
                     const __nv_bfloat162 pu = __floats2bfloat162_rn(du0, du1);\n\
                     dgp = *reinterpret_cast<const uint32_t*>(&pg);\n\
                     dup = *reinterpret_cast<const uint32_t*>(&pu);\n\
                 }};\n\
                 for (int idx = gid; idx < vec_n; idx += stride) {{\n\
                     const uint4 dv = dy_v[idx], gv = g_v[idx], uv = u_v[idx];\n\
                     uint4 og, ou;\n\
                     eval_pair(dv.x, gv.x, uv.x, og.x, ou.x);\n\
                     eval_pair(dv.y, gv.y, uv.y, og.y, ou.y);\n\
                     eval_pair(dv.z, gv.z, uv.z, og.z, ou.z);\n\
                     eval_pair(dv.w, gv.w, uv.w, og.w, ou.w);\n\
                     siphon_dsl::st_global_cs_u4(&dg_v[idx], og);\n\
                     siphon_dsl::st_global_cs_u4(&du_v[idx], ou);\n\
                 }}\n\
                 for (int i = (vec_n << 3) + gid; i < num_elems; i += stride) {{\n\
                     const float dy = __bfloat162float(d_y[i]);\n\
                     const float g = __bfloat162float(gate[i]);\n\
                     const float u = __bfloat162float(up[i]);\n\
                     const float sig = 1.0f / (1.0f + expf(-g));\n\
                     d_gate[i] = __float2bfloat16_rn(dy * u * sig * fmaf(g, 1.0f - sig, 1.0f));\n\
                     d_up[i] = __float2bfloat16_rn(dy * g * sig);\n\
                 }}\n\
             }}"
        );
        return [(hidden as u32).div_ceil(threads * 8).max(1), 1, 1];
    }
    if act_enc == QuantEncoding::F32 {
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
             void {sym}({dy_p}, {g_p}, {u_p}, {dg_p}, {du_p}, int num_elems) {{\n\
                 (void)sizeof(int[{hidden}]);\n\
                 const int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);\n\
                 const int stride = static_cast<int>(gridDim.x * blockDim.x);\n\
                 const int vec_n = num_elems >> 2;\n\
                 const float4* dy_v = reinterpret_cast<const float4*>(d_y);\n\
                 const float4* g_v  = reinterpret_cast<const float4*>(gate);\n\
                 const float4* u_v  = reinterpret_cast<const float4*>(up);\n\
                 float4* dg_v = reinterpret_cast<float4*>(d_gate);\n\
                 float4* du_v = reinterpret_cast<float4*>(d_up);\n\
                 auto eval1 = [](float dy, float g, float u, float& dg, float& du) {{\n\
                     const float sig = 1.0f / (1.0f + expf(-g));\n\
                     dg = dy * u * sig * fmaf(g, 1.0f - sig, 1.0f);\n\
                     du = dy * g * sig;\n\
                 }};\n\
                 for (int idx = gid; idx < vec_n; idx += stride) {{\n\
                     const float4 dv = dy_v[idx], gv = g_v[idx], uv = u_v[idx];\n\
                     float4 og, ou;\n\
                     eval1(dv.x, gv.x, uv.x, og.x, ou.x);\n\
                     eval1(dv.y, gv.y, uv.y, og.y, ou.y);\n\
                     eval1(dv.z, gv.z, uv.z, og.z, ou.z);\n\
                     eval1(dv.w, gv.w, uv.w, og.w, ou.w);\n\
                     dg_v[idx] = og;\n\
                     du_v[idx] = ou;\n\
                 }}\n\
                 for (int i = (vec_n << 2) + gid; i < num_elems; i += stride) {{\n\
                     const float dy = d_y[i], g = gate[i], u = up[i];\n\
                     const float sig = 1.0f / (1.0f + expf(-g));\n\
                     d_gate[i] = dy * u * sig * fmaf(g, 1.0f - sig, 1.0f);\n\
                     d_up[i] = dy * g * sig;\n\
                 }}\n\
             }}"
        );
        return [(hidden as u32).div_ceil(threads * 4).max(1), 1, 1];
    }
    let ldy = cuda_to_f32(act_enc, "d_y[gid]");
    let lg = cuda_to_f32(act_enc, "gate[gid]");
    let lu = cuda_to_f32(act_enc, "up[gid]");
    let sdg = cuda_from_f32(act_enc, "dg");
    let sdu = cuda_from_f32(act_enc, "du");
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}({dy_p}, {g_p}, {u_p}, {dg_p}, {du_p}, int num_elems) {{\n\
             (void)sizeof(int[{hidden}]);\n\
             int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);\n\
             if (gid >= num_elems) return;\n\
             float dy = {ldy}, g = {lg}, u = {lu};\n\
             float sig = 1.f / (1.f + expf(-g));\n\
             float s = g * sig;\n\
             float dg = dy * u * sig * (1.f + g * (1.f - sig));\n\
             float du = dy * s;\n\
             d_gate[gid] = {sdg};\n\
             d_up[gid] = {sdu};\n\
         }}"
    );
    [(hidden as u32).div_ceil(threads).max(1), 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "Passes unpacked KernelBody::RopeBwd fields and standard ML gradient names (d_q, d_k) for CUDA codegen."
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
    program: &KernelProgram,
    pdl_enabled: bool,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let ty = act_enc.cuda_storage_type();
    let dq_p = ptr_param(ty, "d_q", ArgRole::ActivationIn, true, pdl_enabled);
    let dk_p = ptr_param(ty, "d_k", ArgRole::ActivationIn, true, pdl_enabled);
    let dqi_p = ptr_param(ty, "d_q_in", ArgRole::Output, false, pdl_enabled);
    let dki_p = ptr_param(ty, "d_k_in", ArgRole::Output, false, pdl_enabled);
    let l0 = cuda_to_f32(act_enc, "src[tid]");
    let l1 = cuda_to_f32(act_enc, "src[tid + half_r]");
    let s0 = cuda_from_f32(act_enc, "o0");
    let s1 = cuda_from_f32(act_enc, "o1");
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}(\n\
             {dq_p}, {dk_p}, {dqi_p}, {dki_p},\n\
             int batch, int seq_len, int num_q_heads, int num_kv_heads, int head_dim, int rot_dim, float rope_theta\n\
         ) {{\n\
             (void)sizeof(int[{head_dim}]); (void)sizeof(int[{rot_dim}]); (void){rope_theta:?}f;\n\
             int head_idx = static_cast<int>(blockIdx.x);\n\
             int row = static_cast<int>(blockIdx.y);\n\
             if (row >= batch * seq_len) return;\n\
             int pos = row % seq_len;\n\
             bool is_q = head_idx < num_q_heads;\n\
             int h = is_q ? head_idx : (head_idx - num_q_heads);\n\
             if (!is_q && h >= num_kv_heads) return;\n\
             int heads = is_q ? num_q_heads : num_kv_heads;\n\
             size_t off = (static_cast<size_t>(row) * heads + h) * head_dim;\n\
             const {ty}* src = (is_q ? d_q : d_k) + off;\n\
             {ty}* dst = (is_q ? d_q_in : d_k_in) + off;\n\
             int tid = static_cast<int>(threadIdx.x), half_r = rot_dim / 2;\n\
             if (tid < half_r) {{\n\
                 float freq = __expf(-__logf(rope_theta) * (static_cast<float>(2 * tid) / static_cast<float>(rot_dim)));\n\
                 float angle = static_cast<float>(pos) * freq;\n\
                 float sa = __sinf(angle), ca = __cosf(angle);\n\
                 float dy0 = {l0}, dy1 = {l1};\n\
                 float o0 = dy0 * ca + dy1 * sa;\n\
                 float o1 = -dy0 * sa + dy1 * ca;\n\
                 dst[tid] = {s0}; dst[tid + half_r] = {s1};\n\
             }} else if (tid >= rot_dim && tid < head_dim) {{\n\
                 dst[tid] = src[tid];\n\
             }}\n\
         }}"
    );
    [(num_q_heads + num_kv_heads) as u32, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Passes unpacked KernelBody::AttentionBwd fields and standard ML gradient names (d_out, d_q, d_k, d_v) for FlashAttention-2 Tensor Core CUDA codegen."
)]
fn emit_attention_bwd(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    causal: bool,
    sliding_window: Option<usize>,
    act_enc: QuantEncoding,
    use_lse: bool,
    out_enc: Option<QuantEncoding>,
    program: &KernelProgram,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    if use_lse && act_enc == QuantEncoding::Bf16 && (head_dim == 64 || head_dim == 128) {
        let br: usize = 64;
        let bc: usize = 64;
        let chunks_d = head_dim / 8;
        let d_tiles = head_dim / 8;
        let k_tile_bytes = bc * head_dim * 2;
        let q_tile_bytes = br * head_dim * 2;
        let ds_tile_bytes = bc * br * 2;
        let use_dyn_smem = head_dim == 128;
        let causal_lit = if causal { "true" } else { "false" };
        let sw = sliding_window.unwrap_or(0);
        let kv_out_enc = out_enc.or(req.quantize_out).unwrap_or(QuantEncoding::F32);
        let kv_out_ty = kv_out_enc.cuda_storage_type();
        let do_p = ptr_param(
            "__nv_bfloat16",
            "d_out",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        );
        let q_p = ptr_param(
            "__nv_bfloat16",
            "q",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        );
        let k_p = ptr_param(
            "__nv_bfloat16",
            "k",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        );
        let v_p = ptr_param(
            "__nv_bfloat16",
            "v",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        );
        let lse_p = ptr_param("float", "lse", ArgRole::ActivationIn, true, pdl_enabled);
        let delta_p = ptr_param("float", "d_delta", ArgRole::ActivationIn, true, pdl_enabled);
        let dqa_p = ptr_param("float", "d_q_accum", ArgRole::Output, false, pdl_enabled);
        let dk_p = ptr_param(kv_out_ty, "d_k", ArgRole::Output, false, pdl_enabled);
        let dv_p = ptr_param(kv_out_ty, "d_v", ArgRole::Output, false, pdl_enabled);
        let dk_store = match kv_out_enc {
            QuantEncoding::Bf16 => {
                "*reinterpret_cast<__nv_bfloat162*>(&d_k[kv_off + d0]) = __floats2bfloat162_rn(\n\
                 (dk_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0])     * scale,\n\
                 (dk_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]) * scale);"
            }
            QuantEncoding::F16 => {
                "*reinterpret_cast<__half2*>(&d_k[kv_off + d0]) = __floats2half2_rn(\n\
                 (dk_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0])     * scale,\n\
                 (dk_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]) * scale);"
            }
            _ => {
                "*reinterpret_cast<float2*>(&d_k[kv_off + d0]) = make_float2(\n\
                 (dk_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0])     * scale,\n\
                 (dk_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]) * scale);"
            }
        };
        let dv_store = match kv_out_enc {
            QuantEncoding::Bf16 => {
                "*reinterpret_cast<__nv_bfloat162*>(&d_v[kv_off + d0]) = __floats2bfloat162_rn(\n\
                 dv_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0],\n\
                 dv_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]);"
            }
            QuantEncoding::F16 => {
                "*reinterpret_cast<__half2*>(&d_v[kv_off + d0]) = __floats2half2_rn(\n\
                 dv_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0],\n\
                 dv_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]);"
            }
            _ => {
                "*reinterpret_cast<float2*>(&d_v[kv_off + d0]) = make_float2(\n\
                 dv_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0],\n\
                 dv_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]);"
            }
        };
        let smem_decl = if use_dyn_smem {
            format!(
                "extern __shared__ __align__(128) uint8_t dyn_smem[];\n\
                 uint16_t* kv_smem  = reinterpret_cast<uint16_t*>(dyn_smem);\n\
                 uint16_t* qdo_smem = reinterpret_cast<uint16_t*>(dyn_smem + {});\n\
                 uint16_t* ds_smem  = reinterpret_cast<uint16_t*>(dyn_smem + {});",
                2 * k_tile_bytes,
                2 * k_tile_bytes + 2 * q_tile_bytes
            )
        } else {
            "__shared__ alignas(128) uint16_t kv_smem[2 * kBc * kHeadDim];\n\
             __shared__ alignas(128) uint16_t qdo_smem[2 * kBr * kHeadDim];\n\
             __shared__ alignas(128) uint16_t ds_smem[kBc * kBr];"
                .to_owned()
        };
        let dyn_note = if use_dyn_smem {
            format!(
                "dynamic smem = {} B",
                2 * k_tile_bytes + 2 * q_tile_bytes + ds_tile_bytes
            )
        } else {
            "static smem = 41472 B (dyn=0)".to_owned()
        };

        // 1. Companion prep kernel: D_i = dot(dO_i, O_i) + zero d_q_accum in one fused pass.
        let _ = writeln!(
            out,
            "\n// FlashAttention-2 Backward Prep: computes d_delta[b, qh, qp] = dot(dO, O) and zeroes d_q_accum.\n\
             // Dispatch grid: [ceil(seq_len / 8), num_q_heads, batch], block: [256, 1, 1].\n\
             extern \"C\" __global__ __launch_bounds__(256, 2)\n\
             void {sym}_prep(\n\
                 const __nv_bfloat16* __restrict__ d_out,\n\
                 const __nv_bfloat16* __restrict__ fwd_out,\n\
                 float* __restrict__ d_delta,\n\
                 float* __restrict__ d_q_accum,\n\
                 int batch, int seq_len, int num_q_heads, int head_dim\n\
             ) {{\n\
                 constexpr int kHeadDim = {head_dim};\n\
                 (void)head_dim;\n\
                 const int tid = static_cast<int>(threadIdx.x);\n\
                 const int warp = tid >> 5;\n\
                 const int lane = tid & 31;\n\
                 const int qp = static_cast<int>(blockIdx.x) * 8 + warp;\n\
                 const int qh = static_cast<int>(blockIdx.y);\n\
                 const int b = static_cast<int>(blockIdx.z);\n\
                 if (b >= batch || qh >= num_q_heads || qp >= seq_len) return;\n\
                 const size_t row_off = (static_cast<size_t>(b * seq_len + qp) * num_q_heads + qh) * kHeadDim;\n\
                 const size_t dqa_row_off = ((static_cast<size_t>(b) * num_q_heads + qh) * seq_len + qp) * kHeadDim;\n\
                 const __nv_bfloat162* do2 = reinterpret_cast<const __nv_bfloat162*>(d_out + row_off);\n\
                 const __nv_bfloat162* o2  = reinterpret_cast<const __nv_bfloat162*>(fwd_out + row_off);\n\
                 float2* dqa2 = reinterpret_cast<float2*>(d_q_accum + dqa_row_off);\n\
                 float acc = 0.0f;\n\
                 #pragma unroll\n\
                 for (int i = lane; i < kHeadDim / 2; i += 32) {{\n\
                     const float2 df = __bfloat1622float2(do2[i]);\n\
                     const float2 of = __bfloat1622float2(o2[i]);\n\
                     acc = fmaf(df.x, of.x, fmaf(df.y, of.y, acc));\n\
                     dqa2[i] = make_float2(0.0f, 0.0f);\n\
                 }}\n\
                 #pragma unroll\n\
                 for (int off = 16; off > 0; off >>= 1) {{\n\
                     acc += __shfl_xor_sync(0xffffffffu, acc, off);\n\
                 }}\n\
                 if (lane == 0) {{\n\
                     d_delta[(static_cast<size_t>(b) * num_q_heads + qh) * seq_len + qp] = acc;\n\
                 }}\n\
             }}"
        );

        // 2. Main KV-Outer 8-warp FlashAttention-2 Tensor Core Backward kernel.
        let _ = writeln!(
            out,
            "\n// FlashAttention-2 KV-Outer Tensor Core Backward (Br={br}, Bc={bc}, 8 warps = 256 threads, {dyn_note}).\n\
             // Zero Pass-1 recompute, zero dK/dV atomics, zero P SMEM, overlapped Q/dO cp.async behind dQ MMA.\n\
             // Dispatch grid: [num_kv_heads, ceil(seq_len / {bc}), batch], block: [256, 1, 1].\n\
             extern \"C\" __global__ __launch_bounds__(256, 1)\n\
             void {sym}(\n\
                 {do_p}, {q_p}, {k_p}, {v_p}, {lse_p}, {delta_p}, {dqa_p}, {dk_p}, {dv_p},\n\
                 int batch, int seq_len, int num_q_heads, int num_kv_heads, int head_dim, int sliding_window\n\
             ) {{\n\
                 constexpr bool kCausal = {causal_lit};\n\
                 constexpr int kHeadDim = {head_dim};\n\
                 constexpr int kBr = {br};\n\
                 constexpr int kBc = {bc};\n\
                 constexpr int kChunksD = {chunks_d};\n\
                 constexpr int kDTiles = {d_tiles};\n\
                 constexpr uint32_t kKvTileBytes = {k_tile_bytes}u;\n\
                 constexpr uint32_t kQTileBytes = {q_tile_bytes}u;\n\
                 constexpr float kLog2E = 1.4426950408889634f;\n\
                 (void)head_dim; (void){sw};\n\
                 // Hybrid L2/LPT CTA schedule: use L2-resident kvh-outer when Q+dO exceeds L2 sweet spot (>=32K kv*S),
                 // and LPT kv_blk-outer when Q+dO fits in L2 so longest causal tiles launch first across all heads.
                 const bool l2_outer = (static_cast<size_t>(num_kv_heads) * static_cast<size_t>(seq_len) >= 32768u)
                     || (static_cast<size_t>(batch) * static_cast<size_t>(num_kv_heads) * static_cast<size_t>(seq_len) >= 65536u);
                 int kvh, kv_blk;
                 if (l2_outer) {{\n\
                     const int linear_cta = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);\n\
                     kv_blk = linear_cta % static_cast<int>(gridDim.y);\n\
                     kvh = linear_cta / static_cast<int>(gridDim.y);\n\
                 }} else {{\n\
                     kvh = static_cast<int>(blockIdx.x);\n\
                     kv_blk = static_cast<int>(blockIdx.y);\n\
                 }}\n\
                 const int kv0 = kv_blk * kBc;\n\
                 const int b = static_cast<int>(blockIdx.z);\n\
                 if (b >= batch || kv0 >= seq_len || kvh >= num_kv_heads) return;\n\
                 const int gqa_ratio = num_q_heads / num_kv_heads;\n\
                 const int tid = static_cast<int>(threadIdx.x);\n\
                 const int warp = tid >> 5;\n\
                 const int lane = tid & 31;\n\
                 const int kv_warp = warp >> 1;\n\
                 const int q_half = warp & 1;\n\
                 const int kv_m0 = kv_warp * 16;\n\
                 const int q_w0 = q_half * 32;\n\
                 const int row_in_warp0 = lane >> 2;\n\
                 const int col_in_tile0 = (lane & 3) * 2;\n\
                 const float scale = rsqrtf(static_cast<float>(kHeadDim));\n\
                 const float scale_log2 = scale * kLog2E;\n\
                 {smem_decl}\n\
                 __shared__ float lse_smem[kBr];\n\
                 __shared__ float d_smem[kBr];\n\
                 uint16_t* k_smem = kv_smem;\n\
                 uint16_t* v_smem = kv_smem + kBc * kHeadDim;\n\
                 uint16_t* q_smem = qdo_smem;\n\
                 uint16_t* do_smem = qdo_smem + kBr * kHeadDim;\n\
                 const uint32_t k_base = siphon_dsl::smem_addr(k_smem);\n\
                 const uint32_t v_base = k_base + kKvTileBytes;\n\
                 const uint32_t q_base = siphon_dsl::smem_addr(q_smem);\n\
                 const uint32_t do_base = q_base + kQTileBytes;\n\
                 const uint32_t ds_base = siphon_dsl::smem_addr(ds_smem);\n\
                 auto pack_bf16x2 = [](float a, float b_) -> uint32_t {{\n\
                     const __nv_bfloat162 p = __floats2bfloat162_rn(a, b_);\n\
                     return *reinterpret_cast<const uint32_t*>(&p);\n\
                 }};\n\
                 // Load K and V [64, D] ONCE per CTA via cp.async16 into XOR-swizzled SMEM.\n\
                 {{\n\
                     constexpr int kKvVecs = (kBc * kHeadDim) / 8;\n\
                     #pragma unroll\n\
                     for (int v_idx = tid; v_idx < kKvVecs; v_idx += 256) {{\n\
                         const int r = v_idx / kChunksD;\n\
                         const int d8 = v_idx % kChunksD;\n\
                         const int sd8 = d8 ^ (r & 7);\n\
                         const int kp = kv0 + r;\n\
                         const uint32_t sm_off = static_cast<uint32_t>((r * kChunksD + sd8) * 16);\n\
                         if (kp < seq_len) {{\n\
                             const size_t off = (static_cast<size_t>(b * seq_len + kp) * num_kv_heads + kvh) * kHeadDim + d8 * 8;\n\
                             siphon_dsl::cp_async16_cg_smem(k_base + sm_off, reinterpret_cast<const uint16_t*>(k) + off);\n\
                             siphon_dsl::cp_async16_cg_smem(v_base + sm_off, reinterpret_cast<const uint16_t*>(v) + off);\n\
                         }} else {{\n\
                             *reinterpret_cast<uint4*>(&k_smem[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                             *reinterpret_cast<uint4*>(&v_smem[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_commit();\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                 }}\n\
                 const int q_block_start = kCausal ? ((kv0 / kBr) * kBr) : 0;\n\
                 const int q_block_end = (sliding_window > 0 && (kv0 + kBc + sliding_window - 1) < seq_len)\n\
                     ? (kv0 + kBc + sliding_window - 1) : seq_len;\n\
                 const int num_q_tiles = (q_block_end > q_block_start) ? ((q_block_end - q_block_start + kBr - 1) / kBr) : 0;\n\
                 const int q_phase = (num_q_tiles > 4) ? (kv_blk & 3) : 0;\n\
                 const int total_iters = gqa_ratio * num_q_tiles;\n\
                 auto iter_coords = [&](int iter, int& qh_out, int& q0_out) {{\n\
                     qh_out = kvh * gqa_ratio + (iter / num_q_tiles);\n\
                     int qt = q_phase + (iter % num_q_tiles);\n\
                     if (qt >= num_q_tiles) qt -= num_q_tiles;\n\
                     q0_out = q_block_start + qt * kBr;\n\
                 }};\n\
                 auto issue_q_do = [&](int qh_cur, int q0_cur) {{\n\
                     constexpr int kQVecs = (kBr * kHeadDim) / 8;\n\
                     const bool full_q = (q0_cur + kBr <= seq_len);\n\
                     if (full_q) {{\n\
                         #pragma unroll\n\
                         for (int v_idx = tid; v_idx < kQVecs; v_idx += 256) {{\n\
                             const int r = v_idx / kChunksD;\n\
                             const int d8 = v_idx % kChunksD;\n\
                             const int sd8 = d8 ^ (r & 7);\n\
                             const uint32_t sm_off = static_cast<uint32_t>((r * kChunksD + sd8) * 16);\n\
                             const size_t off = (static_cast<size_t>(b * seq_len + (q0_cur + r)) * num_q_heads + qh_cur) * kHeadDim + d8 * 8;\n\
                             siphon_dsl::cp_async16_cg_smem(q_base + sm_off, reinterpret_cast<const uint16_t*>(q) + off);\n\
                             siphon_dsl::cp_async16_cg_smem(do_base + sm_off, reinterpret_cast<const uint16_t*>(d_out) + off);\n\
                         }}\n\
                     }} else {{\n\
                         #pragma unroll\n\
                         for (int v_idx = tid; v_idx < kQVecs; v_idx += 256) {{\n\
                             const int r = v_idx / kChunksD;\n\
                             const int d8 = v_idx % kChunksD;\n\
                             const int sd8 = d8 ^ (r & 7);\n\
                             const int qp = q0_cur + r;\n\
                             const uint32_t sm_off = static_cast<uint32_t>((r * kChunksD + sd8) * 16);\n\
                             if (qp < seq_len) {{\n\
                                 const size_t off = (static_cast<size_t>(b * seq_len + qp) * num_q_heads + qh_cur) * kHeadDim + d8 * 8;\n\
                                 siphon_dsl::cp_async16_cg_smem(q_base + sm_off, reinterpret_cast<const uint16_t*>(q) + off);\n\
                                 siphon_dsl::cp_async16_cg_smem(do_base + sm_off, reinterpret_cast<const uint16_t*>(d_out) + off);\n\
                             }} else {{\n\
                                 *reinterpret_cast<uint4*>(&q_smem[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                                 *reinterpret_cast<uint4*>(&do_smem[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_commit();\n\
                 }};\n\
                 // Precompute ldmatrix base addresses (shared offsets for K/V and Q/dO save 11 regs).\n\
                 const int kr_a = kv_m0 + (lane & 15);\n\
                 const int kd8_a = lane >> 4;\n\
                 const uint32_t k_a_ld_base = k_base + static_cast<uint32_t>((kr_a * kChunksD + (kd8_a ^ (kr_a & 7))) * 16);\n\
                 const int qr_b_off = ((lane >> 4) * 8) + (lane & 7);\n\
                 const int qd8_b = (lane >> 3) & 1;\n\
                 uint32_t q_b_ld_base[2];\n\
                 #pragma unroll\n\
                 for (int bi = 0; bi < 2; ++bi) {{\n\
                     const int qr = q_w0 + bi * 16 + qr_b_off;\n\
                     q_b_ld_base[bi] = q_base + static_cast<uint32_t>((qr * kChunksD + (qd8_b ^ (qr & 7))) * 16);\n\
                 }}\n\
                 const int qt_row = q_w0 + (lane & 15);\n\
                 const int qt_d8 = lane >> 4;\n\
                 uint32_t q_t_ld_base[kDTiles / 2];\n\
                 #pragma unroll\n\
                 for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {{\n\
                     const int d8 = dbi * 2 + qt_d8;\n\
                     q_t_ld_base[dbi] = q_base + static_cast<uint32_t>((qt_row * kChunksD + (d8 ^ (qt_row & 7))) * 16);\n\
                 }}\n\
                 const int dq_m0 = kv_warp * 16;\n\
                 const int dq_d_half = q_half;\n\
                 const int kt_row = lane & 15;\n\
                 const int kt_d8 = lane >> 4;\n\
                 uint32_t k_t_ld_base[kDTiles / 4];\n\
                 #pragma unroll\n\
                 for (int dbi = 0; dbi < kDTiles / 4; ++dbi) {{\n\
                     const int d8 = dq_d_half * (kChunksD / 2) + dbi * 2 + kt_d8;\n\
                     k_t_ld_base[dbi] = k_base + static_cast<uint32_t>((kt_row * kChunksD + (d8 ^ (kt_row & 7))) * 16);\n\
                 }}\n\
                 const int ds_rk0 = ((lane >> 4) * 8) + (lane & 7);\n\
                 const int ds_cm8 = (dq_m0 >> 3) + ((lane >> 3) & 1);\n\
                 const uint32_t ds_ld_base = ds_base + static_cast<uint32_t>((ds_rk0 * 8 + (ds_cm8 ^ (ds_rk0 & 7))) * 16);\n\
                 float dk_acc[kDTiles][4];\n\
                 float dv_acc[kDTiles][4];\n\
                 #pragma unroll\n\
                 for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                     dk_acc[dt][0] = 0.0f; dk_acc[dt][1] = 0.0f; dk_acc[dt][2] = 0.0f; dk_acc[dt][3] = 0.0f;\n\
                     dv_acc[dt][0] = 0.0f; dv_acc[dt][1] = 0.0f; dv_acc[dt][2] = 0.0f; dv_acc[dt][3] = 0.0f;\n\
                 }}\n\
                 if (total_iters > 0) {{\n\
                     int qh0, q0_init;\n\
                     iter_coords(0, qh0, q0_init);\n\
                     issue_q_do(qh0, q0_init);\n\
                 }}\n\
                 for (int iter = 0; iter < total_iters; ++iter) {{\n\
                     int qh, q0;\n\
                     iter_coords(iter, qh, q0);\n\
                     // Load LSE * log2(e) and D = dot(dO, O) for this Q block (hidden behind cp.async wait).\n\
                     if (tid < kBr) {{\n\
                         const int qp = q0 + tid;\n\
                         if (qp < seq_len) {{\n\
                             const size_t lse_idx = (static_cast<size_t>(b) * num_q_heads + qh) * seq_len + qp;\n\
                             lse_smem[tid] = lse[lse_idx] * kLog2E;\n\
                             d_smem[tid] = d_delta[lse_idx];\n\
                         }} else {{\n\
                             lse_smem[tid] = 0.0f;\n\
                             d_smem[tid] = 0.0f;\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                     // 1. S^T = K @ Q^T and dP^T = V @ dO^T ([16 KV, 32 Q] per warp on mma.m16n8k16).\n\
                     float s_acc[4][4];\n\
                     float dp_acc[4][4];\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < 4; ++ni) {{\n\
                         s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;\n\
                         dp_acc[ni][0] = 0.0f; dp_acc[ni][1] = 0.0f; dp_acc[ni][2] = 0.0f; dp_acc[ni][3] = 0.0f;\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int ks = 0; ks < kHeadDim / 16; ++ks) {{\n\
                         const uint32_t k_hi = static_cast<uint32_t>((ks >> 2) * 128);\n\
                         const uint32_t k_lo = static_cast<uint32_t>((ks & 3) * 32);\n\
                         uint32_t ka[4], va[4];\n\
                         siphon_dsl::ldmatrix_x4_smem(ka, (k_a_ld_base + k_hi) ^ k_lo);\n\
                         siphon_dsl::ldmatrix_x4_smem(va, ((k_a_ld_base + kKvTileBytes) + k_hi) ^ k_lo);\n\
                         #pragma unroll\n\
                         for (int bi = 0; bi < 2; ++bi) {{\n\
                             uint32_t qb4[4], dob4[4];\n\
                             siphon_dsl::ldmatrix_x4_smem(qb4,  (q_b_ld_base[bi] + k_hi) ^ k_lo);\n\
                             siphon_dsl::ldmatrix_x4_smem(dob4, ((q_b_ld_base[bi] + kQTileBytes) + k_hi) ^ k_lo);\n\
                             siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2],      ka[0], ka[1], ka[2], ka[3], qb4[0],  qb4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2 + 1],  ka[0], ka[1], ka[2], ka[3], qb4[2],  qb4[3]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dp_acc[bi * 2],     va[0], va[1], va[2], va[3], dob4[0], dob4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dp_acc[bi * 2 + 1], va[0], va[1], va[2], va[3], dob4[2], dob4[3]);\n\
                         }}\n\
                     }}\n\
                     // 2. Pointwise P^T and unscaled dS^T in registers (branchless ex2.approx.ftz on interior tiles; * scale hoisted out!).\n\
                     const bool need_mask = (q0 + kBr > seq_len) || (kv0 + kBc > seq_len) || (sliding_window > 0)\n\
                         || (kCausal && (q0 + q_w0 < kv0 + kv_m0 + 16));\n\
                     if (need_mask) {{\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < 4; ++ni) {{\n\
                             #pragma unroll\n\
                             for (int ci = 0; ci < 2; ++ci) {{\n\
                                 const int q_local = q_w0 + ni * 8 + col_in_tile0 + ci;\n\
                                 const float lse_v = lse_smem[q_local];\n\
                                 const float d_v = d_smem[q_local];\n\
                                 const int qp = q0 + q_local;\n\
                                 #pragma unroll\n\
                                 for (int ri = 0; ri < 2; ++ri) {{\n\
                                     const int kp = kv0 + kv_m0 + row_in_warp0 + ri * 8;\n\
                                     const bool valid = (qp < seq_len) && (kp < seq_len) && (!kCausal || kp <= qp) && (sliding_window <= 0 || kp + sliding_window > qp);\n\
                                     const float pv = valid ? siphon_dsl::ex2_approx_ftz(fmaf(s_acc[ni][ri * 2 + ci], scale_log2, -lse_v)) : 0.0f;\n\
                                     s_acc[ni][ri * 2 + ci] = pv;\n\
                                     dp_acc[ni][ri * 2 + ci] = pv * (dp_acc[ni][ri * 2 + ci] - d_v);\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }} else {{\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < 4; ++ni) {{\n\
                             #pragma unroll\n\
                             for (int ci = 0; ci < 2; ++ci) {{\n\
                                 const int q_local = q_w0 + ni * 8 + col_in_tile0 + ci;\n\
                                 const float lse_v = lse_smem[q_local];\n\
                                 const float d_v = d_smem[q_local];\n\
                                 const float pv0 = siphon_dsl::ex2_approx_ftz(fmaf(s_acc[ni][ci],     scale_log2, -lse_v));\n\
                                 const float pv1 = siphon_dsl::ex2_approx_ftz(fmaf(s_acc[ni][2 + ci], scale_log2, -lse_v));\n\
                                 s_acc[ni][ci]      = pv0;\n\
                                 s_acc[ni][2 + ci]  = pv1;\n\
                                 dp_acc[ni][ci]     = pv0 * (dp_acc[ni][ci]     - d_v);\n\
                                 dp_acc[ni][2 + ci] = pv1 * (dp_acc[ni][2 + ci] - d_v);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     // 3. In-register dV += P^T @ dO, dK += dS^T @ Q, and single-pack store of dS^T into XOR-swizzled ds_smem.\n\
                     {{\n\
                         const int r0 = kv_m0 + row_in_warp0;\n\
                         const int r1 = r0 + 8;\n\
                         #pragma unroll\n\
                         for (int kp_step = 0; kp_step < 2; ++kp_step) {{\n\
                             uint32_t pa[4], dsa[4];\n\
                             pa[0]  = pack_bf16x2(s_acc[kp_step * 2][0],      s_acc[kp_step * 2][1]);\n\
                             pa[1]  = pack_bf16x2(s_acc[kp_step * 2][2],      s_acc[kp_step * 2][3]);\n\
                             pa[2]  = pack_bf16x2(s_acc[kp_step * 2 + 1][0],  s_acc[kp_step * 2 + 1][1]);\n\
                             pa[3]  = pack_bf16x2(s_acc[kp_step * 2 + 1][2],  s_acc[kp_step * 2 + 1][3]);\n\
                             dsa[0] = pack_bf16x2(dp_acc[kp_step * 2][0],     dp_acc[kp_step * 2][1]);\n\
                             dsa[1] = pack_bf16x2(dp_acc[kp_step * 2][2],     dp_acc[kp_step * 2][3]);\n\
                             dsa[2] = pack_bf16x2(dp_acc[kp_step * 2 + 1][0], dp_acc[kp_step * 2 + 1][1]);\n\
                             dsa[3] = pack_bf16x2(dp_acc[kp_step * 2 + 1][2], dp_acc[kp_step * 2 + 1][3]);\n\
                             const int c8_0 = (q_w0 >> 3) + kp_step * 2;\n\
                             const int c8_1 = c8_0 + 1;\n\
                             *reinterpret_cast<uint32_t*>(&ds_smem[(r0 * 8 + (c8_0 ^ (r0 & 7))) * 8 + col_in_tile0]) = dsa[0];\n\
                             *reinterpret_cast<uint32_t*>(&ds_smem[(r1 * 8 + (c8_0 ^ (r1 & 7))) * 8 + col_in_tile0]) = dsa[1];\n\
                             *reinterpret_cast<uint32_t*>(&ds_smem[(r0 * 8 + (c8_1 ^ (r0 & 7))) * 8 + col_in_tile0]) = dsa[2];\n\
                             *reinterpret_cast<uint32_t*>(&ds_smem[(r1 * 8 + (c8_1 ^ (r1 & 7))) * 8 + col_in_tile0]) = dsa[3];\n\
                             const uint32_t q_row_off = static_cast<uint32_t>(kp_step * 16 * kHeadDim * 2);\n\
                             #pragma unroll\n\
                             for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {{\n\
                                 uint32_t dob4[4], qb4[4];\n\
                                 siphon_dsl::ldmatrix_x4_trans_smem(dob4, (q_t_ld_base[dbi] + kQTileBytes) + q_row_off);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(dv_acc[dbi * 2],     pa[0],  pa[1],  pa[2],  pa[3],  dob4[0], dob4[1]);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(dv_acc[dbi * 2 + 1], pa[0],  pa[1],  pa[2],  pa[3],  dob4[2], dob4[3]);\n\
                                 siphon_dsl::ldmatrix_x4_trans_smem(qb4,  q_t_ld_base[dbi] + q_row_off);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(dk_acc[dbi * 2],     dsa[0], dsa[1], dsa[2], dsa[3], qb4[0],  qb4[1]);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(dk_acc[dbi * 2 + 1], dsa[0], dsa[1], dsa[2], dsa[3], qb4[2],  qb4[3]);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                     // 5. Overlap next Q & dO cp.async16 behind dQ = dS @ K (q_smem/do_smem are dead now!).\n\
                     if (iter + 1 < total_iters) {{\n\
                         int qh_next, q0_next;\n\
                         iter_coords(iter + 1, qh_next, q0_next);\n\
                         issue_q_do(qh_next, q0_next);\n\
                     }}\n\
                     // 6. dQ [64 Q, D] = dS [64 Q, 64 KV] @ K [64 KV, D] (each warp computes [16 Q, D/2]).\n\
                     float dq_acc[kDTiles / 2][4];\n\
                     #pragma unroll\n\
                     for (int dt = 0; dt < kDTiles / 2; ++dt) {{\n\
                         dq_acc[dt][0] = 0.0f; dq_acc[dt][1] = 0.0f; dq_acc[dt][2] = 0.0f; dq_acc[dt][3] = 0.0f;\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int ks = 0; ks < 4; ++ks) {{\n\
                         uint32_t dsa[4];\n\
                         siphon_dsl::ldmatrix_x4_trans_smem(dsa, ds_ld_base + static_cast<uint32_t>(ks * 16 * kBr * 2));\n\
                         const uint32_t k_row_off = static_cast<uint32_t>(ks * 16 * kHeadDim * 2);\n\
                         #pragma unroll\n\
                         for (int dbi = 0; dbi < kDTiles / 4; ++dbi) {{\n\
                             uint32_t kb4[4];\n\
                             siphon_dsl::ldmatrix_x4_trans_smem(kb4, k_t_ld_base[dbi] + k_row_off);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dq_acc[dbi * 2],     dsa[0], dsa[1], dsa[2], dsa[3], kb4[0], kb4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dq_acc[dbi * 2 + 1], dsa[0], dsa[1], dsa[2], dsa[3], kb4[2], kb4[3]);\n\
                         }}\n\
                     }}\n\
                     // 8x-coalesced dQ accumulation: transpose 8x32 float tiles per warp in dead ds_smem (1 KB/warp) and fire-and-forget RED.E.ADD.F32.\n\
                     __syncthreads();\n\
                     float* warp_dq_smem = reinterpret_cast<float*>(ds_smem) + warp * 256;\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         #pragma unroll\n\
                         for (int chk = 0; chk < kDTiles / 8; ++chk) {{\n\
                             #pragma unroll\n\
                             for (int t = 0; t < 4; ++t) {{\n\
                                 const int dt = chk * 4 + t;\n\
                                 const int c = t * 8 + col_in_tile0;\n\
                                 warp_dq_smem[row_in_warp0 * 32 + c]     = dq_acc[dt][ri * 2]     * scale;\n\
                                 warp_dq_smem[row_in_warp0 * 32 + c + 1] = dq_acc[dt][ri * 2 + 1] * scale;\n\
                             }}\n\
                             __syncwarp();\n\
                             const int d_col = dq_d_half * (kHeadDim / 2) + chk * 32 + lane;\n\
                             #pragma unroll\n\
                             for (int r = 0; r < 8; ++r) {{\n\
                                 const int qp = q0 + dq_m0 + ri * 8 + r;\n\
                                 if (qp < seq_len) {{\n\
                                     const size_t q_off = ((static_cast<size_t>(b) * num_q_heads + qh) * seq_len + qp) * kHeadDim + d_col;\n\
                                     siphon_dsl::red_global_add_f32(&d_q_accum[q_off], warp_dq_smem[r * 32 + lane]);\n\
                                 }}\n\
                             }}\n\
                             __syncwarp();\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 // 7. Final warp-pair reduction of dK and dV into dead qdo_smem, then direct non-atomic stores.\n\
                 float* red_buf = reinterpret_cast<float*>(qdo_smem);\n\
                 __syncthreads();\n\
                 if (q_half == 1) {{\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int r = kv_m0 + row_in_warp0 + ri * 8;\n\
                         #pragma unroll\n\
                         for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                             const int d0 = dt * 8 + col_in_tile0;\n\
                             red_buf[r * kHeadDim + d0]     = dk_acc[dt][ri * 2];\n\
                             red_buf[r * kHeadDim + d0 + 1] = dk_acc[dt][ri * 2 + 1];\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
                 if (q_half == 0) {{\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int r = kv_m0 + row_in_warp0 + ri * 8;\n\
                         const int kp = kv0 + r;\n\
                         if (kp < seq_len) {{\n\
                             const size_t kv_off = (static_cast<size_t>(b * seq_len + kp) * num_kv_heads + kvh) * kHeadDim;\n\
                             #pragma unroll\n\
                             for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                                 const int d0 = dt * 8 + col_in_tile0;\n\
                                 {dk_store}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
                 if (q_half == 1) {{\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int r = kv_m0 + row_in_warp0 + ri * 8;\n\
                         #pragma unroll\n\
                         for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                             const int d0 = dt * 8 + col_in_tile0;\n\
                             red_buf[r * kHeadDim + d0]     = dv_acc[dt][ri * 2];\n\
                             red_buf[r * kHeadDim + d0 + 1] = dv_acc[dt][ri * 2 + 1];\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
                 if (q_half == 0) {{\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int r = kv_m0 + row_in_warp0 + ri * 8;\n\
                         const int kp = kv0 + r;\n\
                         if (kp < seq_len) {{\n\
                             const size_t kv_off = (static_cast<size_t>(b * seq_len + kp) * num_kv_heads + kvh) * kHeadDim;\n\
                             #pragma unroll\n\
                             for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                                 const int d0 = dt * 8 + col_in_tile0;\n\
                                 {dv_store}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}"
        );

        // 3. Companion dQ cast kernel: converts head-contiguous [B, Hq, S, D] FP32 d_q_accum to [B, S, Hq, D] BF16 d_q.
        let _ = writeln!(
            out,
            "\n// FlashAttention-2 Backward dQ Cast: converts [B, Hq, S, D] FP32 d_q_accum to [B, S, Hq, D] BF16 d_q.\n\
             // Dispatch grid: [ceil(seq_len / 8), num_q_heads, batch], block: [256, 1, 1].\n\
             extern \"C\" __global__ __launch_bounds__(256, 2)\n\
             void {sym}_dq_cast(\n\
                 const float* __restrict__ d_q_accum,\n\
                 __nv_bfloat16* __restrict__ d_q,\n\
                 int batch, int seq_len, int num_q_heads, int head_dim\n\
             ) {{\n\
                 constexpr int kHeadDim = {head_dim};\n\
                 (void)head_dim;\n\
                 const int tid = static_cast<int>(threadIdx.x);\n\
                 const int warp = tid >> 5;\n\
                 const int lane = tid & 31;\n\
                 const int qp = static_cast<int>(blockIdx.x) * 8 + warp;\n\
                 const int qh = static_cast<int>(blockIdx.y);\n\
                 const int b = static_cast<int>(blockIdx.z);\n\
                 if (b >= batch || qh >= num_q_heads || qp >= seq_len) return;\n\
                 const size_t src_off = ((static_cast<size_t>(b) * num_q_heads + qh) * seq_len + qp) * kHeadDim;\n\
                 const size_t dst_off = (static_cast<size_t>(b * seq_len + qp) * num_q_heads + qh) * kHeadDim;\n\
                 const float2* src2 = reinterpret_cast<const float2*>(d_q_accum + src_off);\n\
                 __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(d_q + dst_off);\n\
                 #pragma unroll\n\
                 for (int i = lane; i < kHeadDim / 2; i += 32) {{\n\
                     const float2 v = src2[i];\n\
                     dst2[i] = __floats2bfloat162_rn(v.x, v.y);\n\
                 }}\n\
             }}"
        );
        return [num_kv_heads as u32, 1, 1];
    }

    let use_fa2_bwd = act_enc == QuantEncoding::Bf16 && (head_dim == 64 || head_dim == 128);
    if use_fa2_bwd {
        let br: usize = 64;
        let bc: usize = if head_dim == 64 { 64 } else { 32 };
        let chunks_d = head_dim / 8;
        let chunks_bc = bc / 8;
        let d_tiles = head_dim / 8;
        let bc_tiles = bc / 8;
        let bc_ksteps = bc / 16;
        let swizzle_bc = swizzle_expr_for_chunks(chunks_bc as u32);
        let ty = act_enc.cuda_storage_type();
        let do_p = ptr_param(ty, "d_out", ArgRole::ActivationIn, true, pdl_enabled);
        let q_p = ptr_param(ty, "q", ArgRole::ActivationIn, true, pdl_enabled);
        let k_p = ptr_param(ty, "k", ArgRole::ActivationIn, true, pdl_enabled);
        let v_p = ptr_param(ty, "v", ArgRole::ActivationIn, true, pdl_enabled);
        let o_p = ptr_param(ty, "fwd_out", ArgRole::ActivationIn, true, pdl_enabled);
        let dq_p = ptr_param(ty, "d_q", ArgRole::Output, false, pdl_enabled);
        let dk_p = ptr_param("float", "d_k", ArgRole::Output, false, pdl_enabled);
        let dv_p = ptr_param("float", "d_v", ArgRole::Output, false, pdl_enabled);
        let causal_lit = if causal { "true" } else { "false" };
        let sw = sliding_window.unwrap_or(0);
        let dv_dk_body = if bc == 32 {
            // Parallel warp split: warps 0..1 compute dV = P^T @ dO, warps 2..3 compute dK = dS^T @ Q simultaneously.
            "        {\n\
                 const bool is_dk_warp = (warp >= 2);\n\
                 const int kv_m0 = (warp & 1) * 16;\n\
                 const uint32_t lhs_base = is_dk_warp ? k_base : v_base;\n\
                 const uint32_t rhs_base = is_dk_warp ? q_base : do_base;\n\
                 float* g_dst = is_dk_warp ? d_k : d_v;\n\
                 float g_acc[kDTiles][4];\n\
                 #pragma unroll\n\
                 for (int dt = 0; dt < kDTiles; ++dt) {\n\
                     g_acc[dt][0] = 0.0f; g_acc[dt][1] = 0.0f; g_acc[dt][2] = 0.0f; g_acc[dt][3] = 0.0f;\n\
                 }\n\
                 const int p_km_row = ((lane >> 4) * 8) + (lane & 7);\n\
                 const int p_km_m8 = (kv_m0 >> 3) + ((lane >> 3) & 1);\n\
                 const int rhs_kn_row = lane & 15;\n\
                 const int rhs_kn_d8 = lane >> 4;\n\
                 #pragma unroll\n\
                 for (int ks = 0; ks < 4; ++ks) {\n\
                     const int rk_p = ks * 16 + p_km_row;\n\
                     const int sm8 = swizzle_bc(rk_p, p_km_m8);\n\
                     uint32_t pa[4];\n\
                     siphon_dsl::ldmatrix_x4_trans_smem(pa, lhs_base + static_cast<uint32_t>((rk_p * kChunksBc + sm8) * 16));\n\
                     const int rk_r = ks * 16 + rhs_kn_row;\n\
                     #pragma unroll\n\
                     for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {\n\
                         const int d8 = dbi * 2 + rhs_kn_d8;\n\
                         uint32_t rb4[4];\n\
                         siphon_dsl::ldmatrix_x4_trans_smem(rb4, rhs_base + static_cast<uint32_t>((rk_r * kChunksD + (d8 ^ (rk_r & 7))) * 16));\n\
                         siphon_dsl::mma_bf16_m16n8k16(g_acc[dbi * 2],     pa[0], pa[1], pa[2], pa[3], rb4[0], rb4[1]);\n\
                         siphon_dsl::mma_bf16_m16n8k16(g_acc[dbi * 2 + 1], pa[0], pa[1], pa[2], pa[3], rb4[2], rb4[3]);\n\
                     }\n\
                 }\n\
                 #pragma unroll\n\
                 for (int ri = 0; ri < 2; ++ri) {\n\
                     const int kv_pos = kv0 + kv_m0 + row_in_warp0 + ri * 8;\n\
                     if (kv_pos < k_block_end) {\n\
                         const size_t kv_off = (static_cast<size_t>(b * seq_len + kv_pos) * num_kv_heads + kvh) * kHeadDim;\n\
                         #pragma unroll\n\
                         for (int dt = 0; dt < kDTiles; ++dt) {\n\
                             const int d0 = dt * 8 + col_in_tile0;\n\
                             atomicAdd(&g_dst[kv_off + d0],     g_acc[dt][ri * 2]);\n\
                             atomicAdd(&g_dst[kv_off + d0 + 1], g_acc[dt][ri * 2 + 1]);\n\
                         }\n\
                     }\n\
                 }\n\
             }"
        } else {
            // Bc=64 (D=64): all 4 warps compute dV (4x16=64 KV rows), then all 4 warps compute dK (4x16=64 KV rows).
            "        #pragma unroll\n\
             for (int pass = 0; pass < 2; ++pass) {\n\
                 const int kv_m0 = warp * 16;\n\
                 const uint32_t lhs_base = (pass == 0) ? v_base : k_base;\n\
                 const uint32_t rhs_base = (pass == 0) ? do_base : q_base;\n\
                 float* g_dst = (pass == 0) ? d_v : d_k;\n\
                 float g_acc[kDTiles][4];\n\
                 #pragma unroll\n\
                 for (int dt = 0; dt < kDTiles; ++dt) {\n\
                     g_acc[dt][0] = 0.0f; g_acc[dt][1] = 0.0f; g_acc[dt][2] = 0.0f; g_acc[dt][3] = 0.0f;\n\
                 }\n\
                 const int p_km_row = ((lane >> 4) * 8) + (lane & 7);\n\
                 const int p_km_m8 = (kv_m0 >> 3) + ((lane >> 3) & 1);\n\
                 const int rhs_kn_row = lane & 15;\n\
                 const int rhs_kn_d8 = lane >> 4;\n\
                 #pragma unroll\n\
                 for (int ks = 0; ks < 4; ++ks) {\n\
                     const int rk_p = ks * 16 + p_km_row;\n\
                     const int sm8 = swizzle_bc(rk_p, p_km_m8);\n\
                     uint32_t pa[4];\n\
                     siphon_dsl::ldmatrix_x4_trans_smem(pa, lhs_base + static_cast<uint32_t>((rk_p * kChunksBc + sm8) * 16));\n\
                     const int rk_r = ks * 16 + rhs_kn_row;\n\
                     #pragma unroll\n\
                     for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {\n\
                         const int d8 = dbi * 2 + rhs_kn_d8;\n\
                         uint32_t rb4[4];\n\
                         siphon_dsl::ldmatrix_x4_trans_smem(rb4, rhs_base + static_cast<uint32_t>((rk_r * kChunksD + (d8 ^ (rk_r & 7))) * 16));\n\
                         siphon_dsl::mma_bf16_m16n8k16(g_acc[dbi * 2],     pa[0], pa[1], pa[2], pa[3], rb4[0], rb4[1]);\n\
                         siphon_dsl::mma_bf16_m16n8k16(g_acc[dbi * 2 + 1], pa[0], pa[1], pa[2], pa[3], rb4[2], rb4[3]);\n\
                     }\n\
                 }\n\
                 #pragma unroll\n\
                 for (int ri = 0; ri < 2; ++ri) {\n\
                     const int kv_pos = kv0 + kv_m0 + row_in_warp0 + ri * 8;\n\
                     if (kv_pos < k_block_end) {\n\
                         const size_t kv_off = (static_cast<size_t>(b * seq_len + kv_pos) * num_kv_heads + kvh) * kHeadDim;\n\
                         #pragma unroll\n\
                         for (int dt = 0; dt < kDTiles; ++dt) {\n\
                             const int d0 = dt * 8 + col_in_tile0;\n\
                             atomicAdd(&g_dst[kv_off + d0],     g_acc[dt][ri * 2]);\n\
                             atomicAdd(&g_dst[kv_off + d0 + 1], g_acc[dt][ri * 2 + 1]);\n\
                         }\n\
                     }\n\
                 }\n\
             }"
        };

        let _ = writeln!(
            out,
            "\n// FlashAttention-2 Tensor Core Backward (Br={br}, Bc={bc}, 4 warps = 128 threads, all 5 matmuls on mma.m16n8k16).\n\
             // Dispatch grid: [ceil(seq_len / {br}), num_q_heads, batch], block: [128, 1, 1], static smem <= 48 KiB.\n\
             extern \"C\" __global__ __launch_bounds__(128, 2)\n\
             void {sym}(\n\
                 {do_p}, {q_p}, {k_p}, {v_p}, {o_p}, {dq_p}, {dk_p}, {dv_p},\n\
                 int batch, int seq_len, int num_q_heads, int num_kv_heads, int head_dim, int sliding_window\n\
             ) {{\n\
                 constexpr bool kCausal = {causal_lit};\n\
                 constexpr int kHeadDim = {head_dim};\n\
                 constexpr int kBr = {br};\n\
                 constexpr int kBc = {bc};\n\
                 constexpr int kChunksD = {chunks_d};\n\
                 constexpr int kChunksBc = {chunks_bc};\n\
                 constexpr int kDTiles = {d_tiles};\n\
                 constexpr int kBcTiles = {bc_tiles};\n\
                 constexpr int kBcKSteps = {bc_ksteps};\n\
                 constexpr float kLog2E = 1.4426950408889634f;\n\
                 (void)head_dim; (void){sw};\n\
                 const int q0 = static_cast<int>(blockIdx.x) * kBr;\n\
                 const int qh = static_cast<int>(blockIdx.y);\n\
                 const int b = static_cast<int>(blockIdx.z);\n\
                 if (b >= batch || q0 >= seq_len || qh >= num_q_heads) return;\n\
                 const int kvh = qh / (num_q_heads / num_kv_heads);\n\
                 const int tid = static_cast<int>(threadIdx.x);\n\
                 const int warp = tid >> 5;\n\
                 const int lane = tid & 31;\n\
                 const int warp_q0 = warp * 16;\n\
                 const int row_in_warp0 = lane >> 2;\n\
                 const int col_in_tile0 = (lane & 3) * 2;\n\
                 const float scale = rsqrtf(static_cast<float>(kHeadDim));\n\
                 const float scale_log2 = scale * kLog2E;\n\
                 __shared__ alignas(128) uint16_t q_smem[kBr * kHeadDim];\n\
                 __shared__ alignas(128) uint16_t do_smem[kBr * kHeadDim];\n\
                 __shared__ alignas(128) uint16_t k_smem[kBc * kHeadDim];\n\
                 __shared__ alignas(128) uint16_t v_smem[kBc * kHeadDim];\n\
                 const uint32_t q_base = siphon_dsl::smem_addr(q_smem);\n\
                 const uint32_t do_base = siphon_dsl::smem_addr(do_smem);\n\
                 const uint32_t k_base = siphon_dsl::smem_addr(k_smem);\n\
                 const uint32_t v_base = siphon_dsl::smem_addr(v_smem);\n\
                 auto swizzle_bc = [](int r, int c8) -> int {{ return {swizzle_bc}; }};\n\
                 auto pack_bf16x2 = [](float a, float b_) -> uint32_t {{\n\
                     const __nv_bfloat162 p = __floats2bfloat162_rn(a, b_);\n\
                     return *reinterpret_cast<const uint32_t*>(&p);\n\
                 }};\n\
                 // Load Q and dO [64, D] once via cp.async16 into XOR-swizzled SMEM.\n\
                 {{\n\
                     constexpr int kQVecs = (kBr * kHeadDim) / 8;\n\
                     #pragma unroll\n\
                     for (int v_idx = tid; v_idx < kQVecs; v_idx += 128) {{\n\
                         const int r = v_idx / kChunksD;\n\
                         const int d8 = v_idx % kChunksD;\n\
                         const int sd8 = d8 ^ (r & 7);\n\
                         const int qp = q0 + r;\n\
                         const uint32_t sm_off = static_cast<uint32_t>((r * kChunksD + sd8) * 16);\n\
                         if (qp < seq_len) {{\n\
                             const size_t off = (static_cast<size_t>(b * seq_len + qp) * num_q_heads + qh) * kHeadDim + d8 * 8;\n\
                             siphon_dsl::cp_async16_cg_smem(q_base + sm_off, reinterpret_cast<const uint16_t*>(q) + off);\n\
                             siphon_dsl::cp_async16_cg_smem(do_base + sm_off, reinterpret_cast<const uint16_t*>(d_out) + off);\n\
                         }} else {{\n\
                             *reinterpret_cast<uint4*>(&q_smem[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                             *reinterpret_cast<uint4*>(&do_smem[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_commit();\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                 }}\n\
                 // Compute D_i = dot(dO_i, O_i) in warp registers (vectorized bf162, zero SMEM).\n\
                 float d_row[2] = {{0.0f, 0.0f}};\n\
                 #pragma unroll\n\
                 for (int ri = 0; ri < 2; ++ri) {{\n\
                     const int qp = q0 + warp_q0 + row_in_warp0 + ri * 8;\n\
                     float acc_d = 0.0f;\n\
                     if (qp < seq_len) {{\n\
                         const size_t off = (static_cast<size_t>(b * seq_len + qp) * num_q_heads + qh) * kHeadDim;\n\
                         const __nv_bfloat162* do2 = reinterpret_cast<const __nv_bfloat162*>(d_out + off);\n\
                         const __nv_bfloat162* o2  = reinterpret_cast<const __nv_bfloat162*>(fwd_out + off);\n\
                         #pragma unroll\n\
                         for (int d2 = (lane & 3); d2 < kHeadDim / 2; d2 += 4) {{\n\
                             const float2 df = __bfloat1622float2(do2[d2]);\n\
                             const float2 of = __bfloat1622float2(o2[d2]);\n\
                             acc_d = fmaf(df.x, of.x, fmaf(df.y, of.y, acc_d));\n\
                         }}\n\
                     }}\n\
                     acc_d += __shfl_xor_sync(0xffffffffu, acc_d, 1);\n\
                     acc_d += __shfl_xor_sync(0xffffffffu, acc_d, 2);\n\
                     d_row[ri] = acc_d;\n\
                 }}\n\
                 const int k_block_end = kCausal ? (((q0 + kBr) < seq_len) ? (q0 + kBr) : seq_len) : seq_len;\n\
                 const int k_block_start = (sliding_window > 0 && q0 + 1 > sliding_window) ? (q0 + 1 - sliding_window) : 0;\n\
                 auto load_kv_tile = [&](uint16_t* dst_ptr, uint32_t dst_base, const __nv_bfloat16* src_g, int kv0) {{\n\
                     constexpr int kKvVecs = (kBc * kHeadDim) / 8;\n\
                     #pragma unroll\n\
                     for (int v_idx = tid; v_idx < kKvVecs; v_idx += 128) {{\n\
                         const int r = v_idx / kChunksD;\n\
                         const int d8 = v_idx % kChunksD;\n\
                         const int sd8 = d8 ^ (r & 7);\n\
                         const int kp = kv0 + r;\n\
                         if (kp < k_block_end) {{\n\
                             const size_t off = (static_cast<size_t>(b * seq_len + kp) * num_kv_heads + kvh) * kHeadDim + d8 * 8;\n\
                             siphon_dsl::cp_async16_cg_smem(dst_base + static_cast<uint32_t>((r * kChunksD + sd8) * 16), reinterpret_cast<const uint16_t*>(src_g) + off);\n\
                         }} else {{\n\
                             *reinterpret_cast<uint4*>(&dst_ptr[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_commit();\n\
                 }};\n\
                 const int qr_lane = warp_q0 + (lane & 15);\n\
                 const int qd8_lane = lane >> 4;\n\
                 const int kr_lane4 = ((lane >> 4) * 8) + (lane & 7);\n\
                 const int kd8_lane = (lane >> 3) & 1;\n\
                 const uint32_t q_ld_base = q_base + static_cast<uint32_t>((qr_lane * kChunksD + (qd8_lane ^ (qr_lane & 7))) * 16);\n\
                 const uint32_t do_ld_base = do_base + static_cast<uint32_t>((qr_lane * kChunksD + (qd8_lane ^ (qr_lane & 7))) * 16);\n\
                 uint32_t k_ld_base[kBcTiles / 2];\n\
                 uint32_t v_ld_base[kBcTiles / 2];\n\
                 #pragma unroll\n\
                 for (int bi = 0; bi < kBcTiles / 2; ++bi) {{\n\
                     const int kr = bi * 16 + kr_lane4;\n\
                     const uint32_t off = static_cast<uint32_t>((kr * kChunksD + (kd8_lane ^ (kr & 7))) * 16);\n\
                     k_ld_base[bi] = k_base + off;\n\
                     v_ld_base[bi] = v_base + off;\n\
                 }}\n\
                 // Pass 1: Tensor Core online softmax stats (m_row, l_row) in warp registers.\n\
                 float m_row[2] = {{-1.0e30f, -1.0e30f}};\n\
                 float l_row[2] = {{0.0f, 0.0f}};\n\
                 const int num_kv_tiles = (k_block_end - k_block_start + kBc - 1) / kBc;\n\
                 const int kv_phase = (num_kv_tiles > 0) ? (static_cast<int>(blockIdx.x) % num_kv_tiles) : 0;\n\
                 for (int kv_step = 0; kv_step < num_kv_tiles; ++kv_step) {{\n\
                     int kv_t = kv_phase + kv_step;\n\
                     if (kv_t >= num_kv_tiles) kv_t -= num_kv_tiles;\n\
                     const int kv0 = k_block_start + kv_t * kBc;\n\
                     load_kv_tile(k_smem, k_base, k, kv0);\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                     float s_acc[kBcTiles][4];\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kBcTiles; ++ni) {{\n\
                         s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int ks = 0; ks < kHeadDim / 16; ++ks) {{\n\
                         uint32_t qa[4];\n\
                         siphon_dsl::ldmatrix_x4_smem(qa, (q_ld_base + static_cast<uint32_t>((ks >> 2) * 128)) ^ static_cast<uint32_t>((ks & 3) * 32));\n\
                         #pragma unroll\n\
                         for (int bi = 0; bi < kBcTiles / 2; ++bi) {{\n\
                             uint32_t kb4[4];\n\
                             siphon_dsl::ldmatrix_x4_smem(kb4, (k_ld_base[bi] + static_cast<uint32_t>((ks >> 2) * 128)) ^ static_cast<uint32_t>((ks & 3) * 32));\n\
                             siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2],     qa[0], qa[1], qa[2], qa[3], kb4[0], kb4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2 + 1], qa[0], qa[1], qa[2], qa[3], kb4[2], kb4[3]);\n\
                         }}\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int qp = q0 + warp_q0 + row_in_warp0 + ri * 8;\n\
                         float m_tile = -1.0e30f;\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < kBcTiles; ++ni) {{\n\
                             #pragma unroll\n\
                             for (int ci = 0; ci < 2; ++ci) {{\n\
                                 const int kp = kv0 + ni * 8 + col_in_tile0 + ci;\n\
                                 const bool valid = (qp < seq_len) && (kp < k_block_end) && (!kCausal || kp <= qp) && (sliding_window <= 0 || kp + sliding_window > qp);\n\
                                 const float sv = valid ? (s_acc[ni][ri * 2 + ci] * scale_log2) : -1.0e30f;\n\
                                 s_acc[ni][ri * 2 + ci] = sv;\n\
                                 m_tile = fmaxf(m_tile, sv);\n\
                             }}\n\
                         }}\n\
                         m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 1));\n\
                         m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 2));\n\
                         const bool has_valid = (m_tile > -1.0e29f);\n\
                         const float m_new = has_valid ? fmaxf(m_row[ri], m_tile) : m_row[ri];\n\
                         const float alpha = (has_valid && l_row[ri] > 0.0f) ? exp2f(m_row[ri] - m_new) : 0.0f;\n\
                         float l_tile = 0.0f;\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < kBcTiles; ++ni) {{\n\
                             const float s0 = s_acc[ni][ri * 2];\n\
                             const float s1 = s_acc[ni][ri * 2 + 1];\n\
                             l_tile += ((has_valid && s0 > -1.0e29f) ? exp2f(s0 - m_new) : 0.0f) + ((has_valid && s1 > -1.0e29f) ? exp2f(s1 - m_new) : 0.0f);\n\
                         }}\n\
                         l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 1);\n\
                         l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 2);\n\
                         if (has_valid) {{\n\
                             l_row[ri] = l_row[ri] * alpha + l_tile;\n\
                             m_row[ri] = m_new;\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                 }}\n\
                 const float inv_l[2] = {{(l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f, (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f}};\n\
                 // Pass 2: Tensor Core dQ, dV, dK sweep (all 5 matmuls on mma.m16n8k16).\n\
                 float dq_acc[kDTiles][4];\n\
                 #pragma unroll\n\
                 for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                     dq_acc[dt][0] = 0.0f; dq_acc[dt][1] = 0.0f; dq_acc[dt][2] = 0.0f; dq_acc[dt][3] = 0.0f;\n\
                 }}\n\
                 const int kt_lane_row = lane & 15;\n\
                 const int kt_lane_d8 = lane >> 4;\n\
                 uint32_t kt_ld_base[kDTiles / 2];\n\
                 #pragma unroll\n\
                 for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {{\n\
                     const int d8 = dbi * 2 + kt_lane_d8;\n\
                     kt_ld_base[dbi] = k_base + static_cast<uint32_t>((kt_lane_row * kChunksD + (d8 ^ (kt_lane_row & 7))) * 16);\n\
                 }}\n\
                 for (int kv_step = 0; kv_step < num_kv_tiles; ++kv_step) {{\n\
                     int kv_t = kv_phase + kv_step;\n\
                     if (kv_t >= num_kv_tiles) kv_t -= num_kv_tiles;\n\
                     const int kv0 = k_block_start + kv_t * kBc;\n\
                     load_kv_tile(k_smem, k_base, k, kv0);\n\
                     load_kv_tile(v_smem, v_base, v, kv0);\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                     float s_acc[kBcTiles][4];\n\
                     float dp_acc[kBcTiles][4];\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < kBcTiles; ++ni) {{\n\
                         s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;\n\
                         dp_acc[ni][0] = 0.0f; dp_acc[ni][1] = 0.0f; dp_acc[ni][2] = 0.0f; dp_acc[ni][3] = 0.0f;\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int ks = 0; ks < kHeadDim / 16; ++ks) {{\n\
                         uint32_t qa[4], doa[4];\n\
                         siphon_dsl::ldmatrix_x4_smem(qa,  (q_ld_base  + static_cast<uint32_t>((ks >> 2) * 128)) ^ static_cast<uint32_t>((ks & 3) * 32));\n\
                         siphon_dsl::ldmatrix_x4_smem(doa, (do_ld_base + static_cast<uint32_t>((ks >> 2) * 128)) ^ static_cast<uint32_t>((ks & 3) * 32));\n\
                         #pragma unroll\n\
                         for (int bi = 0; bi < kBcTiles / 2; ++bi) {{\n\
                             uint32_t kb4[4], vb4[4];\n\
                             siphon_dsl::ldmatrix_x4_smem(kb4, (k_ld_base[bi] + static_cast<uint32_t>((ks >> 2) * 128)) ^ static_cast<uint32_t>((ks & 3) * 32));\n\
                             siphon_dsl::ldmatrix_x4_smem(vb4, (v_ld_base[bi] + static_cast<uint32_t>((ks >> 2) * 128)) ^ static_cast<uint32_t>((ks & 3) * 32));\n\
                             siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2],      qa[0],  qa[1],  qa[2],  qa[3],  kb4[0], kb4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2 + 1],  qa[0],  qa[1],  qa[2],  qa[3],  kb4[2], kb4[3]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dp_acc[bi * 2],     doa[0], doa[1], doa[2], doa[3], vb4[0], vb4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dp_acc[bi * 2 + 1], doa[0], doa[1], doa[2], doa[3], vb4[2], vb4[3]);\n\
                         }}\n\
                     }}\n\
                     // Compute P and dS in registers.\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int qp = q0 + warp_q0 + row_in_warp0 + ri * 8;\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < kBcTiles; ++ni) {{\n\
                             #pragma unroll\n\
                             for (int ci = 0; ci < 2; ++ci) {{\n\
                                 const int kp = kv0 + ni * 8 + col_in_tile0 + ci;\n\
                                 const bool valid = (qp < seq_len) && (kp < k_block_end) && (!kCausal || kp <= qp) && (sliding_window <= 0 || kp + sliding_window > qp);\n\
                                 const float pv = valid ? (exp2f(s_acc[ni][ri * 2 + ci] * scale_log2 - m_row[ri]) * inv_l[ri]) : 0.0f;\n\
                                 const float dsv = pv * (dp_acc[ni][ri * 2 + ci] - d_row[ri]) * scale;\n\
                                 s_acc[ni][ri * 2 + ci] = pv;\n\
                                 dp_acc[ni][ri * 2 + ci] = dsv;\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     // dQ += dS @ K on Tensor Cores directly in registers.\n\
                     #pragma unroll\n\
                     for (int kp = 0; kp < kBcKSteps; ++kp) {{\n\
                         uint32_t ds_frag[4];\n\
                         ds_frag[0] = pack_bf16x2(dp_acc[kp * 2][0],     dp_acc[kp * 2][1]);\n\
                         ds_frag[1] = pack_bf16x2(dp_acc[kp * 2][2],     dp_acc[kp * 2][3]);\n\
                         ds_frag[2] = pack_bf16x2(dp_acc[kp * 2 + 1][0], dp_acc[kp * 2 + 1][1]);\n\
                         ds_frag[3] = pack_bf16x2(dp_acc[kp * 2 + 1][2], dp_acc[kp * 2 + 1][3]);\n\
                         const uint32_t k_row_off = static_cast<uint32_t>(kp * 16 * kHeadDim * 2);\n\
                         #pragma unroll\n\
                         for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {{\n\
                             uint32_t kb4[4];\n\
                             siphon_dsl::ldmatrix_x4_trans_smem(kb4, kt_ld_base[dbi] + k_row_off);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dq_acc[dbi * 2],     ds_frag[0], ds_frag[1], ds_frag[2], ds_frag[3], kb4[0], kb4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dq_acc[dbi * 2 + 1], ds_frag[0], ds_frag[1], ds_frag[2], ds_frag[3], kb4[2], kb4[3]);\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                     // Alias v_smem -> P [64, kBc] and k_smem -> dS [64, kBc] (XOR-swizzled) for Tensor Core dV and dK.\n\
                     {{\n\
                         const int r0 = warp_q0 + row_in_warp0;\n\
                         const int r1 = r0 + 8;\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < kBcTiles; ++ni) {{\n\
                             const int sc0 = swizzle_bc(r0, ni);\n\
                             const int sc1 = swizzle_bc(r1, ni);\n\
                             *reinterpret_cast<uint32_t*>(&v_smem[(r0 * kChunksBc + sc0) * 8 + col_in_tile0]) = pack_bf16x2(s_acc[ni][0], s_acc[ni][1]);\n\
                             *reinterpret_cast<uint32_t*>(&v_smem[(r1 * kChunksBc + sc1) * 8 + col_in_tile0]) = pack_bf16x2(s_acc[ni][2], s_acc[ni][3]);\n\
                             *reinterpret_cast<uint32_t*>(&k_smem[(r0 * kChunksBc + sc0) * 8 + col_in_tile0]) = pack_bf16x2(dp_acc[ni][0], dp_acc[ni][1]);\n\
                             *reinterpret_cast<uint32_t*>(&k_smem[(r1 * kChunksBc + sc1) * 8 + col_in_tile0]) = pack_bf16x2(dp_acc[ni][2], dp_acc[ni][3]);\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
{dv_dk_body}\n\
                     __syncthreads();\n\
                 }}\n\
                 // Store dQ [64, D] directly from registers (vectorized bf162, zero atomics).\n\
                 #pragma unroll\n\
                 for (int ri = 0; ri < 2; ++ri) {{\n\
                     const int qp = q0 + warp_q0 + row_in_warp0 + ri * 8;\n\
                     if (qp >= seq_len) continue;\n\
                     const size_t q_off = (static_cast<size_t>(b * seq_len + qp) * num_q_heads + qh) * kHeadDim;\n\
                     #pragma unroll\n\
                     for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                         const int d0 = dt * 8 + col_in_tile0;\n\
                         *reinterpret_cast<__nv_bfloat162*>(&d_q[q_off + d0]) = __floats2bfloat162_rn(dq_acc[dt][ri * 2], dq_acc[dt][ri * 2 + 1]);\n\
                     }}\n\
                 }}\n\
             }}"
        );
        return [1, num_q_heads as u32, 1];
    }

    let threads = program.schedule.block_threads.max(head_dim as u32);
    let ty = act_enc.cuda_storage_type();
    let do_p = ptr_param(ty, "d_out", ArgRole::ActivationIn, true, pdl_enabled);
    let q_p = ptr_param(ty, "q", ArgRole::ActivationIn, true, pdl_enabled);
    let k_p = ptr_param(ty, "k", ArgRole::ActivationIn, true, pdl_enabled);
    let v_p = ptr_param(ty, "v", ArgRole::ActivationIn, true, pdl_enabled);
    let o_p = ptr_param(ty, "fwd_out", ArgRole::ActivationIn, true, pdl_enabled);
    let dq_p = ptr_param(ty, "d_q", ArgRole::Output, false, pdl_enabled);
    let dk_p = ptr_param("float", "d_k", ArgRole::Output, false, pdl_enabled);
    let dv_p = ptr_param("float", "d_v", ArgRole::Output, false, pdl_enabled);
    let lq = cuda_to_f32(act_enc, "q[q_off + tid]");
    let ldo = cuda_to_f32(act_enc, "d_out[q_off + tid]");
    let lo = cuda_to_f32(act_enc, "fwd_out[q_off + tid]");
    let lk = cuda_to_f32(act_enc, "k[kv_off + tid]");
    let lv = cuda_to_f32(act_enc, "v[kv_off + tid]");
    let sdq = cuda_from_f32(act_enc, "dq_acc");
    let causal_lit = if causal { "true" } else { "false" };
    let sw = sliding_window.unwrap_or(0);
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}(\n\
             {do_p}, {q_p}, {k_p}, {v_p}, {o_p}, {dq_p}, {dk_p}, {dv_p},\n\
             int batch, int seq_len, int num_q_heads, int num_kv_heads, int head_dim, int sliding_window\n\
         ) {{\n\
             constexpr bool kCausal = {causal_lit};\n\
             (void)sizeof(int[{head_dim}]); (void){sw};\n\
             int q_pos = static_cast<int>(blockIdx.x);\n\
             int qh = static_cast<int>(blockIdx.y);\n\
             int b = static_cast<int>(blockIdx.z);\n\
             if (b >= batch || q_pos >= seq_len || qh >= num_q_heads) return;\n\
             int tid = static_cast<int>(threadIdx.x);\n\
             bool active = tid < head_dim;\n\
             int kvh = qh / (num_q_heads / num_kv_heads);\n\
             size_t q_off = (static_cast<size_t>(b * seq_len + q_pos) * num_q_heads + qh) * head_dim;\n\
             float qv = active ? {lq} : 0.f, dov = active ? {ldo} : 0.f, ov = active ? {lo} : 0.f;\n\
             float scale = rsqrtf(static_cast<float>(head_dim));\n\
             __shared__ float s_red[256];\n\
             if (active) s_red[tid] = dov * ov;\n\
             __syncthreads();\n\
             float d_scalar = 0.f;\n\
             for (int i = 0; i < head_dim; ++i) d_scalar += s_red[i];\n\
             int k_end = kCausal ? (q_pos + 1) : seq_len;\n\
             int k_start = (sliding_window > 0 && k_end > sliding_window) ? (k_end - sliding_window) : 0;\n\
             float max_s = -1e30f;\n\
             for (int kp = k_start; kp < k_end; ++kp) {{\n\
                 size_t kv_off = (static_cast<size_t>(b * seq_len + kp) * num_kv_heads + kvh) * head_dim;\n\
                 if (active) s_red[tid] = qv * {lk};\n\
                 __syncthreads();\n\
                 float dot = 0.f; for (int i = 0; i < head_dim; ++i) dot += s_red[i];\n\
                 max_s = fmaxf(max_s, dot * scale);\n\
             }}\n\
             float sum_exp = 0.f;\n\
             for (int kp = k_start; kp < k_end; ++kp) {{\n\
                 size_t kv_off = (static_cast<size_t>(b * seq_len + kp) * num_kv_heads + kvh) * head_dim;\n\
                 if (active) s_red[tid] = qv * {lk};\n\
                 __syncthreads();\n\
                 float dot = 0.f; for (int i = 0; i < head_dim; ++i) dot += s_red[i];\n\
                 sum_exp += expf(dot * scale - max_s);\n\
             }}\n\
             float dq_acc = 0.f;\n\
             for (int kp = k_start; kp < k_end; ++kp) {{\n\
                 size_t kv_off = (static_cast<size_t>(b * seq_len + kp) * num_kv_heads + kvh) * head_dim;\n\
                 float kv_k = active ? {lk} : 0.f, kv_v = active ? {lv} : 0.f;\n\
                 if (active) s_red[tid] = qv * kv_k;\n\
                 __syncthreads();\n\
                 float dot = 0.f; for (int i = 0; i < head_dim; ++i) dot += s_red[i];\n\
                 float prob = expf(dot * scale - max_s) / sum_exp;\n\
                 if (active) s_red[tid] = dov * kv_v;\n\
                 __syncthreads();\n\
                 float dp = 0.f; for (int i = 0; i < head_dim; ++i) dp += s_red[i];\n\
                 float ds = prob * (dp - d_scalar) * scale;\n\
                 if (active) {{\n\
                     dq_acc += ds * kv_k;\n\
                     atomicAdd(&d_k[kv_off + tid], ds * qv);\n\
                     atomicAdd(&d_v[kv_off + tid], prob * dov);\n\
                 }}\n\
             }}\n\
             if (active) d_q[q_off + tid] = {sdq};\n\
         }}"
    );
    [1, num_q_heads as u32, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::AdamWStep fields and emits vectorized F32/F32, BF16/F32, BF16/BF16 CUDA paths."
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
    pdl_enabled: bool,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let p_ty = param_enc.cuda_storage_type();
    let s_ty = state_enc.cuda_storage_type();
    let p_p = ptr_param(p_ty, "param", ArgRole::State, false, pdl_enabled);
    let g_p = ptr_param(p_ty, "grad", ArgRole::ActivationIn, true, pdl_enabled);
    let m_p = ptr_param(s_ty, "exp_avg", ArgRole::State, false, pdl_enabled);
    let v_p = ptr_param(s_ty, "exp_avg_sq", ArgRole::State, false, pdl_enabled);
    let lp = cuda_to_f32(param_enc, "param[gid]");
    let lg = cuda_to_f32(param_enc, "grad[gid]");
    let lm = cuda_to_f32(state_enc, "exp_avg[gid]");
    let lv = cuda_to_f32(state_enc, "exp_avg_sq[gid]");
    let sp = cuda_from_f32(param_enc, "w");
    let sm = cuda_from_f32(state_enc, "m");
    let sv = cuda_from_f32(state_enc, "v");
    if param_enc == QuantEncoding::F32 && state_enc == QuantEncoding::F32 {
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
             void {sym}(\n\
                 {p_p}, {g_p}, {m_p}, {v_p},\n\
                 int num_elems, float lr, float beta1, float beta2, float eps, float weight_decay, float inv_bc1, float inv_bc2\n\
             ) {{\n\
                 (void)sizeof(int[{num_elems}]); (void){lr:?}f; (void){beta1:?}f; (void){beta2:?}f; (void){eps:?}f; (void){weight_decay:?}f;\n\
                 const int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);\n\
                 const int stride = static_cast<int>(gridDim.x * blockDim.x);\n\
                 const float decay = 1.0f - lr * weight_decay;\n\
                 const float one_m_b1 = 1.0f - beta1;\n\
                 const float one_m_b2 = 1.0f - beta2;\n\
                 const float step_size = -lr * inv_bc1;\n\
                 const float sqrt_inv_bc2 = sqrtf(inv_bc2);\n\
                 const int vec_n = num_elems >> 2;\n\
                 float4* p4 = reinterpret_cast<float4*>(param);\n\
                 const float4* g4 = reinterpret_cast<const float4*>(grad);\n\
                 float4* m4 = reinterpret_cast<float4*>(exp_avg);\n\
                 float4* v4 = reinterpret_cast<float4*>(exp_avg_sq);\n\
                 for (int idx = gid; idx < vec_n; idx += stride) {{\n\
                     float4 w = p4[idx], g = g4[idx], m = m4[idx], v = v4[idx];\n\
                     m.x = fmaf(beta1, m.x, one_m_b1 * g.x); v.x = fmaf(beta2, v.x, one_m_b2 * g.x * g.x);\n\
                     m.y = fmaf(beta1, m.y, one_m_b1 * g.y); v.y = fmaf(beta2, v.y, one_m_b2 * g.y * g.y);\n\
                     m.z = fmaf(beta1, m.z, one_m_b1 * g.z); v.z = fmaf(beta2, v.z, one_m_b2 * g.z * g.z);\n\
                     m.w = fmaf(beta1, m.w, one_m_b1 * g.w); v.w = fmaf(beta2, v.w, one_m_b2 * g.w * g.w);\n\
                     w.x = fmaf(w.x, decay, step_size * m.x * __frcp_rn(fmaf(sqrtf(v.x), sqrt_inv_bc2, eps)));\n\
                     w.y = fmaf(w.y, decay, step_size * m.y * __frcp_rn(fmaf(sqrtf(v.y), sqrt_inv_bc2, eps)));\n\
                     w.z = fmaf(w.z, decay, step_size * m.z * __frcp_rn(fmaf(sqrtf(v.z), sqrt_inv_bc2, eps)));\n\
                     w.w = fmaf(w.w, decay, step_size * m.w * __frcp_rn(fmaf(sqrtf(v.w), sqrt_inv_bc2, eps)));\n\
                     p4[idx] = w; m4[idx] = m; v4[idx] = v;\n\
                 }}\n\
                 for (int i = (vec_n << 2) + gid; i < num_elems; i += stride) {{\n\
                     float w = param[i], g = grad[i];\n\
                     float m = fmaf(beta1, exp_avg[i], one_m_b1 * g);\n\
                     float v = fmaf(beta2, exp_avg_sq[i], one_m_b2 * g * g);\n\
                     w = fmaf(w, decay, step_size * m * __frcp_rn(fmaf(sqrtf(v), sqrt_inv_bc2, eps)));\n\
                     param[i] = w; exp_avg[i] = m; exp_avg_sq[i] = v;\n\
                 }}\n\
             }}"
        );
        return [(num_elems as u32).div_ceil(threads * 4).max(1), 1, 1];
    }
    if param_enc == QuantEncoding::Bf16 && state_enc == QuantEncoding::F32 {
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
             void {sym}(\n\
                 {p_p}, {g_p}, {m_p}, {v_p},\n\
                 int num_elems, float lr, float beta1, float beta2, float eps, float weight_decay, float inv_bc1, float inv_bc2\n\
             ) {{\n\
                 (void)sizeof(int[{num_elems}]); (void){lr:?}f; (void){beta1:?}f; (void){beta2:?}f; (void){eps:?}f; (void){weight_decay:?}f;\n\
                 const int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);\n\
                 const int stride = static_cast<int>(gridDim.x * blockDim.x);\n\
                 const float decay = 1.0f - lr * weight_decay;\n\
                 const float one_m_b1 = 1.0f - beta1;\n\
                 const float one_m_b2 = 1.0f - beta2;\n\
                 const float step_size = -lr * inv_bc1;\n\
                 const float sqrt_inv_bc2 = sqrtf(inv_bc2);\n\
                 const int vec_n = num_elems >> 3;\n\
                 uint4* p_v = reinterpret_cast<uint4*>(param);\n\
                 const uint4* g_v = reinterpret_cast<const uint4*>(grad);\n\
                 float4* m_v = reinterpret_cast<float4*>(exp_avg);\n\
                 float4* v_v = reinterpret_cast<float4*>(exp_avg_sq);\n\
                 auto upd2 = [&](uint32_t pp, uint32_t gp, float& m0, float& m1, float& v0, float& v1) -> uint32_t {{\n\
                     const float g0 = siphon_dsl::bf16_lo(gp), g1 = siphon_dsl::bf16_hi(gp);\n\
                     m0 = fmaf(beta1, m0, one_m_b1 * g0); v0 = fmaf(beta2, v0, one_m_b2 * g0 * g0);\n\
                     m1 = fmaf(beta1, m1, one_m_b1 * g1); v1 = fmaf(beta2, v1, one_m_b2 * g1 * g1);\n\
                     const float w0 = fmaf(siphon_dsl::bf16_lo(pp), decay, step_size * m0 * __frcp_rn(fmaf(sqrtf(v0), sqrt_inv_bc2, eps)));\n\
                     const float w1 = fmaf(siphon_dsl::bf16_hi(pp), decay, step_size * m1 * __frcp_rn(fmaf(sqrtf(v1), sqrt_inv_bc2, eps)));\n\
                     const __nv_bfloat162 r = __floats2bfloat162_rn(w0, w1);\n\
                     return *reinterpret_cast<const uint32_t*>(&r);\n\
                 }};\n\
                 for (int idx = gid; idx < vec_n; idx += stride) {{\n\
                     uint4 pv = p_v[idx];\n\
                     const uint4 gv = g_v[idx];\n\
                     float4 m0 = m_v[idx * 2],     m1 = m_v[idx * 2 + 1];\n\
                     float4 v0 = v_v[idx * 2],     v1 = v_v[idx * 2 + 1];\n\
                     pv.x = upd2(pv.x, gv.x, m0.x, m0.y, v0.x, v0.y);\n\
                     pv.y = upd2(pv.y, gv.y, m0.z, m0.w, v0.z, v0.w);\n\
                     pv.z = upd2(pv.z, gv.z, m1.x, m1.y, v1.x, v1.y);\n\
                     pv.w = upd2(pv.w, gv.w, m1.z, m1.w, v1.z, v1.w);\n\
                     p_v[idx] = pv;\n\
                     m_v[idx * 2] = m0; m_v[idx * 2 + 1] = m1;\n\
                     v_v[idx * 2] = v0; v_v[idx * 2 + 1] = v1;\n\
                 }}\n\
                 for (int i = (vec_n << 3) + gid; i < num_elems; i += stride) {{\n\
                     float w = __bfloat162float(param[i]), g = __bfloat162float(grad[i]);\n\
                     float m = fmaf(beta1, exp_avg[i], one_m_b1 * g);\n\
                     float v = fmaf(beta2, exp_avg_sq[i], one_m_b2 * g * g);\n\
                     w = fmaf(w, decay, step_size * m * __frcp_rn(fmaf(sqrtf(v), sqrt_inv_bc2, eps)));\n\
                     param[i] = __float2bfloat16_rn(w); exp_avg[i] = m; exp_avg_sq[i] = v;\n\
                 }}\n\
             }}"
        );
        return [(num_elems as u32).div_ceil(threads * 8).max(1), 1, 1];
    }
    if param_enc == QuantEncoding::Bf16 && state_enc == QuantEncoding::Bf16 {
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
             void {sym}(\n\
                 {p_p}, {g_p}, {m_p}, {v_p},\n\
                 int num_elems, float lr, float beta1, float beta2, float eps, float weight_decay, float inv_bc1, float inv_bc2\n\
             ) {{\n\
                 (void)sizeof(int[{num_elems}]); (void){lr:?}f; (void){beta1:?}f; (void){beta2:?}f; (void){eps:?}f; (void){weight_decay:?}f;\n\
                 const int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);\n\
                 const int stride = static_cast<int>(gridDim.x * blockDim.x);\n\
                 const float decay = 1.0f - lr * weight_decay;\n\
                 const float one_m_b1 = 1.0f - beta1;\n\
                 const float one_m_b2 = 1.0f - beta2;\n\
                 const float step_size = -lr * inv_bc1;\n\
                 const float sqrt_inv_bc2 = sqrtf(inv_bc2);\n\
                 const int vec_n = num_elems >> 3;\n\
                 uint4* p_v = reinterpret_cast<uint4*>(param);\n\
                 const uint4* g_v = reinterpret_cast<const uint4*>(grad);\n\
                 uint4* m_v = reinterpret_cast<uint4*>(exp_avg);\n\
                 uint4* v_v = reinterpret_cast<uint4*>(exp_avg_sq);\n\
                 auto upd2 = [&](uint32_t& pp, uint32_t gp, uint32_t& mp, uint32_t& vp) {{\n\
                     const float g0 = siphon_dsl::bf16_lo(gp), g1 = siphon_dsl::bf16_hi(gp);\n\
                     const float m0 = fmaf(beta1, siphon_dsl::bf16_lo(mp), one_m_b1 * g0);\n\
                     const float m1 = fmaf(beta1, siphon_dsl::bf16_hi(mp), one_m_b1 * g1);\n\
                     const float v0 = fmaf(beta2, siphon_dsl::bf16_lo(vp), one_m_b2 * g0 * g0);\n\
                     const float v1 = fmaf(beta2, siphon_dsl::bf16_hi(vp), one_m_b2 * g1 * g1);\n\
                     const float w0 = fmaf(siphon_dsl::bf16_lo(pp), decay, step_size * m0 * __frcp_rn(fmaf(sqrtf(v0), sqrt_inv_bc2, eps)));\n\
                     const float w1 = fmaf(siphon_dsl::bf16_hi(pp), decay, step_size * m1 * __frcp_rn(fmaf(sqrtf(v1), sqrt_inv_bc2, eps)));\n\
                     const __nv_bfloat162 rp = __floats2bfloat162_rn(w0, w1);\n\
                     const __nv_bfloat162 rm = __floats2bfloat162_rn(m0, m1);\n\
                     const __nv_bfloat162 rv = __floats2bfloat162_rn(v0, v1);\n\
                     pp = *reinterpret_cast<const uint32_t*>(&rp);\n\
                     mp = *reinterpret_cast<const uint32_t*>(&rm);\n\
                     vp = *reinterpret_cast<const uint32_t*>(&rv);\n\
                 }};\n\
                 for (int idx = gid; idx < vec_n; idx += stride) {{\n\
                     uint4 pv = p_v[idx], mv = m_v[idx], vv = v_v[idx];\n\
                     const uint4 gv = g_v[idx];\n\
                     upd2(pv.x, gv.x, mv.x, vv.x); upd2(pv.y, gv.y, mv.y, vv.y);\n\
                     upd2(pv.z, gv.z, mv.z, vv.z); upd2(pv.w, gv.w, mv.w, vv.w);\n\
                     p_v[idx] = pv; m_v[idx] = mv; v_v[idx] = vv;\n\
                 }}\n\
                 for (int i = (vec_n << 3) + gid; i < num_elems; i += stride) {{\n\
                     float w = __bfloat162float(param[i]), g = __bfloat162float(grad[i]);\n\
                     float m = fmaf(beta1, __bfloat162float(exp_avg[i]), one_m_b1 * g);\n\
                     float v = fmaf(beta2, __bfloat162float(exp_avg_sq[i]), one_m_b2 * g * g);\n\
                     w = fmaf(w, decay, step_size * m * __frcp_rn(fmaf(sqrtf(v), sqrt_inv_bc2, eps)));\n\
                     param[i] = __float2bfloat16_rn(w);\n\
                     exp_avg[i] = __float2bfloat16_rn(m);\n\
                     exp_avg_sq[i] = __float2bfloat16_rn(v);\n\
                 }}\n\
             }}"
        );
        return [(num_elems as u32).div_ceil(threads * 8).max(1), 1, 1];
    }
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}(\n\
             {p_p}, {g_p}, {m_p}, {v_p},\n\
             int num_elems, float lr, float beta1, float beta2, float eps, float weight_decay, float inv_bc1, float inv_bc2\n\
         ) {{\n\
             (void)sizeof(int[{num_elems}]); (void){lr:?}f; (void){beta1:?}f; (void){beta2:?}f; (void){eps:?}f; (void){weight_decay:?}f;\n\
             int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);\n\
             if (gid >= num_elems) return;\n\
             float w = {lp}, g = {lg};\n\
             float m = beta1 * {lm} + (1.f - beta1) * g;\n\
             float v = beta2 * {lv} + (1.f - beta2) * g * g;\n\
             float m_hat = m * inv_bc1;\n\
             float v_hat = v * inv_bc2;\n\
             w = w * (1.f - lr * weight_decay) - lr * m_hat / (sqrtf(v_hat) + eps);\n\
             param[gid] = {sp};\n\
             exp_avg[gid] = {sm};\n\
             exp_avg_sq[gid] = {sv};\n\
         }}"
    );
    [(num_elems as u32).div_ceil(threads).max(1), 1, 1]
}

fn cuda_pointwise_expr(op: PointwiseOp, args: &[String]) -> String {
    match op {
        PointwiseOp::Neg => format!("(-{})", args[0]),
        PointwiseOp::Abs => format!("fabsf({})", args[0]),
        PointwiseOp::Exp => format!("expf({})", args[0]),
        PointwiseOp::Log => format!("logf({})", args[0]),
        PointwiseOp::Sqrt => format!("sqrtf({})", args[0]),
        PointwiseOp::Rsqrt => format!("rsqrtf({})", args[0]),
        PointwiseOp::Sin => format!("sinf({})", args[0]),
        PointwiseOp::Cos => format!("cosf({})", args[0]),
        PointwiseOp::Tanh => format!("tanhf({})", args[0]),
        PointwiseOp::Sigmoid => format!("(1.0f / (1.0f + expf(-{})))", args[0]),
        PointwiseOp::Relu => format!("fmaxf({}, 0.0f)", args[0]),
        PointwiseOp::Relu2 => format!("(fmaxf({a}, 0.0f) * fmaxf({a}, 0.0f))", a = args[0]),
        PointwiseOp::Silu => format!("({a} / (1.0f + expf(-{a})))", a = args[0]),
        PointwiseOp::Gelu => format!(
            "(0.5f * {a} * (1.0f + tanhf(0.7978845608f * ({a} + 0.044715f * {a} * {a} * {a}))))",
            a = args[0]
        ),
        PointwiseOp::Square => format!("({a} * {a})", a = args[0]),
        PointwiseOp::Recip => format!("(1.0f / {})", args[0]),
        PointwiseOp::Scale(c) => format!("({} * {c:?}f)", args[0]),
        PointwiseOp::AddScalar(c) => format!("({} + {c:?}f)", args[0]),
        PointwiseOp::Clamp { min, max } => {
            format!("fminf(fmaxf({}, {min:?}f), {max:?}f)", args[0])
        }
        PointwiseOp::LeakyRelu(alpha) => {
            format!("({a} >= 0.0f ? {a} : ({a} * {alpha:?}f))", a = args[0])
        }
        PointwiseOp::Cast(_) => args[0].clone(),
        PointwiseOp::Add => format!("({} + {})", args[0], args[1]),
        PointwiseOp::Sub => format!("({} - {})", args[0], args[1]),
        PointwiseOp::Mul => format!("({} * {})", args[0], args[1]),
        PointwiseOp::Div => format!("({} / {})", args[0], args[1]),
        PointwiseOp::Max => format!("fmaxf({}, {})", args[0], args[1]),
        PointwiseOp::Min => format!("fminf({}, {})", args[0], args[1]),
        PointwiseOp::Pow => format!("powf({}, {})", args[0], args[1]),
        PointwiseOp::Where => format!("({} != 0.0f ? {} : {})", args[0], args[1], args[2]),
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Passes unpacked KernelBody::FusedElementwise fields and emits 128-bit vectorized BF16/F32 + scalar tail CUDA paths."
)]
fn emit_fused_elementwise(
    out: &mut String,
    sym: &str,
    num_inputs: usize,
    steps: &[PointwiseStep],
    output_steps: &[usize],
    act_enc: QuantEncoding,
    program: &KernelProgram,
    pdl_enabled: bool,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let ty = act_enc.cuda_storage_type();
    let mut params = Vec::new();
    for i in 0..num_inputs {
        params.push(ptr_param(
            ty,
            &format!("in_{i}"),
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        ));
    }
    for o in 0..output_steps.len() {
        params.push(ptr_param(
            ty,
            &format!("out_{o}"),
            ArgRole::Output,
            false,
            pdl_enabled,
        ));
    }
    params.push("int num_elems".to_owned());

    let mut body = String::new();
    for i in 0..num_inputs {
        let load = cuda_to_f32(act_enc, &format!("in_{i}[idx]"));
        let _ = writeln!(body, "        float v{i} = {load};");
    }
    for (si, step) in steps.iter().enumerate() {
        let vid = num_inputs + si;
        let arg_names: Vec<String> = step.args.iter().map(|&a| format!("v{a}")).collect();
        let expr = cuda_pointwise_expr(step.op, &arg_names);
        let _ = writeln!(body, "        float v{vid} = {expr};");
    }
    for (oi, &ostep) in output_steps.iter().enumerate() {
        let vid = num_inputs + ostep;
        let store = cuda_from_f32(act_enc, &format!("v{vid}"));
        let _ = writeln!(body, "        out_{oi}[idx] = {store};");
    }

    let mut vec_loop = String::new();
    if act_enc == QuantEncoding::Bf16 {
        let mut v_body = String::new();
        for i in 0..num_inputs {
            let _ = writeln!(
                v_body,
                "        const uint4 raw_in_{i} = reinterpret_cast<const uint4*>(in_{i})[vidx];\n\
                 float in_arr_{i}[8];\n\
                 {{ const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw_in_{i});\n\
                 #pragma unroll\n\
                 for (int lane = 0; lane < 4; ++lane) {{ float2 f2 = __bfloat1622float2(p2[lane]); in_arr_{i}[lane*2] = f2.x; in_arr_{i}[lane*2+1] = f2.y; }} }}"
            );
        }
        for o in 0..output_steps.len() {
            let _ = writeln!(v_body, "        float out_arr_{o}[8];");
        }
        v_body.push_str("        #pragma unroll\n        for (int u = 0; u < 8; ++u) {\n");
        for i in 0..num_inputs {
            let _ = writeln!(v_body, "            float v{i} = in_arr_{i}[u];");
        }
        for (si, step) in steps.iter().enumerate() {
            let vid = num_inputs + si;
            let arg_names: Vec<String> = step.args.iter().map(|&a| format!("v{a}")).collect();
            let expr = cuda_pointwise_expr(step.op, &arg_names);
            let _ = writeln!(v_body, "            float v{vid} = {expr};");
        }
        for (oi, &ostep) in output_steps.iter().enumerate() {
            let vid = num_inputs + ostep;
            let _ = writeln!(v_body, "            out_arr_{oi}[u] = v{vid};");
        }
        v_body.push_str("        }\n");
        for o in 0..output_steps.len() {
            let _ = writeln!(
                v_body,
                "        uint4 raw_out_{o};\n\
                 {{ __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&raw_out_{o});\n\
                 #pragma unroll\n\
                 for (int lane = 0; lane < 4; ++lane) p2[lane] = __floats2bfloat162_rn(out_arr_{o}[lane*2], out_arr_{o}[lane*2+1]); }}\n\
                 reinterpret_cast<uint4*>(out_{o})[vidx] = raw_out_{o};"
            );
        }
        let _ = writeln!(
            vec_loop,
            "    const int vec_n = num_elems >> 3;\n\
             for (int vidx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); vidx < vec_n; vidx += stride) {{\n\
             {v_body}    }}\n\
             for (int idx = (vec_n << 3) + static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); idx < num_elems; idx += stride) {{\n\
             {body}    }}"
        );
    } else if act_enc == QuantEncoding::F32 {
        let mut v_body = String::new();
        for i in 0..num_inputs {
            let _ = writeln!(
                v_body,
                "        const float4 raw_in_{i} = reinterpret_cast<const float4*>(in_{i})[vidx];\n\
                 float in_arr_{i}[4] = {{raw_in_{i}.x, raw_in_{i}.y, raw_in_{i}.z, raw_in_{i}.w}};"
            );
        }
        for o in 0..output_steps.len() {
            let _ = writeln!(v_body, "        float out_arr_{o}[4];");
        }
        v_body.push_str("        #pragma unroll\n        for (int u = 0; u < 4; ++u) {\n");
        for i in 0..num_inputs {
            let _ = writeln!(v_body, "            float v{i} = in_arr_{i}[u];");
        }
        for (si, step) in steps.iter().enumerate() {
            let vid = num_inputs + si;
            let arg_names: Vec<String> = step.args.iter().map(|&a| format!("v{a}")).collect();
            let expr = cuda_pointwise_expr(step.op, &arg_names);
            let _ = writeln!(v_body, "            float v{vid} = {expr};");
        }
        for (oi, &ostep) in output_steps.iter().enumerate() {
            let vid = num_inputs + ostep;
            let _ = writeln!(v_body, "            out_arr_{oi}[u] = v{vid};");
        }
        v_body.push_str("        }\n");
        for o in 0..output_steps.len() {
            let _ = writeln!(
                v_body,
                "        reinterpret_cast<float4*>(out_{o})[vidx] = make_float4(out_arr_{o}[0], out_arr_{o}[1], out_arr_{o}[2], out_arr_{o}[3]);"
            );
        }
        let _ = writeln!(
            vec_loop,
            "    const int vec_n = num_elems >> 2;\n\
             for (int vidx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); vidx < vec_n; vidx += stride) {{\n\
             {v_body}    }}\n\
             for (int idx = (vec_n << 2) + static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); idx < num_elems; idx += stride) {{\n\
             {body}    }}"
        );
    } else {
        let _ = writeln!(
            vec_loop,
            "    for (int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); idx < num_elems; idx += stride) {{\n\
             {body}    }}"
        );
    }

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}(\n    {}\n) {{\n\
             const int stride = static_cast<int>(gridDim.x * blockDim.x);\n\
         {vec_loop}}}",
        params.join(",\n    ")
    );
    [64, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::EmbedLookup fields for CUDA codegen."
)]
fn emit_embed_lookup(
    out: &mut String,
    sym: &str,
    vocab_size: usize,
    hidden: usize,
    weight_enc: QuantEncoding,
    out_enc: QuantEncoding,
    program: &KernelProgram,
    pdl_enabled: bool,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let w_ty = weight_enc.cuda_storage_type();
    let o_ty = out_enc.cuda_storage_type();
    let tok_p = ptr_param(
        "uint32_t",
        "token_ids",
        ArgRole::Metadata,
        true,
        pdl_enabled,
    );
    let w_p = ptr_param(w_ty, "weight", ArgRole::ReadOnlyWeight, true, pdl_enabled);
    let o_p = ptr_param(o_ty, "out", ArgRole::Output, false, pdl_enabled);
    let load = cuda_to_f32(weight_enc, "weight[static_cast<size_t>(tok) * hidden + d]");
    let store = cuda_from_f32(out_enc, &load);
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}(\n\
             {tok_p}, {w_p}, {o_p}, int num_tokens, int hidden, int vocab_size\n\
         ) {{\n\
             (void)sizeof(int[{vocab_size}]); (void)sizeof(int[{hidden}]);\n\
             const int row = static_cast<int>(blockIdx.x);\n\
             if (row >= num_tokens) return;\n\
             const uint32_t tok = token_ids[row];\n\
             if (static_cast<int>(tok) >= vocab_size) return;\n\
             for (int d = static_cast<int>(threadIdx.x); d < hidden; d += static_cast<int>(blockDim.x)) {{\n\
                 out[static_cast<size_t>(row) * hidden + d] = {store};\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

#[expect(
    clippy::similar_names,
    reason = "dy_p/dw_p follow standard gradient pointer naming"
)]
fn emit_embed_bwd(
    out: &mut String,
    sym: &str,
    vocab_size: usize,
    hidden: usize,
    act_enc: QuantEncoding,
    program: &KernelProgram,
    pdl_enabled: bool,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let ty = act_enc.cuda_storage_type();
    let dy_p = ptr_param(ty, "d_out", ArgRole::ActivationIn, true, pdl_enabled);
    let tok_p = ptr_param(
        "uint32_t",
        "token_ids",
        ArgRole::Metadata,
        true,
        pdl_enabled,
    );
    let dw_p = ptr_param("float", "d_weight", ArgRole::Output, false, pdl_enabled);
    let load = cuda_to_f32(act_enc, "d_out[static_cast<size_t>(row) * hidden + d]");
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}(\n\
             {dy_p}, {tok_p}, {dw_p}, int num_tokens, int hidden, int vocab_size\n\
         ) {{\n\
             (void)sizeof(int[{vocab_size}]); (void)sizeof(int[{hidden}]);\n\
             const int row = static_cast<int>(blockIdx.x);\n\
             if (row >= num_tokens) return;\n\
             const uint32_t tok = token_ids[row];\n\
             if (static_cast<int>(tok) >= vocab_size) return;\n\
             for (int d = static_cast<int>(threadIdx.x); d < hidden; d += static_cast<int>(blockDim.x)) {{\n\
                 siphon_dsl::red_global_add_f32(&d_weight[static_cast<size_t>(tok) * hidden + d], {load});\n\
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
    pdl_enabled: bool,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let warps = (threads / 32).max(1);
    let ty = act_enc.cuda_storage_type();
    let g_in = ptr_param(ty, "grad", ArgRole::ActivationIn, true, pdl_enabled);
    let g_out = ptr_param(ty, "out_grad", ArgRole::Output, false, pdl_enabled);
    let load = cuda_to_f32(act_enc, "grad[i]");
    let store = cuda_from_f32(act_enc, "val");
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}_norm_sq({g_in}, float* norm_sq_acc, int num_elems) {{\n\
             (void)sizeof(int[{num_elems}]);\n\
             float acc = 0.0f;\n\
             const int stride = static_cast<int>(gridDim.x * blockDim.x);\n\
             for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < num_elems; i += stride) {{\n\
                 float v = {load};\n\
                 acc = fmaf(v, v, acc);\n\
             }}\n\
             for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);\n\
             __shared__ float smem[{warps}];\n\
             const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;\n\
             if (lane == 0) smem[wid] = acc;\n\
             __syncthreads();\n\
             if (wid == 0) {{\n\
                 float s = (lane < {warps}) ? smem[lane] : 0.0f;\n\
                 for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);\n\
                 if (lane == 0) siphon_dsl::red_global_add_f32(norm_sq_acc, s);\n\
             }}\n\
         }}\n\
         \n\
         extern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}({g_in}, {g_out}, const float* norm_sq_acc, int num_elems, float max_norm) {{\n\
             (void){max_norm:?}f;\n\
             const float norm = sqrtf(fmaxf(*norm_sq_acc, 0.0f));\n\
             const float scale = (norm > max_norm && norm > 1e-6f) ? (max_norm / (norm + 1e-6f)) : 1.0f;\n\
             const int stride = static_cast<int>(gridDim.x * blockDim.x);\n\
             for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < num_elems; i += stride) {{\n\
                 float val = {load} * scale;\n\
                 out_grad[i] = {store};\n\
             }}\n\
         }}"
    );
    [(num_elems as u32).div_ceil(threads).clamp(1, 256), 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    reason = "Passes unpacked KernelBody::LayerNorm fields for CUDA codegen."
)]
fn emit_layer_norm(
    out: &mut String,
    sym: &str,
    hidden: usize,
    eps: f32,
    has_bias: bool,
    act_enc: QuantEncoding,
    program: &KernelProgram,
    pdl_enabled: bool,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let warps = (threads / 32).max(1);
    let ty = act_enc.cuda_storage_type();
    let x_p = ptr_param(ty, "x", ArgRole::ActivationIn, true, pdl_enabled);
    let w_p = ptr_param(ty, "weight", ArgRole::ReadOnlyWeight, true, pdl_enabled);
    let b_p = if has_bias {
        format!(
            ", {}",
            ptr_param(ty, "bias", ArgRole::ReadOnlyWeight, true, pdl_enabled)
        )
    } else {
        String::new()
    };
    let o_p = ptr_param(ty, "out", ArgRole::Output, false, pdl_enabled);
    let lx = cuda_to_f32(act_enc, "row_x[d]");
    let lw = cuda_to_f32(act_enc, "weight[d]");
    let lb = if has_bias {
        format!(" + {}", cuda_to_f32(act_enc, "bias[d]"))
    } else {
        String::new()
    };
    let so = cuda_from_f32(act_enc, "val");
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}({x_p}, {w_p}{b_p}, {o_p}, int num_rows, int hidden, float eps) {{\n\
             (void)sizeof(int[{hidden}]); (void){eps:?}f;\n\
             const int row = static_cast<int>(blockIdx.x);\n\
             if (row >= num_rows) return;\n\
             const {ty}* row_x = x + static_cast<size_t>(row) * hidden;\n\
             {ty}* row_o = out + static_cast<size_t>(row) * hidden;\n\
             float sum = 0.0f, sq = 0.0f;\n\
             for (int d = static_cast<int>(threadIdx.x); d < hidden; d += static_cast<int>(blockDim.x)) {{\n\
                 float v = {lx};\n\
                 sum += v; sq = fmaf(v, v, sq);\n\
             }}\n\
             for (int off = 16; off > 0; off >>= 1) {{\n\
                 sum += __shfl_xor_sync(0xffffffffu, sum, off);\n\
                 sq  += __shfl_xor_sync(0xffffffffu, sq, off);\n\
             }}\n\
             __shared__ float sm_s[{warps}], sm_q[{warps}];\n\
             const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;\n\
             if (lane == 0) {{ sm_s[wid] = sum; sm_q[wid] = sq; }}\n\
             __syncthreads();\n\
             if (wid == 0) {{\n\
                 float s = (lane < {warps}) ? sm_s[lane] : 0.0f;\n\
                 float q = (lane < {warps}) ? sm_q[lane] : 0.0f;\n\
                 for (int off = 16; off > 0; off >>= 1) {{\n\
                     s += __shfl_xor_sync(0xffffffffu, s, off);\n\
                     q += __shfl_xor_sync(0xffffffffu, q, off);\n\
                 }}\n\
                 if (lane == 0) {{ sm_s[0] = s; sm_q[0] = q; }}\n\
             }}\n\
             __syncthreads();\n\
             const float inv_h = 1.0f / static_cast<float>(hidden);\n\
             const float mean = sm_s[0] * inv_h;\n\
             const float var = fmaxf(sm_q[0] * inv_h - mean * mean, 0.0f);\n\
             const float inv = rsqrtf(var + eps);\n\
             for (int d = static_cast<int>(threadIdx.x); d < hidden; d += static_cast<int>(blockDim.x)) {{\n\
                 float val = ({lx} - mean) * inv * {lw}{lb};\n\
                 row_o[d] = {so};\n\
             }}\n\
         }}"
    );
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::similar_names,
    reason = "Passes unpacked KernelBody::LayerNormBwd fields and standard dy/dx/dw/db naming."
)]
fn emit_layer_norm_bwd(
    out: &mut String,
    sym: &str,
    hidden: usize,
    eps: f32,
    has_bias: bool,
    act_enc: QuantEncoding,
    program: &KernelProgram,
    pdl_enabled: bool,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let warps = (threads / 32).max(1);
    let ty = act_enc.cuda_storage_type();
    let dy_p = ptr_param(ty, "d_y", ArgRole::ActivationIn, true, pdl_enabled);
    let x_p = ptr_param(ty, "x", ArgRole::ActivationIn, true, pdl_enabled);
    let w_p = ptr_param(ty, "weight", ArgRole::ReadOnlyWeight, true, pdl_enabled);
    let dx_p = ptr_param(ty, "d_x", ArgRole::Output, false, pdl_enabled);
    let dw_p = ptr_param("float", "d_w", ArgRole::Output, false, pdl_enabled);
    let db_p = if has_bias {
        format!(
            ", {}",
            ptr_param("float", "d_b", ArgRole::Output, false, pdl_enabled)
        )
    } else {
        String::new()
    };
    let db_accum = if has_bias {
        "siphon_dsl::red_global_add_f32(&d_b[d], dy_v);\n"
    } else {
        ""
    };
    let lx = cuda_to_f32(act_enc, "row_x[d]");
    let ldy = cuda_to_f32(act_enc, "row_dy[d]");
    let lw = cuda_to_f32(act_enc, "weight[d]");
    let sdx = cuda_from_f32(act_enc, "dx_v");
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}({dy_p}, {x_p}, {w_p}, {dx_p}, {dw_p}{db_p}, int num_rows, int hidden, float eps) {{\n\
             (void)sizeof(int[{hidden}]); (void){eps:?}f;\n\
             const int row = static_cast<int>(blockIdx.x);\n\
             if (row >= num_rows) return;\n\
             const {ty}* row_x = x + static_cast<size_t>(row) * hidden;\n\
             const {ty}* row_dy = d_y + static_cast<size_t>(row) * hidden;\n\
             {ty}* row_dx = d_x + static_cast<size_t>(row) * hidden;\n\
             float sum = 0.0f, sq = 0.0f;\n\
             for (int d = static_cast<int>(threadIdx.x); d < hidden; d += static_cast<int>(blockDim.x)) {{\n\
                 float v = {lx}; sum += v; sq = fmaf(v, v, sq);\n\
             }}\n\
             for (int off = 16; off > 0; off >>= 1) {{\n\
                 sum += __shfl_xor_sync(0xffffffffu, sum, off);\n\
                 sq  += __shfl_xor_sync(0xffffffffu, sq, off);\n\
             }}\n\
             __shared__ float sm_a[{warps}], sm_b[{warps}];\n\
             const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;\n\
             if (lane == 0) {{ sm_a[wid] = sum; sm_b[wid] = sq; }}\n\
             __syncthreads();\n\
             if (wid == 0) {{\n\
                 float s = (lane < {warps}) ? sm_a[lane] : 0.0f;\n\
                 float q = (lane < {warps}) ? sm_b[lane] : 0.0f;\n\
                 for (int off = 16; off > 0; off >>= 1) {{\n\
                     s += __shfl_xor_sync(0xffffffffu, s, off);\n\
                     q += __shfl_xor_sync(0xffffffffu, q, off);\n\
                 }}\n\
                 if (lane == 0) {{ sm_a[0] = s; sm_b[0] = q; }}\n\
             }}\n\
             __syncthreads();\n\
             const float inv_h = 1.0f / static_cast<float>(hidden);\n\
             const float mean = sm_a[0] * inv_h;\n\
             const float inv = rsqrtf(fmaxf(sm_b[0] * inv_h - mean * mean, 0.0f) + eps);\n\
             float s1 = 0.0f, s2 = 0.0f;\n\
             for (int d = static_cast<int>(threadIdx.x); d < hidden; d += static_cast<int>(blockDim.x)) {{\n\
                 float xh = ({lx} - mean) * inv;\n\
                 float dy_v = {ldy};\n\
                 float dyw = dy_v * {lw};\n\
                 s1 += dyw; s2 = fmaf(dyw, xh, s2);\n\
                 siphon_dsl::red_global_add_f32(&d_w[d], dy_v * xh);\n\
                 {db_accum}\
             }}\n\
             for (int off = 16; off > 0; off >>= 1) {{\n\
                 s1 += __shfl_xor_sync(0xffffffffu, s1, off);\n\
                 s2 += __shfl_xor_sync(0xffffffffu, s2, off);\n\
             }}\n\
             if (lane == 0) {{ sm_a[wid] = s1; sm_b[wid] = s2; }}\n\
             __syncthreads();\n\
             if (wid == 0) {{\n\
                 float a = (lane < {warps}) ? sm_a[lane] : 0.0f;\n\
                 float b = (lane < {warps}) ? sm_b[lane] : 0.0f;\n\
                 for (int off = 16; off > 0; off >>= 1) {{\n\
                     a += __shfl_xor_sync(0xffffffffu, a, off);\n\
                     b += __shfl_xor_sync(0xffffffffu, b, off);\n\
                 }}\n\
                 if (lane == 0) {{ sm_a[0] = a * inv_h; sm_b[0] = b * inv_h; }}\n\
             }}\n\
             __syncthreads();\n\
             const float m1 = sm_a[0], m2 = sm_b[0];\n\
             for (int d = static_cast<int>(threadIdx.x); d < hidden; d += static_cast<int>(blockDim.x)) {{\n\
                 float xh = ({lx} - mean) * inv;\n\
                 float dx_v = inv * ({ldy} * {lw} - m1 - xh * m2);\n\
                 row_dx[d] = {sdx};\n\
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
    pdl_enabled: bool,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.clamp(32, 256);
    let warps = (threads / 32).max(1);
    let ty = act_enc.cuda_storage_type();
    let x_p = ptr_param(ty, "x", ArgRole::ActivationIn, true, pdl_enabled);
    let q_p = ptr_param("uint8_t", "out_q", ArgRole::Output, false, pdl_enabled);
    let sc_p = ptr_param("uint8_t", "out_scales", ArgRole::Output, false, pdl_enabled);
    let load_x = cuda_to_f32(act_enc, "x[idx]");
    let _ = writeln!(
        out,
        "\n// 1x32 OCP MXFP8 Quantizer: 1 warp (32 lanes) per 32-element block, 0 SMEM, coalesced E4M3 + UE8M0 stores.\n\
         // Dispatch grid: [ceil((rows * cols / 32) / {warps}), 1, 1], block: [{threads}, 1, 1].\n\
         extern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}(\n\
             {x_p}, {q_p}, {sc_p},\n\
             int rows, int cols\n\
         ) {{\n\
             (void)sizeof(int[{cols}]);\n\
             const int lane = static_cast<int>(threadIdx.x) & 31;\n\
             const int warp = static_cast<int>(threadIdx.x) >> 5;\n\
             const int blk = static_cast<int>(blockIdx.x) * {warps} + warp;\n\
             const int total_blocks = (rows * cols) >> 5;\n\
             if (blk >= total_blocks) return;\n\
             const size_t idx = static_cast<size_t>(blk) * 32 + lane;\n\
             const float v = {load_x};\n\
             float amax = fabsf(v);\n\
             #pragma unroll\n\
             for (int off = 16; off > 0; off >>= 1) {{\n\
                 amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));\n\
             }}\n\
             const uint8_t ue = siphon_dsl::amax_to_ue8m0(amax);\n\
             const float inv_sc = 1.0f / siphon_dsl::ue8m0_to_f32(ue);\n\
             out_q[idx] = siphon_dsl::f32_to_fp8_e4m3_bits(v * inv_sc);\n\
             if (lane == 0) out_scales[blk] = ue;\n\
         }}"
    );
    [1, 1, 1]
}

#[expect(
    clippy::similar_names,
    reason = "dy_p/dx_p follow standard gradient pointer naming"
)]
fn emit_softmax(
    out: &mut String,
    sym: &str,
    cols: usize,
    act_enc: QuantEncoding,
    backward: bool,
    program: &KernelProgram,
    pdl_enabled: bool,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let warps = (threads / 32).max(1);
    let ty = act_enc.cuda_storage_type();
    if backward {
        let dy_p = ptr_param(ty, "d_y", ArgRole::ActivationIn, true, pdl_enabled);
        let y_p = ptr_param(ty, "y", ArgRole::ActivationIn, true, pdl_enabled);
        let dx_p = ptr_param(ty, "d_x", ArgRole::Output, false, pdl_enabled);
        let ldy = cuda_to_f32(act_enc, "row_dy[c]");
        let ly = cuda_to_f32(act_enc, "row_y[c]");
        let sdx = cuda_from_f32(act_enc, "dx_v");
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
             void {sym}({dy_p}, {y_p}, {dx_p}, int num_rows, int cols) {{\n\
                 (void)sizeof(int[{cols}]);\n\
                 const int row = static_cast<int>(blockIdx.x);\n\
                 if (row >= num_rows) return;\n\
                 const {ty}* row_dy = d_y + static_cast<size_t>(row) * cols;\n\
                 const {ty}* row_y = y + static_cast<size_t>(row) * cols;\n\
                 {ty}* row_dx = d_x + static_cast<size_t>(row) * cols;\n\
                 float dot = 0.0f;\n\
                 for (int c = static_cast<int>(threadIdx.x); c < cols; c += static_cast<int>(blockDim.x)) {{\n\
                     dot = fmaf({ldy}, {ly}, dot);\n\
                 }}\n\
                 for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);\n\
                 __shared__ float sm[{warps}];\n\
                 const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;\n\
                 if (lane == 0) sm[wid] = dot;\n\
                 __syncthreads();\n\
                 if (wid == 0) {{\n\
                     float s = (lane < {warps}) ? sm[lane] : 0.0f;\n\
                     for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);\n\
                     if (lane == 0) sm[0] = s;\n\
                 }}\n\
                 __syncthreads();\n\
                 const float row_dot = sm[0];\n\
                 for (int c = static_cast<int>(threadIdx.x); c < cols; c += static_cast<int>(blockDim.x)) {{\n\
                     float dx_v = {ly} * ({ldy} - row_dot);\n\
                     row_dx[c] = {sdx};\n\
                 }}\n\
             }}"
        );
    } else {
        let x_p = ptr_param(ty, "x", ArgRole::ActivationIn, true, pdl_enabled);
        let o_p = ptr_param(ty, "out", ArgRole::Output, false, pdl_enabled);
        let lx = cuda_to_f32(act_enc, "row_x[c]");
        let so = cuda_from_f32(act_enc, "val");
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
             void {sym}({x_p}, {o_p}, int num_rows, int cols) {{\n\
                 (void)sizeof(int[{cols}]);\n\
                 const int row = static_cast<int>(blockIdx.x);\n\
                 if (row >= num_rows) return;\n\
                 const {ty}* row_x = x + static_cast<size_t>(row) * cols;\n\
                 {ty}* row_o = out + static_cast<size_t>(row) * cols;\n\
                 float mx = -3.402823466e+38f;\n\
                 for (int c = static_cast<int>(threadIdx.x); c < cols; c += static_cast<int>(blockDim.x)) {{\n\
                     mx = fmaxf(mx, {lx});\n\
                 }}\n\
                 for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));\n\
                 __shared__ float sm[{warps}];\n\
                 const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;\n\
                 if (lane == 0) sm[wid] = mx;\n\
                 __syncthreads();\n\
                 if (wid == 0) {{\n\
                     float m = (lane < {warps}) ? sm[lane] : -3.402823466e+38f;\n\
                     for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));\n\
                     if (lane == 0) sm[0] = m;\n\
                 }}\n\
                 __syncthreads();\n\
                 const float row_max = sm[0];\n\
                 float denom = 0.0f;\n\
                 for (int c = static_cast<int>(threadIdx.x); c < cols; c += static_cast<int>(blockDim.x)) {{\n\
                     denom += expf({lx} - row_max);\n\
                 }}\n\
                 for (int off = 16; off > 0; off >>= 1) denom += __shfl_xor_sync(0xffffffffu, denom, off);\n\
                 if (lane == 0) sm[wid] = denom;\n\
                 __syncthreads();\n\
                 if (wid == 0) {{\n\
                     float d = (lane < {warps}) ? sm[lane] : 0.0f;\n\
                     for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);\n\
                     if (lane == 0) sm[0] = 1.0f / fmaxf(d, 1e-30f);\n\
                 }}\n\
                 __syncthreads();\n\
                 const float inv = sm[0];\n\
                 for (int c = static_cast<int>(threadIdx.x); c < cols; c += static_cast<int>(blockDim.x)) {{\n\
                     float val = expf({lx} - row_max) * inv;\n\
                     row_o[c] = {so};\n\
                 }}\n\
             }}"
        );
    }
    [1, 1, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::fn_params_excessive_bools,
    reason = "Varlen packed FlashAttention-2 forward kernel emitter (Tensor Core m16n8k16 + scalar fallback)."
)]
fn emit_attention_prefill_varlen(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    sliding_window: Option<usize>,
    logit_softcap: Option<f32>,
    causal: bool,
    save_lse: bool,
    out_enc: Option<QuantEncoding>,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    let sched = &program.schedule;
    let threads = sched.block_threads as usize;
    let effective_out_enc = out_enc.or(req.quantize_out).unwrap_or(QuantEncoding::F32);
    let out_ty = effective_out_enc.cuda_storage_type();
    let use_fa2_reg =
        (head_dim == 64 || head_dim == 128) && threads >= 128 && threads.is_multiple_of(32);

    let q_p = ptr_param(
        "__nv_bfloat16",
        "q",
        ArgRole::ActivationIn,
        true,
        pdl_enabled,
    );
    let k_p = ptr_param(
        "__nv_bfloat16",
        "k",
        ArgRole::ActivationIn,
        true,
        pdl_enabled,
    );
    let v_p = ptr_param(
        "__nv_bfloat16",
        "v",
        ArgRole::ActivationIn,
        true,
        pdl_enabled,
    );
    let o_p = ptr_param(out_ty, "out", ArgRole::Output, false, pdl_enabled);
    let cu_p = ptr_param(
        "uint32_t",
        "cu_seqlens",
        ArgRole::Metadata,
        true,
        pdl_enabled,
    );
    let lse_param = if save_lse {
        format!(
            ", {}",
            ptr_param("float", "lse_out", ArgRole::Output, false, pdl_enabled)
        )
    } else {
        String::new()
    };

    if use_fa2_reg {
        let active_warps: usize = if threads >= 256 { 8 } else { 4 };
        let br: usize = active_warps * 16;
        let bc: usize = 64;
        let smem_bytes = (br + 2 * bc) * head_dim * 2;
        let use_dyn_smem = smem_bytes > 49_152;
        let chunks_d = head_dim / 8;
        let d_tiles = head_dim / 8;
        let causal_lit = if causal { "true" } else { "false" };
        let kv_block_end_expr = if causal {
            "((q0 + kBr < seq_len) ? (q0 + kBr) : seq_len)"
        } else {
            "seq_len"
        };
        let kv_block_start_expr = if let Some(win) = sliding_window {
            format!("(((q0 + 1) > {win}) ? (q0 + 1 - {win}) : 0)")
        } else {
            "0".to_owned()
        };
        let valid_cond_expr = match (causal, sliding_window) {
            (true, Some(win)) => format!(
                "(qp < seq_len) && (kv_pos < seq_len) && (kv_pos <= qp) && (kv_pos + {win} > qp)"
            ),
            (true, None) => "(qp < seq_len) && (kv_pos < seq_len) && (kv_pos <= qp)".to_owned(),
            (false, Some(win)) => {
                format!("(qp < seq_len) && (kv_pos < seq_len) && (kv_pos + {win} > seq_len)")
            }
            (false, None) => "(qp < seq_len) && (kv_pos < seq_len)".to_owned(),
        };
        let mask_check_expr = match (causal, sliding_window) {
            (true, Some(win)) => format!(
                "(kv0 + kBc > kv_block_end) || (kv0 + kBc > q0 + warp_q0) || (kv0 < q0 + warp_q0 + 16 - {win})"
            ),
            (true, None) => "(kv0 + kBc > kv_block_end) || (kv0 + kBc > q0 + warp_q0)".to_owned(),
            (false, Some(win)) => {
                format!("(kv0 + kBc > kv_block_end) || (kv0 + {win} <= seq_len)")
            }
            (false, None) => "(kv0 + kBc > kv_block_end)".to_owned(),
        };
        let softmax_block = if let Some(cap) = logit_softcap {
            format!(
                "                     const bool need_mask = {mask_check_expr};\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int qp = q0 + warp_q0 + row_in_warp0 + ri * 8;\n\
                         float m_tile = -1.0e30f;\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < 8; ++ni) {{\n\
                             #pragma unroll\n\
                             for (int ci = 0; ci < 2; ++ci) {{\n\
                                 float s = s_acc[ni][ri * 2 + ci];\n\
                                 if (need_mask) {{\n\
                                     const int kv_pos = kv0 + ni * 8 + col_in_tile0 + ci;\n\
                                     const bool valid = {valid_cond_expr};\n\
                                     s = valid ? (({cap:?}f * tanhf((s * inv_sqrt_d) / {cap:?}f)) * kLog2E) : -1.0e30f;\n\
                                 }} else {{\n\
                                     s = ({cap:?}f * tanhf((s * inv_sqrt_d) / {cap:?}f)) * kLog2E;\n\
                                 }}\n\
                                 s_acc[ni][ri * 2 + ci] = s;\n\
                                 m_tile = fmaxf(m_tile, s);\n\
                             }}\n\
                         }}\n\
                         m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 1));\n\
                         m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 2));\n\
                         const bool has_valid = (m_tile > -1.0e29f);\n\
                         const float m_new = has_valid ? fmaxf(m_row[ri], m_tile) : m_row[ri];\n\
                         const float alpha = (has_valid && l_row[ri] > 0.0f) ? siphon_dsl::ex2_approx_ftz(m_row[ri] - m_new) : 1.0f;\n\
                         if (has_valid) {{\n\
                             #pragma unroll\n\
                             for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                                 o_acc[dt][ri * 2] *= alpha;\n\
                                 o_acc[dt][ri * 2 + 1] *= alpha;\n\
                             }}\n\
                         }}\n\
                         const float m_sub = has_valid ? m_new : 0.0f;\n\
                         float l_tile = 0.0f;\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < 8; ++ni) {{\n\
                             const float p0 = siphon_dsl::ex2_approx_ftz(s_acc[ni][ri * 2] - m_sub);\n\
                             const float p1 = siphon_dsl::ex2_approx_ftz(s_acc[ni][ri * 2 + 1] - m_sub);\n\
                             s_acc[ni][ri * 2] = p0;\n\
                             s_acc[ni][ri * 2 + 1] = p1;\n\
                             l_tile += p0 + p1;\n\
                         }}\n\
                         l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 1);\n\
                         l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 2);\n\
                         if (has_valid) {{\n\
                             l_row[ri] = l_row[ri] * alpha + l_tile;\n\
                             m_row[ri] = m_new;\n\
                         }}\n\
                     }}"
            )
        } else {
            format!(
                "                     const bool need_mask = {mask_check_expr};\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         float m_tile = -1.0e30f;\n\
                         if (need_mask) {{\n\
                             const int qp = q0 + warp_q0 + row_in_warp0 + ri * 8;\n\
                             #pragma unroll\n\
                             for (int ni = 0; ni < 8; ++ni) {{\n\
                                 #pragma unroll\n\
                                 for (int ci = 0; ci < 2; ++ci) {{\n\
                                     const int kv_pos = kv0 + ni * 8 + col_in_tile0 + ci;\n\
                                     const bool valid = {valid_cond_expr};\n\
                                     const float s = valid ? s_acc[ni][ri * 2 + ci] : -1.0e30f;\n\
                                     s_acc[ni][ri * 2 + ci] = s;\n\
                                     m_tile = fmaxf(m_tile, s);\n\
                                 }}\n\
                             }}\n\
                         }} else {{\n\
                             #pragma unroll\n\
                             for (int ni = 0; ni < 8; ++ni) {{\n\
                                 m_tile = fmaxf(m_tile, fmaxf(s_acc[ni][ri * 2], s_acc[ni][ri * 2 + 1]));\n\
                             }}\n\
                         }}\n\
                         m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 1));\n\
                         m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, 2));\n\
                         const bool has_valid = (m_tile > -1.0e29f);\n\
                         const float m_new = has_valid ? fmaxf(m_row[ri], m_tile) : m_row[ri];\n\
                         const float alpha = (has_valid && l_row[ri] > 0.0f) ? siphon_dsl::ex2_approx_ftz((m_row[ri] - m_new) * scale_log2) : 1.0f;\n\
                         if (has_valid) {{\n\
                             #pragma unroll\n\
                             for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                                 o_acc[dt][ri * 2] *= alpha;\n\
                                 o_acc[dt][ri * 2 + 1] *= alpha;\n\
                             }}\n\
                         }}\n\
                         const float m_new_scaled = has_valid ? (-m_new * scale_log2) : 0.0f;\n\
                         float l_tile = 0.0f;\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < 8; ++ni) {{\n\
                             const float p0 = siphon_dsl::ex2_approx_ftz(fmaf(s_acc[ni][ri * 2],     scale_log2, m_new_scaled));\n\
                             const float p1 = siphon_dsl::ex2_approx_ftz(fmaf(s_acc[ni][ri * 2 + 1], scale_log2, m_new_scaled));\n\
                             s_acc[ni][ri * 2] = p0;\n\
                             s_acc[ni][ri * 2 + 1] = p1;\n\
                             l_tile += p0 + p1;\n\
                         }}\n\
                         l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 1);\n\
                         l_tile += __shfl_xor_sync(0xffffffffu, l_tile, 2);\n\
                         if (has_valid) {{\n\
                             l_row[ri] = l_row[ri] * alpha + l_tile;\n\
                             m_row[ri] = m_new;\n\
                         }}\n\
                     }}"
            )
        };
        let smem_decl = if use_dyn_smem {
            "extern __shared__ __align__(128) uint16_t dyn_smem[];\n\
             uint16_t* q_smem = dyn_smem;\n\
             uint16_t* k_smem = q_smem + kBr * kHeadDim;\n\
             uint16_t* v_smem = k_smem + kBc * kHeadDim;"
        } else {
            "__shared__ alignas(128) uint16_t q_smem[kBr * kHeadDim];\n\
             __shared__ alignas(128) uint16_t k_smem[kBc * kHeadDim];\n\
             __shared__ alignas(128) uint16_t v_smem[kBc * kHeadDim];"
        };
        let fa2_lb_attr =
            if threads >= 256 && head_dim == 128 && sched.occupancy.min_blocks_per_sm >= 2 {
                format!("__launch_bounds__({threads}, 1)")
            } else {
                launch_bounds_attr(sched)
            };
        let out_store = match effective_out_enc {
            QuantEncoding::Bf16 => {
                "                     #pragma unroll\n\
                     for (int dt = 0; dt < kDTiles; ++dt) {\n\
                         const int d0 = dt * 8 + col_in_tile0;\n\
                         *reinterpret_cast<__nv_bfloat162*>(&out[row_off + d0]) = __floats2bfloat162_rn(\n\
                             o_acc[dt][ri * 2] * inv_l, o_acc[dt][ri * 2 + 1] * inv_l);\n\
                     }"
            }
            QuantEncoding::F16 => {
                "                     #pragma unroll\n\
                     for (int dt = 0; dt < kDTiles; ++dt) {\n\
                         const int d0 = dt * 8 + col_in_tile0;\n\
                         *reinterpret_cast<__half2*>(&out[row_off + d0]) = __floats2half2_rn(\n\
                             o_acc[dt][ri * 2] * inv_l, o_acc[dt][ri * 2 + 1] * inv_l);\n\
                     }"
            }
            _ => {
                "                     #pragma unroll\n\
                     for (int dt = 0; dt < kDTiles; ++dt) {\n\
                         const int d0 = dt * 8 + col_in_tile0;\n\
                         *reinterpret_cast<float2*>(&out[row_off + d0]) = make_float2(\n\
                             o_acc[dt][ri * 2] * inv_l, o_acc[dt][ri * 2 + 1] * inv_l);\n\
                     }"
            }
        };
        let lse_store_fa2 = if save_lse {
            if logit_softcap.is_some() {
                "                     if (lse_out != nullptr && (lane & 3) == 0) {\n\
                         const float lse_v = (l_row[ri] > 0.0f) ? ((m_row[ri] + log2f(l_row[ri])) * 0.6931471805599453f) : -1.0e30f;\n\
                         lse_out[static_cast<size_t>(s0 + qp) * num_q_heads + q_head] = lse_v;\n\
                     }\n"
            } else {
                "                     if (lse_out != nullptr && (lane & 3) == 0) {\n\
                         const float lse_v = (l_row[ri] > 0.0f) ? (m_row[ri] * inv_sqrt_d + logf(l_row[ri])) : -1.0e30f;\n\
                         lse_out[static_cast<size_t>(s0 + qp) * num_q_heads + q_head] = lse_v;\n\
                     }\n"
            }
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "\n// Varlen Packed Register-Resident FlashAttention-2 Tensor Core Forward (Br={br}, Bc={bc}, {active_warps} warps, smem={smem_bytes}B).\n\
             // Dispatch grid: [num_q_heads, ceil(max_seqlen / {br}), batch], block: [{threads}, 1, 1].\n\
             extern \"C\" __global__ {}{}\n\
             void {sym}(\n\
                 {q_p}, {k_p}, {v_p}, {o_p}, {cu_p}{lse_param},\n\
                 int batch, int max_seqlen, int num_q_heads, int num_kv_heads, float scale\n\
             ) {{\n\
                 constexpr bool kCausal = {causal_lit};\n\
                 constexpr int kHeadDim = {head_dim};\n\
                 constexpr int kChunksD = {chunks_d};\n\
                 constexpr int kDTiles = {d_tiles};\n\
                 constexpr int kBr = {br};\n\
                 constexpr int kBc = {bc};\n\
                 constexpr int kActiveWarps = {active_warps};\n\
                 constexpr int kBlockThreads = {threads};\n\
                 constexpr float kLog2E = 1.4426950408889634f;\n\
                 (void)sizeof(int[{num_q_heads}]); (void)sizeof(int[{num_kv_heads}]); (void)max_seqlen;\n\
                 const int q_head = static_cast<int>(blockIdx.x);\n\
                 const int batch_idx = static_cast<int>(blockIdx.z);\n\
                 if (batch_idx >= batch || q_head >= num_q_heads) return;\n\
                 const int s0 = static_cast<int>(cu_seqlens[batch_idx]);\n\
                 const int s1 = static_cast<int>(cu_seqlens[batch_idx + 1]);\n\
                 const int seq_len = s1 - s0;\n\
                 if (seq_len <= 0) return;\n\
                 const int num_q_blks = (seq_len + kBr - 1) / kBr;\n\
                 const int raw_q_blk = static_cast<int>(blockIdx.y);\n\
                 if (raw_q_blk >= num_q_blks) return;\n\
                 const int q_blk = kCausal ? (num_q_blks - 1 - raw_q_blk) : raw_q_blk;\n\
                 const int q0 = q_blk * kBr;\n\
                 const int gqa_ratio = num_q_heads / num_kv_heads;\n\
                 const int kv_head = q_head / gqa_ratio;\n\
                 const int tid = static_cast<int>(threadIdx.x);\n\
                 const int warp = tid >> 5;\n\
                 const int lane = tid & 31;\n\
                 const int warp_q0 = warp * 16;\n\
                 const float inv_sqrt_d = scale;\n\
                 const float scale_log2 = inv_sqrt_d * kLog2E;\n\
                 (void)scale_log2;\n\
                 {smem_decl}\n\
                 const uint32_t q_base = siphon_dsl::smem_addr(q_smem);\n\
                 const uint32_t k_base = siphon_dsl::smem_addr(k_smem);\n\
                 const uint32_t v_base = siphon_dsl::smem_addr(v_smem);\n\
                 auto pack_bf16x2 = [](float a, float b) -> uint32_t {{\n\
                     const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);\n\
                     return *reinterpret_cast<const uint32_t*>(&p);\n\
                 }};\n\
                 auto load_q = [&]() {{\n\
                     constexpr int kTotalVecs = (kBr * kHeadDim) / 8;\n\
                     #pragma unroll\n\
                     for (int v_i = tid; v_i < kTotalVecs; v_i += kBlockThreads) {{\n\
                         const int r = v_i / kChunksD;\n\
                         const int d8 = v_i % kChunksD;\n\
                         const int sd8 = d8 ^ (r & 7);\n\
                         const int qp = q0 + r;\n\
                         uint16_t* dst = &q_smem[(r * kChunksD + sd8) * 8];\n\
                         if (qp < seq_len) {{\n\
                             const uint16_t* src = reinterpret_cast<const uint16_t*>(q) + (static_cast<size_t>(s0 + qp) * num_q_heads + q_head) * kHeadDim + d8 * 8;\n\
                             siphon_dsl::cp_async16_cg_smem(q_base + static_cast<uint32_t>((r * kChunksD + sd8) * 16), src);\n\
                         }} else {{\n\
                             *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_commit();\n\
                 }};\n\
                 const int kv_block_start = {kv_block_start_expr};\n\
                 const int kv_block_end = {kv_block_end_expr};\n\
                 auto issue_kv = [&](uint16_t* smem_dst, uint32_t smem_base, const __nv_bfloat16* gmem_ptr, int kv0) {{\n\
                     constexpr int kTotalVecs = (kBc * kHeadDim) / 8;\n\
                     const bool full_kv = (kv0 + kBc <= kv_block_end);\n\
                     if (full_kv) {{\n\
                         #pragma unroll\n\
                         for (int v_i = tid; v_i < kTotalVecs; v_i += kBlockThreads) {{\n\
                             const int r = v_i / kChunksD;\n\
                             const int d8 = v_i % kChunksD;\n\
                             const int sd8 = d8 ^ (r & 7);\n\
                             const uint16_t* src = reinterpret_cast<const uint16_t*>(gmem_ptr) + (static_cast<size_t>(s0 + kv0 + r) * num_kv_heads + kv_head) * kHeadDim + d8 * 8;\n\
                             siphon_dsl::cp_async16_cg_smem(smem_base + static_cast<uint32_t>((r * kChunksD + sd8) * 16), src);\n\
                         }}\n\
                     }} else {{\n\
                         #pragma unroll\n\
                         for (int v_i = tid; v_i < kTotalVecs; v_i += kBlockThreads) {{\n\
                             const int r = v_i / kChunksD;\n\
                             const int d8 = v_i % kChunksD;\n\
                             const int sd8 = d8 ^ (r & 7);\n\
                             if (kv0 + r < kv_block_end) {{\n\
                                 const uint16_t* src = reinterpret_cast<const uint16_t*>(gmem_ptr) + (static_cast<size_t>(s0 + kv0 + r) * num_kv_heads + kv_head) * kHeadDim + d8 * 8;\n\
                                 siphon_dsl::cp_async16_cg_smem(smem_base + static_cast<uint32_t>((r * kChunksD + sd8) * 16), src);\n\
                             }} else {{\n\
                                 *reinterpret_cast<uint4*>(&smem_dst[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_commit();\n\
                 }};\n\
                 load_q();\n\
                 if (kv_block_start < kv_block_end) {{\n\
                     issue_kv(k_smem, k_base, k, kv_block_start);\n\
                 }}\n\
                 float o_acc[kDTiles][4];\n\
                 #pragma unroll\n\
                 for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                     o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;\n\
                 }}\n\
                 float m_row[2] = {{-1.0e30f, -1.0e30f}};\n\
                 float l_row[2] = {{0.0f, 0.0f}};\n\
                 const int qr_lane = warp_q0 + (lane & 15);\n\
                 const int qd8_lane = lane >> 4;\n\
                 const int kr_lane4 = ((lane >> 4) * 8) + (lane & 7);\n\
                 const int kd8_lane = (lane >> 3) & 1;\n\
                 const int vr_lane = lane & 15;\n\
                 const int vd8_lane = lane >> 4;\n\
                 const int row_in_warp0 = lane >> 2;\n\
                 const int col_in_tile0 = (lane & 3) * 2;\n\
                 const uint32_t q_ld_base = q_base + static_cast<uint32_t>((qr_lane * kChunksD + (qd8_lane ^ (qr_lane & 7))) * 16);\n\
                 uint32_t k_ld_base[4];\n\
                 #pragma unroll\n\
                 for (int bi = 0; bi < 4; ++bi) {{\n\
                     const int kr = bi * 16 + kr_lane4;\n\
                     k_ld_base[bi] = k_base + static_cast<uint32_t>((kr * kChunksD + (kd8_lane ^ (kr & 7))) * 16);\n\
                 }}\n\
                 uint32_t v_ld_base[kDTiles / 2];\n\
                 #pragma unroll\n\
                 for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {{\n\
                     const int d8 = dbi * 2 + vd8_lane;\n\
                     v_ld_base[dbi] = v_base + static_cast<uint32_t>((vr_lane * kChunksD + (d8 ^ (vr_lane & 7))) * 16);\n\
                 }}\n\
                 for (int kv0 = kv_block_start; kv0 < kv_block_end; kv0 += kBc) {{\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                     issue_kv(v_smem, v_base, v, kv0);\n\
                     uint32_t p_frag[4][4];\n\
                     if (warp < kActiveWarps) {{\n\
                         float s_acc[8][4];\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < 8; ++ni) {{\n\
                             s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;\n\
                         }}\n\
                         #pragma unroll\n\
                         for (int ks = 0; ks < kHeadDim / 16; ++ks) {{\n\
                             uint32_t qa[4];\n\
                             siphon_dsl::ldmatrix_x4_smem(qa, (q_ld_base + static_cast<uint32_t>((ks >> 2) * 128)) ^ static_cast<uint32_t>((ks & 3) * 32));\n\
                             #pragma unroll\n\
                             for (int bi = 0; bi < 4; ++bi) {{\n\
                                 uint32_t kb4[4];\n\
                                 siphon_dsl::ldmatrix_x4_smem(kb4, (k_ld_base[bi] + static_cast<uint32_t>((ks >> 2) * 128)) ^ static_cast<uint32_t>((ks & 3) * 32));\n\
                                 siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2],     qa[0], qa[1], qa[2], qa[3], kb4[0], kb4[1]);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2 + 1], qa[0], qa[1], qa[2], qa[3], kb4[2], kb4[3]);\n\
                             }}\n\
                         }}\n\
{softmax_block}\n\
                         #pragma unroll\n\
                         for (int kp = 0; kp < 4; ++kp) {{\n\
                             p_frag[kp][0] = pack_bf16x2(s_acc[kp * 2][0], s_acc[kp * 2][1]);\n\
                             p_frag[kp][1] = pack_bf16x2(s_acc[kp * 2][2], s_acc[kp * 2][3]);\n\
                             p_frag[kp][2] = pack_bf16x2(s_acc[kp * 2 + 1][0], s_acc[kp * 2 + 1][1]);\n\
                             p_frag[kp][3] = pack_bf16x2(s_acc[kp * 2 + 1][2], s_acc[kp * 2 + 1][3]);\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                     if (kv0 + kBc < kv_block_end) {{\n\
                         issue_kv(k_smem, k_base, k, kv0 + kBc);\n\
                     }}\n\
                     if (warp < kActiveWarps) {{\n\
                         #pragma unroll\n\
                         for (int kp = 0; kp < 4; ++kp) {{\n\
                             const uint32_t v_row_off = static_cast<uint32_t>(kp * 16 * kHeadDim * 2);\n\
                             #pragma unroll\n\
                             for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {{\n\
                                 uint32_t vb4[4];\n\
                                 siphon_dsl::ldmatrix_x4_trans_smem(vb4, v_ld_base[dbi] + v_row_off);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(o_acc[dbi * 2],     p_frag[kp][0], p_frag[kp][1], p_frag[kp][2], p_frag[kp][3], vb4[0], vb4[1]);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(o_acc[dbi * 2 + 1], p_frag[kp][0], p_frag[kp][1], p_frag[kp][2], p_frag[kp][3], vb4[2], vb4[3]);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 if (warp < kActiveWarps) {{\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int qp = q0 + warp_q0 + row_in_warp0 + ri * 8;\n\
                         if (qp >= seq_len) continue;\n\
                         const float inv_l = (l_row[ri] > 0.0f) ? (1.0f / l_row[ri]) : 0.0f;\n\
                         const size_t row_off = (static_cast<size_t>(s0 + qp) * num_q_heads + q_head) * kHeadDim;\n\
{out_store}\n\
{lse_store_fa2}\
                     }}\n\
                 }}\n\
             }}",
            cluster_attr(sched, is_sm89),
            fa2_lb_attr,
        );
        return [
            num_q_heads as u32,
            sched.tile_m.div_ceil(br as u32).max(1),
            1,
        ];
    }

    let threads_c = program.schedule.block_threads.clamp(32, 256);
    let warps = (threads_c / 32).max(1);
    let group = (num_q_heads / num_kv_heads.max(1)).max(1);
    let sw = sliding_window.unwrap_or(0);
    let out_store_scalar = cuda_from_f32(effective_out_enc, "acc[e] * inv_l");
    let lse_store = if save_lse {
        "if (lane == 0) lse_out[static_cast<size_t>(q_tok) * num_q_heads + qh] = m_i + logf(fmaxf(l_i, 1e-30f));"
    } else {
        ""
    };
    let causal_flag = i32::from(causal);
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads_c}, 2)\n\
         void {sym}(\n\
             {q_p}, {k_p}, {v_p}, {o_p}, {cu_p}{lse_param},\n\
             int batch, int max_seqlen, int num_q_heads, int num_kv_heads, float scale\n\
         ) {{\n\
             (void)sizeof(int[{head_dim}]); (void)sizeof(int[{num_q_heads}]); (void)sizeof(int[{num_kv_heads}]);\n\
             const int b = static_cast<int>(blockIdx.z);\n\
             const int qh = static_cast<int>(blockIdx.y);\n\
             if (b >= batch || qh >= num_q_heads) return;\n\
             const int s0 = static_cast<int>(cu_seqlens[b]);\n\
             const int s1 = static_cast<int>(cu_seqlens[b + 1]);\n\
             const int slen = s1 - s0;\n\
             const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;\n\
             const int q_local = static_cast<int>(blockIdx.x) * {warps} + wid;\n\
             if (q_local >= slen || q_local >= max_seqlen) return;\n\
             const int q_tok = s0 + q_local;\n\
             const int kvh = qh / {group};\n\
             const __nv_bfloat16* q_row = q + (static_cast<size_t>(q_tok) * num_q_heads + qh) * {head_dim};\n\
             {out_ty}* o_row = out + (static_cast<size_t>(q_tok) * num_q_heads + qh) * {head_dim};\n\
             float q_reg[4] = {{0,0,0,0}}, acc[4] = {{0,0,0,0}};\n\
             const int elems_per_lane = ({head_dim} + 31) / 32;\n\
             for (int e = 0; e < elems_per_lane; ++e) {{\n\
                 int d = e * 32 + lane;\n\
                 if (d < {head_dim}) q_reg[e] = __bfloat162float(q_row[d]) * scale;\n\
             }}\n\
             const int k_end = {causal_flag} ? (q_local + 1) : slen;\n\
             const int k_start = ({sw} > 0 && q_local + 1 > {sw}) ? (q_local + 1 - {sw}) : 0;\n\
             float m_i = -3.402823466e+38f, l_i = 0.0f;\n\
             for (int kp = k_start; kp < k_end; ++kp) {{\n\
                 const int k_tok = s0 + kp;\n\
                 const __nv_bfloat16* k_row = k + (static_cast<size_t>(k_tok) * num_kv_heads + kvh) * {head_dim};\n\
                 const __nv_bfloat16* v_row = v + (static_cast<size_t>(k_tok) * num_kv_heads + kvh) * {head_dim};\n\
                 float dot = 0.0f;\n\
                 for (int e = 0; e < elems_per_lane; ++e) {{\n\
                     int d = e * 32 + lane;\n\
                     if (d < {head_dim}) dot = fmaf(q_reg[e], __bfloat162float(k_row[d]), dot);\n\
                 }}\n\
                 for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);\n\
                 float m_new = fmaxf(m_i, dot);\n\
                 float alpha = expf(m_i - m_new);\n\
                 float p = expf(dot - m_new);\n\
                 l_i = l_i * alpha + p;\n\
                 for (int e = 0; e < elems_per_lane; ++e) {{\n\
                     int d = e * 32 + lane;\n\
                     float vv = (d < {head_dim}) ? __bfloat162float(v_row[d]) : 0.0f;\n\
                     acc[e] = acc[e] * alpha + p * vv;\n\
                 }}\n\
                 m_i = m_new;\n\
             }}\n\
             const float inv_l = 1.0f / fmaxf(l_i, 1e-30f);\n\
             for (int e = 0; e < elems_per_lane; ++e) {{\n\
                 int d = e * 32 + lane;\n\
                 if (d < {head_dim}) o_row[d] = {out_store_scalar};\n\
             }}\n\
             {lse_store}\n\
         }}"
    );
    [1, num_q_heads as u32, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "Varlen packed FlashAttention-2 backward kernel emitter (Tensor Core KV-outer + scalar fallback)."
)]
fn emit_attention_bwd_varlen(
    out: &mut String,
    sym: &str,
    head_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    causal: bool,
    sliding_window: Option<usize>,
    act_enc: QuantEncoding,
    use_lse: bool,
    out_enc: Option<QuantEncoding>,
    program: &KernelProgram,
    pdl_enabled: bool,
    req: EpilogueRequirements,
) -> [u32; 3] {
    if use_lse && act_enc == QuantEncoding::Bf16 && (head_dim == 64 || head_dim == 128) {
        let br: usize = 64;
        let bc: usize = 64;
        let chunks_d = head_dim / 8;
        let d_tiles = head_dim / 8;
        let k_tile_bytes = bc * head_dim * 2;
        let q_tile_bytes = br * head_dim * 2;
        let ds_tile_bytes = bc * br * 2;
        let use_dyn_smem = head_dim == 128;
        let causal_lit = if causal { "true" } else { "false" };
        let sw = sliding_window.unwrap_or(0);
        let kv_out_enc = out_enc.or(req.quantize_out).unwrap_or(QuantEncoding::F32);
        let kv_out_ty = kv_out_enc.cuda_storage_type();
        let do_p = ptr_param(
            "__nv_bfloat16",
            "d_out",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        );
        let q_p = ptr_param(
            "__nv_bfloat16",
            "q",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        );
        let k_p = ptr_param(
            "__nv_bfloat16",
            "k",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        );
        let v_p = ptr_param(
            "__nv_bfloat16",
            "v",
            ArgRole::ActivationIn,
            true,
            pdl_enabled,
        );
        let cu_p = ptr_param(
            "uint32_t",
            "cu_seqlens",
            ArgRole::Metadata,
            true,
            pdl_enabled,
        );
        let lse_p = ptr_param("float", "lse", ArgRole::ActivationIn, true, pdl_enabled);
        let delta_p = ptr_param("float", "d_delta", ArgRole::ActivationIn, true, pdl_enabled);
        let dqa_p = ptr_param("float", "d_q_accum", ArgRole::Output, false, pdl_enabled);
        let dk_p = ptr_param(kv_out_ty, "d_k", ArgRole::Output, false, pdl_enabled);
        let dv_p = ptr_param(kv_out_ty, "d_v", ArgRole::Output, false, pdl_enabled);
        let dk_store = match kv_out_enc {
            QuantEncoding::Bf16 => {
                "*reinterpret_cast<__nv_bfloat162*>(&d_k[kv_off + d0]) = __floats2bfloat162_rn(\n\
                 (dk_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0])     * scale,\n\
                 (dk_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]) * scale);"
            }
            QuantEncoding::F16 => {
                "*reinterpret_cast<__half2*>(&d_k[kv_off + d0]) = __floats2half2_rn(\n\
                 (dk_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0])     * scale,\n\
                 (dk_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]) * scale);"
            }
            _ => {
                "*reinterpret_cast<float2*>(&d_k[kv_off + d0]) = make_float2(\n\
                 (dk_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0])     * scale,\n\
                 (dk_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]) * scale);"
            }
        };
        let dv_store = match kv_out_enc {
            QuantEncoding::Bf16 => {
                "*reinterpret_cast<__nv_bfloat162*>(&d_v[kv_off + d0]) = __floats2bfloat162_rn(\n\
                 dv_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0],\n\
                 dv_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]);"
            }
            QuantEncoding::F16 => {
                "*reinterpret_cast<__half2*>(&d_v[kv_off + d0]) = __floats2half2_rn(\n\
                 dv_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0],\n\
                 dv_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]);"
            }
            _ => {
                "*reinterpret_cast<float2*>(&d_v[kv_off + d0]) = make_float2(\n\
                 dv_acc[dt][ri * 2]     + red_buf[r * kHeadDim + d0],\n\
                 dv_acc[dt][ri * 2 + 1] + red_buf[r * kHeadDim + d0 + 1]);"
            }
        };
        let smem_decl = if use_dyn_smem {
            format!(
                "extern __shared__ __align__(128) uint8_t dyn_smem[];\n\
                 uint16_t* kv_smem  = reinterpret_cast<uint16_t*>(dyn_smem);\n\
                 uint16_t* qdo_smem = reinterpret_cast<uint16_t*>(dyn_smem + {});\n\
                 uint16_t* ds_smem  = reinterpret_cast<uint16_t*>(dyn_smem + {});",
                2 * k_tile_bytes,
                2 * k_tile_bytes + 2 * q_tile_bytes
            )
        } else {
            "__shared__ alignas(128) uint16_t kv_smem[2 * kBc * kHeadDim];\n\
             __shared__ alignas(128) uint16_t qdo_smem[2 * kBr * kHeadDim];\n\
             __shared__ alignas(128) uint16_t ds_smem[kBc * kBr];"
                .to_owned()
        };
        let dyn_note = if use_dyn_smem {
            format!(
                "dynamic smem = {} B",
                2 * k_tile_bytes + 2 * q_tile_bytes + ds_tile_bytes
            )
        } else {
            "static smem = 41472 B (dyn=0)".to_owned()
        };

        // 1. Companion varlen prep kernel: D_i = dot(dO_i, O_i) + zero [total_tokens, Hq, D] d_q_accum.
        let _ = writeln!(
            out,
            "\n// Varlen FlashAttention-2 Backward Prep: computes d_delta[tok, qh] = dot(dO, O) and zeroes d_q_accum[tok, qh, :].\n\
             // Dispatch grid: [ceil(max_seqlen / 8), num_q_heads, batch], block: [256, 1, 1].\n\
             extern \"C\" __global__ __launch_bounds__(256, 2)\n\
             void {sym}_prep(\n\
                 const __nv_bfloat16* __restrict__ d_out,\n\
                 const __nv_bfloat16* __restrict__ fwd_out,\n\
                 const uint32_t* __restrict__ cu_seqlens,\n\
                 float* __restrict__ d_delta,\n\
                 float* __restrict__ d_q_accum,\n\
                 int batch, int max_seqlen, int num_q_heads, int head_dim\n\
             ) {{\n\
                 constexpr int kHeadDim = {head_dim};\n\
                 (void)head_dim;\n\
                 const int tid = static_cast<int>(threadIdx.x);\n\
                 const int warp = tid >> 5;\n\
                 const int lane = tid & 31;\n\
                 const int qp = static_cast<int>(blockIdx.x) * 8 + warp;\n\
                 const int qh = static_cast<int>(blockIdx.y);\n\
                 const int b = static_cast<int>(blockIdx.z);\n\
                 if (b >= batch || qh >= num_q_heads || qp >= max_seqlen) return;\n\
                 const int s0 = static_cast<int>(cu_seqlens[b]);\n\
                 const int s1 = static_cast<int>(cu_seqlens[b + 1]);\n\
                 const int slen = s1 - s0;\n\
                 if (qp >= slen) return;\n\
                 const size_t tok = static_cast<size_t>(s0 + qp);\n\
                 const size_t row_off = (tok * num_q_heads + qh) * kHeadDim;\n\
                 const __nv_bfloat162* do2 = reinterpret_cast<const __nv_bfloat162*>(d_out + row_off);\n\
                 const __nv_bfloat162* o2  = reinterpret_cast<const __nv_bfloat162*>(fwd_out + row_off);\n\
                 float2* dqa2 = reinterpret_cast<float2*>(d_q_accum + row_off);\n\
                 float acc = 0.0f;\n\
                 #pragma unroll\n\
                 for (int i = lane; i < kHeadDim / 2; i += 32) {{\n\
                     const float2 df = __bfloat1622float2(do2[i]);\n\
                     const float2 of = __bfloat1622float2(o2[i]);\n\
                     acc = fmaf(df.x, of.x, fmaf(df.y, of.y, acc));\n\
                     dqa2[i] = make_float2(0.0f, 0.0f);\n\
                 }}\n\
                 #pragma unroll\n\
                 for (int off = 16; off > 0; off >>= 1) {{\n\
                     acc += __shfl_xor_sync(0xffffffffu, acc, off);\n\
                 }}\n\
                 if (lane == 0) {{\n\
                     d_delta[tok * num_q_heads + qh] = acc;\n\
                 }}\n\
             }}"
        );

        // 2. Main Varlen KV-Outer 8-warp FlashAttention-2 Tensor Core Backward kernel.
        let _ = writeln!(
            out,
            "\n// Varlen FlashAttention-2 KV-Outer Tensor Core Backward (Br={br}, Bc={bc}, 8 warps = 256 threads, {dyn_note}).\n\
             // Zero Pass-1 recompute, zero dK/dV atomics, 8x-coalesced ds_smem RED.E.ADD, direct {kv_out_ty} dK/dV stores.\n\
             // Dispatch grid: [num_kv_heads, ceil(max_seqlen / {bc}), batch], block: [256, 1, 1].\n\
             extern \"C\" __global__ __launch_bounds__(256, 1)\n\
             void {sym}(\n\
                 {do_p}, {q_p}, {k_p}, {v_p}, {cu_p}, {lse_p}, {delta_p}, {dqa_p}, {dk_p}, {dv_p},\n\
                 int batch, int max_seqlen, int num_q_heads, int num_kv_heads, int head_dim, int sliding_window\n\
             ) {{\n\
                 constexpr bool kCausal = {causal_lit};\n\
                 constexpr int kHeadDim = {head_dim};\n\
                 constexpr int kBr = {br};\n\
                 constexpr int kBc = {bc};\n\
                 constexpr int kChunksD = {chunks_d};\n\
                 constexpr int kDTiles = {d_tiles};\n\
                 constexpr uint32_t kKvTileBytes = {k_tile_bytes}u;\n\
                 constexpr uint32_t kQTileBytes = {q_tile_bytes}u;\n\
                 constexpr float kLog2E = 1.4426950408889634f;\n\
                 (void)head_dim; (void){sw}; (void)sizeof(int[{num_q_heads}]); (void)sizeof(int[{num_kv_heads}]);\n\
                 const bool l2_outer = (static_cast<size_t>(num_kv_heads) * static_cast<size_t>(max_seqlen) >= 32768u)\n\
                     || (static_cast<size_t>(batch) * static_cast<size_t>(num_kv_heads) * static_cast<size_t>(max_seqlen) >= 65536u);\n\
                 int kvh, kv_blk;\n\
                 if (l2_outer) {{\n\
                     const int linear_cta = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);\n\
                     kv_blk = linear_cta % static_cast<int>(gridDim.y);\n\
                     kvh = linear_cta / static_cast<int>(gridDim.y);\n\
                 }} else {{\n\
                     kvh = static_cast<int>(blockIdx.x);\n\
                     kv_blk = static_cast<int>(blockIdx.y);\n\
                 }}\n\
                 const int b = static_cast<int>(blockIdx.z);\n\
                 if (b >= batch || kvh >= num_kv_heads) return;\n\
                 const int s0 = static_cast<int>(cu_seqlens[b]);\n\
                 const int s1 = static_cast<int>(cu_seqlens[b + 1]);\n\
                 const int seq_len = s1 - s0;\n\
                 const int kv0 = kv_blk * kBc;\n\
                 if (seq_len <= 0 || kv0 >= seq_len) return;\n\
                 const int gqa_ratio = num_q_heads / num_kv_heads;\n\
                 const int tid = static_cast<int>(threadIdx.x);\n\
                 const int warp = tid >> 5;\n\
                 const int lane = tid & 31;\n\
                 const int kv_warp = warp >> 1;\n\
                 const int q_half = warp & 1;\n\
                 const int kv_m0 = kv_warp * 16;\n\
                 const int q_w0 = q_half * 32;\n\
                 const int row_in_warp0 = lane >> 2;\n\
                 const int col_in_tile0 = (lane & 3) * 2;\n\
                 const float scale = rsqrtf(static_cast<float>(kHeadDim));\n\
                 const float scale_log2 = scale * kLog2E;\n\
                 {smem_decl}\n\
                 __shared__ float lse_smem[kBr];\n\
                 __shared__ float d_smem[kBr];\n\
                 uint16_t* k_smem = kv_smem;\n\
                 uint16_t* v_smem = kv_smem + kBc * kHeadDim;\n\
                 uint16_t* q_smem = qdo_smem;\n\
                 uint16_t* do_smem = qdo_smem + kBr * kHeadDim;\n\
                 const uint32_t k_base = siphon_dsl::smem_addr(k_smem);\n\
                 const uint32_t v_base = k_base + kKvTileBytes;\n\
                 const uint32_t q_base = siphon_dsl::smem_addr(q_smem);\n\
                 const uint32_t do_base = q_base + kQTileBytes;\n\
                 const uint32_t ds_base = siphon_dsl::smem_addr(ds_smem);\n\
                 auto pack_bf16x2 = [](float a, float b_) -> uint32_t {{\n\
                     const __nv_bfloat162 p = __floats2bfloat162_rn(a, b_);\n\
                     return *reinterpret_cast<const uint32_t*>(&p);\n\
                 }};\n\
                 {{\n\
                     constexpr int kKvVecs = (kBc * kHeadDim) / 8;\n\
                     #pragma unroll\n\
                     for (int v_idx = tid; v_idx < kKvVecs; v_idx += 256) {{\n\
                         const int r = v_idx / kChunksD;\n\
                         const int d8 = v_idx % kChunksD;\n\
                         const int sd8 = d8 ^ (r & 7);\n\
                         const int kp = kv0 + r;\n\
                         const uint32_t sm_off = static_cast<uint32_t>((r * kChunksD + sd8) * 16);\n\
                         if (kp < seq_len) {{\n\
                             const size_t off = (static_cast<size_t>(s0 + kp) * num_kv_heads + kvh) * kHeadDim + d8 * 8;\n\
                             siphon_dsl::cp_async16_cg_smem(k_base + sm_off, reinterpret_cast<const uint16_t*>(k) + off);\n\
                             siphon_dsl::cp_async16_cg_smem(v_base + sm_off, reinterpret_cast<const uint16_t*>(v) + off);\n\
                         }} else {{\n\
                             *reinterpret_cast<uint4*>(&k_smem[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                             *reinterpret_cast<uint4*>(&v_smem[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_commit();\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                 }}\n\
                 const int q_block_start = kCausal ? ((kv0 / kBr) * kBr) : 0;\n\
                 const int q_block_end = (sliding_window > 0 && (kv0 + kBc + sliding_window - 1) < seq_len)\n\
                     ? (kv0 + kBc + sliding_window - 1) : seq_len;\n\
                 const int num_q_tiles = (q_block_end > q_block_start) ? ((q_block_end - q_block_start + kBr - 1) / kBr) : 0;\n\
                 const int q_phase = (num_q_tiles > 4) ? (kv_blk & 3) : 0;\n\
                 const int total_iters = gqa_ratio * num_q_tiles;\n\
                 auto iter_coords = [&](int iter, int& qh_out, int& q0_out) {{\n\
                     qh_out = kvh * gqa_ratio + (iter / num_q_tiles);\n\
                     int qt = q_phase + (iter % num_q_tiles);\n\
                     if (qt >= num_q_tiles) qt -= num_q_tiles;\n\
                     q0_out = q_block_start + qt * kBr;\n\
                 }};\n\
                 auto issue_q_do = [&](int qh_cur, int q0_cur) {{\n\
                     constexpr int kQVecs = (kBr * kHeadDim) / 8;\n\
                     const bool full_q = (q0_cur + kBr <= seq_len);\n\
                     if (full_q) {{\n\
                         #pragma unroll\n\
                         for (int v_idx = tid; v_idx < kQVecs; v_idx += 256) {{\n\
                             const int r = v_idx / kChunksD;\n\
                             const int d8 = v_idx % kChunksD;\n\
                             const int sd8 = d8 ^ (r & 7);\n\
                             const uint32_t sm_off = static_cast<uint32_t>((r * kChunksD + sd8) * 16);\n\
                             const size_t off = (static_cast<size_t>(s0 + q0_cur + r) * num_q_heads + qh_cur) * kHeadDim + d8 * 8;\n\
                             siphon_dsl::cp_async16_cg_smem(q_base + sm_off, reinterpret_cast<const uint16_t*>(q) + off);\n\
                             siphon_dsl::cp_async16_cg_smem(do_base + sm_off, reinterpret_cast<const uint16_t*>(d_out) + off);\n\
                         }}\n\
                     }} else {{\n\
                         #pragma unroll\n\
                         for (int v_idx = tid; v_idx < kQVecs; v_idx += 256) {{\n\
                             const int r = v_idx / kChunksD;\n\
                             const int d8 = v_idx % kChunksD;\n\
                             const int sd8 = d8 ^ (r & 7);\n\
                             const int qp = q0_cur + r;\n\
                             const uint32_t sm_off = static_cast<uint32_t>((r * kChunksD + sd8) * 16);\n\
                             if (qp < seq_len) {{\n\
                                 const size_t off = (static_cast<size_t>(s0 + qp) * num_q_heads + qh_cur) * kHeadDim + d8 * 8;\n\
                                 siphon_dsl::cp_async16_cg_smem(q_base + sm_off, reinterpret_cast<const uint16_t*>(q) + off);\n\
                                 siphon_dsl::cp_async16_cg_smem(do_base + sm_off, reinterpret_cast<const uint16_t*>(d_out) + off);\n\
                             }} else {{\n\
                                 *reinterpret_cast<uint4*>(&q_smem[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                                 *reinterpret_cast<uint4*>(&do_smem[(r * kChunksD + sd8) * 8]) = make_uint4(0, 0, 0, 0);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_commit();\n\
                 }};\n\
                 const int kr_a = kv_m0 + (lane & 15);\n\
                 const int kd8_a = lane >> 4;\n\
                 const uint32_t k_a_ld_base = k_base + static_cast<uint32_t>((kr_a * kChunksD + (kd8_a ^ (kr_a & 7))) * 16);\n\
                 const int qr_b_off = ((lane >> 4) * 8) + (lane & 7);\n\
                 const int qd8_b = (lane >> 3) & 1;\n\
                 uint32_t q_b_ld_base[2];\n\
                 #pragma unroll\n\
                 for (int bi = 0; bi < 2; ++bi) {{\n\
                     const int qr = q_w0 + bi * 16 + qr_b_off;\n\
                     q_b_ld_base[bi] = q_base + static_cast<uint32_t>((qr * kChunksD + (qd8_b ^ (qr & 7))) * 16);\n\
                 }}\n\
                 const int qt_row = q_w0 + (lane & 15);\n\
                 const int qt_d8 = lane >> 4;\n\
                 uint32_t q_t_ld_base[kDTiles / 2];\n\
                 #pragma unroll\n\
                 for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {{\n\
                     const int d8 = dbi * 2 + qt_d8;\n\
                     q_t_ld_base[dbi] = q_base + static_cast<uint32_t>((qt_row * kChunksD + (d8 ^ (qt_row & 7))) * 16);\n\
                 }}\n\
                 const int dq_m0 = kv_warp * 16;\n\
                 const int dq_d_half = q_half;\n\
                 const int kt_row = lane & 15;\n\
                 const int kt_d8 = lane >> 4;\n\
                 uint32_t k_t_ld_base[kDTiles / 4];\n\
                 #pragma unroll\n\
                 for (int dbi = 0; dbi < kDTiles / 4; ++dbi) {{\n\
                     const int d8 = dq_d_half * (kChunksD / 2) + dbi * 2 + kt_d8;\n\
                     k_t_ld_base[dbi] = k_base + static_cast<uint32_t>((kt_row * kChunksD + (d8 ^ (kt_row & 7))) * 16);\n\
                 }}\n\
                 const int ds_rk0 = ((lane >> 4) * 8) + (lane & 7);\n\
                 const int ds_cm8 = (dq_m0 >> 3) + ((lane >> 3) & 1);\n\
                 const uint32_t ds_ld_base = ds_base + static_cast<uint32_t>((ds_rk0 * 8 + (ds_cm8 ^ (ds_rk0 & 7))) * 16);\n\
                 float dk_acc[kDTiles][4];\n\
                 float dv_acc[kDTiles][4];\n\
                 #pragma unroll\n\
                 for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                     dk_acc[dt][0] = 0.0f; dk_acc[dt][1] = 0.0f; dk_acc[dt][2] = 0.0f; dk_acc[dt][3] = 0.0f;\n\
                     dv_acc[dt][0] = 0.0f; dv_acc[dt][1] = 0.0f; dv_acc[dt][2] = 0.0f; dv_acc[dt][3] = 0.0f;\n\
                 }}\n\
                 if (total_iters > 0) {{\n\
                     int qh0, q0_init;\n\
                     iter_coords(0, qh0, q0_init);\n\
                     issue_q_do(qh0, q0_init);\n\
                 }}\n\
                 for (int iter = 0; iter < total_iters; ++iter) {{\n\
                     int qh, q0;\n\
                     iter_coords(iter, qh, q0);\n\
                     if (tid < kBr) {{\n\
                         const int qp = q0 + tid;\n\
                         if (qp < seq_len) {{\n\
                             const size_t lse_idx = static_cast<size_t>(s0 + qp) * num_q_heads + qh;\n\
                             lse_smem[tid] = lse[lse_idx] * kLog2E;\n\
                             d_smem[tid] = d_delta[lse_idx];\n\
                         }} else {{\n\
                             lse_smem[tid] = 0.0f;\n\
                             d_smem[tid] = 0.0f;\n\
                         }}\n\
                     }}\n\
                     siphon_dsl::cp_async_wait<0>();\n\
                     __syncthreads();\n\
                     float s_acc[4][4];\n\
                     float dp_acc[4][4];\n\
                     #pragma unroll\n\
                     for (int ni = 0; ni < 4; ++ni) {{\n\
                         s_acc[ni][0] = 0.0f; s_acc[ni][1] = 0.0f; s_acc[ni][2] = 0.0f; s_acc[ni][3] = 0.0f;\n\
                         dp_acc[ni][0] = 0.0f; dp_acc[ni][1] = 0.0f; dp_acc[ni][2] = 0.0f; dp_acc[ni][3] = 0.0f;\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int ks = 0; ks < kHeadDim / 16; ++ks) {{\n\
                         const uint32_t k_hi = static_cast<uint32_t>((ks >> 2) * 128);\n\
                         const uint32_t k_lo = static_cast<uint32_t>((ks & 3) * 32);\n\
                         uint32_t ka[4], va[4];\n\
                         siphon_dsl::ldmatrix_x4_smem(ka, (k_a_ld_base + k_hi) ^ k_lo);\n\
                         siphon_dsl::ldmatrix_x4_smem(va, ((k_a_ld_base + kKvTileBytes) + k_hi) ^ k_lo);\n\
                         #pragma unroll\n\
                         for (int bi = 0; bi < 2; ++bi) {{\n\
                             uint32_t qb4[4], dob4[4];\n\
                             siphon_dsl::ldmatrix_x4_smem(qb4,  (q_b_ld_base[bi] + k_hi) ^ k_lo);\n\
                             siphon_dsl::ldmatrix_x4_smem(dob4, ((q_b_ld_base[bi] + kQTileBytes) + k_hi) ^ k_lo);\n\
                             siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2],      ka[0], ka[1], ka[2], ka[3], qb4[0],  qb4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(s_acc[bi * 2 + 1],  ka[0], ka[1], ka[2], ka[3], qb4[2],  qb4[3]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dp_acc[bi * 2],     va[0], va[1], va[2], va[3], dob4[0], dob4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dp_acc[bi * 2 + 1], va[0], va[1], va[2], va[3], dob4[2], dob4[3]);\n\
                         }}\n\
                     }}\n\
                     const bool need_mask = (q0 + kBr > seq_len) || (kv0 + kBc > seq_len) || (sliding_window > 0)\n\
                         || (kCausal && (q0 + q_w0 < kv0 + kv_m0 + 16));\n\
                     if (need_mask) {{\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < 4; ++ni) {{\n\
                             #pragma unroll\n\
                             for (int ci = 0; ci < 2; ++ci) {{\n\
                                 const int q_local = q_w0 + ni * 8 + col_in_tile0 + ci;\n\
                                 const float lse_v = lse_smem[q_local];\n\
                                 const float d_v = d_smem[q_local];\n\
                                 const int qp = q0 + q_local;\n\
                                 #pragma unroll\n\
                                 for (int ri = 0; ri < 2; ++ri) {{\n\
                                     const int kp = kv0 + kv_m0 + row_in_warp0 + ri * 8;\n\
                                     const bool valid = (qp < seq_len) && (kp < seq_len) && (!kCausal || kp <= qp) && (sliding_window <= 0 || kp + sliding_window > qp);\n\
                                     const float pv = valid ? siphon_dsl::ex2_approx_ftz(fmaf(s_acc[ni][ri * 2 + ci], scale_log2, -lse_v)) : 0.0f;\n\
                                     s_acc[ni][ri * 2 + ci] = pv;\n\
                                     dp_acc[ni][ri * 2 + ci] = pv * (dp_acc[ni][ri * 2 + ci] - d_v);\n\
                                 }}\n\
                             }}\n\
                         }}\n\
                     }} else {{\n\
                         #pragma unroll\n\
                         for (int ni = 0; ni < 4; ++ni) {{\n\
                             #pragma unroll\n\
                             for (int ci = 0; ci < 2; ++ci) {{\n\
                                 const int q_local = q_w0 + ni * 8 + col_in_tile0 + ci;\n\
                                 const float lse_v = lse_smem[q_local];\n\
                                 const float d_v = d_smem[q_local];\n\
                                 const float pv0 = siphon_dsl::ex2_approx_ftz(fmaf(s_acc[ni][ci],     scale_log2, -lse_v));\n\
                                 const float pv1 = siphon_dsl::ex2_approx_ftz(fmaf(s_acc[ni][2 + ci], scale_log2, -lse_v));\n\
                                 s_acc[ni][ci]      = pv0;\n\
                                 s_acc[ni][2 + ci]  = pv1;\n\
                                 dp_acc[ni][ci]     = pv0 * (dp_acc[ni][ci]     - d_v);\n\
                                 dp_acc[ni][2 + ci] = pv1 * (dp_acc[ni][2 + ci] - d_v);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     {{\n\
                         const int r0 = kv_m0 + row_in_warp0;\n\
                         const int r1 = r0 + 8;\n\
                         #pragma unroll\n\
                         for (int kp_step = 0; kp_step < 2; ++kp_step) {{\n\
                             uint32_t pa[4], dsa[4];\n\
                             pa[0]  = pack_bf16x2(s_acc[kp_step * 2][0],      s_acc[kp_step * 2][1]);\n\
                             pa[1]  = pack_bf16x2(s_acc[kp_step * 2][2],      s_acc[kp_step * 2][3]);\n\
                             pa[2]  = pack_bf16x2(s_acc[kp_step * 2 + 1][0],  s_acc[kp_step * 2 + 1][1]);\n\
                             pa[3]  = pack_bf16x2(s_acc[kp_step * 2 + 1][2],  s_acc[kp_step * 2 + 1][3]);\n\
                             dsa[0] = pack_bf16x2(dp_acc[kp_step * 2][0],     dp_acc[kp_step * 2][1]);\n\
                             dsa[1] = pack_bf16x2(dp_acc[kp_step * 2][2],     dp_acc[kp_step * 2][3]);\n\
                             dsa[2] = pack_bf16x2(dp_acc[kp_step * 2 + 1][0], dp_acc[kp_step * 2 + 1][1]);\n\
                             dsa[3] = pack_bf16x2(dp_acc[kp_step * 2 + 1][2], dp_acc[kp_step * 2 + 1][3]);\n\
                             const int c8_0 = (q_w0 >> 3) + kp_step * 2;\n\
                             const int c8_1 = c8_0 + 1;\n\
                             *reinterpret_cast<uint32_t*>(&ds_smem[(r0 * 8 + (c8_0 ^ (r0 & 7))) * 8 + col_in_tile0]) = dsa[0];\n\
                             *reinterpret_cast<uint32_t*>(&ds_smem[(r1 * 8 + (c8_0 ^ (r1 & 7))) * 8 + col_in_tile0]) = dsa[1];\n\
                             *reinterpret_cast<uint32_t*>(&ds_smem[(r0 * 8 + (c8_1 ^ (r0 & 7))) * 8 + col_in_tile0]) = dsa[2];\n\
                             *reinterpret_cast<uint32_t*>(&ds_smem[(r1 * 8 + (c8_1 ^ (r1 & 7))) * 8 + col_in_tile0]) = dsa[3];\n\
                             const uint32_t q_row_off = static_cast<uint32_t>(kp_step * 16 * kHeadDim * 2);\n\
                             #pragma unroll\n\
                             for (int dbi = 0; dbi < kDTiles / 2; ++dbi) {{\n\
                                 uint32_t dob4[4], qb4[4];\n\
                                 siphon_dsl::ldmatrix_x4_trans_smem(dob4, (q_t_ld_base[dbi] + kQTileBytes) + q_row_off);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(dv_acc[dbi * 2],     pa[0],  pa[1],  pa[2],  pa[3],  dob4[0], dob4[1]);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(dv_acc[dbi * 2 + 1], pa[0],  pa[1],  pa[2],  pa[3],  dob4[2], dob4[3]);\n\
                                 siphon_dsl::ldmatrix_x4_trans_smem(qb4,  q_t_ld_base[dbi] + q_row_off);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(dk_acc[dbi * 2],     dsa[0], dsa[1], dsa[2], dsa[3], qb4[0],  qb4[1]);\n\
                                 siphon_dsl::mma_bf16_m16n8k16(dk_acc[dbi * 2 + 1], dsa[0], dsa[1], dsa[2], dsa[3], qb4[2],  qb4[3]);\n\
                             }}\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                     if (iter + 1 < total_iters) {{\n\
                         int qh_next, q0_next;\n\
                         iter_coords(iter + 1, qh_next, q0_next);\n\
                         issue_q_do(qh_next, q0_next);\n\
                     }}\n\
                     float dq_acc[kDTiles / 2][4];\n\
                     #pragma unroll\n\
                     for (int dt = 0; dt < kDTiles / 2; ++dt) {{\n\
                         dq_acc[dt][0] = 0.0f; dq_acc[dt][1] = 0.0f; dq_acc[dt][2] = 0.0f; dq_acc[dt][3] = 0.0f;\n\
                     }}\n\
                     #pragma unroll\n\
                     for (int ks = 0; ks < 4; ++ks) {{\n\
                         uint32_t dsa[4];\n\
                         siphon_dsl::ldmatrix_x4_trans_smem(dsa, ds_ld_base + static_cast<uint32_t>(ks * 16 * kBr * 2));\n\
                         const uint32_t k_row_off = static_cast<uint32_t>(ks * 16 * kHeadDim * 2);\n\
                         #pragma unroll\n\
                         for (int dbi = 0; dbi < kDTiles / 4; ++dbi) {{\n\
                             uint32_t kb4[4];\n\
                             siphon_dsl::ldmatrix_x4_trans_smem(kb4, k_t_ld_base[dbi] + k_row_off);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dq_acc[dbi * 2],     dsa[0], dsa[1], dsa[2], dsa[3], kb4[0], kb4[1]);\n\
                             siphon_dsl::mma_bf16_m16n8k16(dq_acc[dbi * 2 + 1], dsa[0], dsa[1], dsa[2], dsa[3], kb4[2], kb4[3]);\n\
                         }}\n\
                     }}\n\
                     __syncthreads();\n\
                     float* warp_dq_smem = reinterpret_cast<float*>(ds_smem) + warp * 256;\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         #pragma unroll\n\
                         for (int chk = 0; chk < kDTiles / 8; ++chk) {{\n\
                             #pragma unroll\n\
                             for (int t = 0; t < 4; ++t) {{\n\
                                 const int dt = chk * 4 + t;\n\
                                 const int c = t * 8 + col_in_tile0;\n\
                                 warp_dq_smem[row_in_warp0 * 32 + c]     = dq_acc[dt][ri * 2]     * scale;\n\
                                 warp_dq_smem[row_in_warp0 * 32 + c + 1] = dq_acc[dt][ri * 2 + 1] * scale;\n\
                             }}\n\
                             __syncwarp();\n\
                             const int d_col = dq_d_half * (kHeadDim / 2) + chk * 32 + lane;\n\
                             #pragma unroll\n\
                             for (int r = 0; r < 8; ++r) {{\n\
                                 const int qp = q0 + dq_m0 + ri * 8 + r;\n\
                                 if (qp < seq_len) {{\n\
                                     const size_t q_off = (static_cast<size_t>(s0 + qp) * num_q_heads + qh) * kHeadDim + d_col;\n\
                                     siphon_dsl::red_global_add_f32(&d_q_accum[q_off], warp_dq_smem[r * 32 + lane]);\n\
                                 }}\n\
                             }}\n\
                             __syncwarp();\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 float* red_buf = reinterpret_cast<float*>(qdo_smem);\n\
                 __syncthreads();\n\
                 if (q_half == 1) {{\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int r = kv_m0 + row_in_warp0 + ri * 8;\n\
                         #pragma unroll\n\
                         for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                             const int d0 = dt * 8 + col_in_tile0;\n\
                             red_buf[r * kHeadDim + d0]     = dk_acc[dt][ri * 2];\n\
                             red_buf[r * kHeadDim + d0 + 1] = dk_acc[dt][ri * 2 + 1];\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
                 if (q_half == 0) {{\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int r = kv_m0 + row_in_warp0 + ri * 8;\n\
                         const int kp = kv0 + r;\n\
                         if (kp < seq_len) {{\n\
                             const size_t kv_off = (static_cast<size_t>(s0 + kp) * num_kv_heads + kvh) * kHeadDim;\n\
                             #pragma unroll\n\
                             for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                                 const int d0 = dt * 8 + col_in_tile0;\n\
                                 {dk_store}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
                 if (q_half == 1) {{\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int r = kv_m0 + row_in_warp0 + ri * 8;\n\
                         #pragma unroll\n\
                         for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                             const int d0 = dt * 8 + col_in_tile0;\n\
                             red_buf[r * kHeadDim + d0]     = dv_acc[dt][ri * 2];\n\
                             red_buf[r * kHeadDim + d0 + 1] = dv_acc[dt][ri * 2 + 1];\n\
                         }}\n\
                     }}\n\
                 }}\n\
                 __syncthreads();\n\
                 if (q_half == 0) {{\n\
                     #pragma unroll\n\
                     for (int ri = 0; ri < 2; ++ri) {{\n\
                         const int r = kv_m0 + row_in_warp0 + ri * 8;\n\
                         const int kp = kv0 + r;\n\
                         if (kp < seq_len) {{\n\
                             const size_t kv_off = (static_cast<size_t>(s0 + kp) * num_kv_heads + kvh) * kHeadDim;\n\
                             #pragma unroll\n\
                             for (int dt = 0; dt < kDTiles; ++dt) {{\n\
                                 const int d0 = dt * 8 + col_in_tile0;\n\
                                 {dv_store}\n\
                             }}\n\
                         }}\n\
                     }}\n\
                 }}\n\
             }}"
        );

        // 3. Companion varlen dQ cast kernel: [total_tokens, Hq, D] FP32 -> BF16.
        let _ = writeln!(
            out,
            "\n// Varlen FlashAttention-2 Backward dQ Cast: converts [total_tokens, Hq, D] FP32 d_q_accum to BF16 d_q.\n\
             // Dispatch grid: [ceil(max_seqlen / 8), num_q_heads, batch], block: [256, 1, 1].\n\
             extern \"C\" __global__ __launch_bounds__(256, 2)\n\
             void {sym}_dq_cast(\n\
                 const float* __restrict__ d_q_accum,\n\
                 const uint32_t* __restrict__ cu_seqlens,\n\
                 __nv_bfloat16* __restrict__ d_q,\n\
                 int batch, int max_seqlen, int num_q_heads, int head_dim\n\
             ) {{\n\
                 constexpr int kHeadDim = {head_dim};\n\
                 (void)head_dim;\n\
                 const int tid = static_cast<int>(threadIdx.x);\n\
                 const int warp = tid >> 5;\n\
                 const int lane = tid & 31;\n\
                 const int qp = static_cast<int>(blockIdx.x) * 8 + warp;\n\
                 const int qh = static_cast<int>(blockIdx.y);\n\
                 const int b = static_cast<int>(blockIdx.z);\n\
                 if (b >= batch || qh >= num_q_heads || qp >= max_seqlen) return;\n\
                 const int s0 = static_cast<int>(cu_seqlens[b]);\n\
                 const int s1 = static_cast<int>(cu_seqlens[b + 1]);\n\
                 const int slen = s1 - s0;\n\
                 if (qp >= slen) return;\n\
                 const size_t off = (static_cast<size_t>(s0 + qp) * num_q_heads + qh) * kHeadDim;\n\
                 const float2* src2 = reinterpret_cast<const float2*>(d_q_accum + off);\n\
                 __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(d_q + off);\n\
                 #pragma unroll\n\
                 for (int i = lane; i < kHeadDim / 2; i += 32) {{\n\
                     const float2 v = src2[i];\n\
                     dst2[i] = __floats2bfloat162_rn(v.x, v.y);\n\
                 }}\n\
             }}"
        );
        return [num_kv_heads as u32, 1, 1];
    }

    let threads = program.schedule.block_threads.clamp(32, 256);
    let warps = (threads / 32).max(1);
    let group = (num_q_heads / num_kv_heads.max(1)).max(1);
    let sw = sliding_window.unwrap_or(0);
    let ty = act_enc.cuda_storage_type();
    let do_p = ptr_param(ty, "d_out", ArgRole::ActivationIn, true, pdl_enabled);
    let q_p = ptr_param(ty, "q", ArgRole::ActivationIn, true, pdl_enabled);
    let k_p = ptr_param(ty, "k", ArgRole::ActivationIn, true, pdl_enabled);
    let v_p = ptr_param(ty, "v", ArgRole::ActivationIn, true, pdl_enabled);
    let o_p = ptr_param(ty, "o", ArgRole::ActivationIn, true, pdl_enabled);
    let cu_p = ptr_param(
        "uint32_t",
        "cu_seqlens",
        ArgRole::Metadata,
        true,
        pdl_enabled,
    );
    let dq_p = ptr_param("float", "d_q", ArgRole::Output, false, pdl_enabled);
    let dk_p = ptr_param("float", "d_k", ArgRole::Output, false, pdl_enabled);
    let dv_p = ptr_param("float", "d_v", ArgRole::Output, false, pdl_enabled);
    let lq = cuda_to_f32(act_enc, "q_row[d]");
    let ldo = cuda_to_f32(act_enc, "do_row[d]");
    let lo = cuda_to_f32(act_enc, "o_row[d]");
    let lk = cuda_to_f32(act_enc, "k_row[d]");
    let lv = cuda_to_f32(act_enc, "v_row[d]");
    let causal_flag = i32::from(causal);
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ __launch_bounds__({threads}, 2)\n\
         void {sym}(\n\
             {do_p}, {q_p}, {k_p}, {v_p}, {o_p}, {cu_p}, {dq_p}, {dk_p}, {dv_p},\n\
             int batch, int max_seqlen, int num_q_heads, int num_kv_heads, float scale\n\
         ) {{\n\
             (void)sizeof(int[{head_dim}]); (void)sizeof(int[{num_q_heads}]); (void)sizeof(int[{num_kv_heads}]);\n\
             const int b = static_cast<int>(blockIdx.z);\n\
             const int qh = static_cast<int>(blockIdx.y);\n\
             if (b >= batch || qh >= num_q_heads) return;\n\
             const int s0 = static_cast<int>(cu_seqlens[b]);\n\
             const int s1 = static_cast<int>(cu_seqlens[b + 1]);\n\
             const int slen = s1 - s0;\n\
             const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;\n\
             const int q_local = static_cast<int>(blockIdx.x) * {warps} + wid;\n\
             if (q_local >= slen || q_local >= max_seqlen) return;\n\
             const int q_tok = s0 + q_local;\n\
             const int kvh = qh / {group};\n\
             const size_t q_base = (static_cast<size_t>(q_tok) * num_q_heads + qh) * {head_dim};\n\
             const {ty}* q_row = q + q_base;\n\
             const {ty}* do_row = d_out + q_base;\n\
             const {ty}* o_row = o + q_base;\n\
             float q_reg[4] = {{0,0,0,0}}, do_reg[4] = {{0,0,0,0}}, dq_reg[4] = {{0,0,0,0}};\n\
             const int elems_per_lane = ({head_dim} + 31) / 32;\n\
             float D_i = 0.0f;\n\
             for (int e = 0; e < elems_per_lane; ++e) {{\n\
                 int d = e * 32 + lane;\n\
                 if (d < {head_dim}) {{\n\
                     q_reg[e] = {lq};\n\
                     do_reg[e] = {ldo};\n\
                     D_i = fmaf(do_reg[e], {lo}, D_i);\n\
                 }}\n\
             }}\n\
             for (int off = 16; off > 0; off >>= 1) D_i += __shfl_xor_sync(0xffffffffu, D_i, off);\n\
             const int k_end = {causal_flag} ? (q_local + 1) : slen;\n\
             const int k_start = ({sw} > 0 && q_local + 1 > {sw}) ? (q_local + 1 - {sw}) : 0;\n\
             float m_i = -3.402823466e+38f, l_i = 0.0f;\n\
             for (int kp = k_start; kp < k_end; ++kp) {{\n\
                 const {ty}* k_row = k + (static_cast<size_t>(s0 + kp) * num_kv_heads + kvh) * {head_dim};\n\
                 float dot = 0.0f;\n\
                 for (int e = 0; e < elems_per_lane; ++e) {{\n\
                     int d = e * 32 + lane;\n\
                     if (d < {head_dim}) dot = fmaf(q_reg[e], {lk}, dot);\n\
                 }}\n\
                 for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);\n\
                 dot *= scale;\n\
                 float m_new = fmaxf(m_i, dot);\n\
                 l_i = l_i * expf(m_i - m_new) + expf(dot - m_new);\n\
                 m_i = m_new;\n\
             }}\n\
             const float inv_l = 1.0f / fmaxf(l_i, 1e-30f);\n\
             for (int kp = k_start; kp < k_end; ++kp) {{\n\
                 const size_t kv_base = (static_cast<size_t>(s0 + kp) * num_kv_heads + kvh) * {head_dim};\n\
                 const {ty}* k_row = k + kv_base;\n\
                 const {ty}* v_row = v + kv_base;\n\
                 float dot = 0.0f, dp = 0.0f;\n\
                 for (int e = 0; e < elems_per_lane; ++e) {{\n\
                     int d = e * 32 + lane;\n\
                     if (d < {head_dim}) {{\n\
                         dot = fmaf(q_reg[e], {lk}, dot);\n\
                         dp  = fmaf(do_reg[e], {lv}, dp);\n\
                     }}\n\
                 }}\n\
                 for (int off = 16; off > 0; off >>= 1) {{\n\
                     dot += __shfl_xor_sync(0xffffffffu, dot, off);\n\
                     dp  += __shfl_xor_sync(0xffffffffu, dp, off);\n\
                 }}\n\
                 float p = expf(dot * scale - m_i) * inv_l;\n\
                 float ds = p * (dp - D_i) * scale;\n\
                 for (int e = 0; e < elems_per_lane; ++e) {{\n\
                     int d = e * 32 + lane;\n\
                     if (d < {head_dim}) {{\n\
                         dq_reg[e] = fmaf(ds, {lk}, dq_reg[e]);\n\
                         siphon_dsl::red_global_add_f32(&d_k[kv_base + d], ds * q_reg[e]);\n\
                         siphon_dsl::red_global_add_f32(&d_v[kv_base + d], p * do_reg[e]);\n\
                     }}\n\
                 }}\n\
             }}\n\
             for (int e = 0; e < elems_per_lane; ++e) {{\n\
                 int d = e * 32 + lane;\n\
                 if (d < {head_dim}) d_q[q_base + d] = dq_reg[e];\n\
             }}\n\
         }}"
    );
    [1, num_q_heads as u32, 1]
}

fn emit_standalone_harness(out: &mut String, sym: &str) {
    let _ = writeln!(
        out,
        "\n#ifdef SIPHON_DSL_STANDALONE\n\
         #include <cstdio>\n\
         int main() {{\n\
             std::printf(\"siphon-dsl kernel symbol: {sym}\\n\");\n\
             return 0;\n\
         }}\n\
         #endif"
    );
}

fn cuda_load_fn(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::Bf16 => "__bfloat162float",
        QuantEncoding::F16 => "__half2float",
        _ => "static_cast<float>",
    }
}

fn cuda_store_fn(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::Bf16 => "__float2bfloat16_rn",
        QuantEncoding::F16 => "__float2half_rn",
        _ => "static_cast<float>",
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::if_not_else,
    reason = "Direct CUDA codegen for declarative HyperConnectionsMix (inject, inject_rms_norm, up-mix, down-mix)."
)]
fn emit_hyper_connections_mix_cuda(
    out: &mut String,
    sym: &str,
    hidden: usize,
    streams: usize,
    is_down: bool,
    eps: f32,
    act_enc: QuantEncoding,
    inject_mode: HcInjectMode,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
) -> [u32; 3] {
    let sched = &program.schedule;
    let threads = sched.block_threads.max(32);
    if inject_mode == HcInjectMode::Inject {
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n\
                 __nv_bfloat16* hyper,\n\
                 const __nv_bfloat16* block_out,\n\
                 const float* inj_w,\n\
                 int rows,\n\
                 int hidden,\n\
                 int hc_count\n\
             ) {{\n\
                 (void){hidden}; (void){streams};\n\
                 const int r = static_cast<int>(blockIdx.x);\n\
                 const int idx = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);\n\
                 const int hc_hidden = hc_count * hidden;\n\
                 if (r >= rows || idx >= hc_hidden) return;\n\
                 const int s = idx / hidden;\n\
                 const int d = idx - s * hidden;\n\
                 const uint64_t h_off = static_cast<uint64_t>(r) * hc_hidden + idx;\n\
                 const float h = siphon_dsl::bf16_to_f32(hyper[h_off]);\n\
                 const float b = siphon_dsl::bf16_to_f32(block_out[static_cast<uint64_t>(r) * hidden + d]);\n\
                 const float w = inj_w[r * hc_count + s];\n\
                 hyper[h_off] = siphon_dsl::f32_to_bf16(fmaf(b, w, h));\n\
             }}",
            cluster_attr(sched, is_sm89),
            launch_bounds_attr(sched),
        );
        return [1, ((streams * hidden) as u32).div_ceil(threads).max(1), 1];
    }
    if inject_mode == HcInjectMode::InjectRmsNorm1p {
        let pdl_w = if pdl_enabled {
            "siphon_dsl::pdl_wait();"
        } else {
            ""
        };
        let pdl_t = if pdl_enabled {
            "siphon_dsl::pdl_trigger();"
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n\
                 __nv_bfloat16* hyper,\n\
                 const __nv_bfloat16* block_out,\n\
                 const float* inj_w,\n\
                 const __nv_bfloat16* __restrict__ norm_w,\n\
                 __nv_bfloat16* hyper_normed,\n\
                 int rows,\n\
                 int hidden,\n\
                 int hc_count,\n\
                 int weight_len,\n\
                 float eps\n\
             ) {{\n\
                 (void){hidden}; (void){streams}; (void){eps:.8e}f;\n\
                 const int r = static_cast<int>(blockIdx.x);\n\
                 const int s = static_cast<int>(blockIdx.y);\n\
                 if (r >= rows || s >= hc_count) return;\n\
                 __shared__ float smem[8];\n\
                 const uint64_t h_base = (static_cast<uint64_t>(r) * hc_count + s) * hidden;\n\
                 const uint64_t b_base = static_cast<uint64_t>(r) * hidden;\n\
                 const int w_base = static_cast<int>((static_cast<uint64_t>(s) * hidden) % weight_len);\n\
                 if ((hidden & 7) == 0 && (w_base & 7) == 0) {{\n\
                     const int vec8 = hidden >> 3;\n\
                     uint4* hv = reinterpret_cast<uint4*>(hyper + h_base);\n\
                     const uint4* bv = reinterpret_cast<const uint4*>(block_out + b_base);\n\
                     const uint4* wv = reinterpret_cast<const uint4*>(norm_w + w_base);\n\
                     uint4* ov = reinterpret_cast<uint4*>(hyper_normed + h_base);\n\
                     auto pack_bf16x2 = [](float lo, float hi) -> uint32_t {{\n\
                         const __nv_bfloat16 a = siphon_dsl::f32_to_bf16(lo);\n\
                         const __nv_bfloat16 b = siphon_dsl::f32_to_bf16(hi);\n\
                         const uint16_t au = *reinterpret_cast<const uint16_t*>(&a);\n\
                         const uint16_t bu = *reinterpret_cast<const uint16_t*>(&b);\n\
                         return static_cast<uint32_t>(au) | (static_cast<uint32_t>(bu) << 16);\n\
                     }};\n\
                     auto pack_norm = [&](uint32_t xp, uint32_t wp, float inv_rms) -> uint32_t {{\n\
                         return pack_bf16x2(\n\
                             siphon_dsl::bf16_lo(xp) * inv_rms * (1.0f + siphon_dsl::bf16_lo(wp)),\n\
                             siphon_dsl::bf16_hi(xp) * inv_rms * (1.0f + siphon_dsl::bf16_hi(wp)));\n\
                     }};\n\
                     if (vec8 == 256) {{\n\
                         const uint4 ww = wv[threadIdx.x];\n\
                         const float iw = inj_w[r * hc_count + s];\n\
                         const uint4 hq = hv[threadIdx.x];\n\
                         asm volatile(\"\" : : \"r\"(hq.x), \"f\"(iw));\n\
                         {pdl_w}\n\
                         {pdl_t}\n\
                         const uint4 bq = bv[threadIdx.x];\n\
                         uint4 nh;\n\
                         nh.x = pack_bf16x2(fmaf(siphon_dsl::bf16_lo(bq.x), iw, siphon_dsl::bf16_lo(hq.x)),\n\
                                            fmaf(siphon_dsl::bf16_hi(bq.x), iw, siphon_dsl::bf16_hi(hq.x)));\n\
                         nh.y = pack_bf16x2(fmaf(siphon_dsl::bf16_lo(bq.y), iw, siphon_dsl::bf16_lo(hq.y)),\n\
                                            fmaf(siphon_dsl::bf16_hi(bq.y), iw, siphon_dsl::bf16_hi(hq.y)));\n\
                         nh.z = pack_bf16x2(fmaf(siphon_dsl::bf16_lo(bq.z), iw, siphon_dsl::bf16_lo(hq.z)),\n\
                                            fmaf(siphon_dsl::bf16_hi(bq.z), iw, siphon_dsl::bf16_hi(hq.z)));\n\
                         nh.w = pack_bf16x2(fmaf(siphon_dsl::bf16_lo(bq.w), iw, siphon_dsl::bf16_lo(hq.w)),\n\
                                            fmaf(siphon_dsl::bf16_hi(bq.w), iw, siphon_dsl::bf16_hi(hq.w)));\n\
                         hv[threadIdx.x] = nh;\n\
                         float sum_sq = 0.0f;\n\
                         const float a0 = siphon_dsl::bf16_lo(nh.x), a1 = siphon_dsl::bf16_hi(nh.x);\n\
                         const float a2 = siphon_dsl::bf16_lo(nh.y), a3 = siphon_dsl::bf16_hi(nh.y);\n\
                         const float a4 = siphon_dsl::bf16_lo(nh.z), a5 = siphon_dsl::bf16_hi(nh.z);\n\
                         const float a6 = siphon_dsl::bf16_lo(nh.w), a7 = siphon_dsl::bf16_hi(nh.w);\n\
                         sum_sq = fmaf(a0, a0, sum_sq); sum_sq = fmaf(a1, a1, sum_sq);\n\
                         sum_sq = fmaf(a2, a2, sum_sq); sum_sq = fmaf(a3, a3, sum_sq);\n\
                         sum_sq = fmaf(a4, a4, sum_sq); sum_sq = fmaf(a5, a5, sum_sq);\n\
                         sum_sq = fmaf(a6, a6, sum_sq); sum_sq = fmaf(a7, a7, sum_sq);\n\
                         const float inv_rms = rsqrtf(siphon_dsl::block_sum_256(sum_sq, smem) / static_cast<float>(hidden) + eps);\n\
                         uint4 res;\n\
                         res.x = pack_norm(nh.x, ww.x, inv_rms);\n\
                         res.y = pack_norm(nh.y, ww.y, inv_rms);\n\
                         res.z = pack_norm(nh.z, ww.z, inv_rms);\n\
                         res.w = pack_norm(nh.w, ww.w, inv_rms);\n\
                         ov[threadIdx.x] = res;\n\
                         return;\n\
                     }}\n\
                     {pdl_w}\n\
                     {pdl_t}\n\
                     const float iw = inj_w[r * hc_count + s];\n\
                     float sum_sq = 0.0f;\n\
                     for (int i = static_cast<int>(threadIdx.x); i < vec8; i += static_cast<int>(blockDim.x)) {{\n\
                         const uint4 hq = hv[i];\n\
                         const uint4 bq = bv[i];\n\
                         uint4 nh;\n\
                         nh.x = pack_bf16x2(fmaf(siphon_dsl::bf16_lo(bq.x), iw, siphon_dsl::bf16_lo(hq.x)),\n\
                                            fmaf(siphon_dsl::bf16_hi(bq.x), iw, siphon_dsl::bf16_hi(hq.x)));\n\
                         nh.y = pack_bf16x2(fmaf(siphon_dsl::bf16_lo(bq.y), iw, siphon_dsl::bf16_lo(hq.y)),\n\
                                            fmaf(siphon_dsl::bf16_hi(bq.y), iw, siphon_dsl::bf16_hi(hq.y)));\n\
                         nh.z = pack_bf16x2(fmaf(siphon_dsl::bf16_lo(bq.z), iw, siphon_dsl::bf16_lo(hq.z)),\n\
                                            fmaf(siphon_dsl::bf16_hi(bq.z), iw, siphon_dsl::bf16_hi(hq.z)));\n\
                         nh.w = pack_bf16x2(fmaf(siphon_dsl::bf16_lo(bq.w), iw, siphon_dsl::bf16_lo(hq.w)),\n\
                                            fmaf(siphon_dsl::bf16_hi(bq.w), iw, siphon_dsl::bf16_hi(hq.w)));\n\
                         hv[i] = nh;\n\
                         const float a0 = siphon_dsl::bf16_lo(nh.x), a1 = siphon_dsl::bf16_hi(nh.x);\n\
                         const float a2 = siphon_dsl::bf16_lo(nh.y), a3 = siphon_dsl::bf16_hi(nh.y);\n\
                         const float a4 = siphon_dsl::bf16_lo(nh.z), a5 = siphon_dsl::bf16_hi(nh.z);\n\
                         const float a6 = siphon_dsl::bf16_lo(nh.w), a7 = siphon_dsl::bf16_hi(nh.w);\n\
                         sum_sq = fmaf(a0, a0, sum_sq); sum_sq = fmaf(a1, a1, sum_sq);\n\
                         sum_sq = fmaf(a2, a2, sum_sq); sum_sq = fmaf(a3, a3, sum_sq);\n\
                         sum_sq = fmaf(a4, a4, sum_sq); sum_sq = fmaf(a5, a5, sum_sq);\n\
                         sum_sq = fmaf(a6, a6, sum_sq); sum_sq = fmaf(a7, a7, sum_sq);\n\
                     }}\n\
                     const float inv_rms = rsqrtf(siphon_dsl::block_sum_256(sum_sq, smem) / static_cast<float>(hidden) + eps);\n\
                     for (int i = static_cast<int>(threadIdx.x); i < vec8; i += static_cast<int>(blockDim.x)) {{\n\
                         const uint4 nh = hv[i];\n\
                         const uint4 ww = wv[i];\n\
                         uint4 res;\n\
                         res.x = pack_norm(nh.x, ww.x, inv_rms);\n\
                         res.y = pack_norm(nh.y, ww.y, inv_rms);\n\
                         res.z = pack_norm(nh.z, ww.z, inv_rms);\n\
                         res.w = pack_norm(nh.w, ww.w, inv_rms);\n\
                         ov[i] = res;\n\
                     }}\n\
                     return;\n\
                 }}\n\
                 {pdl_w}\n\
                 {pdl_t}\n\
                 const float iw = inj_w[r * hc_count + s];\n\
                 float sum_sq = 0.0f;\n\
                 for (int d = static_cast<int>(threadIdx.x); d < hidden; d += static_cast<int>(blockDim.x)) {{\n\
                     const __nv_bfloat16 nh = siphon_dsl::f32_to_bf16(\n\
                         fmaf(siphon_dsl::bf16_to_f32(block_out[b_base + d]), iw, siphon_dsl::bf16_to_f32(hyper[h_base + d])));\n\
                     hyper[h_base + d] = nh;\n\
                     const float v = siphon_dsl::bf16_to_f32(nh);\n\
                     sum_sq = fmaf(v, v, sum_sq);\n\
                 }}\n\
                 const float inv_rms = rsqrtf(siphon_dsl::block_sum_256(sum_sq, smem) / static_cast<float>(hidden) + eps);\n\
                 for (int d = static_cast<int>(threadIdx.x); d < hidden; d += static_cast<int>(blockDim.x)) {{\n\
                     const float v = siphon_dsl::bf16_to_f32(hyper[h_base + d]);\n\
                     hyper_normed[h_base + d] =\n\
                         siphon_dsl::f32_to_bf16(v * inv_rms * (1.0f + siphon_dsl::bf16_to_f32(norm_w[w_base + d])));\n\
                 }}\n\
             }}",
            cluster_attr(sched, is_sm89),
            launch_bounds_attr(sched),
        );
        return [1, streams as u32, 1];
    }
    let ty = act_enc.cuda_storage_type();
    let load = cuda_load_fn(act_enc);
    let store = cuda_store_fn(act_enc);
    if !is_down {
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ void {sym}(\n\
                 const {ty}* __restrict__ hyper, const float* __restrict__ h_pre,\n\
                 const {ty}* __restrict__ norm_w, {ty}* __restrict__ out_norm,\n\
                 int rows, int hidden, float eps\n\
             ) {{\n\
                 (void){hidden}; (void){eps:?}f;\n\
                 int row = blockIdx.x; if (row >= rows) return;\n\
                 constexpr int kStreams = {streams};\n\
                 const {ty}* hb = hyper + static_cast<size_t>(row) * kStreams * hidden;\n\
                 __shared__ float s_sum[32];\n\
                 float sq = 0.0f;\n\
                 for (int c = threadIdx.x; c < hidden; c += blockDim.x) {{\n\
                     float m = 0.0f;\n\
                     for (int s = 0; s < kStreams; ++s) m += {load}(hb[static_cast<size_t>(s) * hidden + c]) * h_pre[row * kStreams + s];\n\
                     sq += m * m;\n\
                 }}\n\
                 for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);\n\
                 if ((threadIdx.x & 31) == 0) s_sum[threadIdx.x >> 5] = sq;\n\
                 __syncthreads();\n\
                 if (threadIdx.x == 0) {{\n\
                     float tot = 0.0f; for (int w = 0; w < (int)((blockDim.x + 31) >> 5); ++w) tot += s_sum[w];\n\
                     s_sum[0] = rsqrtf(tot / float(hidden) + eps);\n\
                 }}\n\
                 __syncthreads();\n\
                 float inv = s_sum[0];\n\
                 {ty}* dst = out_norm + static_cast<size_t>(row) * hidden;\n\
                 for (int c = threadIdx.x; c < hidden; c += blockDim.x) {{\n\
                     float m = 0.0f;\n\
                     for (int s = 0; s < kStreams; ++s) m += {load}(hb[static_cast<size_t>(s) * hidden + c]) * h_pre[row * kStreams + s];\n\
                     dst[c] = {store}(m * inv * (1.0f + {load}(norm_w[c])));\n\
                 }}\n\
             }}"
        );
        [1, 1, 1]
    } else {
        let grid_x = (hidden as u32).div_ceil(threads).max(1);
        let _ = writeln!(
            out,
            "\nextern \"C\" __global__ void {sym}(\n\
                 {ty}* __restrict__ hyper, const {ty}* __restrict__ branch_out,\n\
                 const float* __restrict__ h_res, const float* __restrict__ h_post,\n\
                 int rows, int hidden\n\
             ) {{\n\
                 constexpr int kStreams = {streams};\n\
                 int row = blockIdx.y; int c = blockIdx.x * blockDim.x + threadIdx.x;\n\
                 if (row >= rows || c >= hidden) return;\n\
                 {ty}* hb = hyper + static_cast<size_t>(row) * kStreams * hidden;\n\
                 float s_in[kStreams];\n\
                 for (int s = 0; s < kStreams; ++s) s_in[s] = {load}(hb[static_cast<size_t>(s) * hidden + c]);\n\
                 float b = {load}(branch_out[static_cast<size_t>(row) * hidden + c]);\n\
                 const float* hr = h_res + static_cast<size_t>(row) * kStreams * kStreams;\n\
                 const float* hp = h_post + static_cast<size_t>(row) * kStreams;\n\
                 for (int s = 0; s < kStreams; ++s) {{\n\
                     float acc = hp[s] * b;\n\
                     for (int k = 0; k < kStreams; ++k) acc += hr[s * kStreams + k] * s_in[k];\n\
                     hb[static_cast<size_t>(s) * hidden + c] = {store}(acc);\n\
                 }}\n\
             }}"
        );
        [grid_x, 1, 1]
    }
}

fn emit_ple_gather_add_cuda(
    out: &mut String,
    sym: &str,
    hidden: usize,
    act_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let ty = act_enc.cuda_storage_type();
    let load = cuda_load_fn(act_enc);
    let store = cuda_store_fn(act_enc);
    let grid_x = (hidden as u32).div_ceil(threads).max(1);
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ void {sym}(\n\
             {ty}* __restrict__ x, const {ty}* __restrict__ ple_table, const int* __restrict__ ple_ids,\n\
             int rows, int hidden, float scale\n\
         ) {{\n\
             int row = blockIdx.y; int c = blockIdx.x * blockDim.x + threadIdx.x;\n\
             if (row >= rows || c >= hidden) return;\n\
             int pid = ple_ids[row];\n\
             size_t idx = static_cast<size_t>(row) * hidden + c;\n\
             x[idx] = {store}(fmaf({load}(ple_table[static_cast<size_t>(pid) * hidden + c]), scale, {load}(x[idx])));\n\
         }}"
    );
    [grid_x, 1, 1]
}

fn emit_moe_router_cuda(
    out: &mut String,
    sym: &str,
    num_experts: usize,
    top_k: usize,
    sigmoid_bias: bool,
    program: &KernelProgram,
    is_sm89: bool,
) -> [u32; 3] {
    let sched = &program.schedule;
    let _ = writeln!(
        out,
        "\nstatic __device__ __forceinline__ uint32_t {sym}_f2ord(float x) {{\n\
             const uint32_t u = __float_as_uint(x);\n\
             return (u & 0x80000000u) ? ~u : (u | 0x80000000u);\n\
         }}\n\
         static __device__ __forceinline__ void {sym}_bitonic_desc(uint64_t& key, float& val) {{\n\
             const int lane = threadIdx.x & 31;\n\
         #pragma unroll\n\
             for (int size = 2; size <= 32; size <<= 1) {{\n\
                 const bool dir = (lane & size) == 0;\n\
         #pragma unroll\n\
                 for (int stride = size >> 1; stride > 0; stride >>= 1) {{\n\
                     const uint32_t lo = static_cast<uint32_t>(key);\n\
                     const uint32_t hi = static_cast<uint32_t>(key >> 32);\n\
                     const uint32_t o_lo = __shfl_xor_sync(0xffffffffu, lo, stride);\n\
                     const uint32_t o_hi = __shfl_xor_sync(0xffffffffu, hi, stride);\n\
                     const uint64_t o_key = (static_cast<uint64_t>(o_hi) << 32) | o_lo;\n\
                     const float o_val = __shfl_xor_sync(0xffffffffu, val, stride);\n\
                     const bool swap = ((lane & stride) == 0) == dir ? (o_key > key) : (o_key < key);\n\
                     if (swap) {{ key = o_key; val = o_val; }}\n\
                 }}\n\
             }}\n\
         }}\n\
         extern \"C\" __global__ {}{}\nvoid {sym}(\n\
             const float* logits,\n\
             const float* __restrict__ bias,\n\
             int32_t* indices,\n\
             float* weights,\n\
             int rows,\n\
             float route_scale\n\
         ) {{\n\
             constexpr int kExperts = {num_experts};\n\
             constexpr int kTopK = {top_k};\n\
             (void){sigmoid_bias};\n\
             __shared__ uint64_t top_key[32];\n\
             __shared__ float top_val[32];\n\
             const int row = static_cast<int>(blockIdx.x);\n\
             if (row >= rows) return;\n\
             const int e = static_cast<int>(threadIdx.x);\n\
             const int warp = e >> 5;\n\
             const int lane = e & 31;\n\
             const float b = __ldg(bias + e);\n\
             const float total = logits[static_cast<size_t>(row) * kExperts + e];\n\
             const float y = 1.0f / (1.0f + expf(fabsf(total)));\n\
             const float sc = (total < 0.0f) ? y : (1.0f - y);\n\
             uint64_t key = (static_cast<uint64_t>({sym}_f2ord(sc + b)) << 32) | static_cast<uint32_t>(kExperts - 1 - e);\n\
             float val = sc;\n\
             {sym}_bitonic_desc(key, val);\n\
             if (lane < kTopK) {{\n\
                 top_key[warp * kTopK + lane] = key;\n\
                 top_val[warp * kTopK + lane] = val;\n\
             }}\n\
             __syncthreads();\n\
             if (warp == 0) {{\n\
                 key = top_key[lane];\n\
                 val = top_val[lane];\n\
                 {sym}_bitonic_desc(key, val);\n\
                 float sum = 0.0f;\n\
         #pragma unroll\n\
                 for (int k = 0; k < kTopK; ++k) {{ sum += __shfl_sync(0xffffffffu, val, k); }}\n\
                 if (lane < kTopK) {{\n\
                     indices[static_cast<size_t>(row) * kTopK + lane] = (kExperts - 1) - static_cast<int>(key & 0xffffffffu);\n\
                     weights[static_cast<size_t>(row) * kTopK + lane] = (sum > 0.0f) ? (val / sum) * route_scale : 0.0f;\n\
                 }}\n\
             }}\n\
         }}",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
    );
    [1, 1, 1]
}

fn emit_argmax_partials_cuda(
    out: &mut String,
    sym: &str,
    block_threads: usize,
    program: &KernelProgram,
    is_sm89: bool,
    pdl_enabled: bool,
) -> [u32; 3] {
    let sched = &program.schedule;
    let threads = block_threads.max(32);
    let warps = threads / 32;
    let pdl_w = if pdl_enabled {
        "siphon_dsl::pdl_wait();"
    } else {
        ""
    };
    let pdl_t = if pdl_enabled {
        "siphon_dsl::pdl_trigger();"
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {}{}\nvoid {sym}(\n\
             const float* vals,\n\
             const int32_t* idxs,\n\
             uint32_t* out_ids,\n\
             int rows,\n\
             int count,\n\
             int stride\n\
         ) {{\n\
             const int r = static_cast<int>(blockIdx.x);\n\
             if (r >= rows) return;\n\
             __shared__ float s_val[{warps}];\n\
             __shared__ int s_idx[{warps}];\n\
             const int tid = static_cast<int>(threadIdx.x);\n\
             const int warp = tid >> 5;\n\
             const int lane = tid & 31;\n\
             {pdl_w}\n\
             {pdl_t}\n\
             const float* vrow = vals + static_cast<uint64_t>(r) * stride;\n\
             const int* irow = idxs + static_cast<uint64_t>(r) * stride;\n\
             const float neg_inf = -__int_as_float(0x7f800000);\n\
             const int int_max = 0x7fffffff;\n\
             float best_v = neg_inf;\n\
             int best_i = int_max;\n\
             auto consider = [&](float v, int idx) {{\n\
                 if (siphon_dsl::argmax_better(v, idx, best_v, best_i)) {{ best_v = v; best_i = idx; }}\n\
             }};\n\
             if (((reinterpret_cast<uint64_t>(vrow) & 15ull) == 0ull) &&\n\
                 ((reinterpret_cast<uint64_t>(irow) & 15ull) == 0ull)) {{\n\
                 const int nvecs = count >> 2;\n\
                 const float4* vf4 = reinterpret_cast<const float4*>(vrow);\n\
                 const int4* vi4 = reinterpret_cast<const int4*>(irow);\n\
                 for (int v = tid; v < nvecs; v += {threads}) {{\n\
                     const float4 fv = vf4[v];\n\
                     const int4 iv = vi4[v];\n\
                     consider(fv.x, iv.x); consider(fv.y, iv.y); consider(fv.z, iv.z); consider(fv.w, iv.w);\n\
                 }}\n\
                 const int tail = (nvecs << 2) + tid;\n\
                 if (tail < count) {{ consider(vrow[tail], irow[tail]); }}\n\
             }} else {{\n\
                 for (int i = tid; i < count; i += {threads}) {{ consider(vrow[i], irow[i]); }}\n\
             }}\n\
         #pragma unroll\n\
             for (int offset = 16; offset > 0; offset >>= 1) {{\n\
                 const float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);\n\
                 const int oi = __shfl_xor_sync(0xffffffffu, best_i, offset);\n\
                 consider(ov, oi);\n\
             }}\n\
             if (lane == 0) {{ s_val[warp] = best_v; s_idx[warp] = best_i; }}\n\
             __syncthreads();\n\
             if (warp == 0) {{\n\
                 float bv = (lane < {warps}) ? s_val[lane] : neg_inf;\n\
                 int bi = (lane < {warps}) ? s_idx[lane] : int_max;\n\
         #pragma unroll\n\
                 for (int offset = {half_w}; offset > 0; offset >>= 1) {{\n\
                     const float ov = __shfl_xor_sync(0xffffffffu, bv, offset);\n\
                     const int oi = __shfl_xor_sync(0xffffffffu, bi, offset);\n\
                     if (siphon_dsl::argmax_better(ov, oi, bv, bi)) {{ bv = ov; bi = oi; }}\n\
                 }}\n\
                 if (lane == 0) {{ out_ids[r] = static_cast<uint32_t>(bi); }}\n\
             }}\n\
         }}",
        cluster_attr(sched, is_sm89),
        launch_bounds_attr(sched),
        half_w = (warps / 2).max(1),
    );
    [1, 1, 1]
}

fn emit_h256_quant_b256f_cuda(
    out: &mut String,
    sym: &str,
    cols: usize,
    act_enc: QuantEncoding,
    program: &KernelProgram,
) -> [u32; 3] {
    let threads = program.schedule.block_threads.max(32);
    let warps = (threads / 32).max(1);
    let ty = act_enc.cuda_storage_type();
    let load = cuda_load_fn(act_enc);
    let grid_x = ((cols / 256) as u32).div_ceil(warps).max(1);
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ void {sym}(\n\
             const {ty}* __restrict__ x_in, int8_t* __restrict__ x_i8, float* __restrict__ x_scales,\n\
             int rows, int K\n\
         ) {{\n\
             int num_hblks = K >> 8; int total = rows * num_hblks;\n\
             int gb = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);\n\
             if (gb >= total) return;\n\
             int lane = threadIdx.x & 31; int row = gb / num_hblks; int hb = gb - row * num_hblks;\n\
             int k_base = (hb << 8) + (lane << 3);\n\
             float v[8];\n\
             for (int i = 0; i < 8; ++i) {{\n\
                 unsigned long long z = static_cast<unsigned long long>(k_base + i) + 0x9e3779b97f4a7c15ULL;\n\
                 z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; z ^= z >> 31;\n\
                 v[i] = {load}(x_in[static_cast<size_t>(row) * K + k_base + i]) * ((z & 1ULL) ? -1.0f : 1.0f);\n\
             }}\n\
             for (int i = 0; i < 8; i += 2) {{ float a = v[i], b = v[i+1]; v[i] = a+b; v[i+1] = a-b; }}\n\
             for (int i = 0; i < 8; i += 4) {{ float a0=v[i], b0=v[i+2], a1=v[i+1], b1=v[i+3]; v[i]=a0+b0; v[i+2]=a0-b0; v[i+1]=a1+b1; v[i+3]=a1-b1; }}\n\
             for (int i = 0; i < 4; ++i) {{ float a = v[i], b = v[i+4]; v[i] = a+b; v[i+4] = a-b; }}\n\
             for (int m = 1; m < 32; m <<= 1) {{\n\
                 bool up = (lane & m) != 0;\n\
                 for (int i = 0; i < 8; ++i) {{ float p = __shfl_xor_sync(0xffffffffu, v[i], m); v[i] = up ? (p - v[i]) : (v[i] + p); }}\n\
             }}\n\
             float amax = 0.0f;\n\
             for (int i = 0; i < 8; ++i) {{ v[i] *= 0.0625f; amax = fmaxf(amax, fabsf(v[i])); }}\n\
             for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));\n\
             float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;\n\
             if (lane == 0) x_scales[gb] = amax / 127.0f;\n\
             for (int i = 0; i < 8; ++i) x_i8[static_cast<size_t>(row) * K + k_base + i] = static_cast<int8_t>(rintf(v[i] * inv));\n\
         }}"
    );
    [grid_x, 1, 1]
}

fn emit_hint4xl_gemm_cuda(
    out: &mut String,
    sym: &str,
    m: usize,
    n: usize,
    k: usize,
    per_row: bool,
    out_enc: QuantEncoding,
) -> [u32; 3] {
    let out_ty = out_enc.cuda_storage_type();
    let store = cuda_store_fn(out_enc);
    let grid_x = (n as u32).div_ceil(16).max(1);
    let grid_y = (m as u32).div_ceil(16).max(1);
    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ void {sym}(\n\
             const int8_t* __restrict__ a_i8, const float* __restrict__ a_scales,\n\
             const uint8_t* __restrict__ codes, const uint8_t* __restrict__ sels,\n\
             const float* __restrict__ w_scales, const int8_t* __restrict__ lut_table,\n\
             {out_ty}* __restrict__ c_out, int M, int N, int K\n\
         ) {{\n\
             (void){k}; int c = blockIdx.x * 16 + (threadIdx.x & 15); int r = blockIdx.y * 16 + (threadIdx.x >> 4);\n\
             if (r >= M || c >= N) return;\n\
             int num_hblks = K >> 8;\n\
             float acc = 0.0f;\n\
             for (int hb = 0; hb < num_hblks; ++hb) {{\n\
                 int d = 0;\n\
                 for (int sub = 0; sub < 16; ++sub) {{\n\
                     int blk = hb * 16 + sub;\n\
                     int sel = int(sels[static_cast<size_t>(c) * (K >> 4) + blk]) << 4;\n\
                     for (int j = 0; j < 8; ++j) {{\n\
                         uint8_t b = codes[static_cast<size_t>(c) * (K >> 1) + blk * 8 + j];\n\
                         d += int(a_i8[static_cast<size_t>(r) * K + blk * 16 + j * 2]) * int(lut_table[sel | (b & 15)]);\n\
                         d += int(a_i8[static_cast<size_t>(r) * K + blk * 16 + j * 2 + 1]) * int(lut_table[sel | (b >> 4)]);\n\
                     }}\n\
                 }}\n\
                 acc += float(d) * {};\n\
             }}\n\
             c_out[static_cast<size_t>(r) * N + c] = {store}(acc * w_scales[c]);\n\
         }}",
        if per_row {
            "a_scales[r]"
        } else {
            "a_scales[static_cast<size_t>(r) * num_hblks + hb]"
        }
    );
    [grid_x, grid_y, 1]
}

#[expect(
    clippy::too_many_arguments,
    clippy::if_not_else,
    reason = "Direct CUDA codegen for declarative Hint4XlMoe (gate_up first, then down_combine)."
)]
fn emit_hint4xl_moe_cuda(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::{EpilogueOp, KernelBuilder};

    #[test]
    fn quant_gemv_split_k_emits_self_contained_deterministic_reduction() {
        // Baseline split_k=1 must emit zero workspace overhead.
        let base = KernelBuilder::quant_gemv("gemv_sk1", 512, 2048, QuantEncoding::Nvfp4)
            .threads(128)
            .rows_per_warp(4)
            .split_k(1)
            .no_pdl()
            .build()
            .adapted_for(TargetArch::CudaSm89);
        let emitted_sk1 = emit_cuda(&base, TargetArch::CudaSm89).expect("emit split_k=1");
        assert_eq!(emitted_sk1.launch_grid[2], 1);
        assert!(
            !emitted_sk1.source.contains("_splitk_partials"),
            "split_k=1 must not emit split-K workspace"
        );
        assert!(
            !emitted_sk1.source.contains("atomicAdd"),
            "split_k=1 without atomic epilogue must overwrite output directly"
        );

        // split_k=2 must emit single-pass global partial reduction + barrier reset and overwrite `out`
        // (no atomicAdd into `out`), so uninitialized/poisoned `out` buffers match split_k=1.
        let sk2 = KernelBuilder::quant_gemv("gemv_sk2", 512, 2048, QuantEncoding::Nvfp4)
            .threads(128)
            .rows_per_warp(4)
            .split_k(2)
            .epilogue(EpilogueOp::ScaleOuter)
            .no_pdl()
            .build()
            .adapted_for(TargetArch::CudaSm89);
        let emitted_sk2 = emit_cuda(&sk2, TargetArch::CudaSm89).expect("emit split_k=2");
        assert_eq!(emitted_sk2.launch_grid[2], 2);
        assert!(
            emitted_sk2
                .source
                .contains("static __device__ float gemv_sk2_splitk_partials[1024];"),
            "expected 512 * 2 split-K partial slots"
        );
        assert!(
            emitted_sk2
                .source
                .contains("static __device__ uint32_t gemv_sk2_splitk_barriers[128];"),
            "expected grid_x(32) * warps(4) = 128 warp barrier slots"
        );
        assert!(
            emitted_sk2
                .source
                .contains("siphon_dsl::store_global_cg_f32")
        );
        assert!(
            emitted_sk2
                .source
                .contains("siphon_dsl::load_global_cg_f32")
        );
        assert!(emitted_sk2.source.contains("__threadfence();"));
        assert!(
            emitted_sk2
                .source
                .contains("atomicExch(&gemv_sk2_splitk_barriers[warp_slot], 0u);")
        );
        assert!(
            !emitted_sk2.source.contains("atomicAdd(&out["),
            "non-accumulating split_k=2 must overwrite out directly rather than atomicAdd into out"
        );

        // Grouped experts + split_k=4 scales partials & barriers by grid_y (experts).
        let grouped_sk4 =
            KernelBuilder::quant_gemv("gemv_moe_sk4", 256, 2048, QuantEncoding::Fp8E4m3)
                .grouped_experts(8)
                .threads(128)
                .rows_per_warp(2)
                .split_k(4)
                .no_pdl()
                .build()
                .adapted_for(TargetArch::CudaSm89);
        let emitted_moe =
            emit_cuda(&grouped_sk4, TargetArch::CudaSm89).expect("emit moe split_k=4");
        assert_eq!(emitted_moe.launch_grid, [32, 8, 4]);
        assert!(
            emitted_moe
                .source
                .contains("static __device__ float gemv_moe_sk4_splitk_partials[8192];"),
            "expected 256 * 8 * 4 = 8192 split-K partial slots"
        );
        assert!(
            emitted_moe
                .source
                .contains("static __device__ uint32_t gemv_moe_sk4_splitk_barriers[1024];"),
            "expected 32 * 8 * 4 = 1024 warp barrier slots"
        );

        // Bundle containing multiple split_k kernels isolates static __device__ workspaces cleanly.
        let bundle = emit_cuda_bundle(&[sk2, grouped_sk4], TargetArch::CudaSm89)
            .expect("emit split-K bundle");
        assert!(bundle.contains("gemv_sk2_splitk_partials"));
        assert!(bundle.contains("gemv_moe_sk4_splitk_partials"));
    }
}
