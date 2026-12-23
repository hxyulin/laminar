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

use crate::dsl::{
    EmittedKernelSource,
    epilogue::EpilogueRequirements,
    ext::InlineTarget,
    schedule::{ReduceScope, TargetArch, TileSchedule},
    spec::{ArgRole, KernelBody, KernelProgram, QuantEncoding},
};

/// Canonical HINT4L / HINT4XL LUT tables and templated CUDA device helpers, lazily emitted
/// once per translation unit when any kernel references `siphon_hint4::`.
const HINT4_CUDA_PRELUDE: &str = include_str!("../hint4_cuda_prelude.cuh");
/// Canonical Qwen 4 common math/PTX/quant helpers, lazily emitted once per translation unit
/// when any kernel references `siphon_qwen4`.
const QWEN4_COMMON_PRELUDE: &str = include_str!("../qwen4_common_prelude.cuh");
/// Canonical Qwen 4 vision helpers, lazily emitted when any kernel references `siphon_qwen4_vision`.
const QWEN4_VISION_PRELUDE: &str = include_str!("../qwen4_vision_prelude.cuh");
/// Canonical Qwen 4 grouped MoE templates, lazily emitted when any kernel references `siphon_qwen4_experts`.
const QWEN4_EXPERTS_PRELUDE: &str = include_str!("../qwen4_experts_prelude.cuh");
/// Canonical Qwen 4 Hyper-Connection/PLE helpers, lazily emitted when any kernel references `siphon_qwen4_hc`.
const QWEN4_HC_PRELUDE: &str = include_str!("../qwen4_hc_prelude.cuh");
/// Canonical Qwen 4 MoE/router/INT8 helpers, lazily emitted when any kernel references `siphon_qwen4_moe`.
const QWEN4_MOE_PRELUDE: &str = include_str!("../qwen4_moe_prelude.cuh");
/// Canonical Qwen 4 Gated DeltaNet helpers, lazily emitted when any kernel references `siphon_qwen4_gdn`.
const QWEN4_GDN_PRELUDE: &str = include_str!("../qwen4_gdn_prelude.cuh");
/// Canonical Qwen 4 MTP/DFlash/sampler helpers, lazily emitted when any kernel references `siphon_qwen4_mtp`.
const QWEN4_MTP_PRELUDE: &str = include_str!("../qwen4_mtp_prelude.cuh");
/// Canonical Qwen 4 QSA attention/indexer helpers, lazily emitted when any kernel references `siphon_qwen4_qsa`.
const QWEN4_QSA_PRELUDE: &str = include_str!("../qwen4_qsa_prelude.cuh");

mod attention;
mod gemm;
mod gemv;
mod moe;
mod norm_elem;
mod recurrent;
mod train;

use attention::{
    emit_attention_decode, emit_attention_prefill, emit_attention_prefill_varlen,
    emit_attention_split_reduce, emit_mla_decode, emit_rope_qknorm_kv_write,
};
use gemm::{emit_hint4xl_gemm_cuda, emit_tiled_gemm};
use gemv::{emit_quant_gemv, emit_swiglu_fused};
use moe::{
    emit_argmax_partials_cuda, emit_hint4xl_moe_cuda, emit_moe_combine, emit_moe_router_cuda,
};
use norm_elem::{
    emit_custom_cuda, emit_embed_lookup, emit_fused_elementwise, emit_hyper_connections_mix_cuda,
    emit_layer_norm, emit_ple_gather_add_cuda, emit_quantize_mxfp8, emit_rms_norm, emit_softmax,
};
use recurrent::{emit_causal_conv1d, emit_recurrent_gdn, emit_recurrent_ssm};
use train::{
    emit_adamw_step, emit_attention_bwd, emit_attention_bwd_varlen, emit_cross_entropy_loss,
    emit_embed_bwd, emit_grad_clip_norm, emit_layer_norm_bwd, emit_rms_norm_bwd, emit_rope_bwd,
    emit_silu_mul_bwd,
};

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

#[expect(
    clippy::too_many_lines,
    reason = "Lazily emits every referenced CUDA prelude once per translation unit."
)]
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

    if programs
        .iter()
        .any(|p| matches!(p.body, KernelBody::AttentionDesc(_)))
    {
        super::lower_attention_cuda::emit_attention_cuda_prelude(out);
    }
    if programs.iter().any(|p| {
        matches!(
            &p.body,
            KernelBody::AttentionDesc(a)
                if a.op == crate::dsl::attention_ir::AttentionOp::SparseKvAttnSink
                    && matches!(a.kv_enc, QuantEncoding::Nvfp4 | QuantEncoding::Bf16)
        )
    }) {
        super::lower_sparse_attn_cuda::emit_sparse_attn_cuda_prelude(out);
    }
    if programs
        .iter()
        .any(|p| matches!(p.body, KernelBody::MoeDesc(_)))
    {
        super::lower_moe_cuda::emit_moe_cuda_prelude(out);
    }
    if programs.iter().any(|p| match &p.body {
        KernelBody::UtilityDesc(u) => matches!(
            u.op,
            super::utility_ir::UtilityOp::LdlqChunkQtipV2K3
                | super::utility_ir::UtilityOp::LdlqChunkQtipV2K4
                | super::utility_ir::UtilityOp::LdlqChunkQtipV2K5
                | super::utility_ir::UtilityOp::LdlqChunkQtipV2K6
                | super::utility_ir::UtilityOp::LdlqChunkQtipV2K7
        ),
        KernelBody::MoeDesc(m) => m.weight_enc.is_qtip_v2(),
        _ => false,
    }) {
        super::lower_qtip_cuda::emit_qtip_v2_decode_helpers_cuda(out);
    }
    if programs.iter().any(|p| match &p.body {
        KernelBody::UtilityDesc(u) => matches!(
            u.op,
            super::utility_ir::UtilityOp::LdlqChunkT16K2
                | super::utility_ir::UtilityOp::LdlqChunkT16K3
                | super::utility_ir::UtilityOp::LdlqChunkT16K4
                | super::utility_ir::UtilityOp::LdlqChunkT16K5
                | super::utility_ir::UtilityOp::LdlqChunkT16K6
                | super::utility_ir::UtilityOp::LdlqChunkT16K7
                | super::utility_ir::UtilityOp::LdlqChunkT16K8
                | super::utility_ir::UtilityOp::LdlqChunkT16S12K2
                | super::utility_ir::UtilityOp::LdlqChunkT16S12K3
                | super::utility_ir::UtilityOp::LdlqChunkT16S12K4
                | super::utility_ir::UtilityOp::LdlqT16GainStats
        ),
        KernelBody::MoeDesc(m) => m.weight_enc.is_t16(),
        _ => false,
    }) {
        super::lower_t16_cuda::emit_t16_decode_helpers_cuda(out);
    }
    if programs.iter().any(|p| {
        matches!(
            p.body,
            KernelBody::Scan(ref s) if s.kind == super::scan_ir::ScanKind::DeltaRule
        )
    }) {
        super::lower_scan_cuda::emit_scan_delta_cuda_prelude(out);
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
        format!("-DSIPHON_CLUSTER16={}", u8::from(arch.supports_cluster16())),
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
    if let KernelBody::UtilityDesc(u) = &program.body
        && u.op == crate::dsl::utility_ir::UtilityOp::GemmFp8B32Ue8m0
        && u.in_enc == QuantEncoding::Bf16
    {
        return Ok(super::lower_utility_cuda::emit_utility_desc_cuda(
            src,
            entry_symbol,
            u,
            program,
            is_sm89,
            pdl_enabled,
        ));
    }
    if let KernelBody::AttentionDesc(a) = &program.body
        && ((a.op == crate::dsl::attention_ir::AttentionOp::SparseKvAttnSink
            && matches!(a.kv_enc, QuantEncoding::Nvfp4 | QuantEncoding::Bf16))
            || (a.op == crate::dsl::attention_ir::AttentionOp::GqaAttn
                && a.kv_enc == QuantEncoding::Bf16)
            || (a.op == crate::dsl::attention_ir::AttentionOp::GqaSplitk
                && matches!(a.kv_enc, QuantEncoding::Bf16 | QuantEncoding::Nvfp4))
            || (a.op == crate::dsl::attention_ir::AttentionOp::DflashBlockAttn
                && a.kv_enc == QuantEncoding::Bf16))
    {
        return Ok(super::lower_attention_cuda::emit_attention_desc_cuda(
            src,
            entry_symbol,
            a,
            program,
            arch,
            is_sm89,
            pdl_enabled,
        ));
    }
    if let KernelBody::TiledGemmDesc(g) = &program.body
        && g.extra_params.is_empty()
        && g.epilogue.is_none()
        && g.is_u32_bf16()
        && !(g.bm <= 4 && g.bn <= 8)
    {
        return Ok(super::lower_tiled_gemm_cuda::emit_tiled_gemm_desc_cuda(
            src,
            entry_symbol,
            g,
            program,
            arch,
            is_sm89,
            pdl_enabled,
        ));
    }
    if let KernelBody::MoeDesc(m) = &program.body
        && m.params.is_empty()
        && m.batch_mode == crate::dsl::moe_ir::MoeBatchMode::TokenParallel
        && m.weight_enc == crate::dsl::moe_ir::MoeWeightEnc::Mxfp4
        && matches!(
            m.op,
            crate::dsl::moe_ir::MoeOp::ExpertGateUp | crate::dsl::moe_ir::MoeOp::ExpertDownCombine
        )
    {
        return Ok(super::lower_moe_cuda::emit_moe_desc_cuda(
            src,
            entry_symbol,
            m,
            program,
            is_sm89,
            pdl_enabled,
        ));
    }
    if let Some(res) = super::lower_to_block_ir::try_lower_to_block_ir(program) {
        let (mut kernel, _report) = res?;
        entry_symbol.clone_into(&mut kernel.name);
        return Ok(super::emit_block_cuda::emit_block_kernel_cuda(
            src,
            &kernel,
            is_sm89,
            pdl_enabled,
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
            arch,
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
            arch,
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
            arch,
            is_sm89,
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
            arch,
            is_sm89,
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
            arch,
            is_sm89,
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
            arch,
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
        KernelBody::H256QuantB256f { .. } => {
            unreachable!("H256QuantB256f is lowered via universal BlockIr Horizon 2")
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
        KernelBody::ScalarKernel(_) | KernelBody::BlockKernel(_) => {
            unreachable!("ScalarKernel/BlockKernel is always lowered via try_lower_to_block_ir")
        }
        KernelBody::Contract(c) => super::lower_contract_cuda::emit_contract_cuda(
            src,
            entry_symbol,
            c,
            program,
            arch,
            is_sm89,
            pdl_enabled,
        ),
        KernelBody::TiledGemmDesc(g) => super::lower_tiled_gemm_cuda::emit_tiled_gemm_desc_cuda(
            src,
            entry_symbol,
            g,
            program,
            arch,
            is_sm89,
            pdl_enabled,
        ),
        KernelBody::Scan(s) => super::lower_scan_cuda::emit_scan_cuda(
            src,
            entry_symbol,
            s,
            program,
            arch,
            is_sm89,
            pdl_enabled,
        ),
        KernelBody::AttentionDesc(a) => super::lower_attention_cuda::emit_attention_desc_cuda(
            src,
            entry_symbol,
            a,
            program,
            arch,
            is_sm89,
            pdl_enabled,
        ),
        KernelBody::DflashDesc(d) => super::lower_dflash_cuda::emit_dflash_desc_cuda(
            src,
            entry_symbol,
            d,
            program,
            is_sm89,
            pdl_enabled,
        ),
        KernelBody::UtilityDesc(u) => super::lower_utility_cuda::emit_utility_desc_cuda(
            src,
            entry_symbol,
            u,
            program,
            is_sm89,
            pdl_enabled,
        ),
        KernelBody::MoeDesc(m) => super::lower_moe_cuda::emit_moe_desc_cuda(
            src,
            entry_symbol,
            m,
            program,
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
        "siphon_kernel".to_owned()
    } else {
        out
    }
}

/// Formats a CUDA pointer parameter with strict PDL `__restrict__` hygiene.
pub(super) fn ptr_param(
    ty: &str,
    name: &str,
    role: ArgRole,
    read_only: bool,
    pdl_enabled: bool,
) -> String {
    let cv = if read_only { "const " } else { "" };
    let restrict = if role.allows_cuda_restrict(pdl_enabled) {
        " __restrict__"
    } else {
        ""
    };
    format!("{cv}{ty}*{restrict} {name}")
}

pub(super) fn cluster_attr(sched: &TileSchedule, is_sm89: bool) -> String {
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

pub(super) fn launch_bounds_attr(sched: &TileSchedule) -> String {
    if sched.occupancy.min_blocks_per_sm == 0 {
        String::new()
    } else {
        format!(
            "__launch_bounds__({}, {})",
            sched.block_threads, sched.occupancy.min_blocks_per_sm
        )
    }
}

/// Formats a declarative `TileParam` list as a CUDA `__global__` parameter list.
pub(crate) fn format_cuda_tile_signature(
    params: &[crate::dsl::epilogue_expr::TileParam],
    pdl_enabled: bool,
    restrict_output: bool,
) -> String {
    params
        .iter()
        .map(|p| match p {
            crate::dsl::epilogue_expr::TileParam::Buffer {
                name,
                role,
                encoding,
                read_only,
                ..
            } => {
                let c_ty = encoding.cuda_storage_type();
                let const_q = if *read_only { "const " } else { "" };
                let restrict_q = if role.allows_cuda_restrict(pdl_enabled)
                    || (restrict_output && *role == ArgRole::Output && !*read_only)
                {
                    " __restrict__"
                } else {
                    ""
                };
                format!("{const_q}{c_ty}*{restrict_q} {name}")
            }
            crate::dsl::epilogue_expr::TileParam::Scalar { name, encoding } => {
                let c_ty = match encoding {
                    QuantEncoding::I32 => "int",
                    other => other.cuda_storage_type(),
                };
                format!("{c_ty} {name}")
            }
        })
        .collect::<Vec<_>>()
        .join(",\n    ")
}

/// Formats cluster + `__launch_bounds__` CUDA attributes for declarative IR kernels.
pub(crate) fn cuda_launch_attrs(sched: &TileSchedule, is_sm89: bool) -> String {
    let cluster = cluster_attr(sched, is_sm89);
    let threads = sched.block_threads.max(32);
    if sched.occupancy.min_blocks_per_sm > 0 {
        format!(
            "{cluster}__launch_bounds__({}, {})",
            threads, sched.occupancy.min_blocks_per_sm
        )
    } else {
        format!("{cluster}__launch_bounds__({threads})")
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Emits self-contained CUDA PTX helper prologue matching Siphon headers."
)]
fn emit_header(out: &mut String, program: &KernelProgram, arch: TargetArch, pdl_enabled: bool) {
    let is_sm89 = !arch.has_hopper_isa();
    let sm_num = arch.cuda_sm_num().unwrap_or(89);
    let cluster16_default = u8::from(arch.supports_cluster16());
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
         #define SIPHON_CLUSTER16 {cluster16_default}\n\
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
         __device__ __forceinline__ float gelu_tanh_f32(float x) {{ return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))); }}\n\
         __device__ __forceinline__ float relu2_f32(float x) {{ const float r = fmaxf(x, 0.0f); return r * r; }}\n\
         __device__ __forceinline__ float sign_f32(float x) {{ return (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f); }}\n\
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
         __device__ __forceinline__ float warp_sum_f32(float v) {{\n\
             #pragma unroll\n\
             for (int offset = 16; offset > 0; offset >>= 1) {{\n\
                 v += __shfl_xor_sync(0xffffffffu, v, offset);\n\
             }}\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ float warp_max_f32(float v) {{\n\
             #pragma unroll\n\
             for (int offset = 16; offset > 0; offset >>= 1) {{\n\
                 v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));\n\
             }}\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ float fast_sigmoid_f32(float x) {{\n\
             return __fdividef(1.0f, 1.0f + __expf(-x));\n\
         }}\n\
         \n\
         __device__ __forceinline__ float fast_silu_f32(float x) {{\n\
             return __fdividef(x, 1.0f + __expf(-x));\n\
         }}\n\
         \n\
         __device__ __forceinline__ float fast_tanh_f32(float x) {{\n\
             float y;\n\
             asm(\"tanh.approx.f32 %0, %1;\" : \"=f\"(y) : \"f\"(x));\n\
             return y;\n\
         }}\n\
         \n\
         __device__ __forceinline__ float e2m1_to_f32(uint32_t nib) {{\n\
             const uint32_t m = nib & 7u;\n\
             uint32_t bits = (m == 0u) ? 0u\n\
                           : (m == 1u) ? 0x3F000000u\n\
                           : (((126u + (m >> 1u)) << 23u) | ((m & 1u) << 22u));\n\
             bits |= (nib & 8u) << 28u;\n\
             return __uint_as_float(bits);\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {{\n\
             return pack_bf16x2_f32(lo, hi);\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint4 load_u4_stream(const uint4* p) {{\n\
             return load_weight_stream(p);\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint32_t load_u16_stream(const uint16_t* p) {{\n\
             uint16_t v;\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\"ld.global.L1::no_allocate.u16 %0, [%1];\" : \"=h\"(v) : \"l\"(p));\n\
         #else\n\
             v = ld_global_cs_u16(p);\n\
         #endif\n\
             return static_cast<uint32_t>(v);\n\
         }}\n\
         \n\
         __device__ __forceinline__ float dot16_nvfp4_bf16(\n\
             const __nv_bfloat16* __restrict__ x_blk,\n\
             const uint8_t* __restrict__ w_blk8,\n\
             uint8_t sc_byte\n\
         ) {{\n\
             const uint2 packed = *reinterpret_cast<const uint2*>(w_blk8);\n\
             const float sc = e4m3_to_f32(sc_byte);\n\
             return dot16_e2m1_bf16(reinterpret_cast<const uint32_t*>(x_blk), packed.x, packed.y) * sc;\n\
         }}\n\
         \n\
         __device__ __forceinline__ float dot32_nvfp4_bf16(\n\
             const __nv_bfloat16* __restrict__ x_blk32,\n\
             const uint8_t* __restrict__ w_blk16,\n\
             const uint8_t* __restrict__ sc_pair\n\
         ) {{\n\
             const uint4 wv = *reinterpret_cast<const uint4*>(w_blk16);\n\
             const uint32_t s_bits = static_cast<uint32_t>(sc_pair[0]) | (static_cast<uint32_t>(sc_pair[1]) << 8u);\n\
             const float2 sc = e4m3x2_to_float2(s_bits);\n\
             const uint32_t* xp = reinterpret_cast<const uint32_t*>(x_blk32);\n\
             const float d0 = dot16_e2m1_bf16(xp, wv.x, wv.y);\n\
             const float d1 = dot16_e2m1_bf16(xp + 8, wv.z, wv.w);\n\
             return fmaf(d1, sc.y, d0 * sc.x);\n\
         }}\n\
         \n\
         __device__ __forceinline__ void dot8_split_reg(uint32_t w, uint4 xv, float& a0, float& a1) {{\n\
             const float2 p0 = e2m1x2_to_float2(w & 0xFFu);\n\
             const float2 p1 = e2m1x2_to_float2((w >> 8u) & 0xFFu);\n\
             const float2 p2 = e2m1x2_to_float2((w >> 16u) & 0xFFu);\n\
             const float2 p3 = e2m1x2_to_float2(w >> 24u);\n\
             a0 = fmaf(bf16_lo(xv.x), p0.x, a0);\n\
             a1 = fmaf(bf16_hi(xv.x), p0.y, a1);\n\
             a0 = fmaf(bf16_lo(xv.y), p1.x, a0);\n\
             a1 = fmaf(bf16_hi(xv.y), p1.y, a1);\n\
             a0 = fmaf(bf16_lo(xv.z), p2.x, a0);\n\
             a1 = fmaf(bf16_hi(xv.z), p2.y, a1);\n\
             a0 = fmaf(bf16_lo(xv.w), p3.x, a0);\n\
             a1 = fmaf(bf16_hi(xv.w), p3.y, a1);\n\
         }}\n\
         \n\
         __device__ __forceinline__ float dot32_nvfp4_reg(\n\
             uint4 x0, uint4 x1, uint4 x2, uint4 x3,\n\
             uint4 wv, uint32_t s_bits\n\
         ) {{\n\
             const float2 sc = e4m3x2_to_float2(s_bits);\n\
             float g0a = 0.0f, g0b = 0.0f;\n\
             dot8_split_reg(wv.x, x0, g0a, g0b);\n\
             dot8_split_reg(wv.y, x1, g0a, g0b);\n\
             float g1a = 0.0f, g1b = 0.0f;\n\
             dot8_split_reg(wv.z, x2, g1a, g1b);\n\
             dot8_split_reg(wv.w, x3, g1a, g1b);\n\
             return fmaf(sc.y, g1a + g1b, sc.x * (g0a + g0b));\n\
         }}\n\
         \n\
         __device__ __forceinline__ int q_offset(int row, int u) {{\n\
             return row * 64 + ((u ^ ((row >> 1) & 3)) << 4);\n\
         }}\n\
         \n\
         __device__ __forceinline__ void cp_async16_cg_zfill(uint32_t dst_smem, const void* src, int src_bytes) {{\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16, %2;\\n\"\n\
                          :: \"r\"(dst_smem), \"l\"(src), \"r\"(src_bytes) : \"memory\");\n\
         #else\n\
             (void)dst_smem; (void)src; (void)src_bytes;\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ void cp_async16_cg_evict_zfill(uint32_t dst_smem, const void* src, int src_bytes, uint64_t policy) {{\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\"cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\\n\"\n\
                          :: \"r\"(dst_smem), \"l\"(src), \"r\"(src_bytes), \"l\"(policy) : \"memory\");\n\
         #else\n\
             (void)dst_smem; (void)src; (void)src_bytes; (void)policy;\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ void cp_async16_ca_zfill(uint32_t dst_smem, const void* src, int src_bytes) {{\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\"cp.async.ca.shared.global [%0], [%1], 16, %2;\\n\"\n\
                          :: \"r\"(dst_smem), \"l\"(src), \"r\"(src_bytes) : \"memory\");\n\
         #else\n\
             (void)dst_smem; (void)src; (void)src_bytes;\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ void cp_async8_ca_zfill(uint32_t dst_smem, const void* src, int src_bytes) {{\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\"cp.async.ca.shared.global [%0], [%1], 8, %2;\\n\"\n\
                          :: \"r\"(dst_smem), \"l\"(src), \"r\"(src_bytes) : \"memory\");\n\
         #else\n\
             (void)dst_smem; (void)src; (void)src_bytes;\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ void cp_async4_ca_zfill(uint32_t dst_smem, const void* src, int src_bytes) {{\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\"cp.async.ca.shared.global [%0], [%1], 4, %2;\\n\"\n\
                          :: \"r\"(dst_smem), \"l\"(src), \"r\"(src_bytes) : \"memory\");\n\
         #else\n\
             (void)dst_smem; (void)src; (void)src_bytes;\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ void cp_async16_cg_ptr(void* dst, const void* src) {{\n\
             const uint32_t smem = smem_addr(dst);\n\
             asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\" :: \"r\"(smem), \"l\"(src));\n\
         }}\n\
         \n\
         __device__ __forceinline__ void cp_async16_cg_evict_ptr(void* dst, const void* src, uint64_t policy) {{\n\
             const uint32_t smem = smem_addr(dst);\n\
             asm volatile(\"cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\" :: \"r\"(smem), \"l\"(src), \"l\"(policy));\n\
         }}\n\
         \n\
         __device__ __forceinline__ void cp_async16_cg_evict_ptr_zfill(void* dst, const void* src, int valid_bytes, uint64_t policy) {{\n\
             const uint32_t smem = smem_addr(dst);\n\
             asm volatile(\"cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\"\n\
                          :: \"r\"(smem), \"l\"(src), \"r\"(valid_bytes), \"l\"(policy));\n\
         }}\n\
         \n\
         __device__ __forceinline__ void cp_async16_cg_ptr_zfill(void* dst, const void* src, int valid_bytes) {{\n\
             const uint32_t smem = smem_addr(dst);\n\
             asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16, %2;\" :: \"r\"(smem), \"l\"(src), \"r\"(valid_bytes));\n\
         }}\n\
         \n\
         template <int kN>\n\
         __device__ __forceinline__ void cp_async_wait_n() {{\n\
         #if SIPHON_HAS_AMPERE\n\
             asm volatile(\"cp.async.wait_group %0;\\n\" :: \"n\"(kN) : \"memory\");\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint32_t f16x2_to_scaled_bf16x2(uint32_t u) {{\n\
             return ((u & 0x7fff7fffu) >> 3u) | (u & 0x80008000u);\n\
         }}\n\
         \n\
         __device__ __forceinline__ void e4m3x2_scale_pairs(uint32_t bits, uint32_t& lo_pair, uint32_t& hi_pair) {{\n\
             const uint32_t scaled = f16x2_to_scaled_bf16x2(e4m3x2_to_f16x2(bits));\n\
             const uint32_t lifted = bf16x2_mul(bf16x2_mul(scaled, 0x77807780u), 0x77807780u);\n\
             const uint32_t lo = lifted & 0xffffu;\n\
             const uint32_t hi = lifted >> 16u;\n\
             lo_pair = lo | (lo << 16u);\n\
             hi_pair = hi | (hi << 16u);\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint32_t e2m1x2_to_scaled_bf16x2(uint32_t byte) {{\n\
         #if SIPHON_HAS_BLACKWELL_FP4\n\
             uint32_t h;\n\
             asm(\"{{ .reg .b8 b0, b1, b2, b3; mov.b32 {{b0, b1, b2, b3}}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }}\" : \"=r\"(h) : \"r\"(byte));\n\
             return f16x2_to_scaled_bf16x2(h);\n\
         #else\n\
             const uint32_t select = ((byte & 0x7u) << 4u) | ((byte & 0x70u) << 8u);\n\
             uint32_t h;\n\
             asm(\"prmt.b32 %0, %1, %2, %3;\" : \"=r\"(h) : \"r\"(0x3e3c3800u), \"r\"(0x46444240u), \"r\"(select));\n\
             return (h >> 3u) | ((byte & 0x8u) << 12u) | ((byte & 0x80u) << 24u);\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint32_t e2m1x2_to_bf16x2_scaled(uint32_t byte, uint32_t scale_p112) {{\n\
             return bf16x2_mul(e2m1x2_to_scaled_bf16x2(byte), scale_p112);\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint32_t pack_e4m3x4_f32(float a, float b, float c, float d) {{\n\
         #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890\n\
             uint32_t r;\n\
             asm(\"{{\\n.reg .b16 lo, hi;\\n\"\n\
                 \"cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\\n\"\n\
                 \"cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\\n\"\n\
                 \"mov.b32 %0, {{lo, hi}};\\n}}\"\n\
                 : \"=r\"(r)\n\
                 : \"f\"(a), \"f\"(b), \"f\"(c), \"f\"(d));\n\
             return r;\n\
         #else\n\
             return static_cast<uint32_t>(f32_to_fp8_e4m3_bits(a))\n\
                  | (static_cast<uint32_t>(f32_to_fp8_e4m3_bits(b)) << 8u)\n\
                  | (static_cast<uint32_t>(f32_to_fp8_e4m3_bits(c)) << 16u)\n\
                  | (static_cast<uint32_t>(f32_to_fp8_e4m3_bits(d)) << 24u);\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint32_t pack_e4m3x4_f16x2(uint32_t h0, uint32_t h1) {{\n\
         #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890\n\
             uint32_t r;\n\
             asm(\"{{\\n.reg .b16 lo, hi;\\n\"\n\
                 \"cvt.rn.satfinite.e4m3x2.f16x2 lo, %1;\\n\"\n\
                 \"cvt.rn.satfinite.e4m3x2.f16x2 hi, %2;\\n\"\n\
                 \"mov.b32 %0, {{lo, hi}};\\n}}\"\n\
                 : \"=r\"(r)\n\
                 : \"r\"(h0), \"r\"(h1));\n\
             return r;\n\
         #else\n\
             const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));\n\
             const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));\n\
             return pack_e4m3x4_f32(f0.x, f0.y, f1.x, f1.y);\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint32_t e2m1x2_to_f16x2(uint32_t byte) {{\n\
         #if SIPHON_HAS_BLACKWELL_FP4\n\
             uint32_t h;\n\
             asm(\"{{ .reg .b8 b0, b1, b2, b3; mov.b32 {{b0, b1, b2, b3}}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }}\"\n\
                 : \"=r\"(h) : \"r\"(byte));\n\
             return h;\n\
         #else\n\
             const uint32_t select = ((byte & 0x7u) << 4u) | ((byte & 0x70u) << 8u);\n\
             uint32_t h;\n\
             asm(\"prmt.b32 %0, %1, %2, %3;\" : \"=r\"(h) : \"r\"(0x3e3c3800u), \"r\"(0x46444240u), \"r\"(select));\n\
             return h | ((byte & 0x8u) << 12u) | ((byte & 0x80u) << 24u);\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint32_t e2m1x4_scaled_to_e4m3x4(uint32_t w2bytes, __half2 hr) {{\n\
             const uint32_t h0_u = e2m1x2_to_f16x2(w2bytes);\n\
             const uint32_t h1_u = e2m1x2_to_f16x2(w2bytes >> 8u);\n\
             const __half2 m0 = __hmul2(*reinterpret_cast<const __half2*>(&h0_u), hr);\n\
             const __half2 m1 = __hmul2(*reinterpret_cast<const __half2*>(&h1_u), hr);\n\
             return pack_e4m3x4_f16x2(\n\
                 *reinterpret_cast<const uint32_t*>(&m0),\n\
                 *reinterpret_cast<const uint32_t*>(&m1)\n\
             );\n\
         }}\n\
         \n\
         __device__ __forceinline__ void w4a8_load_nvfp4_pair(\n\
             const uint8_t* __restrict__ w_u8,\n\
             const uint8_t* __restrict__ sc_u8,\n\
             uint32_t row, uint32_t n, uint32_t k, uint32_t half_k, uint32_t n_blk,\n\
             uint32_t k_off, uint4& wv, uint32_t& sc_pair\n\
         ) {{\n\
             if (row < n && k_off + 32u <= k) {{\n\
                 const uint64_t w_byte = static_cast<uint64_t>(row) * static_cast<uint64_t>(half_k) + (k_off >> 1u);\n\
                 if ((half_k & 15u) == 0u) {{\n\
                     wv = *reinterpret_cast<const uint4*>(w_u8 + w_byte);\n\
                 }} else {{\n\
                     const uint2 lo = *reinterpret_cast<const uint2*>(w_u8 + w_byte);\n\
                     const uint2 hi = *reinterpret_cast<const uint2*>(w_u8 + w_byte + 8u);\n\
                     wv = make_uint4(lo.x, lo.y, hi.x, hi.y);\n\
                 }}\n\
                 const uint8_t* sp = sc_u8 + static_cast<uint64_t>(row) * static_cast<uint64_t>(n_blk) + (k_off >> 4u);\n\
                 sc_pair = static_cast<uint32_t>(sp[0]) | (static_cast<uint32_t>(sp[1]) << 8u);\n\
             }} else if (row < n && k_off + 16u <= k) {{\n\
                 const uint64_t w_byte = static_cast<uint64_t>(row) * static_cast<uint64_t>(half_k) + (k_off >> 1u);\n\
                 const uint2 lo = *reinterpret_cast<const uint2*>(w_u8 + w_byte);\n\
                 wv = make_uint4(lo.x, lo.y, 0u, 0u);\n\
                 const uint8_t* sp = sc_u8 + static_cast<uint64_t>(row) * static_cast<uint64_t>(n_blk) + (k_off >> 4u);\n\
                 sc_pair = static_cast<uint32_t>(sp[0]);\n\
             }} else {{\n\
                 wv = make_uint4(0u, 0u, 0u, 0u);\n\
                 sc_pair = 0u;\n\
             }}\n\
         }}\n\
         \n\
         __device__ __forceinline__ void w4a8_unpack_pair_to_smem(\n\
             uint4 wv, uint32_t sc_pair,\n\
             uint8_t* __restrict__ b_smem_base,\n\
             float* __restrict__ spair_dst,\n\
             int nr, int hk\n\
         ) {{\n\
             const uint32_t sh2 = e4m3x2_to_f16x2(sc_pair);\n\
             const float2 fs = __half22float2(*reinterpret_cast<const __half2*>(&sh2));\n\
             const float s_pair = fmaxf(fabsf(fs.x), fabsf(fs.y));\n\
             const float inv_sp = (s_pair > 0.0f) ? __fdividef(1.0f, s_pair) : 0.0f;\n\
             const __half2 hr0 = __float2half2_rn(fs.x * inv_sp);\n\
             const __half2 hr1 = __float2half2_rn(fs.y * inv_sp);\n\
             uint4 out0, out1;\n\
             out0.x = e2m1x4_scaled_to_e4m3x4(wv.x, hr0);\n\
             out0.y = e2m1x4_scaled_to_e4m3x4(wv.x >> 16u, hr0);\n\
             out0.z = e2m1x4_scaled_to_e4m3x4(wv.y, hr0);\n\
             out0.w = e2m1x4_scaled_to_e4m3x4(wv.y >> 16u, hr0);\n\
             out1.x = e2m1x4_scaled_to_e4m3x4(wv.z, hr1);\n\
             out1.y = e2m1x4_scaled_to_e4m3x4(wv.z >> 16u, hr1);\n\
             out1.z = e2m1x4_scaled_to_e4m3x4(wv.w, hr1);\n\
             out1.w = e2m1x4_scaled_to_e4m3x4(wv.w >> 16u, hr1);\n\
             *reinterpret_cast<uint4*>(b_smem_base + q_offset(nr, 2 * hk + 0)) = out0;\n\
             *reinterpret_cast<uint4*>(b_smem_base + q_offset(nr, 2 * hk + 1)) = out1;\n\
             *spair_dst = s_pair;\n\
         }}\n\
         \n\
         __device__ __forceinline__ float2 lds_float2(uint32_t smem_addr_u) {{\n\
             float2 v;\n\
             asm volatile(\"ld.shared.v2.f32 {{%0, %1}}, [%2];\\n\" : \"=f\"(v.x), \"=f\"(v.y) : \"r\"(smem_addr_u));\n\
             return v;\n\
         }}\n\
         \n\
         __device__ __forceinline__ void mma_fp8_m16n8k32_f16_zero(\n\
             uint32_t& h0, uint32_t& h1,\n\
             const uint32_t (&a)[4],\n\
             uint32_t b0, uint32_t b1\n\
         ) {{\n\
         #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890\n\
             const uint32_t zero = 0u;\n\
             asm volatile(\n\
                 \"mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 \"\n\
                 \"{{%0,%1}}, {{%2,%3,%4,%5}}, {{%6,%7}}, {{%8,%8}};\\n\"\n\
                 : \"=r\"(h0), \"=r\"(h1)\n\
                 : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"r\"(b0), \"r\"(b1), \"r\"(zero)\n\
             );\n\
         #else\n\
             h0 = 0u; h1 = 0u;\n\
             (void)a; (void)b0; (void)b1;\n\
         #endif\n\
         }}\n\
         \n\
         __device__ __forceinline__ void f16x4_fma_cols(\n\
             float (&c)[4], uint32_t h0, uint32_t h1, float sc0, float sc1\n\
         ) {{\n\
             const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));\n\
             const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));\n\
             c[0] = fmaf(f0.x, sc0, c[0]);\n\
             c[1] = fmaf(f0.y, sc1, c[1]);\n\
             c[2] = fmaf(f1.x, sc0, c[2]);\n\
             c[3] = fmaf(f1.y, sc1, c[3]);\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint32_t bf16x2_to_f16x2_div16(uint32_t bx2) {{\n\
             const float lo = __uint_as_float(bx2 << 16u) * 0.0625f;\n\
             const float hi = __uint_as_float(bx2 & 0xffff0000u) * 0.0625f;\n\
             const __half2 h = __floats2half2_rn(lo, hi);\n\
             return *reinterpret_cast<const uint32_t*>(&h);\n\
         }}\n\
         \n\
         __device__ __forceinline__ float2 e4m3x2_to_f32_pair(uint32_t bits) {{\n\
             const uint32_t h = e4m3x2_to_f16x2(bits);\n\
             return __half22float2(*reinterpret_cast<const __half2*>(&h));\n\
         }}\n\
         \n\
         __device__ __forceinline__ void mma_f16_m16n8k16_zero(\n\
             uint32_t& h0, uint32_t& h1,\n\
             uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,\n\
             uint32_t b0, uint32_t b1\n\
         ) {{\n\
             const uint32_t zero = 0u;\n\
             asm volatile(\n\
                 \"mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 \"\n\
                 \"{{%0,%1}}, {{%2,%3,%4,%5}}, {{%6,%7}}, {{%8,%8}};\\n\"\n\
                 : \"=r\"(h0), \"=r\"(h1)\n\
                 : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1), \"r\"(zero)\n\
             );\n\
         }}\n\
         \n\
         __device__ __forceinline__ void sm89_m16_stage_step(\n\
             const uint4* __restrict__ slot,\n\
             const uint32_t* __restrict__ xp0_u32,\n\
             const uint32_t* __restrict__ xp1_u32,\n\
             uint32_t st, uint32_t half_k,\n\
             bool live0, bool live1,\n\
             uint32_t g, uint32_t t,\n\
             float (&acc0)[4], float (&acc1)[4]\n\
         ) {{\n\
             constexpr uint32_t kValVecs = 128u;\n\
             auto val_idx = [](uint32_t r, uint32_t c) -> uint32_t {{ return r * 8u + (c ^ (r & 7u)); }};\n\
             const uint16_t* sc0a = reinterpret_cast<const uint16_t*>(slot + kValVecs + (2u * t));\n\
             const uint16_t* sc0b = reinterpret_cast<const uint16_t*>(slot + kValVecs + (2u * t + 1u));\n\
             const uint16_t* sc1a = reinterpret_cast<const uint16_t*>(slot + kValVecs + (8u + 2u * t));\n\
             const uint16_t* sc1b = reinterpret_cast<const uint16_t*>(slot + kValVecs + (8u + 2u * t + 1u));\n\
             const uint32_t k_base_u32 = st * 128u;\n\
             const uint32_t sh = t << 3u;\n\
             #pragma unroll 2\n\
             for (uint32_t c = 0u; c < 8u; ++c) {{\n\
                 const uint4 w0_v = slot[val_idx(g, c)];\n\
                 const uint4 w8_v = slot[val_idx(g + 8u, c)];\n\
                 const float2 s0a = e4m3x2_to_f32_pair(sc0a[c]);\n\
                 const float2 s0b = e4m3x2_to_f32_pair(sc0b[c]);\n\
                 const float2 s1a = e4m3x2_to_f32_pair(sc1a[c]);\n\
                 const float2 s1b = e4m3x2_to_f32_pair(sc1b[c]);\n\
                 const uint32_t k_u32 = k_base_u32 + c * 16u;\n\
                 uint32_t d00, d01, d10, d11;\n\
                 {{\n\
                     const uint32_t x0_lo = (live0 && k_u32 + t < half_k) ? __ldg(xp0_u32 + k_u32 + t) : 0u;\n\
                     const uint32_t x0_hi = (live0 && k_u32 + 4u + t < half_k) ? __ldg(xp0_u32 + k_u32 + 4u + t) : 0u;\n\
                     const uint32_t x1_lo = (live1 && k_u32 + t < half_k) ? __ldg(xp1_u32 + k_u32 + t) : 0u;\n\
                     const uint32_t x1_hi = (live1 && k_u32 + 4u + t < half_k) ? __ldg(xp1_u32 + k_u32 + 4u + t) : 0u;\n\
                     const uint32_t a0 = bf16x2_to_f16x2_div16(x0_lo);\n\
                     const uint32_t a1 = bf16x2_to_f16x2_div16(x1_lo);\n\
                     const uint32_t a2 = bf16x2_to_f16x2_div16(x0_hi);\n\
                     const uint32_t a3 = bf16x2_to_f16x2_div16(x1_hi);\n\
                     mma_f16_m16n8k16_zero(d00, d01, a0, a1, a2, a3, e2m1x2_to_f16x2(w0_v.x >> sh), e2m1x2_to_f16x2(w0_v.y >> sh));\n\
                     mma_f16_m16n8k16_zero(d10, d11, a0, a1, a2, a3, e2m1x2_to_f16x2(w8_v.x >> sh), e2m1x2_to_f16x2(w8_v.y >> sh));\n\
                     f16x4_fma_cols(acc0, d00, d01, s0a.x, s0b.x);\n\
                     f16x4_fma_cols(acc1, d10, d11, s1a.x, s1b.x);\n\
                 }}\n\
                 {{\n\
                     const uint32_t x0_lo = (live0 && k_u32 + 8u + t < half_k) ? __ldg(xp0_u32 + k_u32 + 8u + t) : 0u;\n\
                     const uint32_t x0_hi = (live0 && k_u32 + 12u + t < half_k) ? __ldg(xp0_u32 + k_u32 + 12u + t) : 0u;\n\
                     const uint32_t x1_lo = (live1 && k_u32 + 8u + t < half_k) ? __ldg(xp1_u32 + k_u32 + 8u + t) : 0u;\n\
                     const uint32_t x1_hi = (live1 && k_u32 + 12u + t < half_k) ? __ldg(xp1_u32 + k_u32 + 12u + t) : 0u;\n\
                     const uint32_t a0 = bf16x2_to_f16x2_div16(x0_lo);\n\
                     const uint32_t a1 = bf16x2_to_f16x2_div16(x1_lo);\n\
                     const uint32_t a2 = bf16x2_to_f16x2_div16(x0_hi);\n\
                     const uint32_t a3 = bf16x2_to_f16x2_div16(x1_hi);\n\
                     mma_f16_m16n8k16_zero(d00, d01, a0, a1, a2, a3, e2m1x2_to_f16x2(w0_v.z >> sh), e2m1x2_to_f16x2(w0_v.w >> sh));\n\
                     mma_f16_m16n8k16_zero(d10, d11, a0, a1, a2, a3, e2m1x2_to_f16x2(w8_v.z >> sh), e2m1x2_to_f16x2(w8_v.w >> sh));\n\
                     f16x4_fma_cols(acc0, d00, d01, s0a.y, s0b.y);\n\
                     f16x4_fma_cols(acc1, d10, d11, s1a.y, s1b.y);\n\
                 }}\n\
             }}\n\
         }}\n\
         \n\
         __device__ __forceinline__ void sm89_m16_stage_step_dual(\n\
             const uint4* __restrict__ sg_slot,\n\
             const uint4* __restrict__ su_slot,\n\
             const uint32_t* __restrict__ xp0_u32,\n\
             const uint32_t* __restrict__ xp1_u32,\n\
             uint32_t st, uint32_t half_k,\n\
             bool live0, bool live1,\n\
             uint32_t g, uint32_t t,\n\
             float (&ag0)[4], float (&ag1)[4],\n\
             float (&au0)[4], float (&au1)[4]\n\
         ) {{\n\
             constexpr uint32_t kValVecs = 128u;\n\
             auto val_idx = [](uint32_t r, uint32_t c) -> uint32_t {{ return r * 8u + (c ^ (r & 7u)); }};\n\
             const uint16_t* scg0a = reinterpret_cast<const uint16_t*>(sg_slot + kValVecs + (2u * t));\n\
             const uint16_t* scg0b = reinterpret_cast<const uint16_t*>(sg_slot + kValVecs + (2u * t + 1u));\n\
             const uint16_t* scg1a = reinterpret_cast<const uint16_t*>(sg_slot + kValVecs + (8u + 2u * t));\n\
             const uint16_t* scg1b = reinterpret_cast<const uint16_t*>(sg_slot + kValVecs + (8u + 2u * t + 1u));\n\
             const uint16_t* scu0a = reinterpret_cast<const uint16_t*>(su_slot + kValVecs + (2u * t));\n\
             const uint16_t* scu0b = reinterpret_cast<const uint16_t*>(su_slot + kValVecs + (2u * t + 1u));\n\
             const uint16_t* scu1a = reinterpret_cast<const uint16_t*>(su_slot + kValVecs + (8u + 2u * t));\n\
             const uint16_t* scu1b = reinterpret_cast<const uint16_t*>(su_slot + kValVecs + (8u + 2u * t + 1u));\n\
             const uint32_t k_base_u32 = st * 128u;\n\
             const uint32_t sh = t << 3u;\n\
             #pragma unroll 1\n\
             for (uint32_t c = 0u; c < 8u; ++c) {{\n\
                 const uint4 wg0_v = sg_slot[val_idx(g, c)];\n\
                 const uint4 wg8_v = sg_slot[val_idx(g + 8u, c)];\n\
                 const uint4 wu0_v = su_slot[val_idx(g, c)];\n\
                 const uint4 wu8_v = su_slot[val_idx(g + 8u, c)];\n\
                 const float2 sg0a = e4m3x2_to_f32_pair(scg0a[c]);\n\
                 const float2 sg0b = e4m3x2_to_f32_pair(scg0b[c]);\n\
                 const float2 sg1a = e4m3x2_to_f32_pair(scg1a[c]);\n\
                 const float2 sg1b = e4m3x2_to_f32_pair(scg1b[c]);\n\
                 const float2 su0a = e4m3x2_to_f32_pair(scu0a[c]);\n\
                 const float2 su0b = e4m3x2_to_f32_pair(scu0b[c]);\n\
                 const float2 su1a = e4m3x2_to_f32_pair(scu1a[c]);\n\
                 const float2 su1b = e4m3x2_to_f32_pair(scu1b[c]);\n\
                 const uint32_t k_u32 = k_base_u32 + c * 16u;\n\
                 uint32_t dg00, dg01, dg10, dg11, du00, du01, du10, du11;\n\
                 {{\n\
                     const uint32_t x0_lo = (live0 && k_u32 + t < half_k) ? __ldg(xp0_u32 + k_u32 + t) : 0u;\n\
                     const uint32_t x0_hi = (live0 && k_u32 + 4u + t < half_k) ? __ldg(xp0_u32 + k_u32 + 4u + t) : 0u;\n\
                     const uint32_t x1_lo = (live1 && k_u32 + t < half_k) ? __ldg(xp1_u32 + k_u32 + t) : 0u;\n\
                     const uint32_t x1_hi = (live1 && k_u32 + 4u + t < half_k) ? __ldg(xp1_u32 + k_u32 + 4u + t) : 0u;\n\
                     const uint32_t a0 = bf16x2_to_f16x2_div16(x0_lo);\n\
                     const uint32_t a1 = bf16x2_to_f16x2_div16(x1_lo);\n\
                     const uint32_t a2 = bf16x2_to_f16x2_div16(x0_hi);\n\
                     const uint32_t a3 = bf16x2_to_f16x2_div16(x1_hi);\n\
                     mma_f16_m16n8k16_zero(dg00, dg01, a0, a1, a2, a3, e2m1x2_to_f16x2(wg0_v.x >> sh), e2m1x2_to_f16x2(wg0_v.y >> sh));\n\
                     mma_f16_m16n8k16_zero(dg10, dg11, a0, a1, a2, a3, e2m1x2_to_f16x2(wg8_v.x >> sh), e2m1x2_to_f16x2(wg8_v.y >> sh));\n\
                     mma_f16_m16n8k16_zero(du00, du01, a0, a1, a2, a3, e2m1x2_to_f16x2(wu0_v.x >> sh), e2m1x2_to_f16x2(wu0_v.y >> sh));\n\
                     mma_f16_m16n8k16_zero(du10, du11, a0, a1, a2, a3, e2m1x2_to_f16x2(wu8_v.x >> sh), e2m1x2_to_f16x2(wu8_v.y >> sh));\n\
                     f16x4_fma_cols(ag0, dg00, dg01, sg0a.x, sg0b.x);\n\
                     f16x4_fma_cols(ag1, dg10, dg11, sg1a.x, sg1b.x);\n\
                     f16x4_fma_cols(au0, du00, du01, su0a.x, su0b.x);\n\
                     f16x4_fma_cols(au1, du10, du11, su1a.x, su1b.x);\n\
                 }}\n\
                 {{\n\
                     const uint32_t x0_lo = (live0 && k_u32 + 8u + t < half_k) ? __ldg(xp0_u32 + k_u32 + 8u + t) : 0u;\n\
                     const uint32_t x0_hi = (live0 && k_u32 + 12u + t < half_k) ? __ldg(xp0_u32 + k_u32 + 12u + t) : 0u;\n\
                     const uint32_t x1_lo = (live1 && k_u32 + 8u + t < half_k) ? __ldg(xp1_u32 + k_u32 + 8u + t) : 0u;\n\
                     const uint32_t x1_hi = (live1 && k_u32 + 12u + t < half_k) ? __ldg(xp1_u32 + k_u32 + 12u + t) : 0u;\n\
                     const uint32_t a0 = bf16x2_to_f16x2_div16(x0_lo);\n\
                     const uint32_t a1 = bf16x2_to_f16x2_div16(x1_lo);\n\
                     const uint32_t a2 = bf16x2_to_f16x2_div16(x0_hi);\n\
                     const uint32_t a3 = bf16x2_to_f16x2_div16(x1_hi);\n\
                     mma_f16_m16n8k16_zero(dg00, dg01, a0, a1, a2, a3, e2m1x2_to_f16x2(wg0_v.z >> sh), e2m1x2_to_f16x2(wg0_v.w >> sh));\n\
                     mma_f16_m16n8k16_zero(dg10, dg11, a0, a1, a2, a3, e2m1x2_to_f16x2(wg8_v.z >> sh), e2m1x2_to_f16x2(wg8_v.w >> sh));\n\
                     mma_f16_m16n8k16_zero(du00, du01, a0, a1, a2, a3, e2m1x2_to_f16x2(wu0_v.z >> sh), e2m1x2_to_f16x2(wu0_v.w >> sh));\n\
                     mma_f16_m16n8k16_zero(du10, du11, a0, a1, a2, a3, e2m1x2_to_f16x2(wu8_v.z >> sh), e2m1x2_to_f16x2(wu8_v.w >> sh));\n\
                     f16x4_fma_cols(ag0, dg00, dg01, sg0a.y, sg0b.y);\n\
                     f16x4_fma_cols(ag1, dg10, dg11, sg1a.y, sg1b.y);\n\
                     f16x4_fma_cols(au0, du00, du01, su0a.y, su0b.y);\n\
                     f16x4_fma_cols(au1, du10, du11, su1a.y, su1b.y);\n\
                 }}\n\
             }}\n\
         }}\n\
         \n\
         __device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {{\n\
             const uint32_t u = __float_as_uint(f);\n\
             const uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;\n\
             return u ^ mask;\n\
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

pub(super) fn cuda_to_f32(enc: QuantEncoding, expr: &str) -> String {
    match enc {
        QuantEncoding::Bf16 => format!("__bfloat162float({expr})"),
        QuantEncoding::F16 => format!("__half2float({expr})"),
        QuantEncoding::Fp8E4m3 | QuantEncoding::Mxfp8 => {
            format!("siphon_dsl::decode_e4m3({expr})")
        }
        _ => format!("static_cast<float>({expr})"),
    }
}

pub(super) fn cuda_from_f32(enc: QuantEncoding, expr: &str) -> String {
    match enc {
        QuantEncoding::Bf16 => format!("__float2bfloat16({expr})"),
        QuantEncoding::F16 => format!("__float2half({expr})"),
        _ => format!("static_cast<{}>({expr})", enc.cuda_storage_type()),
    }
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

pub(super) fn cuda_load_fn(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::Bf16 => "__bfloat162float",
        QuantEncoding::F16 => "__half2float",
        _ => "static_cast<float>",
    }
}

pub(super) fn cuda_store_fn(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::Bf16 => "__float2bfloat16_rn",
        QuantEncoding::F16 => "__float2half_rn",
        _ => "static_cast<float>",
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
