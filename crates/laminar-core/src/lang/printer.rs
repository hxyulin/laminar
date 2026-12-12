//! Canonical pretty-printer and formatter for Laminar's `.lam` kernel language.
//!
//! Guarantees exact lossless round-tripping: for any [`KernelProgram`] `p`,
//! `parse_lam_single(&format_lam(&p)) == Ok(p)`.

use std::fmt::Write as _;

use crate::dsl::{
    ArgRole, CustomKernelOp, EpilogueOp, InlineTarget, KernelArgSpec, KernelBody, KernelProgram,
    LoadPolicy, MemLayout, MmaInst, OccupancyContract, PdlPolicy, PdlTrigger, ReduceScope,
    TileSchedule,
};

use super::parser::default_read_only;

/// Formats a single [`KernelProgram`] as canonical `.lam` source ending with a newline.
#[must_use]
pub fn format_program(program: &KernelProgram) -> String {
    let mut out = String::new();
    write_program(&mut out, program);
    out.push('\n');
    out
}

/// Formats multiple [`KernelProgram`] items as a canonical `.lam` file.
#[must_use]
pub fn format_programs(programs: &[KernelProgram]) -> String {
    if programs.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    for (idx, program) in programs.iter().enumerate() {
        if idx > 0 {
            out.push_str("\n\n");
        }
        write_program(&mut out, program);
    }
    out.push('\n');
    out
}

fn write_program(out: &mut String, program: &KernelProgram) {
    if !program.description.is_empty() {
        let _ = writeln!(
            out,
            "#[doc({})]",
            format_quoted_string(&program.description)
        );
    }

    if let KernelBody::Custom(custom) = &program.body {
        if custom.op_name != program.name {
            let _ = writeln!(out, "#[entry({})]", format_quoted_string(&custom.op_name));
        }
        if !custom.doc.is_empty() {
            let _ = writeln!(out, "#[op_doc({})]", format_quoted_string(&custom.doc));
        }
    }

    write_pdl_attr(out, program.schedule.pdl);
    write_occupancy_attr(out, program.schedule.occupancy);

    match &program.body {
        KernelBody::Custom(custom) => {
            write_custom_header(out, &program.name, custom);
            let [gx, gy, gz] = custom.grid_expr;
            let _ = writeln!(out, "    grid ({gx}, {gy}, {gz});");
            let _ = writeln!(out, "    smem {};", custom.smem_bytes);
            out.push('\n');
            write_schedule(out, &program.schedule);
            if !program.epilogue.is_empty() {
                out.push('\n');
                write_epilogue(out, &program.epilogue);
            }
            write_intrinsics(out, custom);
        }
        body => {
            let _ = writeln!(out, "kernel {} {{", program.name);
            write_op_decl(out, body);
            out.push('\n');
            write_schedule(out, &program.schedule);
            if !program.epilogue.is_empty() {
                out.push('\n');
                write_epilogue(out, &program.epilogue);
            }
        }
    }
    out.push('}');
}

fn write_pdl_attr(out: &mut String, pdl: PdlPolicy) {
    if pdl == PdlPolicy::disabled() {
        return;
    }
    let mut parts = Vec::new();
    if !pdl.enabled {
        parts.push("enabled = false".to_owned());
    }
    parts.push(format!("wait_after_preload = {}", pdl.wait_after_preload));
    parts.push(format!("trigger = {}", format_pdl_trigger(pdl.trigger)));
    let _ = writeln!(out, "#[pdl({})]", parts.join(", "));
}

fn format_pdl_trigger(trigger: PdlTrigger) -> String {
    match trigger {
        PdlTrigger::None => "none".to_owned(),
        PdlTrigger::EarlyStage(n) => format!("early_stage({n})"),
        PdlTrigger::BeforeEpilogue => "before_epilogue".to_owned(),
        PdlTrigger::AfterStore => "after_store".to_owned(),
    }
}

fn write_occupancy_attr(out: &mut String, occ: OccupancyContract) {
    let mut parts = vec![format!("min_blocks = {}", occ.min_blocks_per_sm)];
    if let Some(regs) = occ.max_registers {
        parts.push(format!("max_regs = {regs}"));
    }
    parts.push(format!("max_spills = {}", occ.max_spills));
    if occ.max_dynamic_smem > 0 {
        parts.push(format!("max_smem = {}", occ.max_dynamic_smem));
    }
    let _ = writeln!(out, "#[occupancy({})]", parts.join(", "));
}

fn write_custom_header(out: &mut String, name: &str, custom: &CustomKernelOp) {
    if custom.args.is_empty() && custom.scalar_params.is_empty() {
        let _ = writeln!(out, "kernel {name}() {{");
        return;
    }
    let _ = writeln!(out, "kernel {name}(");
    for arg in &custom.args {
        write_arg_spec(out, arg);
    }
    for (ty, pname) in &custom.scalar_params {
        let _ = writeln!(out, "    param {pname}: {},", format_scalar_type(ty));
    }
    out.push_str(") {\n");
}

fn write_arg_spec(out: &mut String, arg: &KernelArgSpec) {
    let role_str = match arg.role {
        ArgRole::ReadOnlyWeight => "weight",
        ArgRole::ActivationIn => "act",
        ArgRole::Output => "out",
        ArgRole::Scratch => "scratch",
        ArgRole::State => "state",
        ArgRole::Metadata => "meta",
    };

    let mut mods = Vec::new();
    if arg.read_only != default_read_only(arg.role) {
        mods.push(if arg.read_only { "const" } else { "mut" });
    }
    if arg.layout != MemLayout::RowMajor {
        mods.push(match arg.layout {
            MemLayout::RowMajor => "row_major",
            MemLayout::ColMajor => "col_major",
            MemLayout::PairedMma => "paired_mma",
            MemLayout::PagedKv => "paged_kv",
        });
    }

    if mods.is_empty() {
        let _ = writeln!(out, "    {role_str} {}: {},", arg.name, arg.encoding);
    } else {
        let _ = writeln!(
            out,
            "    {role_str}({}) {}: {},",
            mods.join(", "),
            arg.name,
            arg.encoding
        );
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Formats all 7 structured KernelBody variants in one cohesive match."
)]
fn write_op_decl(out: &mut String, body: &KernelBody) {
    match body {
        KernelBody::QuantGemv {
            m,
            k,
            weight_enc,
            act_enc,
            out_enc,
            grouped_experts,
        } => {
            out.push_str("    op quant_gemv(\n");
            let _ = writeln!(out, "        m = {m},");
            let _ = writeln!(out, "        k = {k},");
            let _ = writeln!(out, "        weight = {weight_enc},");
            let _ = writeln!(out, "        act = {act_enc},");
            let _ = writeln!(out, "        out = {out_enc},");
            if let Some(experts) = grouped_experts {
                let _ = writeln!(out, "        grouped_experts = {experts},");
            }
            out.push_str("    );\n");
        }
        KernelBody::TiledGemm {
            m,
            n,
            k,
            weight_enc,
            act_enc,
            out_enc,
        } => {
            out.push_str("    op tiled_gemm(\n");
            let _ = writeln!(out, "        m = {m},");
            let _ = writeln!(out, "        n = {n},");
            let _ = writeln!(out, "        k = {k},");
            let _ = writeln!(out, "        weight = {weight_enc},");
            let _ = writeln!(out, "        act = {act_enc},");
            let _ = writeln!(out, "        out = {out_enc},");
            out.push_str("    );\n");
        }
        KernelBody::RmsNorm {
            hidden,
            eps,
            one_plus_weight,
            residual_add,
        } => {
            out.push_str("    op rms_norm(\n");
            let _ = writeln!(out, "        hidden = {hidden},");
            let _ = writeln!(out, "        eps = {},", format_f32(*eps));
            let _ = writeln!(out, "        one_plus_weight = {one_plus_weight},");
            let _ = writeln!(out, "        residual_add = {residual_add},");
            out.push_str("    );\n");
        }
        KernelBody::SwiGluFused {
            hidden,
            intermediate,
            weight_enc,
            act_enc,
            out_enc,
            grouped_experts,
        } => {
            out.push_str("    op swiglu_fused(\n");
            let _ = writeln!(out, "        hidden = {hidden},");
            let _ = writeln!(out, "        intermediate = {intermediate},");
            let _ = writeln!(out, "        weight = {weight_enc},");
            let _ = writeln!(out, "        act = {act_enc},");
            let _ = writeln!(out, "        out = {out_enc},");
            if let Some(experts) = grouped_experts {
                let _ = writeln!(out, "        grouped_experts = {experts},");
            }
            out.push_str("    );\n");
        }
        KernelBody::MoeCombine {
            hidden,
            top_k,
            weight_enc,
        } => {
            out.push_str("    op moe_combine(\n");
            let _ = writeln!(out, "        hidden = {hidden},");
            let _ = writeln!(out, "        top_k = {top_k},");
            let _ = writeln!(out, "        weight = {weight_enc},");
            out.push_str("    );\n");
        }
        KernelBody::AttentionDecode {
            head_dim,
            num_q_heads,
            num_kv_heads,
            kv_enc,
            split_kv,
        } => {
            out.push_str("    op attention_decode(\n");
            let _ = writeln!(out, "        head_dim = {head_dim},");
            let _ = writeln!(out, "        q_heads = {num_q_heads},");
            let _ = writeln!(out, "        kv_heads = {num_kv_heads},");
            let _ = writeln!(out, "        kv = {kv_enc},");
            let _ = writeln!(out, "        split_kv = {split_kv},");
            out.push_str("    );\n");
        }
        KernelBody::RecurrentGdnStep {
            head_dim,
            num_heads,
            state_enc,
        } => {
            out.push_str("    op recurrent_gdn_step(\n");
            let _ = writeln!(out, "        head_dim = {head_dim},");
            let _ = writeln!(out, "        heads = {num_heads},");
            let _ = writeln!(out, "        state = {state_enc},");
            out.push_str("    );\n");
        }
        KernelBody::Custom(_) => unreachable!("Custom body handled separately"),
    }
}

fn write_schedule(out: &mut String, sched: &TileSchedule) {
    out.push_str("    schedule {\n");
    let _ = writeln!(out, "        threads: {},", sched.block_threads);
    let _ = writeln!(out, "        rows_per_warp: {},", sched.rows_per_warp);
    let _ = writeln!(
        out,
        "        tile: ({}, {}, {}),",
        sched.tile_m, sched.tile_n, sched.tile_k
    );
    let _ = writeln!(out, "        split_k: {},", sched.split_k);
    let _ = writeln!(out, "        vec_bytes: {},", sched.vec_bytes);
    let _ = writeln!(out, "        unroll: {},", sched.unroll);
    let _ = writeln!(
        out,
        "        load: {},",
        format_load_policy(sched.load_policy)
    );
    let _ = writeln!(out, "        stages: {},", sched.stages);
    let _ = writeln!(out, "        preload: {},", sched.preload_stages);
    let _ = writeln!(
        out,
        "        reduce: {},",
        format_reduce_scope(sched.reduce_scope)
    );
    let _ = writeln!(out, "        mma: {},", format_mma_inst(sched.mma));
    out.push_str("    }\n");
}

fn write_epilogue(out: &mut String, ops: &[EpilogueOp]) {
    out.push_str("    epilogue {\n");
    for op in ops {
        match *op {
            EpilogueOp::ScaleOuter => out.push_str("        scale_outer();\n"),
            EpilogueOp::AddResidual => out.push_str("        add_residual();\n"),
            EpilogueOp::BiasAdd => out.push_str("        bias_add();\n"),
            EpilogueOp::Silu => out.push_str("        silu();\n"),
            EpilogueOp::SiluMulGate => out.push_str("        silu_mul_gate();\n"),
            EpilogueOp::Gelu => out.push_str("        gelu();\n"),
            EpilogueOp::QuantizeOut(enc) => {
                let _ = writeln!(out, "        quantize_out({enc});");
            }
            EpilogueOp::WeightedScatterAdd => out.push_str("        weighted_scatter_add();\n"),
            EpilogueOp::SplitKAtomicAdd => out.push_str("        split_k_atomic_add();\n"),
            EpilogueOp::Clamp { min, max } => {
                let _ = writeln!(
                    out,
                    "        clamp(min = {}, max = {});",
                    format_f32(min),
                    format_f32(max)
                );
            }
        }
    }
    out.push_str("    }\n");
}

fn write_intrinsics(out: &mut String, custom: &CustomKernelOp) {
    let mut ordered: Vec<(&str, &InlineTarget)> = custom
        .targets
        .iter()
        .map(|(k, v)| (k.as_str(), v))
        .collect();
    ordered.sort_by_key(|(k, target)| (family_rank(target), *k));

    for (key, target) in ordered {
        out.push('\n');
        match target {
            InlineTarget::CudaPtx {
                min_sm,
                includes,
                helper_code,
                body_code,
                uses_pdl,
            } => {
                let mut opts = Vec::new();
                if key != "cuda" {
                    opts.push(format!("arch = {}", format_quoted_string(key)));
                }
                opts.push(format!("min_sm = {min_sm}"));
                opts.push(format!("pdl = {uses_pdl}"));
                if !includes.is_empty() {
                    opts.push(format!("includes = {}", format_string_list(includes)));
                }
                let _ = writeln!(out, "    intrinsic cuda({}) {{", opts.join(", "));
                write_intrinsic_code_members(out, helper_code, body_code);
                out.push_str("    }\n");
            }
            InlineTarget::MetalMsl {
                helper_code,
                body_code,
            } => {
                if key == "metal" {
                    out.push_str("    intrinsic metal {\n");
                } else {
                    let _ = writeln!(
                        out,
                        "    intrinsic metal(arch = {}) {{",
                        format_quoted_string(key)
                    );
                }
                write_intrinsic_code_members(out, helper_code, body_code);
                out.push_str("    }\n");
            }
            InlineTarget::VulkanGlsl {
                extensions,
                helper_code,
                body_code,
            } => {
                let mut opts = Vec::new();
                if key != "vulkan" {
                    opts.push(format!("arch = {}", format_quoted_string(key)));
                }
                if !extensions.is_empty() {
                    opts.push(format!("ext = {}", format_string_list(extensions)));
                }
                if opts.is_empty() {
                    out.push_str("    intrinsic vulkan {\n");
                } else {
                    let _ = writeln!(out, "    intrinsic vulkan({}) {{", opts.join(", "));
                }
                write_intrinsic_code_members(out, helper_code, body_code);
                out.push_str("    }\n");
            }
            InlineTarget::CpuSimd {
                target_attr,
                includes,
                helper_code,
                body_code,
            } => {
                let mut opts = Vec::new();
                if key != "cpu" {
                    opts.push(format!("arch = {}", format_quoted_string(key)));
                }
                if let Some(attr) = target_attr {
                    opts.push(format!("target = {}", format_quoted_string(attr)));
                }
                if !includes.is_empty() {
                    opts.push(format!("includes = {}", format_string_list(includes)));
                }
                if opts.is_empty() {
                    out.push_str("    intrinsic cpu {\n");
                } else {
                    let _ = writeln!(out, "    intrinsic cpu({}) {{", opts.join(", "));
                }
                write_intrinsic_code_members(out, helper_code, body_code);
                out.push_str("    }\n");
            }
        }
    }
}

fn write_intrinsic_code_members(out: &mut String, helper_code: &str, body_code: &str) {
    if !helper_code.is_empty() {
        let _ = writeln!(out, "        helper {};", format_raw_string(helper_code));
    }
    let _ = writeln!(out, "        body {};", format_raw_string(body_code));
}

const fn family_rank(target: &InlineTarget) -> u8 {
    match target {
        InlineTarget::CudaPtx { .. } => 0,
        InlineTarget::MetalMsl { .. } => 1,
        InlineTarget::VulkanGlsl { .. } => 2,
        InlineTarget::CpuSimd { .. } => 3,
    }
}

const fn format_load_policy(policy: LoadPolicy) -> &'static str {
    match policy {
        LoadPolicy::CachedCa => "cached_ca",
        LoadPolicy::StreamingCs => "streaming_cs",
        LoadPolicy::EvictFirstL2 => "evict_first_l2",
        LoadPolicy::CpAsync => "cp_async",
        LoadPolicy::TmaBulk => "tma_bulk",
    }
}

fn format_reduce_scope(scope: ReduceScope) -> String {
    match scope {
        ReduceScope::Warp => "warp".to_owned(),
        ReduceScope::Block => "block".to_owned(),
        ReduceScope::Cluster { size } => format!("cluster({size})"),
    }
}

const fn format_mma_inst(mma: MmaInst) -> &'static str {
    match mma {
        MmaInst::None => "none",
        MmaInst::CudaM16n8k16Bf16 => "cuda_m16n8k16_bf16",
        MmaInst::CudaM16n8k16F16 => "cuda_m16n8k16_f16",
        MmaInst::CudaMxf4Nvf4Sm120 => "cuda_mxf4nvf4_sm120",
        MmaInst::CudaMxf8Sm120 => "cuda_mxf8_sm120",
        MmaInst::MetalSimdgroup8x8 => "metal_simdgroup_8x8",
        MmaInst::VulkanCoopMat16x16 => "vulkan_coopmat_16x16",
    }
}

fn format_scalar_type(ty: &str) -> String {
    match ty {
        "int" => "i32".to_owned(),
        "float" => "f32".to_owned(),
        "uint32_t" => "u32".to_owned(),
        "int64_t" => "i64".to_owned(),
        "uint64_t" => "u64".to_owned(),
        "size_t" => "usize".to_owned(),
        other if is_valid_ident(other) => other.to_owned(),
        other => format_quoted_string(other),
    }
}

fn is_valid_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn format_f32(val: f32) -> String {
    format!("{val:?}")
}

fn format_string_list(items: &[String]) -> String {
    let inner: Vec<String> = items.iter().map(|s| format_quoted_string(s)).collect();
    format!("[{}]", inner.join(", "))
}

/// Formats a regular double-quoted `.lam` string literal with standard escapes.
#[must_use]
pub fn format_quoted_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0' => out.push_str("\\0"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

/// Formats a Rust-style raw string literal (`r#"..."#`, `r##"..."##`, ...),
/// automatically choosing the smallest `#` delimiter depth `>= 1` that never
/// collides with the embedded source text.
#[must_use]
pub fn format_raw_string(s: &str) -> String {
    let mut hashes = 1usize;
    loop {
        let mut closing = String::with_capacity(1 + hashes);
        closing.push('"');
        for _ in 0..hashes {
            closing.push('#');
        }
        if !s.contains(&closing) {
            let mut out = String::with_capacity(s.len() + 2 * hashes + 3);
            out.push('r');
            for _ in 0..hashes {
                out.push('#');
            }
            out.push('"');
            out.push_str(s);
            out.push_str(&closing);
            return out;
        }
        hashes += 1;
    }
}
