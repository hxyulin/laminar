//! Canonical pretty-printer and formatter for Laminar's `.lam` kernel language.
//!
//! Guarantees exact lossless round-tripping: for any [`KernelProgram`] `p`,
//! `parse_lam_single(&format_lam(&p)) == Ok(p)`.

mod descriptors;

use std::fmt::Write as _;

use crate::dsl::{
    ArgRole, CustomKernelOp, EpilogueOp, InlineTarget, KReductionOrder, KernelArgSpec, KernelBody,
    KernelProgram, L2Swizzle, LoadPolicy, MemLayout, MemSpace, MmaInst, OccupancyContract,
    PdlPolicy, PdlTrigger, ReduceScope, ScheduleTransform, StagingMode, TileSchedule,
    TiledGemmSwizzle, TuneSpace, VectorizeProofHint, WarpSpecialize,
};

use super::{
    generics,
    graph_ast::{
        GraphAttrValue, GraphBinSugar, GraphDef, LamModule, PatternExpr, RewriteDef, RewriteGuard,
        RewriteParamType, TypeAliasDef,
    },
    parser::default_read_only,
    types::TensorType,
};

use descriptors::{
    write_attention_desc_body, write_contract_body, write_contract_header, write_dflash_desc_body,
    write_moe_desc_body, write_params_header, write_scalar_kernel_body, write_scalar_kernel_header,
    write_scan_body, write_tiled_gemm_desc_body, write_utility_desc_body,
};

/// Formats a complete [`LamModule`] (`mod` + `import` + `prelude` + `type` + `kernel` + `graph` + `rewrite` items) as canonical `.lam` source.
#[must_use]
pub fn format_module(module: &LamModule) -> String {
    if module.mods.is_empty()
        && module.imports.is_empty()
        && module.preludes.is_empty()
        && module.type_aliases.is_empty()
        && module.kernels.is_empty()
        && module.kernel_templates.is_empty()
        && module.exports.is_empty()
        && module.graphs.is_empty()
        && module.rewrites.is_empty()
    {
        return String::new();
    }
    let mut out = String::new();
    let mut first = true;
    let mut sep = |out: &mut String| {
        if !first {
            out.push_str("\n\n");
        }
        first = false;
    };
    if !module.mods.is_empty() || !module.imports.is_empty() {
        sep(&mut out);
        for m in &module.mods {
            let _ = writeln!(out, "mod {m};");
        }
        for imp in &module.imports {
            let _ = writeln!(out, "import {};", format_quoted_string(imp));
        }
        if out.ends_with('\n') {
            out.pop();
        }
    }
    for prelude in &module.preludes {
        sep(&mut out);
        let _ = writeln!(out, "prelude {} {} {{", prelude.backend, prelude.name);
        let _ = writeln!(out, "    {};", format_raw_string(&prelude.code));
        out.push('}');
    }
    if !module.type_aliases.is_empty() {
        sep(&mut out);
        for alias in &module.type_aliases {
            write_type_alias(&mut out, alias, "");
        }
        if out.ends_with('\n') {
            out.pop();
        }
    }
    for program in &module.kernels {
        if module.expanded_kernel_names.contains(&program.name) {
            continue;
        }
        sep(&mut out);
        write_program(&mut out, program);
    }
    for tmpl in &module.kernel_templates {
        sep(&mut out);
        generics::format_kernel_template(&mut out, tmpl);
    }
    for item in &module.exports {
        sep(&mut out);
        generics::format_export_item(&mut out, item, "");
    }
    for graph in &module.graphs {
        sep(&mut out);
        write_graph(&mut out, graph);
    }
    for rw in &module.rewrites {
        sep(&mut out);
        write_rewrite(&mut out, rw);
    }
    out.push('\n');
    out
}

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

fn write_epilogue_and_tune(out: &mut String, program: &KernelProgram) {
    if !program.epilogue.is_empty() {
        out.push('\n');
        write_epilogue(out, &program.epilogue);
    }
    if let Some(tune) = &program.tune_space
        && !tune.is_empty()
    {
        out.push('\n');
        write_tune_space(out, tune);
    }
}

fn write_defaultable_sched_and_tail(
    out: &mut String,
    program: &KernelProgram,
    mut default_sched: TileSchedule,
) {
    default_sched.pdl = program.schedule.pdl;
    default_sched.occupancy = program.schedule.occupancy;
    if program.schedule != default_sched {
        out.push('\n');
        write_schedule(out, &program.schedule, true);
    }
    write_epilogue_and_tune(out, program);
}

#[expect(
    clippy::too_many_lines,
    reason = "Formats kernel attributes and dispatches all KernelBody variants."
)]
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
    } else if let Some(entry) = &program.entry_symbol
        && entry != &program.name
    {
        let _ = writeln!(out, "#[entry({})]", format_quoted_string(entry));
    }

    if !matches!(program.body, KernelBody::BlockKernel(_)) {
        write_pdl_attr(out, program.schedule.pdl);
        write_occupancy_attr(out, program.schedule.occupancy);
    }

    match &program.body {
        KernelBody::BlockKernel(bk) => {
            super::block_printer::write_block_kernel_into(out, &program.name, bk, |dst| {
                write_epilogue_and_tune(dst, program);
            });
            return;
        }
        KernelBody::ScalarKernel(sk) => {
            write_scalar_kernel_header(out, &program.name, sk);
            write_scalar_kernel_body(out, sk);
            write_defaultable_sched_and_tail(
                out,
                program,
                sk.default_schedule(program.schedule.pdl, program.schedule.occupancy),
            );
        }
        KernelBody::Contract(contract) => {
            write_contract_header(out, &program.name, contract);
            write_contract_body(out, contract);
            write_defaultable_sched_and_tail(
                out,
                program,
                contract.default_schedule(program.schedule.pdl, program.schedule.occupancy),
            );
        }
        KernelBody::TiledGemmDesc(gemm) => {
            write_params_header(out, &program.name, &gemm.extra_params);
            write_tiled_gemm_desc_body(out, gemm);
            write_defaultable_sched_and_tail(out, program, gemm.default_schedule());
        }
        KernelBody::Scan(scan) => {
            write_params_header(out, &program.name, &scan.params);
            write_scan_body(out, scan);
            write_defaultable_sched_and_tail(out, program, scan.default_schedule());
        }
        KernelBody::AttentionDesc(attn) => {
            write_params_header(out, &program.name, &attn.params);
            write_attention_desc_body(out, attn);
            write_defaultable_sched_and_tail(out, program, attn.default_schedule());
        }
        KernelBody::DflashDesc(dflash) => {
            write_params_header(out, &program.name, &dflash.params);
            write_dflash_desc_body(out, dflash);
            write_defaultable_sched_and_tail(out, program, dflash.default_schedule());
        }
        KernelBody::UtilityDesc(util) => {
            write_params_header(out, &program.name, &util.params);
            write_utility_desc_body(out, util);
            write_defaultable_sched_and_tail(out, program, util.default_schedule());
        }
        KernelBody::MoeDesc(moe) => {
            write_params_header(out, &program.name, &moe.params);
            write_moe_desc_body(out, moe);
            write_defaultable_sched_and_tail(out, program, moe.default_schedule());
        }
        KernelBody::Custom(custom) => {
            write_custom_header(out, &program.name, custom);
            let mut wrote_header_meta = false;
            if !custom.uses_preludes.is_empty() {
                let _ = writeln!(out, "    uses {};", custom.uses_preludes.join(", "));
                wrote_header_meta = true;
            }
            if let Some([gx, gy, gz]) = &custom.grid_sym {
                let _ = writeln!(out, "    grid ({gx}, {gy}, {gz});");
                wrote_header_meta = true;
            } else if custom.grid_expr != [1, 1, 1] {
                let [gx, gy, gz] = custom.grid_expr;
                let _ = writeln!(out, "    grid ({gx}, {gy}, {gz});");
                wrote_header_meta = true;
            }
            if custom.smem_bytes > 0 {
                let _ = writeln!(out, "    smem {};", custom.smem_bytes);
                wrote_header_meta = true;
            }
            if wrote_header_meta {
                out.push('\n');
            }
            write_schedule(out, &program.schedule, true);
            write_epilogue_and_tune(out, program);
            write_intrinsics(out, custom);
        }
        body => {
            let _ = writeln!(out, "kernel {} {{", program.name);
            write_op_decl(out, body);
            out.push('\n');
            write_schedule(out, &program.schedule, false);
            write_epilogue_and_tune(out, program);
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
    if let Some(pct) = occ.smem_carveout {
        parts.push(format!("smem_carveout = {pct}"));
    }
    let _ = writeln!(out, "#[occupancy({})]", parts.join(", "));
}

fn write_custom_header(out: &mut String, name: &str, custom: &CustomKernelOp) {
    let generics = if custom.dim_params.is_empty() {
        String::new()
    } else {
        let items: Vec<String> = custom.dim_params.iter().map(ToString::to_string).collect();
        format!("<{}>", items.join(", "))
    };
    if custom.args.is_empty() && custom.scalar_params.is_empty() {
        let _ = writeln!(out, "kernel {name}{generics}() {{");
        return;
    }
    let _ = writeln!(out, "kernel {name}{generics}(");
    if custom.param_order.len() == custom.args.len() + custom.scalar_params.len()
        && !custom.param_order.is_empty()
    {
        let (mut ai, mut si) = (0usize, 0usize);
        for &is_arg in &custom.param_order {
            if is_arg {
                write_arg_spec(out, &custom.args[ai]);
                ai += 1;
            } else {
                let (ty, pname) = &custom.scalar_params[si];
                let _ = writeln!(out, "    param {pname}: {},", format_scalar_type(ty));
                si += 1;
            }
        }
    } else {
        for arg in &custom.args {
            write_arg_spec(out, arg);
        }
        for (ty, pname) in &custom.scalar_params {
            let _ = writeln!(out, "    param {pname}: {},", format_scalar_type(ty));
        }
    }
    out.push_str(") {\n");
}

pub(super) fn write_arg_spec(out: &mut String, arg: &KernelArgSpec) {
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

    let ty_str = match &arg.shape {
        Some(shape) => TensorType::new(shape.clone(), arg.encoding).to_string(),
        None => arg.encoding.to_string(),
    };

    if mods.is_empty() {
        let _ = writeln!(out, "    {role_str} {}: {ty_str},", arg.name);
    } else {
        let _ = writeln!(
            out,
            "    {role_str}({}) {}: {ty_str},",
            mods.join(", "),
            arg.name
        );
    }
}

const fn graph_role_prefix(role: ArgRole) -> &'static str {
    match role {
        ArgRole::ActivationIn => "",
        ArgRole::ReadOnlyWeight => "weight ",
        ArgRole::State => "state ",
        ArgRole::Metadata => "meta ",
        ArgRole::Scratch => "scratch ",
        ArgRole::Output => "out ",
    }
}

fn write_type_alias(out: &mut String, alias: &TypeAliasDef, indent: &str) {
    let params = if alias.params.is_empty() {
        String::new()
    } else {
        format!("<{}>", alias.params.join(", "))
    };
    let role_prefix = match alias.role {
        None => "",
        Some(ArgRole::ActivationIn) => "act ",
        Some(other) => graph_role_prefix(other),
    };
    let _ = writeln!(
        out,
        "{indent}type {}{params} = {role_prefix}{};",
        alias.name, alias.target
    );
}

#[expect(
    clippy::too_many_lines,
    reason = "Formats graph header, type aliases, inferred/annotated let statements, binary sugar, and return."
)]
fn write_graph(out: &mut String, graph: &GraphDef) {
    if !graph.doc.is_empty() {
        let _ = writeln!(out, "#[doc({})]", format_quoted_string(&graph.doc));
    }
    let generics = if graph.dim_params.is_empty() {
        String::new()
    } else {
        let items: Vec<String> = graph.dim_params.iter().map(ToString::to_string).collect();
        format!("<{}>", items.join(", "))
    };
    let format_out = |idx: usize, tt: &TensorType| -> String {
        graph
            .output_type_refs
            .get(idx)
            .and_then(|opt| opt.as_ref())
            .map_or_else(|| tt.to_string(), ToString::to_string)
    };
    let ret_str = if graph.outputs.len() == 1 {
        format_out(0, &graph.outputs[0])
    } else {
        let items: Vec<String> = graph
            .outputs
            .iter()
            .enumerate()
            .map(|(i, t)| format_out(i, t))
            .collect();
        format!("({})", items.join(", "))
    };
    if graph.inputs.is_empty() {
        let _ = writeln!(out, "graph {}{generics}() -> {ret_str} {{", graph.name);
    } else {
        let _ = writeln!(out, "graph {}{generics}(", graph.name);
        for inp in &graph.inputs {
            let role_prefix = if inp.role_from_alias {
                ""
            } else {
                graph_role_prefix(inp.role)
            };
            let ty_str = inp
                .type_alias
                .as_ref()
                .map_or_else(|| inp.ty.to_string(), ToString::to_string);
            let _ = writeln!(out, "    {}: {role_prefix}{ty_str},", inp.name);
        }
        let _ = writeln!(out, ") -> {ret_str} {{");
    }

    for alias in &graph.type_aliases {
        write_type_alias(out, alias, "    ");
    }

    for stmt in &graph.stmts {
        let fmt_binding = |idx: usize, (b, ty): &(String, Option<TensorType>)| -> String {
            if let Some(Some(alias_ref)) = stmt.binding_type_refs.get(idx) {
                format!("{b}: {alias_ref}")
            } else if let Some(t) = ty {
                format!("{b}: {t}")
            } else {
                b.clone()
            }
        };
        let lhs = if stmt.bindings.len() == 1 {
            fmt_binding(0, &stmt.bindings[0])
        } else {
            let parts: Vec<String> = stmt
                .bindings
                .iter()
                .enumerate()
                .map(|(i, pair)| fmt_binding(i, pair))
                .collect();
            format!("({})", parts.join(", "))
        };
        if let Some(sugar) = stmt.bin_sugar
            && stmt.args.len() == 2
            && stmt.attrs.is_empty()
        {
            let op_tok = match sugar {
                GraphBinSugar::Add => "+",
                GraphBinSugar::Mul => "*",
            };
            let _ = writeln!(
                out,
                "    let {lhs} = {} {op_tok} {};",
                stmt.args[0], stmt.args[1]
            );
        } else {
            let mut call_parts: Vec<String> = stmt.args.clone();
            for (k, v) in &stmt.attrs {
                let vs = match v {
                    GraphAttrValue::Bool(b) => b.to_string(),
                    GraphAttrValue::Dim(d) => d.to_string(),
                    GraphAttrValue::Float(f) => format_f32(*f as f32),
                    GraphAttrValue::Encoding(e) => e.to_string(),
                    GraphAttrValue::Str(s) => format_quoted_string(s),
                };
                call_parts.push(format!("{k} = {vs}"));
            }
            let _ = writeln!(
                out,
                "    let {lhs} = {}({});",
                stmt.op,
                call_parts.join(", ")
            );
        }
    }

    if graph.return_values.len() == 1 {
        let _ = writeln!(out, "    return {};", graph.return_values[0]);
    } else {
        let _ = writeln!(out, "    return ({});", graph.return_values.join(", "));
    }
    out.push('}');
}

fn write_rewrite(out: &mut String, rw: &RewriteDef) {
    if !rw.doc.is_empty() {
        let _ = writeln!(out, "#[doc({})]", format_quoted_string(&rw.doc));
    }
    if rw.params.is_empty() {
        let _ = writeln!(out, "rewrite {}() {{", rw.name);
    } else {
        let _ = writeln!(out, "rewrite {}(", rw.name);
        for p in &rw.params {
            match &p.ty {
                RewriteParamType::Tensor { role, ty } => {
                    let _ = writeln!(out, "    {}: {}{ty},", p.name, graph_role_prefix(*role));
                }
                RewriteParamType::Scalar(enc) => {
                    let _ = writeln!(out, "    {}: {enc},", p.name);
                }
                RewriteParamType::Bool => {
                    let _ = writeln!(out, "    {}: bool,", p.name);
                }
            }
        }
        out.push_str(") {\n");
    }

    let lhs_s = format_pattern_expr(&rw.lhs);
    let rhs_s = format_pattern_expr(&rw.rhs);
    let _ = writeln!(out, "    {lhs_s}");
    if let Some(guard) = &rw.guard {
        let _ = writeln!(out, "        => {rhs_s}");
        let _ = writeln!(out, "        where {};", format_rewrite_guard(guard));
    } else {
        let _ = writeln!(out, "        => {rhs_s};");
    }
    out.push('}');
}

fn format_pattern_expr(expr: &PatternExpr) -> String {
    match expr {
        PatternExpr::Var(name) => name.clone(),
        PatternExpr::Call { op, args, attrs } => {
            let mut parts: Vec<String> = args.iter().map(format_pattern_expr).collect();
            for (k, v) in attrs {
                let vs = match v {
                    GraphAttrValue::Bool(b) => b.to_string(),
                    GraphAttrValue::Dim(d) => d.to_string(),
                    GraphAttrValue::Float(f) => format_f64_lit(*f),
                    GraphAttrValue::Encoding(e) => e.to_string(),
                    GraphAttrValue::Str(s) => format_quoted_string(s),
                };
                parts.push(format!("{k} = {vs}"));
            }
            format!("{op}({})", parts.join(", "))
        }
    }
}

fn format_rewrite_guard(guard: &RewriteGuard) -> String {
    match guard {
        RewriteGuard::MaxAbsErrLe(tol) => format!("max_abs_err <= {}", format_f64_lit(*tol)),
        RewriteGuard::DtypeCmp { var, eq, dtype } => {
            format!("dtype({var}) {} {dtype}", if *eq { "==" } else { "!=" })
        }
        RewriteGuard::RankCmp { var, op, rank } => {
            format!("rank({var}) {} {rank}", op.as_str())
        }
        RewriteGuard::And(a, b) => {
            let wrap = |g: &RewriteGuard| match g {
                RewriteGuard::Or(_, _) => format!("({})", format_rewrite_guard(g)),
                _ => format_rewrite_guard(g),
            };
            format!("{} && {}", wrap(a), wrap(b))
        }
        RewriteGuard::Or(a, b) => {
            format!("{} || {}", format_rewrite_guard(a), format_rewrite_guard(b))
        }
    }
}

pub(super) fn format_f64_lit(v: f64) -> String {
    if v == 0.0 {
        return "0.0".to_owned();
    }
    let abs = v.abs();
    if (1e-1..1e6).contains(&abs) {
        let s = format!("{v}");
        if s.contains('.') || s.contains('e') || s.contains('E') {
            s
        } else {
            format!("{s}.0")
        }
    } else {
        format!("{v:e}")
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Formats all structured KernelBody op declarations in one cohesive match."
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
            let _ = write!(
                out,
                "    op quant_gemv(\n        m = {m},\n        k = {k},\n        weight = {weight_enc},\n        act = {act_enc},\n        out = {out_enc},\n"
            );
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
            trans_a,
            trans_b,
            accumulate,
        } => {
            let _ = write!(
                out,
                "    op tiled_gemm(\n        m = {m},\n        n = {n},\n        k = {k},\n        weight = {weight_enc},\n        act = {act_enc},\n        out = {out_enc},\n"
            );
            if *trans_a {
                out.push_str("        trans_a = true,\n");
            }
            if !*trans_b {
                out.push_str("        trans_b = false,\n");
            }
            if *accumulate {
                out.push_str("        accumulate = true,\n");
            }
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
            let _ = write!(
                out,
                "    op swiglu_fused(\n        hidden = {hidden},\n        intermediate = {intermediate},\n        weight = {weight_enc},\n        act = {act_enc},\n        out = {out_enc},\n"
            );
            if let Some(experts) = grouped_experts {
                let _ = writeln!(out, "        grouped_experts = {experts},");
            }
            out.push_str("    );\n");
        }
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
        } => {
            let _ = write!(
                out,
                "    op attention_decode(\n        head_dim = {head_dim},\n        q_heads = {num_q_heads},\n        kv_heads = {num_kv_heads},\n        kv = {kv_enc},\n        split_kv = {split_kv},\n"
            );
            if let Some(w) = sliding_window {
                let _ = writeln!(out, "        sliding_window = {w},");
            }
            if *sink_tokens > 0 {
                let _ = writeln!(out, "        sink_tokens = {sink_tokens},");
            }
            if let Some(cap) = logit_softcap {
                let _ = writeln!(out, "        logit_softcap = {},", format_f32(*cap));
            }
            if *gqa_group_shared {
                out.push_str("        gqa_group_shared = true,\n");
            }
            if *output_gate {
                out.push_str("        output_gate = true,\n");
            }
            if let Some(bs) = paged_block_size {
                let _ = writeln!(out, "        paged_block_size = {bs},");
            }
            out.push_str("    );\n");
        }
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
            let _ = write!(
                out,
                "    op attention_prefill(\n        head_dim = {head_dim},\n        q_heads = {num_q_heads},\n        kv_heads = {num_kv_heads},\n"
            );
            if let Some(w) = sliding_window {
                let _ = writeln!(out, "        sliding_window = {w},");
            }
            if let Some(cap) = logit_softcap {
                let _ = writeln!(out, "        logit_softcap = {},", format_f32(*cap));
            }
            let _ = writeln!(out, "        causal = {causal},");
            if *save_lse {
                out.push_str("        save_lse = true,\n");
            }
            if *varlen {
                out.push_str("        varlen = true,\n");
            }
            if let Some(enc) = out_enc {
                let _ = writeln!(out, "        out = {enc},");
            }
            out.push_str("    );\n");
        }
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
            let _ = write!(
                out,
                "    op attention_bwd(\n        head_dim = {head_dim},\n        q_heads = {num_q_heads},\n        kv_heads = {num_kv_heads},\n        causal = {causal},\n"
            );
            if let Some(w) = sliding_window {
                let _ = writeln!(out, "        sliding_window = {w},");
            }
            let _ = writeln!(out, "        act = {act_enc},");
            if *use_lse {
                out.push_str("        use_lse = true,\n");
            }
            if *varlen {
                out.push_str("        varlen = true,\n");
            }
            if let Some(enc) = out_enc {
                let _ = writeln!(out, "        out = {enc},");
            }
            out.push_str("    );\n");
        }
        KernelBody::Hint4XlGemm {
            m,
            n,
            k,
            per_row,
            out_enc,
        } => {
            let _ = write!(
                out,
                "    op hint4xl_gemm(\n        m = {m},\n        n = {n},\n        k = {k},\n        per_row = {per_row},\n        out = {out_enc},\n    );\n"
            );
        }
        KernelBody::Hint4XlMoe {
            hidden,
            intermediate,
            top_k,
            is_down,
            out_enc,
        } => {
            let stage = if *is_down { "down_combine" } else { "gate_up" };
            let _ = write!(
                out,
                "    op hint4xl_moe(\n        hidden = {hidden},\n        intermediate = {intermediate},\n        top_k = {top_k},\n        stage = {stage},\n        out = {out_enc},\n    );\n"
            );
        }
        KernelBody::ScalarKernel(_)
        | KernelBody::BlockKernel(_)
        | KernelBody::Contract(_)
        | KernelBody::TiledGemmDesc(_)
        | KernelBody::Scan(_)
        | KernelBody::AttentionDesc(_)
        | KernelBody::DflashDesc(_)
        | KernelBody::UtilityDesc(_)
        | KernelBody::MoeDesc(_)
        | KernelBody::Custom(_) => unreachable!("structured descriptor body handled separately"),
    }
}

fn write_schedule(out: &mut String, sched: &TileSchedule, concise_custom: bool) {
    out.push_str("    schedule {\n");
    let _ = writeln!(out, "        threads: {},", sched.block_threads);
    if !concise_custom || sched.rows_per_warp != 1 {
        let _ = writeln!(out, "        rows_per_warp: {},", sched.rows_per_warp);
    }
    if !concise_custom || (sched.tile_m, sched.tile_n, sched.tile_k) != (1, 1, 1) {
        let _ = writeln!(
            out,
            "        tile: ({}, {}, {}),",
            sched.tile_m, sched.tile_n, sched.tile_k
        );
    }
    if !concise_custom || sched.split_k != 1 {
        let _ = writeln!(out, "        split_k: {},", sched.split_k);
    }
    if !concise_custom || sched.vec_bytes != 16 {
        let _ = writeln!(out, "        vec_bytes: {},", sched.vec_bytes);
    }
    if !concise_custom || sched.unroll != 1 {
        let _ = writeln!(out, "        unroll: {},", sched.unroll);
    }
    if !concise_custom || sched.load_policy != LoadPolicy::CachedCa {
        let _ = writeln!(
            out,
            "        load: {},",
            format_load_policy(sched.load_policy)
        );
    }
    if !concise_custom || sched.stages != 1 {
        let _ = writeln!(out, "        stages: {},", sched.stages);
    }
    if !concise_custom || sched.preload_stages != 0 {
        let _ = writeln!(out, "        preload: {},", sched.preload_stages);
    }
    if !concise_custom || sched.reduce_scope != ReduceScope::Warp {
        let _ = writeln!(
            out,
            "        reduce: {},",
            format_reduce_scope(sched.reduce_scope)
        );
    }
    if !concise_custom || sched.mma != MmaInst::None {
        let _ = writeln!(out, "        mma: {},", format_mma_inst(sched.mma));
    }
    if sched.staging != StagingMode::Smem {
        let _ = writeln!(
            out,
            "        staging: {},",
            match sched.staging {
                StagingMode::Smem => "smem",
                StagingMode::RegisterDirect => "register_direct",
            }
        );
    }
    if sched.k_reduce != KReductionOrder::Default {
        let _ = writeln!(
            out,
            "        k_reduce: {},",
            match sched.k_reduce {
                KReductionOrder::Default => "default",
                KReductionOrder::RowInvariantTree => "row_invariant_tree",
            }
        );
    }
    match sched.l2_swizzle {
        L2Swizzle::None => {}
        L2Swizzle::RowGroup { group_m } => {
            let _ = writeln!(out, "        l2_swizzle: row_group({group_m}),");
        }
        L2Swizzle::ColGroup { group_n } => {
            let _ = writeln!(out, "        l2_swizzle: col_group({group_n}),");
        }
    }
    if let WarpSpecialize::ProducerConsumer {
        producer_warps,
        consumer_warps,
    } = sched.warp_spec
    {
        let _ = writeln!(
            out,
            "        warp_spec: producer_consumer({producer_warps}, {consumer_warps}),"
        );
    }
    for tr in &sched.transforms {
        write_schedule_transform(out, tr);
    }
    out.push_str("    }\n");
}

fn write_schedule_transform(out: &mut String, tr: &ScheduleTransform) {
    match tr {
        ScheduleTransform::Tile { m, n, k } => {
            let _ = writeln!(out, "        tile({m}, {n}, {k});");
        }
        ScheduleTransform::StageTo {
            space,
            buf,
            copy,
            stages,
            swizzle,
        } => {
            let space_kw = match space {
                MemSpace::Global => "global",
                MemSpace::Shared => "shared",
                MemSpace::Register => "register",
                MemSpace::Constant => "constant",
            };
            let swizzle_kw = match swizzle {
                TiledGemmSwizzle::None => "none",
                TiledGemmSwizzle::Xor128B => "xor_128b",
                TiledGemmSwizzle::Pad16B => "pad_16b",
                TiledGemmSwizzle::L2Raster => "l2_raster",
            };
            let _ = writeln!(
                out,
                "        stage_to({space_kw}, {buf}, copy = {}, stages = {stages}, swizzle = {swizzle_kw});",
                copy.keyword(),
            );
        }
        ScheduleTransform::Vectorize { buf, width, proof } => {
            let proof_str = match proof {
                VectorizeProofHint::StaticMultiple(n) => format!("static_multiple({n})"),
                VectorizeProofHint::RuntimeGuarded {
                    alignment,
                    guard_expr,
                } => format!("runtime_guarded({alignment}, {guard_expr})"),
                VectorizeProofHint::Unaligned => "unaligned".to_owned(),
            };
            let _ = writeln!(
                out,
                "        vectorize({buf}, width = {width}, proof = {proof_str});"
            );
        }
        ScheduleTransform::GuardTail {
            mma_label,
            cond_var,
        } => {
            let _ = writeln!(out, "        guard_tail({mma_label}, {cond_var});");
        }
        ScheduleTransform::Unroll { loop_var, factor } => {
            let _ = writeln!(out, "        unroll({loop_var}, {factor});");
        }
        ScheduleTransform::Bind { axis, dim } => {
            let _ = writeln!(out, "        bind({axis}, {});", dim.keyword());
        }
    }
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
            EpilogueOp::Relu2 => out.push_str("        relu2();\n"),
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

fn write_tune_space(out: &mut String, tune: &TuneSpace) {
    out.push_str("    tune {\n");
    for param in &tune.params {
        let vals: Vec<String> = param.values.iter().map(ToString::to_string).collect();
        if let Some(default_val) = &param.default {
            let _ = writeln!(
                out,
                "        {} in [{}] default {};",
                param.name,
                vals.join(", "),
                default_val,
            );
        } else {
            let _ = writeln!(out, "        {} in [{}];", param.name, vals.join(", "));
        }
    }
    for constraint in &tune.constraints {
        let _ = writeln!(out, "        where {};", constraint.expr);
    }
    out.push_str("    }\n");
}

fn write_intrinsics(out: &mut String, custom: &CustomKernelOp) {
    if let Some(fallback) = &custom.fallback_op {
        let mut fb = String::new();
        write_op_decl(&mut fb, fallback);
        if let Some(rest) = fb.strip_prefix("    op ") {
            out.push_str("\n    fallback op ");
            out.push_str(rest);
        }
    }
    let mut ordered: Vec<(&str, &InlineTarget)> = custom
        .targets
        .iter()
        .map(|(k, v)| (k.as_str(), v))
        .collect();
    ordered.sort_by_key(|(k, target)| (family_rank(target), *k));

    for (key, target) in ordered {
        out.push('\n');
        let (backend, mut opts, helper_code, body_code) = match target {
            InlineTarget::CudaPtx {
                min_sm,
                includes,
                helper_code,
                body_code,
                uses_pdl,
                pdl_mode,
                source_loc: _,
            } => {
                let mut opts = Vec::new();
                if key != "cuda" {
                    opts.push(format!("arch = {}", format_quoted_string(key)));
                }
                opts.push(format!("min_sm = {min_sm}"));
                let pdl_str = match pdl_mode {
                    Some(crate::dsl::PdlMode::Manual) => "manual",
                    Some(crate::dsl::PdlMode::Auto) => "auto",
                    None if *uses_pdl => "auto",
                    Some(crate::dsl::PdlMode::Off) | None => "off",
                };
                opts.push(format!("pdl = {pdl_str}"));
                if !includes.is_empty() {
                    opts.push(format!("includes = {}", format_string_list(includes)));
                }
                ("cuda", opts, helper_code.as_str(), body_code.as_str())
            }
            InlineTarget::MetalMsl {
                helper_code,
                body_code,
                source_loc: _,
            } => {
                let opts = if key == "metal" {
                    Vec::new()
                } else {
                    vec![format!("arch = {}", format_quoted_string(key))]
                };
                ("metal", opts, helper_code.as_str(), body_code.as_str())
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
                ("vulkan", opts, helper_code.as_str(), body_code.as_str())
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
                ("cpu", opts, helper_code.as_str(), body_code.as_str())
            }
        };
        if opts.is_empty() {
            let _ = writeln!(out, "    intrinsic {backend} {{");
        } else {
            let _ = writeln!(out, "    intrinsic {backend}({}) {{", opts.join(", "));
        }
        opts.clear();
        if !helper_code.is_empty() {
            let _ = writeln!(out, "        helper {};", format_raw_string(helper_code));
        }
        let _ = writeln!(out, "        body {};", format_raw_string(body_code));
        out.push_str("    }\n");
    }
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
        MmaInst::CudaM16n8k8F16 => "cuda_m16n8k8_f16",
        MmaInst::CudaM16n8k8F16Accum => "cuda_m16n8k8_f16_accum",
        MmaInst::CudaM8n8k16Int8 => "cuda_m8n8k16_int8",
        MmaInst::CudaM16n8k16Bf16 => "cuda_m16n8k16_bf16",
        MmaInst::CudaM16n8k16F16 => "cuda_m16n8k16_f16",
        MmaInst::CudaM16n8k16F16Accum => "cuda_m16n8k16_f16_accum",
        MmaInst::CudaM16n8k32Int8 => "cuda_m16n8k32_int8",
        MmaInst::CudaM16n8k32Fp8F16Accum => "cuda_m16n8k32_fp8_f16_accum",
        MmaInst::CudaWgmmaSm90 => "cuda_wgmma_sm90",
        MmaInst::CudaMxf4Nvf4Sm120 => "cuda_mxf4nvf4_sm120",
        MmaInst::CudaMxf8Sm120 => "cuda_mxf8_sm120",
        MmaInst::MetalSimdgroup8x8 => "metal_simdgroup_8x8",
        MmaInst::VulkanCoopMat16x16 => "vulkan_coopmat_16x16",
        MmaInst::CpuAvx2Fma16x4 => "cpu_avx2_fma_16x4",
        MmaInst::CpuAvx2Vnni16x6 => "cpu_avx2_vnni_16x6",
        MmaInst::CpuAvx2Vnni8x12 => "cpu_avx2_vnni_8x12",
        MmaInst::CpuAvx512Fma32x6 => "cpu_avx512_fma_32x6",
        MmaInst::CpuNeonFma8x4 => "cpu_neon_fma_8x4",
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
