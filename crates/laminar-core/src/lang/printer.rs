//! Canonical pretty-printer and formatter for Laminar's `.lam` kernel language.
//!
//! Guarantees exact lossless round-tripping: for any [`KernelProgram`] `p`,
//! `parse_lam_single(&format_lam(&p)) == Ok(p)`.

use std::fmt::Write as _;

use crate::dsl::{
    ArgRole, AttentionBatchMode, AttentionMaskKind, AttentionSpec, ContractGeometry, ContractSpec,
    CustomKernelOp, DflashSpec, EpilogueOp, IndexCond, IndexExpr, InlineTarget, KReductionOrder,
    KernelArgSpec, KernelBody, KernelProgram, L2Swizzle, LoadPolicy, MemLayout, MemSpace, MmaInst,
    MoeActivation, MoeBatchMode, MoeOp, MoeRouterMode, MoeSpec, MoeWeightEnc, OccupancyContract,
    OutputFusion, OutputGateKind, PdlPolicy, PdlTrigger, PosEncKind, QkNormKind, QuantEncoding,
    ReduceScope, ScanExecMode, ScanKind, ScanSpec, ScheduleTransform, StagingMode, TileBinaryOp,
    TileDomain, TileExpr, TileParam, TileProgramSpec, TileReduceKind, TileSchedule, TileStmt,
    TileStoreOp, TileUnaryOp, TiledGemmSpec, TiledGemmSwizzle, TuneSpace, UtilityOp, UtilitySpec,
    VectorizeProofHint, WarpSpecialize,
};

use super::{
    graph_ast::{
        GraphAttrValue, GraphBinSugar, GraphDef, LamModule, PatternExpr, RewriteDef, RewriteGuard,
        RewriteParamType, TypeAliasDef,
    },
    parser::default_read_only,
    types::TensorType,
};

/// Formats a complete [`LamModule`] (`mod` + `import` + `prelude` + `type` + `kernel` + `graph` + `rewrite` items) as canonical `.lam` source.
#[must_use]
pub fn format_module(module: &LamModule) -> String {
    if module.mods.is_empty()
        && module.imports.is_empty()
        && module.preludes.is_empty()
        && module.type_aliases.is_empty()
        && module.kernels.is_empty()
        && module.graphs.is_empty()
        && module.rewrites.is_empty()
    {
        return String::new();
    }
    let mut out = String::new();
    let mut first = true;
    if !module.mods.is_empty() || !module.imports.is_empty() {
        for m in &module.mods {
            let _ = writeln!(out, "mod {m};");
        }
        for imp in &module.imports {
            let _ = writeln!(out, "import {};", format_quoted_string(imp));
        }
        // Remove trailing newline so the standard `\n\n` separator / final `\n` below applies cleanly.
        if out.ends_with('\n') {
            out.pop();
        }
        first = false;
    }
    for prelude in &module.preludes {
        if !first {
            out.push_str("\n\n");
        }
        first = false;
        let _ = writeln!(out, "prelude {} {} {{", prelude.backend, prelude.name);
        let _ = writeln!(out, "    {};", format_raw_string(&prelude.code));
        out.push('}');
    }
    if !module.type_aliases.is_empty() {
        if !first {
            out.push_str("\n\n");
        }
        first = false;
        for alias in &module.type_aliases {
            write_type_alias(&mut out, alias, "");
        }
        if out.ends_with('\n') {
            out.pop();
        }
    }
    for program in &module.kernels {
        if !first {
            out.push_str("\n\n");
        }
        first = false;
        write_program(&mut out, program);
    }
    for graph in &module.graphs {
        if !first {
            out.push_str("\n\n");
        }
        first = false;
        write_graph(&mut out, graph);
    }
    for rw in &module.rewrites {
        if !first {
            out.push_str("\n\n");
        }
        first = false;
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

#[expect(
    clippy::too_many_lines,
    reason = "Formats kernel attributes and dispatches TileProgram, Contract, Custom, and standard op bodies."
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

    write_pdl_attr(out, program.schedule.pdl);
    write_occupancy_attr(out, program.schedule.occupancy);

    match &program.body {
        KernelBody::TileProgram(tp) => {
            write_tile_program_header(out, &program.name, tp);
            write_tile_program_body(out, tp);
            let default_sched =
                tp.default_schedule(program.schedule.pdl, program.schedule.occupancy);
            if program.schedule != default_sched {
                out.push('\n');
                write_schedule(out, &program.schedule, true);
            }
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
        KernelBody::ScalarKernel(sk) => {
            write_scalar_kernel_header(out, &program.name, sk);
            write_scalar_kernel_body(out, sk);
            let default_sched =
                sk.default_schedule(program.schedule.pdl, program.schedule.occupancy);
            if program.schedule != default_sched {
                out.push('\n');
                write_schedule(out, &program.schedule, true);
            }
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
        KernelBody::Contract(contract) => {
            write_contract_header(out, &program.name, contract);
            write_contract_body(out, contract);
            let default_sched =
                contract.default_schedule(program.schedule.pdl, program.schedule.occupancy);
            if program.schedule != default_sched {
                out.push('\n');
                write_schedule(out, &program.schedule, true);
            }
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
        KernelBody::TiledGemmDesc(gemm) => {
            write_params_header(out, &program.name, &gemm.extra_params);
            write_tiled_gemm_desc_body(out, gemm);
            let mut default_sched = gemm.default_schedule();
            default_sched.pdl = program.schedule.pdl;
            default_sched.occupancy = program.schedule.occupancy;
            if program.schedule != default_sched {
                out.push('\n');
                write_schedule(out, &program.schedule, true);
            }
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
        KernelBody::Scan(scan) => {
            write_params_header(out, &program.name, &scan.params);
            write_scan_body(out, scan);
            let mut default_sched = scan.default_schedule();
            default_sched.pdl = program.schedule.pdl;
            default_sched.occupancy = program.schedule.occupancy;
            if program.schedule != default_sched {
                out.push('\n');
                write_schedule(out, &program.schedule, true);
            }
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
        KernelBody::AttentionDesc(attn) => {
            write_params_header(out, &program.name, &attn.params);
            write_attention_desc_body(out, attn);
            let mut default_sched = attn.default_schedule();
            default_sched.pdl = program.schedule.pdl;
            default_sched.occupancy = program.schedule.occupancy;
            if program.schedule != default_sched {
                out.push('\n');
                write_schedule(out, &program.schedule, true);
            }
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
        KernelBody::DflashDesc(dflash) => {
            write_params_header(out, &program.name, &dflash.params);
            write_dflash_desc_body(out, dflash);
            let mut default_sched = dflash.default_schedule();
            default_sched.pdl = program.schedule.pdl;
            default_sched.occupancy = program.schedule.occupancy;
            if program.schedule != default_sched {
                out.push('\n');
                write_schedule(out, &program.schedule, true);
            }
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
        KernelBody::UtilityDesc(util) => {
            write_params_header(out, &program.name, &util.params);
            write_utility_desc_body(out, util);
            let mut default_sched = util.default_schedule();
            default_sched.pdl = program.schedule.pdl;
            default_sched.occupancy = program.schedule.occupancy;
            if program.schedule != default_sched {
                out.push('\n');
                write_schedule(out, &program.schedule, true);
            }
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
        KernelBody::MoeDesc(moe) => {
            write_params_header(out, &program.name, &moe.params);
            write_moe_desc_body(out, moe);
            let mut default_sched = moe.default_schedule();
            default_sched.pdl = program.schedule.pdl;
            default_sched.occupancy = program.schedule.occupancy;
            if program.schedule != default_sched {
                out.push('\n');
                write_schedule(out, &program.schedule, true);
            }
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
            write_intrinsics(out, custom);
        }
        body => {
            let _ = writeln!(out, "kernel {} {{", program.name);
            write_op_decl(out, body);
            out.push('\n');
            write_schedule(out, &program.schedule, false);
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
        let mut ai = 0usize;
        let mut si = 0usize;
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

fn write_type_alias(out: &mut String, alias: &TypeAliasDef, indent: &str) {
    let params = if alias.params.is_empty() {
        String::new()
    } else {
        format!("<{}>", alias.params.join(", "))
    };
    let role_prefix = match alias.role {
        None => "",
        Some(ArgRole::ActivationIn) => "act ",
        Some(ArgRole::ReadOnlyWeight) => "weight ",
        Some(ArgRole::State) => "state ",
        Some(ArgRole::Metadata) => "meta ",
        Some(ArgRole::Scratch) => "scratch ",
        Some(ArgRole::Output) => "out ",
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
                match inp.role {
                    ArgRole::ActivationIn => "",
                    ArgRole::ReadOnlyWeight => "weight ",
                    ArgRole::State => "state ",
                    ArgRole::Metadata => "meta ",
                    ArgRole::Scratch => "scratch ",
                    ArgRole::Output => "out ",
                }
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
                    let role_prefix = match role {
                        ArgRole::ActivationIn => "",
                        ArgRole::ReadOnlyWeight => "weight ",
                        ArgRole::State => "state ",
                        ArgRole::Metadata => "meta ",
                        ArgRole::Scratch => "scratch ",
                        ArgRole::Output => "out ",
                    };
                    let _ = writeln!(out, "    {}: {role_prefix}{ty},", p.name);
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
            let op = if *eq { "==" } else { "!=" };
            format!("dtype({var}) {op} {dtype}")
        }
        RewriteGuard::RankCmp { var, op, rank } => {
            format!("rank({var}) {} {rank}", op.as_str())
        }
        RewriteGuard::And(a, b) => {
            let ls = match a.as_ref() {
                RewriteGuard::Or(_, _) => format!("({})", format_rewrite_guard(a)),
                _ => format_rewrite_guard(a),
            };
            let rs = match b.as_ref() {
                RewriteGuard::Or(_, _) => format!("({})", format_rewrite_guard(b)),
                _ => format_rewrite_guard(b),
            };
            format!("{ls} && {rs}")
        }
        RewriteGuard::Or(a, b) => {
            format!("{} || {}", format_rewrite_guard(a), format_rewrite_guard(b))
        }
    }
}

fn format_f64_lit(v: f64) -> String {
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
            trans_a,
            trans_b,
            accumulate,
        } => {
            out.push_str("    op tiled_gemm(\n");
            let _ = writeln!(out, "        m = {m},");
            let _ = writeln!(out, "        n = {n},");
            let _ = writeln!(out, "        k = {k},");
            let _ = writeln!(out, "        weight = {weight_enc},");
            let _ = writeln!(out, "        act = {act_enc},");
            let _ = writeln!(out, "        out = {out_enc},");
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
        KernelBody::RmsNorm {
            hidden,
            eps,
            one_plus_weight,
            residual_add,
            act_enc,
            grouped,
            round_normed_bf16,
        } => {
            out.push_str("    op rms_norm(\n");
            let _ = writeln!(out, "        hidden = {hidden},");
            let _ = writeln!(out, "        eps = {},", format_f32(*eps));
            let _ = writeln!(out, "        one_plus_weight = {one_plus_weight},");
            let _ = writeln!(out, "        residual_add = {residual_add},");
            if let Some(act) = act_enc {
                let _ = writeln!(out, "        act = {act},");
            }
            if *grouped {
                out.push_str("        grouped = true,\n");
            }
            if *round_normed_bf16 {
                out.push_str("        round_normed_bf16 = true,\n");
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
            shared_gate,
        } => {
            out.push_str("    op moe_combine(\n");
            let _ = writeln!(out, "        hidden = {hidden},");
            let _ = writeln!(out, "        top_k = {top_k},");
            let _ = writeln!(out, "        weight = {weight_enc},");
            if *shared_gate {
                out.push_str("        shared_gate = true,\n");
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
            out.push_str("    op attention_decode(\n");
            let _ = writeln!(out, "        head_dim = {head_dim},");
            let _ = writeln!(out, "        q_heads = {num_q_heads},");
            let _ = writeln!(out, "        kv_heads = {num_kv_heads},");
            let _ = writeln!(out, "        kv = {kv_enc},");
            let _ = writeln!(out, "        split_kv = {split_kv},");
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
        KernelBody::AttentionSplitReduce {
            head_dim,
            num_q_heads,
            split_kv,
            out_enc,
            output_gate,
        } => {
            out.push_str("    op attention_split_reduce(\n");
            let _ = writeln!(out, "        head_dim = {head_dim},");
            let _ = writeln!(out, "        q_heads = {num_q_heads},");
            let _ = writeln!(out, "        split_kv = {split_kv},");
            let _ = writeln!(out, "        out = {out_enc},");
            if *output_gate {
                out.push_str("        output_gate = true,\n");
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
            out.push_str("    op attention_prefill(\n");
            let _ = writeln!(out, "        head_dim = {head_dim},");
            let _ = writeln!(out, "        q_heads = {num_q_heads},");
            let _ = writeln!(out, "        kv_heads = {num_kv_heads},");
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
        KernelBody::MlaDecode {
            kv_lora_rank,
            qk_rope_head_dim,
            v_head_dim,
            num_q_heads,
            kv_enc,
            split_kv,
        } => {
            out.push_str("    op mla_decode(\n");
            let _ = writeln!(out, "        kv_lora_rank = {kv_lora_rank},");
            let _ = writeln!(out, "        qk_rope_head_dim = {qk_rope_head_dim},");
            let _ = writeln!(out, "        v_head_dim = {v_head_dim},");
            let _ = writeln!(out, "        q_heads = {num_q_heads},");
            let _ = writeln!(out, "        kv = {kv_enc},");
            let _ = writeln!(out, "        split_kv = {split_kv},");
            out.push_str("    );\n");
        }
        KernelBody::RecurrentGdnStep {
            head_dim,
            num_heads,
            state_enc,
            num_k_heads,
            l2_norm_qk,
            gated_rmsnorm,
        } => {
            out.push_str("    op recurrent_gdn_step(\n");
            let _ = writeln!(out, "        head_dim = {head_dim},");
            let _ = writeln!(out, "        heads = {num_heads},");
            let _ = writeln!(out, "        state = {state_enc},");
            if *num_k_heads > 0 {
                let _ = writeln!(out, "        k_heads = {num_k_heads},");
            }
            if *l2_norm_qk {
                out.push_str("        l2_norm_qk = true,\n");
            }
            if *gated_rmsnorm {
                out.push_str("        gated_rmsnorm = true,\n");
            }
            out.push_str("    );\n");
        }
        KernelBody::CausalConv1dStep {
            channels,
            kernel_size,
            silu,
            act_enc,
        } => {
            out.push_str("    op causal_conv1d_step(\n");
            let _ = writeln!(out, "        channels = {channels},");
            let _ = writeln!(out, "        kernel_size = {kernel_size},");
            let _ = writeln!(out, "        silu = {silu},");
            let _ = writeln!(out, "        act = {act_enc},");
            out.push_str("    );\n");
        }
        KernelBody::RecurrentSsmStep {
            num_heads,
            head_dim,
            d_state,
            state_enc,
        } => {
            out.push_str("    op recurrent_ssm_step(\n");
            let _ = writeln!(out, "        heads = {num_heads},");
            let _ = writeln!(out, "        head_dim = {head_dim},");
            let _ = writeln!(out, "        d_state = {d_state},");
            let _ = writeln!(out, "        state = {state_enc},");
            out.push_str("    );\n");
        }
        KernelBody::RopeQkNormKvWrite {
            head_dim,
            num_q_heads,
            num_kv_heads,
            rot_dim,
            rope_theta,
            one_plus_weight,
            qk_norm,
            kv_enc,
        } => {
            out.push_str("    op rope_qknorm_kv_write(\n");
            let _ = writeln!(out, "        head_dim = {head_dim},");
            let _ = writeln!(out, "        q_heads = {num_q_heads},");
            let _ = writeln!(out, "        kv_heads = {num_kv_heads},");
            let _ = writeln!(out, "        rot_dim = {rot_dim},");
            let _ = writeln!(out, "        rope_theta = {},", format_f32(*rope_theta));
            let _ = writeln!(out, "        one_plus_weight = {one_plus_weight},");
            let _ = writeln!(out, "        qk_norm = {qk_norm},");
            let _ = writeln!(out, "        kv = {kv_enc},");
            out.push_str("    );\n");
        }
        KernelBody::CrossEntropyLoss {
            vocab_size,
            act_enc,
            backward,
        } => {
            out.push_str("    op cross_entropy_loss(\n");
            let _ = writeln!(out, "        vocab_size = {vocab_size},");
            let _ = writeln!(out, "        act = {act_enc},");
            let _ = writeln!(out, "        backward = {backward},");
            out.push_str("    );\n");
        }
        KernelBody::RmsNormBwd {
            hidden,
            eps,
            one_plus_weight,
            act_enc,
        } => {
            out.push_str("    op rms_norm_bwd(\n");
            let _ = writeln!(out, "        hidden = {hidden},");
            let _ = writeln!(out, "        eps = {},", format_f32(*eps));
            let _ = writeln!(out, "        one_plus_weight = {one_plus_weight},");
            let _ = writeln!(out, "        act = {act_enc},");
            out.push_str("    );\n");
        }
        KernelBody::SiluMulBwd { hidden, act_enc } => {
            out.push_str("    op silu_mul_bwd(\n");
            let _ = writeln!(out, "        hidden = {hidden},");
            let _ = writeln!(out, "        act = {act_enc},");
            out.push_str("    );\n");
        }
        KernelBody::RopeBwd {
            head_dim,
            num_q_heads,
            num_kv_heads,
            rot_dim,
            rope_theta,
            act_enc,
        } => {
            out.push_str("    op rope_bwd(\n");
            let _ = writeln!(out, "        head_dim = {head_dim},");
            let _ = writeln!(out, "        q_heads = {num_q_heads},");
            let _ = writeln!(out, "        kv_heads = {num_kv_heads},");
            let _ = writeln!(out, "        rot_dim = {rot_dim},");
            let _ = writeln!(out, "        rope_theta = {},", format_f32(*rope_theta));
            let _ = writeln!(out, "        act = {act_enc},");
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
            out.push_str("    op attention_bwd(\n");
            let _ = writeln!(out, "        head_dim = {head_dim},");
            let _ = writeln!(out, "        q_heads = {num_q_heads},");
            let _ = writeln!(out, "        kv_heads = {num_kv_heads},");
            let _ = writeln!(out, "        causal = {causal},");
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
        KernelBody::AdamWStep {
            num_elems,
            lr,
            beta1,
            beta2,
            eps,
            weight_decay,
            param_enc,
            state_enc,
        } => {
            out.push_str("    op adamw_step(\n");
            let _ = writeln!(out, "        num_elems = {num_elems},");
            let _ = writeln!(out, "        lr = {},", format_f32(*lr));
            let _ = writeln!(out, "        beta1 = {},", format_f32(*beta1));
            let _ = writeln!(out, "        beta2 = {},", format_f32(*beta2));
            let _ = writeln!(out, "        eps = {},", format_f32(*eps));
            let _ = writeln!(out, "        weight_decay = {},", format_f32(*weight_decay));
            let _ = writeln!(out, "        param = {param_enc},");
            let _ = writeln!(out, "        state = {state_enc},");
            out.push_str("    );\n");
        }
        KernelBody::FusedElementwise {
            num_inputs,
            steps,
            output_steps,
            act_enc,
        } => {
            out.push_str("    op fused_elementwise(\n");
            let _ = writeln!(out, "        num_inputs = {num_inputs},");
            let _ = writeln!(out, "        num_steps = {},", steps.len());
            let _ = writeln!(out, "        num_outputs = {},", output_steps.len());
            let _ = writeln!(out, "        act = {act_enc},");
            out.push_str("    );\n");
        }
        KernelBody::EmbedLookup {
            vocab_size,
            hidden,
            weight_enc,
            out_enc,
        } => {
            out.push_str("    op embed_lookup(\n");
            let _ = writeln!(out, "        vocab_size = {vocab_size},");
            let _ = writeln!(out, "        hidden = {hidden},");
            let _ = writeln!(out, "        weight = {weight_enc},");
            let _ = writeln!(out, "        out = {out_enc},");
            out.push_str("    );\n");
        }
        KernelBody::EmbedBwd {
            vocab_size,
            hidden,
            act_enc,
        } => {
            out.push_str("    op embed_bwd(\n");
            let _ = writeln!(out, "        vocab_size = {vocab_size},");
            let _ = writeln!(out, "        hidden = {hidden},");
            let _ = writeln!(out, "        act = {act_enc},");
            out.push_str("    );\n");
        }
        KernelBody::GradClipNorm {
            num_elems,
            max_norm,
            act_enc,
        } => {
            out.push_str("    op grad_clip_norm(\n");
            let _ = writeln!(out, "        num_elems = {num_elems},");
            let _ = writeln!(out, "        max_norm = {},", format_f32(*max_norm));
            let _ = writeln!(out, "        act = {act_enc},");
            out.push_str("    );\n");
        }
        KernelBody::LayerNorm {
            hidden,
            eps,
            has_bias,
            act_enc,
        } => {
            out.push_str("    op layer_norm(\n");
            let _ = writeln!(out, "        hidden = {hidden},");
            let _ = writeln!(out, "        eps = {},", format_f32(*eps));
            let _ = writeln!(out, "        has_bias = {has_bias},");
            let _ = writeln!(out, "        act = {act_enc},");
            out.push_str("    );\n");
        }
        KernelBody::LayerNormBwd {
            hidden,
            eps,
            has_bias,
            act_enc,
        } => {
            out.push_str("    op layer_norm_bwd(\n");
            let _ = writeln!(out, "        hidden = {hidden},");
            let _ = writeln!(out, "        eps = {},", format_f32(*eps));
            let _ = writeln!(out, "        has_bias = {has_bias},");
            let _ = writeln!(out, "        act = {act_enc},");
            out.push_str("    );\n");
        }
        KernelBody::Softmax {
            cols,
            act_enc,
            backward,
        } => {
            out.push_str("    op softmax(\n");
            let _ = writeln!(out, "        cols = {cols},");
            let _ = writeln!(out, "        act = {act_enc},");
            if *backward {
                out.push_str("        backward = true,\n");
            }
            out.push_str("    );\n");
        }
        KernelBody::QuantizeMxfp8 { cols, act_enc } => {
            out.push_str("    op quantize_mxfp8(\n");
            let _ = writeln!(out, "        cols = {cols},");
            let _ = writeln!(out, "        act = {act_enc},");
            out.push_str("    );\n");
        }
        KernelBody::HyperConnectionsMix {
            hidden,
            streams,
            is_down,
            eps,
            act_enc,
            inject_mode,
        } => {
            out.push_str("    op hyper_connections(\n");
            let _ = writeln!(out, "        hidden = {hidden},");
            let _ = writeln!(out, "        streams = {streams},");
            match inject_mode {
                crate::dsl::HcInjectMode::None => {
                    let _ = writeln!(
                        out,
                        "        direction = {},",
                        if *is_down { "down" } else { "up" }
                    );
                    if !*is_down {
                        let _ = writeln!(out, "        eps = {eps:?},");
                    }
                }
                crate::dsl::HcInjectMode::Inject => {
                    out.push_str("        mode = inject,\n");
                }
                crate::dsl::HcInjectMode::InjectRmsNorm1p => {
                    out.push_str("        mode = inject_rms_norm,\n");
                    let _ = writeln!(out, "        eps = {eps:?},");
                }
            }
            let _ = writeln!(out, "        act = {act_enc},");
            out.push_str("    );\n");
        }
        KernelBody::PleGatherAdd { hidden, act_enc } => {
            out.push_str("    op ple_gather_add(\n");
            let _ = writeln!(out, "        hidden = {hidden},");
            let _ = writeln!(out, "        act = {act_enc},");
            out.push_str("    );\n");
        }
        KernelBody::MoeRouter {
            num_experts,
            top_k,
            sigmoid_bias,
        } => {
            out.push_str("    op moe_router(\n");
            let _ = writeln!(out, "        num_experts = {num_experts},");
            let _ = writeln!(out, "        top_k = {top_k},");
            if *sigmoid_bias {
                out.push_str("        sigmoid_bias = true,\n");
            }
            out.push_str("    );\n");
        }
        KernelBody::ArgmaxPartials { block_threads } => {
            out.push_str("    op argmax_partials(\n");
            let _ = writeln!(out, "        block_threads = {block_threads},");
            out.push_str("    );\n");
        }
        KernelBody::H256QuantB256f { cols, act_enc } => {
            out.push_str("    op h256_quant_b256f(\n");
            let _ = writeln!(out, "        cols = {cols},");
            let _ = writeln!(out, "        act = {act_enc},");
            out.push_str("    );\n");
        }
        KernelBody::Hint4XlGemm {
            m,
            n,
            k,
            per_row,
            out_enc,
        } => {
            out.push_str("    op hint4xl_gemm(\n");
            let _ = writeln!(out, "        m = {m},");
            let _ = writeln!(out, "        n = {n},");
            let _ = writeln!(out, "        k = {k},");
            let _ = writeln!(out, "        per_row = {per_row},");
            let _ = writeln!(out, "        out = {out_enc},");
            out.push_str("    );\n");
        }
        KernelBody::Hint4XlMoe {
            hidden,
            intermediate,
            top_k,
            is_down,
            out_enc,
        } => {
            out.push_str("    op hint4xl_moe(\n");
            let _ = writeln!(out, "        hidden = {hidden},");
            let _ = writeln!(out, "        intermediate = {intermediate},");
            let _ = writeln!(out, "        top_k = {top_k},");
            let _ = writeln!(
                out,
                "        stage = {},",
                if *is_down { "down_combine" } else { "gate_up" }
            );
            let _ = writeln!(out, "        out = {out_enc},");
            out.push_str("    );\n");
        }
        KernelBody::TileProgram(_) => unreachable!("TileProgram body handled separately"),
        KernelBody::ScalarKernel(_) => unreachable!("ScalarKernel body handled separately"),
        KernelBody::Contract(_) => unreachable!("Contract body handled separately"),
        KernelBody::TiledGemmDesc(_) => unreachable!("TiledGemmDesc body handled separately"),
        KernelBody::Scan(_) => unreachable!("Scan body handled separately"),
        KernelBody::AttentionDesc(_) => unreachable!("AttentionDesc body handled separately"),
        KernelBody::DflashDesc(_) => unreachable!("DflashDesc body handled separately"),
        KernelBody::UtilityDesc(_) => unreachable!("UtilityDesc body handled separately"),
        KernelBody::MoeDesc(_) => unreachable!("MoeDesc body handled separately"),
        KernelBody::Custom(_) => unreachable!("Custom body handled separately"),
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

#[expect(
    clippy::too_many_lines,
    reason = "Formats fallback op and all four backend InlineTarget variants in canonical .lam syntax."
)]
fn write_intrinsics(out: &mut String, custom: &CustomKernelOp) {
    if let Some(fallback) = &custom.fallback_op {
        let mut fb = String::new();
        write_op_decl(&mut fb, fallback);
        if let Some(rest) = fb.strip_prefix("    op ") {
            out.push('\n');
            out.push_str("    fallback op ");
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
        match target {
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
                let _ = writeln!(out, "    intrinsic cuda({}) {{", opts.join(", "));
                write_intrinsic_code_members(out, helper_code, body_code);
                out.push_str("    }\n");
            }
            InlineTarget::MetalMsl {
                helper_code,
                body_code,
                source_loc: _,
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

fn write_tile_program_header(out: &mut String, name: &str, tp: &TileProgramSpec) {
    if tp.params.is_empty() {
        let _ = writeln!(out, "kernel {name}() {{");
        return;
    }
    let _ = writeln!(out, "kernel {name}(");
    write_tile_params(out, &tp.params);
    out.push_str(") {\n");
}

fn write_scalar_kernel_header(out: &mut String, name: &str, sk: &crate::dsl::ScalarKernelSpec) {
    if sk.params.is_empty() {
        let _ = writeln!(out, "kernel {name}() {{");
        return;
    }
    let _ = writeln!(out, "kernel {name}(");
    write_tile_params(out, &sk.params);
    out.push_str(") {\n");
}

fn format_scalar_bound(bound: &crate::dsl::ScalarBound) -> String {
    match bound {
        crate::dsl::ScalarBound::Param(name) => name.clone(),
        crate::dsl::ScalarBound::Lit(n) => format!("{n}"),
        crate::dsl::ScalarBound::Expr(expr) => format_scalar_expr(expr, 0),
        crate::dsl::ScalarBound::GridX => "grid_rows".to_owned(),
        crate::dsl::ScalarBound::GridY => "grid_groups".to_owned(),
    }
}

fn format_scalar_index(idx: &crate::dsl::ScalarIndex) -> String {
    match idx {
        crate::dsl::ScalarIndex::Idx1(e) => format_scalar_expr(e, 0),
        crate::dsl::ScalarIndex::Idx2(r, c) => {
            format!("{}, {}", format_scalar_expr(r, 0), format_scalar_expr(c, 0))
        }
    }
}

fn format_scalar_expr(expr: &crate::dsl::ScalarExpr, parent_prec: u8) -> String {
    use crate::dsl::{ScalarBinaryOp, ScalarExpr, ScalarUnaryOp};
    match expr {
        ScalarExpr::Float(v) => format_f64_lit(*v),
        ScalarExpr::Int(v) => format!("{v}"),
        ScalarExpr::Bool(b) => if *b { "true" } else { "false" }.to_owned(),
        ScalarExpr::Var(name) => name.clone(),
        ScalarExpr::Load { buf, index } => format!("{buf}[{}]", format_scalar_index(index)),
        ScalarExpr::Unary { op, expr: inner } => {
            if let Some(fn_name) = op.fn_name() {
                format!("{fn_name}({})", format_scalar_expr(inner, 0))
            } else {
                match op {
                    ScalarUnaryOp::RoundToBf16 => {
                        format!("round_to(bf16, {})", format_scalar_expr(inner, 0))
                    }
                    ScalarUnaryOp::RoundToF16 => {
                        format!("round_to(f16, {})", format_scalar_expr(inner, 0))
                    }
                    ScalarUnaryOp::Neg | ScalarUnaryOp::Not => {
                        let prefix = if *op == ScalarUnaryOp::Neg { "-" } else { "!" };
                        let inner_s = format_scalar_expr(inner, 10);
                        let s = format!("{prefix}{inner_s}");
                        if parent_prec > 10 {
                            format!("({s})")
                        } else {
                            s
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
        ScalarExpr::Binary { op, lhs, rhs } => {
            if let Some(tok) = op.infix_token() {
                let prec = op.precedence();
                let left_s = format_scalar_expr(lhs, prec);
                // Non-associative / right-tight operators (`-`, `/`, `%`, shifts, comparisons) parenthesize equal-precedence RHS.
                let right_prec = match op {
                    ScalarBinaryOp::Sub
                    | ScalarBinaryOp::Div
                    | ScalarBinaryOp::Rem
                    | ScalarBinaryOp::Shl
                    | ScalarBinaryOp::Shr
                    | ScalarBinaryOp::Eq
                    | ScalarBinaryOp::Ne
                    | ScalarBinaryOp::Lt
                    | ScalarBinaryOp::Le
                    | ScalarBinaryOp::Gt
                    | ScalarBinaryOp::Ge => prec + 1,
                    _ => prec,
                };
                let right_s = format_scalar_expr(rhs, right_prec);
                let s = format!("{left_s} {tok} {right_s}");
                if prec < parent_prec {
                    format!("({s})")
                } else {
                    s
                }
            } else {
                let fn_name = match op {
                    ScalarBinaryOp::Max => "max",
                    ScalarBinaryOp::Min => "min",
                    ScalarBinaryOp::Pow => "pow",
                    _ => unreachable!(),
                };
                format!(
                    "{fn_name}({}, {})",
                    format_scalar_expr(lhs, 0),
                    format_scalar_expr(rhs, 0)
                )
            }
        }
        ScalarExpr::Clamp { x, lo, hi } => format!(
            "clamp({}, {}, {})",
            format_scalar_expr(x, 0),
            format_scalar_expr(lo, 0),
            format_scalar_expr(hi, 0)
        ),
        ScalarExpr::Fma { a, b, c } => format!(
            "fma({}, {}, {})",
            format_scalar_expr(a, 0),
            format_scalar_expr(b, 0),
            format_scalar_expr(c, 0)
        ),
        ScalarExpr::Select {
            cond,
            then_val,
            else_val,
        } => format!(
            "select({}, {}, {})",
            format_scalar_expr(cond, 0),
            format_scalar_expr(then_val, 0),
            format_scalar_expr(else_val, 0)
        ),
        ScalarExpr::Reduce { op, expr: inner } => {
            format!("{}({})", op.fn_name(), format_scalar_expr(inner, 0))
        }
    }
}

fn write_scalar_stmts(out: &mut String, stmts: &[crate::dsl::ScalarStmt], indent: &str) {
    use crate::dsl::ScalarStmt;
    for stmt in stmts {
        match stmt {
            ScalarStmt::Let { name, expr } => {
                let _ = writeln!(out, "{indent}let {name} = {};", format_scalar_expr(expr, 0));
            }
            ScalarStmt::LetMut { name, expr } => {
                let _ = writeln!(
                    out,
                    "{indent}let mut {name} = {};",
                    format_scalar_expr(expr, 0)
                );
            }
            ScalarStmt::Assign { name, expr } => {
                let _ = writeln!(out, "{indent}{name} = {};", format_scalar_expr(expr, 0));
            }
            ScalarStmt::Store { buf, index, value } => {
                let _ = writeln!(
                    out,
                    "{indent}{buf}[{}] = {};",
                    format_scalar_index(index),
                    format_scalar_expr(value, 0)
                );
            }
            ScalarStmt::If {
                cond,
                then_stmts,
                else_stmts,
            } => {
                let _ = writeln!(out, "{indent}if {} {{", format_scalar_expr(cond, 0));
                let inner = format!("{indent}    ");
                write_scalar_stmts(out, then_stmts, &inner);
                if else_stmts.is_empty() {
                    let _ = writeln!(out, "{indent}}}");
                } else if let [ScalarStmt::If { .. }] = else_stmts.as_slice() {
                    let mut tmp = String::new();
                    write_scalar_stmts(&mut tmp, else_stmts, indent);
                    let trimmed = tmp.strip_prefix(indent).unwrap_or(&tmp);
                    let _ = write!(out, "{indent}}} else {trimmed}");
                } else {
                    let _ = writeln!(out, "{indent}}} else {{");
                    write_scalar_stmts(out, else_stmts, &inner);
                    let _ = writeln!(out, "{indent}}}");
                }
            }
            ScalarStmt::Once { body } => {
                let _ = writeln!(out, "{indent}once {{");
                let inner = format!("{indent}    ");
                write_scalar_stmts(out, body, &inner);
                let _ = writeln!(out, "{indent}}}");
            }
            ScalarStmt::For { var, bound, body } => {
                let _ = writeln!(
                    out,
                    "{indent}for {var} in 0..{} {{",
                    format_scalar_bound(bound)
                );
                let inner = format!("{indent}    ");
                write_scalar_stmts(out, body, &inner);
                let _ = writeln!(out, "{indent}}}");
            }
        }
    }
}

fn write_scalar_kernel_body(out: &mut String, sk: &crate::dsl::ScalarKernelSpec) {
    match &sk.domain {
        crate::dsl::ScalarDomain::Map { var, bound } => {
            let _ = writeln!(out, "    map {var} in 0..{} {{", format_scalar_bound(bound));
        }
        crate::dsl::ScalarDomain::ReduceRows {
            group_var,
            groups_bound,
            row_var,
            rows_bound,
            col_var,
            cols_bound,
        } => {
            if let (Some(gv), Some(gb)) = (group_var, groups_bound) {
                let _ = writeln!(
                    out,
                    "    reduce_rows {gv} in 0..{}, {row_var} in 0..{}, {col_var} in 0..{} {{",
                    format_scalar_bound(gb),
                    format_scalar_bound(rows_bound),
                    format_scalar_bound(cols_bound)
                );
            } else {
                let _ = writeln!(
                    out,
                    "    reduce_rows {row_var} in 0..{}, {col_var} in 0..{} {{",
                    format_scalar_bound(rows_bound),
                    format_scalar_bound(cols_bound)
                );
            }
        }
    }
    write_scalar_stmts(out, &sk.stmts, "        ");
    out.push_str("    }\n");
}

fn write_contract_header(out: &mut String, name: &str, contract: &ContractSpec) {
    if contract.extra_params.is_empty() {
        let _ = writeln!(out, "kernel {name} {{");
        return;
    }
    let _ = writeln!(out, "kernel {name}(");
    write_tile_params(out, &contract.extra_params);
    out.push_str(") {\n");
}

fn write_tile_params(out: &mut String, params: &[TileParam]) {
    for p in params {
        match p {
            TileParam::Buffer {
                name,
                role,
                encoding,
                read_only,
                layout,
                shape,
            } => {
                let spec = KernelArgSpec {
                    name: name.clone(),
                    role: *role,
                    encoding: *encoding,
                    layout: *layout,
                    read_only: *read_only,
                    shape: shape.clone(),
                };
                write_arg_spec(out, &spec);
            }
            TileParam::Scalar { name, encoding } => {
                let _ = writeln!(
                    out,
                    "    param {name}: {},",
                    format_tile_scalar_enc(*encoding)
                );
            }
        }
    }
}

fn write_contract_body(out: &mut String, contract: &ContractSpec) {
    let _ = writeln!(out, "    contract {}(", contract.geometry.keyword());
    match contract.geometry {
        ContractGeometry::DenseGemv { m, k } => {
            let _ = writeln!(out, "        m = {m},");
            let _ = writeln!(out, "        k = {k},");
        }
        ContractGeometry::GroupedMoeGateUp {
            hidden,
            intermediate,
            top_k,
        }
        | ContractGeometry::GroupedMoeDownCombine {
            hidden,
            intermediate,
            top_k,
        } => {
            let _ = writeln!(out, "        hidden = {hidden},");
            let _ = writeln!(out, "        intermediate = {intermediate},");
            let _ = writeln!(out, "        top_k = {top_k},");
        }
        ContractGeometry::GroupedMoeAbsVqW1 {
            hidden,
            intermediate,
            top_k,
            variant,
        }
        | ContractGeometry::GroupedMoeAbsVqW2Combine {
            hidden,
            intermediate,
            top_k,
            variant,
        } => {
            let _ = writeln!(out, "        hidden = {hidden},");
            let _ = writeln!(out, "        intermediate = {intermediate},");
            let _ = writeln!(out, "        top_k = {top_k},");
            let _ = writeln!(out, "        variant = {},", variant.keyword());
        }
        ContractGeometry::TiledGemm { m, n, k } => {
            let _ = writeln!(out, "        m = {m},");
            let _ = writeln!(out, "        n = {n},");
            let _ = writeln!(out, "        k = {k},");
        }
        ContractGeometry::Conv2d {
            in_ch,
            out_ch,
            in_h,
            in_w,
            kernel_h,
            kernel_w,
            stride,
            pad,
            packed_weights,
        } => {
            let _ = writeln!(out, "        in_ch = {in_ch},");
            let _ = writeln!(out, "        out_ch = {out_ch},");
            let _ = writeln!(out, "        in_h = {in_h},");
            let _ = writeln!(out, "        in_w = {in_w},");
            let _ = writeln!(out, "        kernel_h = {kernel_h},");
            let _ = writeln!(out, "        kernel_w = {kernel_w},");
            let _ = writeln!(out, "        stride = {stride},");
            let _ = writeln!(out, "        pad = {pad},");
            if packed_weights {
                let _ = writeln!(out, "        packed_weights = true,");
            }
        }
    }
    if !matches!(
        contract.geometry,
        ContractGeometry::GroupedMoeAbsVqW1 { .. }
            | ContractGeometry::GroupedMoeAbsVqW2Combine { .. }
    ) {
        let _ = writeln!(out, "        weight = {},", contract.weight_enc);
    }
    let _ = writeln!(out, "        act = {},", contract.act_enc);
    let _ = writeln!(out, "        out = {},", contract.out_enc);
    if let Some(re) = contract.round_expert {
        let _ = writeln!(out, "        round_expert = {re},");
    }
    if let Some(epi) = &contract.epilogue {
        out.push_str("    ) {\n");
        out.push_str("        epilogue {\n");
        let _ = writeln!(out, "            {}", format_tile_expr(epi, 0));
        out.push_str("        }\n");
        out.push_str("    }\n");
    } else {
        out.push_str("    );\n");
    }
}

fn write_params_header(out: &mut String, name: &str, params: &[TileParam]) {
    if params.is_empty() {
        let _ = writeln!(out, "kernel {name} {{");
    } else {
        let _ = writeln!(out, "kernel {name}(");
        for param in params {
            match param {
                TileParam::Buffer {
                    name,
                    role,
                    encoding,
                    read_only,
                    layout,
                    shape,
                } => {
                    let spec = KernelArgSpec {
                        name: name.clone(),
                        role: *role,
                        encoding: *encoding,
                        layout: *layout,
                        read_only: *read_only,
                        shape: shape.clone(),
                    };
                    write_arg_spec(out, &spec);
                }
                TileParam::Scalar { name, encoding } => {
                    let _ = writeln!(
                        out,
                        "    param {name}: {},",
                        format_tile_scalar_enc(*encoding)
                    );
                }
            }
        }
        out.push_str(") {\n");
    }
}

fn write_tiled_gemm_desc_body(out: &mut String, gemm: &TiledGemmSpec) {
    out.push_str("    tiled_gemm(\n");
    let _ = writeln!(out, "        m = {},", gemm.m);
    let _ = writeln!(out, "        n = {},", gemm.n);
    let _ = writeln!(out, "        k = {},", gemm.k);
    let _ = writeln!(
        out,
        "        tile = ({}, {}, {}),",
        gemm.bm, gemm.bn, gemm.bk
    );
    let _ = writeln!(out, "        weight = {},", gemm.weight_enc);
    let _ = writeln!(out, "        act = {},", gemm.act_enc);
    let _ = writeln!(out, "        out = {},", gemm.out_enc);
    if gemm.stages != 2 {
        let _ = writeln!(out, "        stages = {},", gemm.stages);
    }
    if gemm.swizzle != TiledGemmSwizzle::Xor128B {
        let _ = writeln!(out, "        swizzle = {},", gemm.swizzle.keyword());
    }
    if gemm.output_fusion != OutputFusion::Single {
        let _ = writeln!(out, "        fusion = {},", gemm.output_fusion.keyword());
    }
    if gemm.trans_a {
        out.push_str("        trans_a = true,\n");
    }
    if !gemm.trans_b {
        out.push_str("        trans_b = false,\n");
    }
    if gemm.accumulate {
        out.push_str("        accumulate = true,\n");
    }
    if gemm.interleaved_scales {
        out.push_str("        interleaved_scales = true,\n");
    }
    if gemm.scalar_outer_scale {
        out.push_str("        scalar_outer_scale = true,\n");
    }
    if gemm.u32_dims {
        out.push_str("        u32_dims = true,\n");
    }
    if gemm.strided_io {
        out.push_str("        strided_io = true,\n");
    }
    if let Some(epi) = &gemm.epilogue {
        out.push_str("    ) {\n");
        out.push_str("        epilogue {\n");
        let _ = writeln!(out, "            {}", format_tile_expr(epi, 0));
        out.push_str("        }\n");
        out.push_str("    }\n");
    } else {
        out.push_str("    );\n");
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Prints all canonical ScanSpec execution modes, optional fields, and epilogue block."
)]
fn write_scan_body(out: &mut String, scan: &ScanSpec) {
    let _ = writeln!(out, "    scan {}(", scan.kind.keyword());
    match scan.mode {
        ScanExecMode::Sequential => {}
        ScanExecMode::Parallel { rows_per_block } => {
            let _ = writeln!(out, "        mode = parallel({rows_per_block}),");
        }
        ScanExecMode::UpdateStateOnly => {
            out.push_str("        mode = update_state,\n");
        }
        ScanExecMode::VerifyHistory => {
            out.push_str("        mode = verify_history,\n");
        }
        ScanExecMode::BatchIndirect { batch_on_y } => {
            let axis = if batch_on_y { "y" } else { "x" };
            let _ = writeln!(out, "        mode = batch_indirect({axis}),");
        }
        ScanExecMode::BatchVerifyIndirect { batch_on_y } => {
            let axis = if batch_on_y { "y" } else { "x" };
            let _ = writeln!(out, "        mode = batch_verify_indirect({axis}),");
        }
        ScanExecMode::InPlaceSnapshots => {
            out.push_str("        mode = in_place_snapshots,\n");
        }
        ScanExecMode::VerifyRecord => {
            out.push_str("        mode = verify_record,\n");
        }
        ScanExecMode::CommitReplay => {
            out.push_str("        mode = commit_replay,\n");
        }
        ScanExecMode::CommitReplayBatch => {
            out.push_str("        mode = commit_replay_batch,\n");
        }
        ScanExecMode::CommitReplayMultiSlot => {
            out.push_str("        mode = commit_replay_multi_slot,\n");
        }
    }
    if scan.kind == ScanKind::CausalConv1d {
        let _ = writeln!(out, "        kernel_size = {},", scan.kernel_size);
        if scan.dilation != 1 {
            let _ = writeln!(out, "        dilation = {},", scan.dilation);
        }
    }
    if scan.state_enc != QuantEncoding::F32 {
        let _ = writeln!(out, "        state_enc = {},", scan.state_enc);
    }
    if scan.householder_rank != 1 {
        let _ = writeln!(out, "        householder_rank = {},", scan.householder_rank);
    }
    if scan.nominal_channels != 2048 {
        let _ = writeln!(out, "        nominal_channels = {},", scan.nominal_channels);
    }
    if scan.nominal_rows != 1 {
        let _ = writeln!(out, "        nominal_rows = {},", scan.nominal_rows);
    }
    let _ = writeln!(out, "        channels = {},", scan.channels_param);
    if let Some(ref r) = scan.rows_param {
        let _ = writeln!(out, "        rows = {r},");
    }
    if let Some(ref b) = scan.batch_param {
        let _ = writeln!(out, "        batch = {b},");
    }
    if let Some(ref w) = scan.window_param {
        let _ = writeln!(out, "        window = {w},");
    }
    if let Some(ref s) = scan.input_stride_param {
        let _ = writeln!(out, "        input_stride = {s},");
    }
    if let Some(ref ss) = scan.save_snapshots_param {
        let _ = writeln!(out, "        save_snapshots = {ss},");
    }
    let _ = writeln!(out, "        input = {},", scan.input_buf);
    if let Some(ref w) = scan.weight_buf {
        let _ = writeln!(out, "        weight = {w},");
    }
    if let Some(ref d) = scan.decay_buf {
        let _ = writeln!(out, "        decay = {d},");
    }
    if let Some(ref s) = scan.state_buf {
        let _ = writeln!(out, "        state = {s},");
    }
    if let Some(ref o) = scan.output_buf {
        let _ = writeln!(out, "        output = {o},");
    }
    if let Some(ref h) = scan.hist_buf {
        let _ = writeln!(out, "        hist = {h},");
    }
    if let Some(ref p) = scan.ptrs_buf {
        let _ = writeln!(out, "        ptrs = {p},");
    }
    if let Some(ref sl) = scan.slot_ids_buf {
        let _ = writeln!(out, "        slot_ids = {sl},");
    }
    if let Some(ref bp) = scan.branch_parent_buf {
        let _ = writeln!(out, "        branch_parent = {bp},");
    }
    if let Some(epi) = &scan.epilogue {
        out.push_str("    ) {\n");
        out.push_str("        epilogue {\n");
        let _ = writeln!(out, "            {}", format_tile_expr(epi, 0));
        out.push_str("        }\n");
        out.push_str("    }\n");
    } else {
        out.push_str("    );\n");
    }
}

fn write_attention_desc_body(out: &mut String, attn: &AttentionSpec) {
    out.push_str("    attention_desc(\n");
    let _ = writeln!(out, "        op = {},", attn.op.keyword());
    let _ = writeln!(out, "        kv_enc = {},", attn.kv_enc);
    if attn.pos_enc != PosEncKind::None {
        let _ = writeln!(out, "        pos_enc = {},", attn.pos_enc.keyword());
    }
    if attn.mask != AttentionMaskKind::Causal {
        let _ = writeln!(out, "        mask = {},", attn.mask.keyword());
    }
    if attn.qk_norm != QkNormKind::None {
        let _ = writeln!(out, "        qk_norm = {},", attn.qk_norm.keyword());
    }
    if attn.output_gate != OutputGateKind::None {
        let _ = writeln!(out, "        output_gate = {},", attn.output_gate.keyword());
    }
    if attn.batch_mode != AttentionBatchMode::SingleSlot {
        let _ = writeln!(out, "        batch_mode = {},", attn.batch_mode.keyword());
    }
    if attn.head_dim != 128 {
        let _ = writeln!(out, "        head_dim = {},", attn.head_dim);
    }
    if attn.num_q_heads != 32 {
        let _ = writeln!(out, "        num_q_heads = {},", attn.num_q_heads);
    }
    if attn.num_kv_heads != 2 {
        let _ = writeln!(out, "        num_kv_heads = {},", attn.num_kv_heads);
    }
    if attn.num_splits != 1 {
        let _ = writeln!(out, "        num_splits = {},", attn.num_splits);
    }
    out.push_str("    );\n");
}

fn write_dflash_desc_body(out: &mut String, dflash: &DflashSpec) {
    out.push_str("    dflash_desc(\n");
    let _ = writeln!(out, "        op = {},", dflash.op.keyword());
    if dflash.act_enc != QuantEncoding::Bf16 {
        let _ = writeln!(out, "        act_enc = {},", dflash.act_enc);
    }
    if dflash.logits_enc != QuantEncoding::F32 {
        let _ = writeln!(out, "        logits_enc = {},", dflash.logits_enc);
    }
    if dflash.num_taps != 5 {
        let _ = writeln!(out, "        num_taps = {},", dflash.num_taps);
    }
    if dflash.max_top_k != 16 {
        let _ = writeln!(out, "        max_top_k = {},", dflash.max_top_k);
    }
    out.push_str("    );\n");
}

fn write_utility_desc_body(out: &mut String, util: &UtilitySpec) {
    out.push_str("    utility_desc(\n");
    let _ = writeln!(out, "        op = {},", util.op.keyword());
    let default_in = match util.op {
        UtilityOp::Argmax | UtilityOp::MhcSinkhorn | UtilityOp::TopkF32I32 => QuantEncoding::F32,
        UtilityOp::EmbedQuant
        | UtilityOp::QuantNvfp4ToAbsvq4d256
        | UtilityOp::QuantNvfp4ToAbsvq4096
        | UtilityOp::QuantNvfp4ToAbsvq8d256
        | UtilityOp::QuantNvfp4ToAbsvq8d16 => QuantEncoding::Nvfp4,
        UtilityOp::QuantActNvfp4
        | UtilityOp::QuantActFp8E4m3
        | UtilityOp::QuantActInt8
        | UtilityOp::QuantPackNvfp4B16
        | UtilityOp::EmbedWideInit
        | UtilityOp::GemvFp8
        | UtilityOp::LinearInt8Dp4a
        | UtilityOp::Mamba2Conv1dSilu
        | UtilityOp::Mamba2SsdScan
        | UtilityOp::MambaRmsnormGated
        | UtilityOp::AttnResMix
        | UtilityOp::MhcMix
        | UtilityOp::Conv1dShort
        | UtilityOp::DeltaRuleStep
        | UtilityOp::MhcPre
        | UtilityOp::MhcPost
        | UtilityOp::GatedStreamInject
        | UtilityOp::GemmFp8B32Ue8m0
        | UtilityOp::GemvInt8RowwiseF32
        | UtilityOp::Fwht256Bf16ToF32
        | UtilityOp::Fwht256Bf16 => QuantEncoding::Bf16,
    };
    let default_out = match util.op {
        UtilityOp::EmbedQuant
        | UtilityOp::GemvFp8
        | UtilityOp::LinearInt8Dp4a
        | UtilityOp::Mamba2Conv1dSilu
        | UtilityOp::Mamba2SsdScan
        | UtilityOp::MambaRmsnormGated
        | UtilityOp::AttnResMix
        | UtilityOp::MhcMix
        | UtilityOp::Conv1dShort
        | UtilityOp::DeltaRuleStep
        | UtilityOp::MhcPre
        | UtilityOp::MhcPost
        | UtilityOp::GatedStreamInject
        | UtilityOp::GemmFp8B32Ue8m0
        | UtilityOp::Fwht256Bf16 => QuantEncoding::Bf16,
        UtilityOp::Argmax => QuantEncoding::U32,
        UtilityOp::TopkF32I32 => QuantEncoding::I32,
        UtilityOp::QuantActNvfp4
        | UtilityOp::QuantPackNvfp4B16
        | UtilityOp::QuantNvfp4ToAbsvq4d256
        | UtilityOp::QuantNvfp4ToAbsvq4096
        | UtilityOp::QuantNvfp4ToAbsvq8d256
        | UtilityOp::QuantNvfp4ToAbsvq8d16 => QuantEncoding::Nvfp4,
        UtilityOp::QuantActFp8E4m3 => QuantEncoding::Fp8E4m3,
        UtilityOp::QuantActInt8 => QuantEncoding::Int8,
        UtilityOp::EmbedWideInit
        | UtilityOp::MhcSinkhorn
        | UtilityOp::GemvInt8RowwiseF32
        | UtilityOp::Fwht256Bf16ToF32 => QuantEncoding::F32,
    };
    if util.in_enc != default_in {
        let _ = writeln!(out, "        in_enc = {},", util.in_enc);
    }
    if util.out_enc != default_out {
        let _ = writeln!(out, "        out_enc = {},", util.out_enc);
    }
    out.push_str("    );\n");
}

fn write_moe_desc_body(out: &mut String, moe: &MoeSpec) {
    out.push_str("    moe_desc(\n");
    let _ = writeln!(out, "        op = {},", moe.op.keyword());
    if moe.op == MoeOp::RouterTopK {
        if moe.router_mode != MoeRouterMode::SigmoidBias {
            let _ = writeln!(out, "        router = {},", moe.router_mode.keyword());
        }
    } else if moe.weight_enc != MoeWeightEnc::Bf16 {
        let _ = writeln!(out, "        weight = {},", moe.weight_enc.keyword());
    }
    if moe.activation != MoeActivation::None {
        let _ = writeln!(out, "        activation = {},", moe.activation.keyword());
    }
    if moe.act_enc != QuantEncoding::Bf16 {
        let _ = writeln!(out, "        act = {},", moe.act_enc);
    }
    if moe.out_enc != QuantEncoding::Bf16 {
        let _ = writeln!(out, "        out = {},", moe.out_enc);
    }
    if moe.num_experts != 512 {
        let _ = writeln!(out, "        num_experts = {},", moe.num_experts);
    }
    if moe.top_k != 10 {
        let _ = writeln!(out, "        top_k = {},", moe.top_k);
    }
    if moe.hidden_dim != 768 {
        let _ = writeln!(out, "        hidden_dim = {},", moe.hidden_dim);
    }
    if moe.intermediate_dim != 4096 {
        let _ = writeln!(out, "        intermediate_dim = {},", moe.intermediate_dim);
    }
    if moe.batch_mode != MoeBatchMode::TokenParallel {
        let _ = writeln!(out, "        batch_mode = {},", moe.batch_mode.keyword());
    }
    out.push_str("    );\n");
}

const fn format_tile_scalar_enc(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::U32 => "u32",
        QuantEncoding::I64 => "i64",
        QuantEncoding::U64 => "u64",
        QuantEncoding::F32 => "f32",
        QuantEncoding::F64 => "f64",
        QuantEncoding::U8 => "u8",
        QuantEncoding::Int8 => "int8",
        QuantEncoding::U16 => "u16",
        _ => "i32",
    }
}

fn write_tile_program_body(out: &mut String, tp: &TileProgramSpec) {
    match &tp.domain {
        TileDomain::RowParallel { rows, width } => {
            let _ = writeln!(
                out,
                "    tile_program rows(rows = {}, width = {}) {{",
                format_tile_index(rows, 0),
                format_tile_index(width, 0)
            );
        }
        TileDomain::WarpRowParallel { rows, width } => {
            let _ = writeln!(
                out,
                "    tile_program warp_rows(rows = {}, width = {}) {{",
                format_tile_index(rows, 0),
                format_tile_index(width, 0)
            );
        }
        TileDomain::GroupRowParallel {
            rows,
            groups,
            group_width,
        } => {
            let _ = writeln!(
                out,
                "    tile_program group_rows(rows = {}, groups = {}, width = {}) {{",
                format_tile_index(rows, 0),
                format_tile_index(groups, 0),
                format_tile_index(group_width, 0)
            );
        }
        TileDomain::ElementParallel { count } => {
            let _ = writeln!(
                out,
                "    tile_program elements(count = {}) {{",
                format_tile_index(count, 0)
            );
        }
    }
    write_tile_stmts(out, &tp.stmts, "        ");
    out.push_str("    }\n");
}

#[expect(
    clippy::too_many_lines,
    reason = "Formats all TileStmt variants including integer locals, indirect pointer ops, conditionals, and loops."
)]
fn write_tile_stmts(out: &mut String, stmts: &[TileStmt], indent: &str) {
    for stmt in stmts {
        match stmt {
            TileStmt::Let {
                name,
                mutable,
                expr,
            } => {
                let mut_kw = if *mutable { "mut " } else { "" };
                let _ = writeln!(
                    out,
                    "{indent}let {mut_kw}{name} = {};",
                    format_tile_expr(expr, 0)
                );
            }
            TileStmt::Assign { name, expr, op } => {
                let op_str = match op {
                    TileStoreOp::Assign => "=",
                    TileStoreOp::AddAssign => "+=",
                };
                let _ = writeln!(
                    out,
                    "{indent}{name} {op_str} {};",
                    format_tile_expr(expr, 0)
                );
            }
            TileStmt::Store {
                buf,
                base,
                value,
                op,
            } => {
                let base_s = format_tile_index(base, 0);
                let val_s = format_tile_expr(value, 0);
                match op {
                    TileStoreOp::Assign => {
                        let _ = writeln!(out, "{indent}store_tile({buf}, {base_s}, {val_s});");
                    }
                    TileStoreOp::AddAssign => {
                        let _ = writeln!(out, "{indent}store_tile({buf}, {base_s}, {val_s}, +=);");
                    }
                }
            }
            TileStmt::StoreScalar {
                buf,
                index,
                value,
                op,
            } => {
                let idx_s = format_tile_index(index, 0);
                let val_s = format_tile_expr(value, 0);
                match op {
                    TileStoreOp::Assign => {
                        let _ = writeln!(out, "{indent}store_scalar({buf}, {idx_s}, {val_s});");
                    }
                    TileStoreOp::AddAssign => {
                        let _ = writeln!(out, "{indent}store_scalar({buf}, {idx_s}, {val_s}, +=);");
                    }
                }
            }
            TileStmt::LetInt {
                name,
                mutable,
                expr,
            } => {
                let mut_kw = if *mutable { "mut " } else { "" };
                let _ = writeln!(
                    out,
                    "{indent}let_int {mut_kw}{name} = {};",
                    format_tile_index(expr, 0)
                );
            }
            TileStmt::AssignInt { name, expr } => {
                let _ = writeln!(
                    out,
                    "{indent}set_int {name} = {};",
                    format_tile_index(expr, 0)
                );
            }
            TileStmt::StoreInt { buf, index, value } => {
                let _ = writeln!(
                    out,
                    "{indent}store_int({buf}, {}, {});",
                    format_tile_index(index, 0),
                    format_tile_index(value, 0)
                );
            }
            TileStmt::StorePtrInt {
                ptr,
                encoding,
                index,
                value,
            } => {
                let _ = writeln!(
                    out,
                    "{indent}store_ptr_int({encoding}, {}, {}, {});",
                    format_tile_index(ptr, 0),
                    format_tile_index(index, 0),
                    format_tile_index(value, 0)
                );
            }
            TileStmt::StorePtrTile {
                ptr,
                encoding,
                base,
                value,
                op,
            } => {
                let ptr_s = format_tile_index(ptr, 0);
                let base_s = format_tile_index(base, 0);
                let val_s = format_tile_expr(value, 0);
                match op {
                    TileStoreOp::Assign => {
                        let _ = writeln!(
                            out,
                            "{indent}store_ptr_tile({encoding}, {ptr_s}, {base_s}, {val_s});"
                        );
                    }
                    TileStoreOp::AddAssign => {
                        let _ = writeln!(
                            out,
                            "{indent}store_ptr_tile({encoding}, {ptr_s}, {base_s}, {val_s}, +=);"
                        );
                    }
                }
            }
            TileStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                write_tile_if(out, cond, then_body, else_body, indent, false);
            }
            TileStmt::Once { body } => {
                let _ = writeln!(out, "{indent}once {{");
                write_tile_stmts(out, body, &format!("{indent}    "));
                let _ = writeln!(out, "{indent}}}");
            }
            TileStmt::ForUnroll {
                var,
                start,
                bound,
                body,
            } => {
                let start_s = start
                    .as_ref()
                    .map_or_else(|| "0".to_owned(), |s| format_tile_index(s, 0));
                let _ = writeln!(
                    out,
                    "{indent}for {var} in {start_s}..{} {{",
                    format_tile_index(bound, 0)
                );
                write_tile_stmts(out, body, &format!("{indent}    "));
                let _ = writeln!(out, "{indent}}}");
            }
        }
    }
}

fn write_tile_if(
    out: &mut String,
    cond: &IndexCond,
    then_body: &[TileStmt],
    else_body: &[TileStmt],
    indent: &str,
    is_else_if: bool,
) {
    let prefix = if is_else_if { " else if " } else { "" };
    if is_else_if {
        let _ = writeln!(out, "{prefix}{} {{", format_tile_cond(cond, 0));
    } else {
        let _ = writeln!(out, "{indent}if {} {{", format_tile_cond(cond, 0));
    }
    write_tile_stmts(out, then_body, &format!("{indent}    "));
    if else_body.is_empty() {
        let _ = writeln!(out, "{indent}}}");
    } else if let [
        TileStmt::If {
            cond: next_cond,
            then_body: next_then,
            else_body: next_else,
        },
    ] = else_body
    {
        let _ = write!(out, "{indent}}}");
        write_tile_if(out, next_cond, next_then, next_else, indent, true);
    } else {
        let _ = writeln!(out, "{indent}}} else {{");
        write_tile_stmts(out, else_body, &format!("{indent}    "));
        let _ = writeln!(out, "{indent}}}");
    }
}

fn format_tile_cond(cond: &IndexCond, parent_prec: u8) -> String {
    let (prec, s) = match cond {
        IndexCond::NonNull(buf) => (3, format!("non_null({buf})")),
        IndexCond::Cmp { op, lhs, rhs } => (
            2,
            format!(
                "{} {} {}",
                format_tile_index(lhs, 0),
                op.as_str(),
                format_tile_index(rhs, 0)
            ),
        ),
        IndexCond::And(a, b) => (
            1,
            format!("{} && {}", format_tile_cond(a, 1), format_tile_cond(b, 1)),
        ),
        IndexCond::Or(a, b) => (
            0,
            format!("{} || {}", format_tile_cond(a, 0), format_tile_cond(b, 0)),
        ),
    };
    if prec < parent_prec {
        format!("({s})")
    } else {
        s
    }
}

fn format_tile_index(expr: &IndexExpr, parent_prec: u8) -> String {
    let (prec, s) = match expr {
        IndexExpr::Const(v) => (3, v.to_string()),
        IndexExpr::Param(n) | IndexExpr::LoopVar(n) => (3, n.clone()),
        IndexExpr::GridRows => (3, "grid_rows".to_owned()),
        IndexExpr::GridGroups => (3, "grid_groups".to_owned()),
        IndexExpr::Row => (3, "row".to_owned()),
        IndexExpr::Group => (3, "group".to_owned()),
        IndexExpr::Elem => (3, "elem".to_owned()),
        IndexExpr::LoadInt { buf, index } => (
            3,
            format!("load_idx({buf}, {})", format_tile_index(index, 0)),
        ),
        IndexExpr::LoadPtrInt {
            ptr,
            encoding,
            index,
        } => (
            3,
            format!(
                "load_ptr_idx({encoding}, {}, {})",
                format_tile_index(ptr, 0),
                format_tile_index(index, 0)
            ),
        ),
        IndexExpr::Select {
            cond,
            then_val,
            else_val,
        } => (
            3,
            format!(
                "select_idx({}, {}, {})",
                format_tile_cond(cond, 0),
                format_tile_index(then_val, 0),
                format_tile_index(else_val, 0)
            ),
        ),
        IndexExpr::Add(a, b) => (
            1,
            format!("{} + {}", format_tile_index(a, 1), format_tile_index(b, 1)),
        ),
        IndexExpr::Sub(a, b) => (
            1,
            format!("{} - {}", format_tile_index(a, 1), format_tile_index(b, 2)),
        ),
        IndexExpr::Mul(a, b) => (
            2,
            format!("{} * {}", format_tile_index(a, 2), format_tile_index(b, 2)),
        ),
        IndexExpr::Div(a, b) => (
            2,
            format!("{} / {}", format_tile_index(a, 2), format_tile_index(b, 3)),
        ),
        IndexExpr::Mod(a, b) => (
            2,
            format!("{} % {}", format_tile_index(a, 2), format_tile_index(b, 3)),
        ),
    };
    if prec < parent_prec {
        format!("({s})")
    } else {
        s
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Formats all TileExpr variants with minimal parenthesization for lossless round-trip."
)]
fn format_tile_expr(expr: &TileExpr, parent_prec: u8) -> String {
    let (prec, s) = match expr {
        TileExpr::LoadTile { buf, base } => (
            4,
            format!("load_tile({buf}, {})", format_tile_index(base, 0)),
        ),
        TileExpr::LoadPtrTile {
            ptr,
            encoding,
            base,
        } => (
            4,
            format!(
                "load_ptr_tile({encoding}, {}, {})",
                format_tile_index(ptr, 0),
                format_tile_index(base, 0)
            ),
        ),
        TileExpr::LoadScalar { buf, index } => (
            4,
            format!("load_scalar({buf}, {})", format_tile_index(index, 0)),
        ),
        TileExpr::LoadScalarOpt {
            buf,
            index,
            default,
        } => (
            4,
            format!(
                "load_scalar_or({buf}, {}, {})",
                format_tile_index(index, 0),
                format_tile_expr(default, 0)
            ),
        ),
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => (
            4,
            format!(
                "select({}, {}, {})",
                format_tile_expr(cond, 0),
                format_tile_expr(then_val, 0),
                format_tile_expr(else_val, 0)
            ),
        ),
        TileExpr::Param(n) | TileExpr::Var(n) => (4, n.clone()),
        TileExpr::ConstF32(v) => {
            let raw = format!("{v}");
            let lit = if raw.contains('.') || raw.contains('e') || raw.contains('E') {
                raw
            } else {
                format!("{raw}.0")
            };
            (4, lit)
        }
        TileExpr::ConstI32(v) => (4, v.to_string()),
        TileExpr::IndexAsF32(idx) => (4, format!("float_idx({})", format_tile_index(idx, 0))),
        TileExpr::Unary {
            op: TileUnaryOp::Neg,
            operand,
        } => (3, format!("-{}", format_tile_expr(operand, 3))),
        TileExpr::Unary {
            op: TileUnaryOp::RoundTo(enc),
            operand,
        } => (
            4,
            format!("round_to({enc}, {})", format_tile_expr(operand, 0)),
        ),
        TileExpr::Unary { op, operand } => {
            let fname = match op {
                TileUnaryOp::Abs => "abs",
                TileUnaryOp::Sqrt => "sqrt",
                TileUnaryOp::Rsqrt => "rsqrt",
                TileUnaryOp::Exp => "exp",
                TileUnaryOp::Sigmoid => "sigmoid",
                TileUnaryOp::Silu => "silu",
                TileUnaryOp::Tanh => "tanh",
                TileUnaryOp::GeluTanh => "gelu_tanh",
                TileUnaryOp::GeluErf => "gelu_erf",
                TileUnaryOp::Log => "log",
                TileUnaryOp::Relu2 => "relu2",
                TileUnaryOp::Sign => "sign",
                TileUnaryOp::Neg | TileUnaryOp::RoundTo(_) => unreachable!(),
            };
            (4, format!("{fname}({})", format_tile_expr(operand, 0)))
        }
        TileExpr::Binary {
            op: TileBinaryOp::Add,
            lhs,
            rhs,
        } => (
            1,
            format!(
                "{} + {}",
                format_tile_expr(lhs, 1),
                format_tile_expr(rhs, 1)
            ),
        ),
        TileExpr::Binary {
            op: TileBinaryOp::Sub,
            lhs,
            rhs,
        } => (
            1,
            format!(
                "{} - {}",
                format_tile_expr(lhs, 1),
                format_tile_expr(rhs, 2)
            ),
        ),
        TileExpr::Binary {
            op: TileBinaryOp::Mul,
            lhs,
            rhs,
        } => (
            2,
            format!(
                "{} * {}",
                format_tile_expr(lhs, 2),
                format_tile_expr(rhs, 2)
            ),
        ),
        TileExpr::Binary {
            op: TileBinaryOp::Div,
            lhs,
            rhs,
        } => (
            2,
            format!(
                "{} / {}",
                format_tile_expr(lhs, 2),
                format_tile_expr(rhs, 3)
            ),
        ),
        TileExpr::Binary {
            op: TileBinaryOp::Max,
            lhs,
            rhs,
        } => (
            4,
            format!(
                "max({}, {})",
                format_tile_expr(lhs, 0),
                format_tile_expr(rhs, 0)
            ),
        ),
        TileExpr::Binary {
            op: TileBinaryOp::Min,
            lhs,
            rhs,
        } => (
            4,
            format!(
                "min({}, {})",
                format_tile_expr(lhs, 0),
                format_tile_expr(rhs, 0)
            ),
        ),
        TileExpr::Fma { a, b, c } => (
            4,
            format!(
                "fma({}, {}, {})",
                format_tile_expr(a, 0),
                format_tile_expr(b, 0),
                format_tile_expr(c, 0)
            ),
        ),
        TileExpr::Reduce { kind, expr: inner } => {
            let fname = match kind {
                TileReduceKind::Sum => "reduce_sum",
                TileReduceKind::Max => "reduce_max",
                TileReduceKind::Min => "reduce_min",
            };
            (4, format!("{fname}({})", format_tile_expr(inner, 0)))
        }
        TileExpr::Mean(inner) => (4, format!("mean({})", format_tile_expr(inner, 0))),
        TileExpr::Fwht256(inner) => (4, format!("fwht256({})", format_tile_expr(inner, 0))),
        TileExpr::Macro { op, args } => {
            let formatted_args: Vec<String> = args.iter().map(|a| format_tile_expr(a, 0)).collect();
            (4, format!("{}({})", op.name(), formatted_args.join(", ")))
        }
    };
    if prec < parent_prec {
        format!("({s})")
    } else {
        s
    }
}
