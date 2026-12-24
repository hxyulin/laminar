//! Canonical lossless `.lam` `block { ... }` pretty-printer for [`BlockKernel`] (`BlockIr`).
//!
//! Formats any [`BlockKernel`] back into idiomatic `.lam` source such that:
//! `parse_block_kernel_source(&print_block_kernel_source(&k)) == Ok(k)` (modulo Pass-2
//! derived [`crate::dsl::block_ir::SynthesizedBarrier`] flags, which Pass 2 re-derives
//! deterministically).

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write as _,
};

use crate::dsl::{
    ArgRole, KernelArgSpec, MemLayout, PdlTrigger,
    abi::KernelAbiParam,
    block_comptime::{ARCH_PREDICATE_VAR_PREFIX, BACKEND_PREDICATE_VAR_PREFIX},
    block_ir::{
        AlignProof, AsyncCopyOp, AtomicOp, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel,
        BlockReduceOp, BlockStmt, BlockType, BlockUnaryOp, CodecConvertOp, CopyTileOp, ForStep,
        FragStoreOp, LaneStmt, MemSpace, MmaAccumOp, MmaTailGuard, MmaTileOp, PdlOp,
        QuantDecodeMode, ScalarType, SwizzleMode, SyncKind, SyncOp, SyncScope,
    },
    memory_model::AccessScope,
};

use super::{
    block_parser::{
        cond_is_single_thread, default_step_for_ty, expr_is_disjoint_tid_index,
        infer_default_access_scope, infer_for_loop_ty, scalar_type_name,
    },
    parser::default_read_only,
};

/// Formats a [`BlockKernel`] into canonical, lossless `.lam` `block { ... }` source.
#[must_use]
pub fn print_block_kernel_source(kernel: &BlockKernel) -> String {
    let mut printer = BlockPrinter::new(kernel);
    printer.print_kernel(kernel, &kernel.name, |_| {});
    printer.out
}

/// Formats a [`BlockKernel`] directly into `out` under `program_name`, allowing the caller
/// (`lang/printer.rs`) to emit optional `epilogue { ... }` / `tune { ... }` sections before the
/// closing `}`.
pub(super) fn write_block_kernel_into(
    out: &mut String,
    program_name: &str,
    kernel: &BlockKernel,
    extra_sections: impl FnOnce(&mut String),
) {
    let mut printer = BlockPrinter::new(kernel);
    printer.print_kernel(kernel, program_name, extra_sections);
    out.push_str(&printer.out);
}

struct BlockPrinter {
    out: String,
    buffers: BTreeMap<String, (MemSpace, ScalarType)>,
    var_types: BTreeMap<String, BlockType>,
    tid_vars: BTreeSet<String>,
    in_single_thread: bool,
}

impl BlockPrinter {
    fn new(kernel: &BlockKernel) -> Self {
        let mut buffers = BTreeMap::new();
        let mut var_types = BTreeMap::new();
        for param in &kernel.abi.params {
            match param {
                KernelAbiParam::Buffer(arg) => {
                    buffers.insert(
                        arg.name.clone(),
                        (
                            MemSpace::Global,
                            ScalarType::from_quant_encoding(arg.encoding),
                        ),
                    );
                }
                KernelAbiParam::Scalar(s) => {
                    var_types.insert(
                        s.name.clone(),
                        BlockType::Scalar(ScalarType::from_quant_encoding(s.encoding)),
                    );
                }
            }
        }
        for alloc in &kernel.shared_allocs {
            buffers.insert(alloc.name.clone(), (MemSpace::Shared, alloc.elem_ty));
        }
        Self {
            out: String::with_capacity(1024),
            buffers,
            var_types,
            tid_vars: BTreeSet::new(),
            in_single_thread: false,
        }
    }

    fn print_kernel(
        &mut self,
        kernel: &BlockKernel,
        program_name: &str,
        extra_sections: impl FnOnce(&mut String),
    ) {
        let _ = writeln!(self.out, "kernel {program_name}(");
        for param in &kernel.abi.params {
            match param {
                KernelAbiParam::Buffer(arg) => self.write_buffer_param(arg),
                KernelAbiParam::Scalar(s) => {
                    let _ = writeln!(self.out, "    param {}: {},", s.name, s.encoding);
                }
            }
        }
        self.out.push_str(") {\n");
        self.out.push_str("    block {\n");

        // Print shared allocations with minimal `align` / `offset` annotations.
        let mut cursor = 0usize;
        for alloc in &kernel.shared_allocs {
            let default_align = alloc.elem_ty.byte_size().max(4);
            let auto_offset = cursor.next_multiple_of(alloc.align_bytes.max(1));
            let _ = write!(
                self.out,
                "        shared {}: [{}; {}]",
                alloc.name,
                scalar_type_name(alloc.elem_ty),
                alloc.count
            );
            if alloc.align_bytes != default_align {
                let _ = write!(self.out, " align {}", alloc.align_bytes);
            }
            if alloc.offset_bytes != auto_offset {
                let _ = write!(self.out, " offset {}", alloc.offset_bytes);
            }
            if let Some(vals) = &alloc.init_values {
                self.out.push_str(" = [");
                for (i, v) in vals.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    let _ = write!(self.out, "{v:?}");
                }
                self.out.push(']');
            }
            self.out.push_str(";\n");
            cursor = cursor.max(
                alloc
                    .offset_bytes
                    .saturating_add(alloc.elem_ty.byte_size().saturating_mul(alloc.count)),
            );
        }
        if !kernel.shared_allocs.is_empty() && !kernel.body.is_empty() {
            self.out.push('\n');
        }

        self.print_block_stmts(&kernel.body, 2);
        self.out.push_str("    }\n");
        self.print_schedule(kernel);
        extra_sections(&mut self.out);
        self.out.push_str("}\n");
    }

    fn write_buffer_param(&mut self, arg: &KernelArgSpec) {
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
            Some(shape) => {
                let dims: Vec<String> = shape.iter().map(ToString::to_string).collect();
                format!("{}[{}]", arg.encoding, dims.join(", "))
            }
            None => arg.encoding.to_string(),
        };
        if mods.is_empty() {
            let _ = writeln!(self.out, "    {role_str} {}: {ty_str},", arg.name);
        } else {
            let _ = writeln!(
                self.out,
                "    {role_str}({}) {}: {ty_str},",
                mods.join(", "),
                arg.name
            );
        }
    }

    fn print_schedule(&mut self, kernel: &BlockKernel) {
        let l = &kernel.launch;
        let p = &kernel.pdl;
        self.out.push_str("    schedule {\n");
        if l.block_dim[1] == 1 && l.block_dim[2] == 1 {
            let _ = writeln!(self.out, "        threads: {},", l.block_dim[0]);
        } else {
            let _ = writeln!(
                self.out,
                "        threads: [{}, {}, {}],",
                l.block_dim[0], l.block_dim[1], l.block_dim[2]
            );
        }
        if l.default_grid != [1, 1, 1] {
            let _ = writeln!(
                self.out,
                "        grid: [{}, {}, {}],",
                l.default_grid[0], l.default_grid[1], l.default_grid[2]
            );
        }
        let _ = writeln!(self.out, "        min_blocks: {},", l.min_blocks_per_sm);
        if l.cluster_size != 0 {
            let _ = writeln!(self.out, "        cluster: {},", l.cluster_size);
        }
        if p.enabled {
            self.out.push_str("        pdl: true,\n");
        }
        if p.wait_after_preload {
            self.out.push_str("        pdl_wait_after_preload: true,\n");
        }
        match p.trigger {
            PdlTrigger::None => {}
            PdlTrigger::EarlyStage(s) => {
                let _ = writeln!(self.out, "        pdl_trigger: early_stage({s}),");
            }
            PdlTrigger::BeforeEpilogue => {
                self.out.push_str("        pdl_trigger: before_epilogue,\n");
            }
            PdlTrigger::AfterStore => {
                self.out.push_str("        pdl_trigger: after_store,\n");
            }
        }
        self.out.push_str("    }\n");
    }

    // ------------------------------------------------------------------------
    // Block Statements
    // ------------------------------------------------------------------------

    #[expect(
        clippy::too_many_lines,
        reason = "Prints every BlockStmt variant losslessly with canonical indentation."
    )]
    fn print_block_stmts(&mut self, stmts: &[BlockStmt], indent: usize) {
        let saved_vars = self.var_types.clone();
        let saved_tids = self.tid_vars.clone();
        let saved_bufs = self.buffers.clone();
        let pad = "    ".repeat(indent);

        for stmt in stmts {
            match stmt {
                BlockStmt::Let { name, ty, expr } => {
                    let rhs = self.fmt_expr(expr);
                    let ty_s = fmt_block_type(*ty);
                    let _ = writeln!(self.out, "{pad}let {name}: {ty_s} = {rhs};");
                    self.var_types.insert(name.clone(), *ty);
                    if expr_is_disjoint_tid_index(expr, &self.tid_vars) {
                        self.tid_vars.insert(name.clone());
                    } else {
                        self.tid_vars.remove(name);
                    }
                }
                BlockStmt::LocalArray { name, elem_ty, len } => {
                    let _ = writeln!(
                        self.out,
                        "{pad}local {name}: [{}; {len}];",
                        scalar_type_name(*elem_ty)
                    );
                    self.buffers
                        .insert(name.clone(), (MemSpace::Register, *elem_ty));
                    self.var_types.insert(
                        name.clone(),
                        BlockType::Array {
                            elem: *elem_ty,
                            len: *len,
                        },
                    );
                }
                BlockStmt::Assign { name, expr } => {
                    let rhs = self.fmt_expr(expr);
                    let _ = writeln!(self.out, "{pad}{name} = {rhs};");
                    if expr_is_disjoint_tid_index(expr, &self.tid_vars) {
                        self.tid_vars.insert(name.clone());
                    } else {
                        self.tid_vars.remove(name);
                    }
                }
                BlockStmt::Store {
                    space,
                    buf,
                    elem_ty,
                    index,
                    value,
                    scope,
                    align,
                } => {
                    self.print_store_stmt(&pad, *space, buf, *elem_ty, index, value, *scope, align);
                }
                BlockStmt::VecStore(vs) => {
                    self.print_vec_store_stmt(&pad, vs);
                }
                BlockStmt::AtomicRmw {
                    dst,
                    space,
                    buf,
                    index,
                    value,
                    op,
                    ..
                } => {
                    self.print_atomic_stmt(&pad, dst.as_deref(), *space, buf, index, value, *op);
                }
                BlockStmt::UniformEarlyReturn { cond } => {
                    let c = self.fmt_expr(cond);
                    let _ = writeln!(self.out, "{pad}if_uniform ({c}) {{ return; }}");
                }
                BlockStmt::UniformIf {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = self.fmt_expr(cond);
                    let _ = writeln!(self.out, "{pad}if_uniform ({c}) {{");
                    self.print_block_stmts(then_body, indent + 1);
                    if !else_body.is_empty() {
                        let _ = writeln!(self.out, "{pad}}} else {{");
                        self.print_block_stmts(else_body, indent + 1);
                    }
                    let _ = writeln!(self.out, "{pad}}}");
                }
                BlockStmt::UniformFor {
                    var,
                    ty,
                    start,
                    end,
                    step,
                    unroll,
                    body,
                } => {
                    self.print_for_header(&pad, "for_uniform", var, *ty, start, end, step, *unroll);
                    let prev_var = self.var_types.insert(var.clone(), BlockType::Scalar(*ty));
                    self.print_block_stmts(body, indent + 1);
                    if let Some(prev) = prev_var {
                        self.var_types.insert(var.clone(), prev);
                    } else {
                        self.var_types.remove(var);
                    }
                    let _ = writeln!(self.out, "{pad}}}");
                }
                BlockStmt::LanePredicated { cond, body } => {
                    let c = self.fmt_expr(cond);
                    let _ = writeln!(self.out, "{pad}lane_if ({c}) {{");
                    let prev = self.in_single_thread;
                    self.in_single_thread = prev || cond_is_single_thread(cond, &self.tid_vars);
                    self.print_lane_stmts(body, indent + 1);
                    self.in_single_thread = prev;
                    let _ = writeln!(self.out, "{pad}}}");
                }
                BlockStmt::LaneIf {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = self.fmt_expr(cond);
                    let _ = writeln!(self.out, "{pad}lane_if ({c}) {{");
                    let prev = self.in_single_thread;
                    self.in_single_thread = prev || cond_is_single_thread(cond, &self.tid_vars);
                    self.print_lane_stmts(then_body, indent + 1);
                    self.in_single_thread = prev;
                    let _ = writeln!(self.out, "{pad}}} else {{");
                    self.print_lane_stmts(else_body, indent + 1);
                    let _ = writeln!(self.out, "{pad}}}");
                }
                BlockStmt::LaneFor {
                    var,
                    ty,
                    start,
                    end,
                    step,
                    unroll,
                    body,
                } => {
                    self.print_for_header(&pad, "lane_for", var, *ty, start, end, step, *unroll);
                    let prev_var = self.var_types.insert(var.clone(), BlockType::Scalar(*ty));
                    self.print_lane_stmts(body, indent + 1);
                    if let Some(prev) = prev_var {
                        self.var_types.insert(var.clone(), prev);
                    } else {
                        self.var_types.remove(var);
                    }
                    let _ = writeln!(self.out, "{pad}}}");
                }
                BlockStmt::Sync(op) => {
                    self.print_sync_stmt(&pad, *op);
                }
                BlockStmt::BlockReduce {
                    dst,
                    op,
                    value,
                    scratch,
                    width,
                    trailing_barrier,
                } => {
                    let fn_name = match op {
                        BlockReduceOp::Sum => "block_reduce_sum",
                        BlockReduceOp::Max => "block_reduce_max",
                        BlockReduceOp::Min => "block_reduce_min",
                    };
                    let val_s = self.fmt_expr(value);
                    if *trailing_barrier {
                        let _ = writeln!(
                            self.out,
                            "{pad}let {dst}: f32 = {fn_name}({val_s}, {scratch}, {width}, true);"
                        );
                    } else {
                        let _ = writeln!(
                            self.out,
                            "{pad}let {dst}: f32 = {fn_name}({val_s}, {scratch}, {width});"
                        );
                    }
                    self.var_types
                        .insert(dst.clone(), BlockType::Scalar(ScalarType::F32));
                }
                BlockStmt::AsyncCopy(op) => match op {
                    AsyncCopyOp::Copy {
                        label,
                        dst_shared,
                        dst_index,
                        src_global,
                        src_index,
                        bytes,
                        align,
                    } => {
                        let di = self.fmt_expr(dst_index);
                        let si = self.fmt_expr(src_index);
                        let _ = write!(
                            self.out,
                            "{pad}async_copy({dst_shared}[{di}], {src_global}[{si}], {bytes}"
                        );
                        if *align != AlignProof::StaticMultiple(*bytes) {
                            let _ = write!(self.out, ", align = {}", fmt_align_proof(align));
                        }
                        if *label != format!("async_copy_{dst_shared}_{src_global}") {
                            let _ = write!(self.out, ", label = {}", fmt_quoted(label));
                        }
                        self.out.push_str(");\n");
                    }
                    AsyncCopyOp::CommitGroup => {
                        let _ = writeln!(self.out, "{pad}async_commit();");
                    }
                    AsyncCopyOp::WaitGroup { pending } => {
                        let _ = writeln!(self.out, "{pad}async_wait({pending});");
                    }
                },
                BlockStmt::MmaTile(mma) => {
                    self.print_mma_tile_stmt(&pad, mma, indent);
                }
                BlockStmt::CopyTile(ct) => {
                    self.print_copy_tile_stmt(&pad, ct);
                }
                BlockStmt::FragZero {
                    name,
                    rows,
                    cols,
                    elem_ty,
                } => {
                    let _ = writeln!(
                        self.out,
                        "{pad}frag_zero {name}: frag<{}, {rows}, {cols}>;",
                        scalar_type_name(*elem_ty)
                    );
                    self.var_types.insert(
                        name.clone(),
                        BlockType::TileFragment {
                            elem: *elem_ty,
                            rows: *rows,
                            cols: *cols,
                        },
                    );
                }
                BlockStmt::MmaAccum(ma) => {
                    self.print_mma_accum_stmt(&pad, ma);
                }
                BlockStmt::FragStore(fs) => {
                    self.print_frag_store_stmt(&pad, fs, indent);
                }
                BlockStmt::Pdl(PdlOp::Wait) => {
                    let _ = writeln!(self.out, "{pad}pdl_wait();");
                }
                BlockStmt::Pdl(PdlOp::Trigger) => {
                    let _ = writeln!(self.out, "{pad}pdl_trigger();");
                }
                BlockStmt::ComptimeIf {
                    cond,
                    then_body,
                    else_body,
                } => {
                    self.print_block_comptime_if(&pad, indent, cond, then_body, else_body, false);
                }
                BlockStmt::ComptimeFor {
                    var,
                    start,
                    end,
                    body,
                } => {
                    let s = self.fmt_expr(start);
                    let e = self.fmt_expr(end);
                    let _ = writeln!(self.out, "{pad}comptime_for {var} in {s}..{e} {{");
                    let prev_var = self
                        .var_types
                        .insert(var.clone(), BlockType::Scalar(ScalarType::U32));
                    self.print_block_stmts(body, indent + 1);
                    if let Some(prev) = prev_var {
                        self.var_types.insert(var.clone(), prev);
                    } else {
                        self.var_types.remove(var);
                    }
                    let _ = writeln!(self.out, "{pad}}}");
                }
                BlockStmt::Comment(text) => {
                    let _ = writeln!(self.out, "{pad}comment({});", fmt_quoted(text));
                }
            }
        }

        self.var_types = saved_vars;
        self.tid_vars = saved_tids;
        self.buffers = saved_bufs;
    }

    // ------------------------------------------------------------------------
    // Lane Statements
    // ------------------------------------------------------------------------

    #[expect(
        clippy::too_many_lines,
        reason = "Prints every LaneStmt variant losslessly with canonical indentation."
    )]
    fn print_lane_stmts(&mut self, stmts: &[LaneStmt], indent: usize) {
        let saved_vars = self.var_types.clone();
        let saved_tids = self.tid_vars.clone();
        let saved_bufs = self.buffers.clone();
        let pad = "    ".repeat(indent);

        for stmt in stmts {
            match stmt {
                LaneStmt::Let { name, ty, expr } => {
                    let rhs = self.fmt_expr(expr);
                    let ty_s = fmt_block_type(*ty);
                    let _ = writeln!(self.out, "{pad}let {name}: {ty_s} = {rhs};");
                    self.var_types.insert(name.clone(), *ty);
                    if expr_is_disjoint_tid_index(expr, &self.tid_vars) {
                        self.tid_vars.insert(name.clone());
                    } else {
                        self.tid_vars.remove(name);
                    }
                }
                LaneStmt::LocalArray { name, elem_ty, len } => {
                    let _ = writeln!(
                        self.out,
                        "{pad}local {name}: [{}; {len}];",
                        scalar_type_name(*elem_ty)
                    );
                    self.buffers
                        .insert(name.clone(), (MemSpace::Register, *elem_ty));
                    self.var_types.insert(
                        name.clone(),
                        BlockType::Array {
                            elem: *elem_ty,
                            len: *len,
                        },
                    );
                }
                LaneStmt::Assign { name, expr } => {
                    let rhs = self.fmt_expr(expr);
                    let _ = writeln!(self.out, "{pad}{name} = {rhs};");
                    if expr_is_disjoint_tid_index(expr, &self.tid_vars) {
                        self.tid_vars.insert(name.clone());
                    } else {
                        self.tid_vars.remove(name);
                    }
                }
                LaneStmt::Store {
                    space,
                    buf,
                    elem_ty,
                    index,
                    value,
                    scope,
                    align,
                } => {
                    self.print_store_stmt(&pad, *space, buf, *elem_ty, index, value, *scope, align);
                }
                LaneStmt::VecStore(vs) => {
                    self.print_vec_store_stmt(&pad, vs);
                }
                LaneStmt::AtomicRmw {
                    dst,
                    space,
                    buf,
                    index,
                    value,
                    op,
                    ..
                } => {
                    self.print_atomic_stmt(&pad, dst.as_deref(), *space, buf, index, value, *op);
                }
                LaneStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = self.fmt_expr(cond);
                    let _ = writeln!(self.out, "{pad}lane_if ({c}) {{");
                    let prev = self.in_single_thread;
                    self.in_single_thread = prev || cond_is_single_thread(cond, &self.tid_vars);
                    self.print_lane_stmts(then_body, indent + 1);
                    self.in_single_thread = prev;
                    if !else_body.is_empty() {
                        let _ = writeln!(self.out, "{pad}}} else {{");
                        self.print_lane_stmts(else_body, indent + 1);
                    }
                    let _ = writeln!(self.out, "{pad}}}");
                }
                LaneStmt::For {
                    var,
                    ty,
                    start,
                    end,
                    step,
                    unroll,
                    body,
                } => {
                    self.print_for_header(&pad, "lane_for", var, *ty, start, end, step, *unroll);
                    let prev_var = self.var_types.insert(var.clone(), BlockType::Scalar(*ty));
                    self.print_lane_stmts(body, indent + 1);
                    if let Some(prev) = prev_var {
                        self.var_types.insert(var.clone(), prev);
                    } else {
                        self.var_types.remove(var);
                    }
                    let _ = writeln!(self.out, "{pad}}}");
                }
                LaneStmt::ComptimeIf {
                    cond,
                    then_body,
                    else_body,
                } => {
                    self.print_lane_comptime_if(&pad, indent, cond, then_body, else_body, false);
                }
                LaneStmt::ComptimeFor {
                    var,
                    start,
                    end,
                    body,
                } => {
                    let s = self.fmt_expr(start);
                    let e = self.fmt_expr(end);
                    let _ = writeln!(self.out, "{pad}comptime_for {var} in {s}..{e} {{");
                    let prev_var = self
                        .var_types
                        .insert(var.clone(), BlockType::Scalar(ScalarType::U32));
                    self.print_lane_stmts(body, indent + 1);
                    if let Some(prev) = prev_var {
                        self.var_types.insert(var.clone(), prev);
                    } else {
                        self.var_types.remove(var);
                    }
                    let _ = writeln!(self.out, "{pad}}}");
                }
                LaneStmt::Comment(text) => {
                    let _ = writeln!(self.out, "{pad}comment({});", fmt_quoted(text));
                }
            }
        }

        self.var_types = saved_vars;
        self.tid_vars = saved_tids;
        self.buffers = saved_bufs;
    }

    // ------------------------------------------------------------------------
    // Shared Statement Printers
    // ------------------------------------------------------------------------

    #[expect(
        clippy::too_many_arguments,
        reason = "Directly prints scalar Store in either idiomatic `buf[idx] = val;` or explicit `store<T>(...)` form."
    )]
    fn print_store_stmt(
        &mut self,
        pad: &str,
        space: MemSpace,
        buf: &str,
        elem_ty: ScalarType,
        index: &BlockExpr,
        value: &BlockExpr,
        scope: AccessScope,
        align: &AlignProof,
    ) {
        let idx_s = self.fmt_expr(index);
        let val_s = self.fmt_expr(value);
        let inferred_scope =
            infer_default_access_scope(space, index, &self.tid_vars, self.in_single_thread);
        let matches_binding = self
            .buffers
            .get(buf)
            .is_some_and(|&(sp, ety)| sp == space && ety == elem_ty);

        if matches_binding && scope == inferred_scope && *align == AlignProof::Unaligned {
            let _ = writeln!(self.out, "{pad}{buf}[{idx_s}] = {val_s};");
        } else {
            let _ = write!(
                self.out,
                "{pad}store<{}>({}, {buf}, {idx_s}, {val_s}",
                scalar_type_name(elem_ty),
                fmt_mem_space(space)
            );
            if scope != inferred_scope {
                let _ = write!(self.out, ", scope = {}", fmt_access_scope(scope));
            }
            if *align != AlignProof::Unaligned {
                let _ = write!(self.out, ", align = {}", fmt_align_proof(align));
            }
            self.out.push_str(");\n");
        }
    }

    fn print_vec_store_stmt(&mut self, pad: &str, vs: &crate::dsl::block_ir::VecLoadStore) {
        let idx_s = self.fmt_expr(&vs.index);
        let val_s = vs
            .value
            .as_ref()
            .map_or_else(|| "0u".to_owned(), |v| self.fmt_expr(v));
        let default_align =
            AlignProof::StaticMultiple(vs.elem_ty.byte_size() * usize::from(vs.lanes));
        let _ = write!(
            self.out,
            "{pad}vec_store<{}x{}>({}, {idx_s}, {val_s}",
            scalar_type_name(vs.elem_ty),
            vs.lanes,
            vs.buf
        );
        if vs.align != default_align {
            let _ = write!(self.out, ", align = {}", fmt_align_proof(&vs.align));
        }
        if vs.label != format!("vec_store_{}", vs.buf) {
            let _ = write!(self.out, ", label = {}", fmt_quoted(&vs.label));
        }
        self.out.push_str(");\n");
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Directly prints AtomicRmw for both BlockStmt and LaneStmt."
    )]
    fn print_atomic_stmt(
        &mut self,
        pad: &str,
        dst: Option<&str>,
        space: MemSpace,
        buf: &str,
        index: &BlockExpr,
        value: &BlockExpr,
        op: AtomicOp,
    ) {
        let fn_name = match op {
            AtomicOp::Add => "atomic_add",
        };
        let idx_s = self.fmt_expr(index);
        let val_s = self.fmt_expr(value);
        let sp = fmt_mem_space(space);
        if let Some(d) = dst {
            let _ = writeln!(
                self.out,
                "{pad}{fn_name}({sp}, {buf}[{idx_s}], {val_s}) -> {d};"
            );
        } else {
            let _ = writeln!(self.out, "{pad}{fn_name}({sp}, {buf}[{idx_s}], {val_s});");
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Prints uniform or lane loop header with minimal type and step annotations."
    )]
    fn print_for_header(
        &mut self,
        pad: &str,
        kw: &str,
        var: &str,
        ty: ScalarType,
        start: &BlockExpr,
        end: &BlockExpr,
        step: &ForStep,
        unroll: Option<u32>,
    ) {
        let inferred_ty = infer_for_loop_ty(start, &self.var_types);
        let s = self.fmt_expr(start);
        let e = self.fmt_expr(end);
        let _ = write!(self.out, "{pad}{kw} {var}");
        if ty != inferred_ty {
            let _ = write!(self.out, ": {}", scalar_type_name(ty));
        }
        let _ = write!(self.out, " in {s}..{e}");
        let default_step = default_step_for_ty(ty);
        if *step != default_step {
            match step {
                ForStep::Add(st) => {
                    let st_s = self.fmt_expr(st);
                    let _ = write!(self.out, " step {st_s}");
                }
                ForStep::Shr(shift) => {
                    let _ = write!(self.out, " shr {shift}");
                }
            }
        }
        if let Some(u) = unroll {
            let _ = write!(self.out, " unroll {u}");
        }
        self.out.push_str(" {\n");
    }

    fn print_sync_stmt(&mut self, pad: &str, op: SyncOp) {
        let scope = match op.scope {
            SyncScope::Warp => "warp",
            SyncScope::Cta => "cta",
            SyncScope::Cluster => "cluster",
            SyncScope::Device => "device",
        };
        let (mem, need_kind) = match (op.mem_space, op.kind) {
            (MemSpace::Shared, SyncKind::ExecAndMem) => ("shared", false),
            (MemSpace::Global, SyncKind::ExecAndMem) => ("global", false),
            (MemSpace::Shared, SyncKind::ExecOnly) => ("none", false),
            (space, _) => (fmt_mem_space(space), true),
        };
        if need_kind {
            let kind = match op.kind {
                SyncKind::ExecOnly => "exec_only",
                SyncKind::MemOnly => "mem_only",
                SyncKind::ExecAndMem => "exec_and_mem",
            };
            let _ = writeln!(self.out, "{pad}sync({scope}, {mem}, {kind});");
        } else {
            let _ = writeln!(self.out, "{pad}sync({scope}, {mem});");
        }
    }

    fn print_mma_tile_stmt(&mut self, pad: &str, mma: &MmaTileOp, indent: usize) {
        let _ = write!(self.out, "{pad}mma_tile<{}, {}, {}>(", mma.m, mma.n, mma.k);
        if let Some(comp) = &mma.compute {
            let a_off = self.fmt_expr(&comp.a_offset);
            let lda = self.fmt_expr(&comp.lda);
            let b_off = self.fmt_expr(&comp.b_offset);
            let ldb = self.fmt_expr(&comp.ldb);
            let mv = self.fmt_expr(&comp.m_valid);
            let nv = self.fmt_expr(&comp.n_valid);
            let _ = write!(
                self.out,
                "{}, {a_off}, {lda}, {}, {b_off}, {ldb}, {}, {mv}, {nv}, {}, {})",
                mma.a_buf, mma.b_buf, comp.c_shared, comp.transpose_b, comp.zero_init_c
            );
            if let Some(d) = &comp.direct_dst {
                let c_off = self.fmt_expr(&d.c_offset);
                let ldc = self.fmt_expr(&d.ldc);
                let _ = write!(
                    self.out,
                    " direct_dst({}, {c_off}, {ldc}, {})",
                    d.dst_buf, d.add_inplace
                );
            }
        } else {
            let _ = write!(self.out, "{}, {})", mma.a_buf, mma.b_buf);
        }

        if mma.in_dynamic_loop {
            self.out.push_str(" dynamic");
        }
        let default_label = format!(
            "mma_{}x{}x{}_{}_{}",
            mma.m, mma.n, mma.k, mma.a_buf, mma.b_buf
        );
        if mma.label != default_label {
            let _ = write!(self.out, " label {}", fmt_quoted(&mma.label));
        }
        let mut ended_with_brace = false;
        if !mma.fast_body.is_empty() {
            self.out.push_str(" fast {\n");
            self.print_block_stmts(&mma.fast_body, indent + 1);
            let _ = write!(self.out, "{pad}}}");
            ended_with_brace = true;
        }
        if let MmaTailGuard::UniformGuarded {
            guard_cond,
            tail_fallback,
        } = &mma.tail_guard
        {
            let gc = self.fmt_expr(guard_cond);
            let _ = writeln!(self.out, " guard ({gc}) else {{");
            self.print_block_stmts(tail_fallback, indent + 1);
            let _ = write!(self.out, "{pad}}}");
            ended_with_brace = true;
        }
        if ended_with_brace {
            self.out.push('\n');
        } else {
            self.out.push_str(";\n");
        }
    }

    fn print_copy_tile_stmt(&mut self, pad: &str, ct: &CopyTileOp) {
        let so = self.fmt_expr(&ct.src_offset);
        let ss = self.fmt_expr(&ct.src_stride);
        let doff = self.fmt_expr(&ct.dst_offset);
        let ds = self.fmt_expr(&ct.dst_stride);
        let _ = write!(
            self.out,
            "{pad}copy_tile<{}, {}, {}>({}, {}, {so}, {ss}, {}, {}, {doff}, {ds}",
            scalar_type_name(ct.elem_ty),
            ct.rows,
            ct.cols,
            fmt_mem_space(ct.src_space),
            ct.src_buf,
            fmt_mem_space(ct.dst_space),
            ct.dst_buf,
        );
        if ct.swizzle != SwizzleMode::None {
            let _ = write!(self.out, ", swizzle = {}", fmt_swizzle_mode(ct.swizzle));
        }
        if ct.align != AlignProof::Unaligned {
            let _ = write!(self.out, ", align = {}", fmt_align_proof(&ct.align));
        }
        if let Some(rl) = &ct.row_limit {
            let _ = write!(self.out, ", row_limit = {}", self.fmt_expr(rl));
        }
        if let Some(cl) = &ct.col_limit {
            let _ = write!(self.out, ", col_limit = {}", self.fmt_expr(cl));
        }
        if ct.label != format!("copy_tile_{}_to_{}", ct.src_buf, ct.dst_buf) {
            let _ = write!(self.out, ", label = {}", fmt_quoted(&ct.label));
        }
        self.out.push_str(");\n");
    }

    fn print_mma_accum_stmt(&mut self, pad: &str, ma: &MmaAccumOp) {
        let ao = self.fmt_expr(&ma.a_offset);
        let ast = self.fmt_expr(&ma.a_stride);
        let bo = self.fmt_expr(&ma.b_offset);
        let bst = self.fmt_expr(&ma.b_stride);
        let _ = write!(
            self.out,
            "{pad}mma_accum<{}, {}, {}>({}, {}, {ao}, {ast}, {}, {bo}, {bst}, {}",
            ma.m, ma.n, ma.k, ma.acc, ma.a_buf, ma.b_buf, ma.b_transposed
        );
        let a_inferred = self
            .buffers
            .get(&ma.a_buf)
            .map_or(ScalarType::F16, |&(_, t)| t);
        if ma.a_ty != a_inferred {
            let _ = write!(self.out, ", a_ty = {}", scalar_type_name(ma.a_ty));
        }
        let b_inferred = self
            .buffers
            .get(&ma.b_buf)
            .map_or(ScalarType::F16, |&(_, t)| t);
        if ma.b_ty != b_inferred {
            let _ = write!(self.out, ", b_ty = {}", scalar_type_name(ma.b_ty));
        }
        if ma.a_swizzle != SwizzleMode::None {
            let _ = write!(self.out, ", a_swizzle = {}", fmt_swizzle_mode(ma.a_swizzle));
        }
        if ma.b_swizzle != SwizzleMode::None {
            let _ = write!(self.out, ", b_swizzle = {}", fmt_swizzle_mode(ma.b_swizzle));
        }
        if ma.label != format!("mma_accum_{}x{}x{}_{}", ma.m, ma.n, ma.k, ma.acc) {
            let _ = write!(self.out, ", label = {}", fmt_quoted(&ma.label));
        }
        self.out.push_str(");\n");
    }

    fn print_frag_store_stmt(&mut self, pad: &str, fs: &FragStoreOp, indent: usize) {
        let doff = self.fmt_expr(&fs.dst_offset);
        let ds = self.fmt_expr(&fs.dst_stride);
        let _ = write!(
            self.out,
            "{pad}frag_store<{}, {}, {}>({}, {}, {}, {doff}, {ds}",
            scalar_type_name(fs.dst_ty),
            fs.m,
            fs.n,
            fs.src,
            fmt_mem_space(fs.dst_space),
            fs.dst_buf,
        );
        if let Some(rl) = &fs.row_limit {
            let _ = write!(self.out, ", row_limit = {}", self.fmt_expr(rl));
        }
        if let Some(cl) = &fs.col_limit {
            let _ = write!(self.out, ", col_limit = {}", self.fmt_expr(cl));
        }
        if fs.label != format!("frag_store_{}_to_{}", fs.src, fs.dst_buf) {
            let _ = write!(self.out, ", label = {}", fmt_quoted(&fs.label));
        }
        self.out.push(')');
        if let Some(MmaTailGuard::UniformGuarded {
            guard_cond,
            tail_fallback,
        }) = &fs.guard
        {
            let gc = self.fmt_expr(guard_cond);
            let _ = writeln!(self.out, " guard ({gc}) else {{");
            self.print_block_stmts(tail_fallback, indent + 1);
            let _ = writeln!(self.out, "{pad}}}");
        } else {
            self.out.push_str(";\n");
        }
    }

    fn print_block_comptime_if(
        &mut self,
        pad: &str,
        indent: usize,
        cond: &BlockExpr,
        then_body: &[BlockStmt],
        else_body: &[BlockStmt],
        is_else_if: bool,
    ) {
        let c = self.fmt_expr(cond);
        if is_else_if {
            let _ = writeln!(self.out, "{pad}}} else comptime_if ({c}) {{");
        } else {
            let _ = writeln!(self.out, "{pad}comptime_if ({c}) {{");
        }
        self.print_block_stmts(then_body, indent + 1);
        if let [
            BlockStmt::ComptimeIf {
                cond: ec,
                then_body: et,
                else_body: ee,
            },
        ] = else_body
        {
            self.print_block_comptime_if(pad, indent, ec, et, ee, true);
        } else if !else_body.is_empty() {
            let _ = writeln!(self.out, "{pad}}} else {{");
            self.print_block_stmts(else_body, indent + 1);
            let _ = writeln!(self.out, "{pad}}}");
        } else {
            let _ = writeln!(self.out, "{pad}}}");
        }
    }

    fn print_lane_comptime_if(
        &mut self,
        pad: &str,
        indent: usize,
        cond: &BlockExpr,
        then_body: &[LaneStmt],
        else_body: &[LaneStmt],
        is_else_if: bool,
    ) {
        let c = self.fmt_expr(cond);
        if is_else_if {
            let _ = writeln!(self.out, "{pad}}} else comptime_if ({c}) {{");
        } else {
            let _ = writeln!(self.out, "{pad}comptime_if ({c}) {{");
        }
        self.print_lane_stmts(then_body, indent + 1);
        if let [
            LaneStmt::ComptimeIf {
                cond: ec,
                then_body: et,
                else_body: ee,
            },
        ] = else_body
        {
            self.print_lane_comptime_if(pad, indent, ec, et, ee, true);
        } else if !else_body.is_empty() {
            let _ = writeln!(self.out, "{pad}}} else {{");
            self.print_lane_stmts(else_body, indent + 1);
            let _ = writeln!(self.out, "{pad}}}");
        } else {
            let _ = writeln!(self.out, "{pad}}}");
        }
    }

    // ------------------------------------------------------------------------
    // Expressions
    // ------------------------------------------------------------------------

    fn fmt_expr(&self, expr: &BlockExpr) -> String {
        self.fmt_expr_prec(expr, 0)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Prints every BlockExpr variant with exact precedence parenthesization."
    )]
    fn fmt_expr_prec(&self, expr: &BlockExpr, parent_prec: u8) -> String {
        match expr {
            BlockExpr::IntLit(v, ty) => match ty {
                ScalarType::I32 => format!("{v}i"),
                ScalarType::I64 => format!("{v}i64"),
                ScalarType::I16 => format!("{v}i16"),
                ScalarType::I8 => format!("{v}i8"),
                other => format!("{v}{}", scalar_type_name(*other)),
            },
            BlockExpr::UIntLit(v, ty) => match ty {
                ScalarType::U32 => format!("{v}u"),
                ScalarType::U64 => format!("{v}u64"),
                ScalarType::U16 => format!("{v}u16"),
                ScalarType::U8 | ScalarType::Fp8E4m3 => format!("{v}u8"),
                other => format!("{v}{}", scalar_type_name(*other)),
            },
            BlockExpr::FloatLit(v, ty) => {
                let raw = format!("{v:?}");
                match ty {
                    ScalarType::F32 => raw,
                    ScalarType::F64 => format!("{raw}f64"),
                    ScalarType::F16 => format!("{raw}f16"),
                    ScalarType::Bf16 => format!("{raw}bf16"),
                    other => format!("{raw}{}", scalar_type_name(*other)),
                }
            }
            BlockExpr::BoolLit(b) => if *b { "true" } else { "false" }.to_owned(),
            BlockExpr::Var(name) => {
                if let Some(slug) = name.strip_prefix(ARCH_PREDICATE_VAR_PREFIX) {
                    let body = format!("arch == {}", fmt_quoted(slug));
                    if 3 < parent_prec {
                        format!("({body})")
                    } else {
                        body
                    }
                } else if let Some(slug) = name.strip_prefix(BACKEND_PREDICATE_VAR_PREFIX) {
                    let body = format!("backend == {}", fmt_quoted(slug));
                    if 3 < parent_prec {
                        format!("({body})")
                    } else {
                        body
                    }
                } else {
                    name.clone()
                }
            }
            BlockExpr::Builtin(b) => match b {
                BlockBuiltin::ThreadIdxX => "tid_x()",
                BlockBuiltin::ThreadIdxY => "tid_y()",
                BlockBuiltin::ThreadIdxZ => "tid_z()",
                BlockBuiltin::BlockIdxX => "bid_x()",
                BlockBuiltin::BlockIdxY => "bid_y()",
                BlockBuiltin::BlockIdxZ => "bid_z()",
                BlockBuiltin::BlockDimX => "bdim_x()",
                BlockBuiltin::GridDimX => "gdim_x()",
                BlockBuiltin::GridDimY => "gdim_y()",
                BlockBuiltin::LaneId => "lane_id()",
                BlockBuiltin::WarpId => "warp_id()",
            }
            .to_owned(),
            BlockExpr::Cast { expr, to } => {
                format!("{}({})", scalar_type_name(*to), self.fmt_expr(expr))
            }
            BlockExpr::CodecConvert { op, expr } => {
                let name = match op {
                    CodecConvertOp::Bf16ToF32 => "bf16_to_f32",
                    CodecConvertOp::F32ToBf16 => "f32_to_bf16",
                    CodecConvertOp::F16ToF32 => "f16_to_f32",
                    CodecConvertOp::F32ToF16 => "f32_to_f16",
                    CodecConvertOp::E4m3ToF32 => "e4m3_to_f32",
                    CodecConvertOp::F32ToE4m3 => "f32_to_e4m3",
                    CodecConvertOp::E2m1NibbleToF32 => "e2m1_to_f32",
                    CodecConvertOp::F32ToE2m1Nibble => "f32_to_e2m1",
                    CodecConvertOp::Ue8m0ToF32 => "ue8m0_to_f32",
                    CodecConvertOp::F32BitsToU32 => "f32_bits_to_u32",
                    CodecConvertOp::U32BitsToF32 => "u32_bits_to_f32",
                    CodecConvertOp::F32ToOrderedU32 => "f32_to_ordered_u32",
                };
                format!("{name}({})", self.fmt_expr(expr))
            }
            BlockExpr::Unary { op, expr } => match op {
                BlockUnaryOp::Neg => {
                    // Parenthesize inner numeric literal so `-1i` doesn't fold into `IntLit(-1)`.
                    let need_parens = matches!(
                        expr.as_ref(),
                        BlockExpr::IntLit(..)
                            | BlockExpr::UIntLit(..)
                            | BlockExpr::FloatLit(..)
                            | BlockExpr::Binary { .. }
                    );
                    if need_parens {
                        format!("-({})", self.fmt_expr(expr))
                    } else {
                        format!("-{}", self.fmt_expr_prec(expr, 10))
                    }
                }
                BlockUnaryOp::Not => {
                    if let BlockExpr::Var(name) = expr.as_ref() {
                        if let Some(slug) = name.strip_prefix(ARCH_PREDICATE_VAR_PREFIX) {
                            let body = format!("arch != {}", fmt_quoted(slug));
                            return if 3 < parent_prec {
                                format!("({body})")
                            } else {
                                body
                            };
                        }
                        if let Some(slug) = name.strip_prefix(BACKEND_PREDICATE_VAR_PREFIX) {
                            let body = format!("backend != {}", fmt_quoted(slug));
                            return if 3 < parent_prec {
                                format!("({body})")
                            } else {
                                body
                            };
                        }
                    }
                    let s = self.fmt_expr_prec(expr, 10);
                    format!("!{s}")
                }
                other => {
                    let name = match other {
                        BlockUnaryOp::Abs => "abs",
                        BlockUnaryOp::Sqrt => "sqrt",
                        BlockUnaryOp::Rsqrt => "rsqrt",
                        BlockUnaryOp::Exp => "exp",
                        BlockUnaryOp::FastExp2 => "fast_exp2",
                        BlockUnaryOp::Log => "log",
                        BlockUnaryOp::Tanh => "tanh",
                        BlockUnaryOp::Sigmoid => "sigmoid",
                        BlockUnaryOp::Silu => "silu",
                        BlockUnaryOp::Floor => "floor",
                        BlockUnaryOp::Ceil => "ceil",
                        BlockUnaryOp::RoundEven => "round_even",
                        BlockUnaryOp::Sin => "sin",
                        BlockUnaryOp::Cos => "cos",
                        BlockUnaryOp::Neg | BlockUnaryOp::Not => unreachable!(),
                    };
                    format!("{name}({})", self.fmt_expr(expr))
                }
            },
            BlockExpr::Binary { op, lhs, rhs } => {
                if let Some(call_name) = match op {
                    BlockBinaryOp::Min => Some("min"),
                    BlockBinaryOp::Max => Some("max"),
                    BlockBinaryOp::Pow => Some("pow"),
                    _ => None,
                } {
                    return format!(
                        "{call_name}({}, {})",
                        self.fmt_expr(lhs),
                        self.fmt_expr(rhs)
                    );
                }
                let (prec, sym) = binop_prec_sym(*op);
                let l = self.fmt_expr_prec(lhs, prec);
                // Require strictly higher precedence on RHS to preserve exact left-associative AST.
                let r = self.fmt_expr_prec(rhs, prec + 1);
                let body = format!("{l} {sym} {r}");
                if prec < parent_prec {
                    format!("({body})")
                } else {
                    body
                }
            }
            BlockExpr::Fma { a, b, c } => {
                format!(
                    "fma({}, {}, {})",
                    self.fmt_expr(a),
                    self.fmt_expr(b),
                    self.fmt_expr(c)
                )
            }
            BlockExpr::Select {
                cond,
                then_val,
                else_val,
            } => {
                format!(
                    "select({}, {}, {})",
                    self.fmt_expr(cond),
                    self.fmt_expr(then_val),
                    self.fmt_expr(else_val)
                )
            }
            BlockExpr::Load {
                space,
                buf,
                elem_ty,
                index,
                scope,
                align,
            } => {
                let idx_s = self.fmt_expr(index);
                let inferred_scope = infer_default_access_scope(
                    *space,
                    index,
                    &self.tid_vars,
                    self.in_single_thread,
                );
                let matches_binding = self
                    .buffers
                    .get(buf)
                    .is_some_and(|&(sp, ety)| sp == *space && ety == *elem_ty);
                if matches_binding && *scope == inferred_scope && *align == AlignProof::Unaligned {
                    format!("{buf}[{idx_s}]")
                } else {
                    let mut s = format!(
                        "load<{}>({}, {buf}, {idx_s}",
                        scalar_type_name(*elem_ty),
                        fmt_mem_space(*space)
                    );
                    if *scope != inferred_scope {
                        let _ = write!(s, ", scope = {}", fmt_access_scope(*scope));
                    }
                    if *align != AlignProof::Unaligned {
                        let _ = write!(s, ", align = {}", fmt_align_proof(align));
                    }
                    s.push(')');
                    s
                }
            }
            BlockExpr::VecLoad(vl) => {
                let idx_s = self.fmt_expr(&vl.index);
                let default_align =
                    AlignProof::StaticMultiple(vl.elem_ty.byte_size() * usize::from(vl.lanes));
                let mut s = format!(
                    "vec_load<{}x{}>({}, {idx_s}",
                    scalar_type_name(vl.elem_ty),
                    vl.lanes,
                    vl.buf
                );
                if vl.align != default_align {
                    let _ = write!(s, ", align = {}", fmt_align_proof(&vl.align));
                }
                if vl.label != format!("vec_load_{}", vl.buf) {
                    let _ = write!(s, ", label = {}", fmt_quoted(&vl.label));
                }
                s.push(')');
                s
            }
            BlockExpr::VecExtract { vec, elem_ty, lane } => {
                if let BlockExpr::Var(v) = vec.as_ref()
                    && self.var_types.get(v).is_some_and(
                        |bt| matches!(bt, BlockType::Vector { elem, .. } if elem == elem_ty),
                    )
                {
                    format!("{v}.{lane}")
                } else {
                    format!(
                        "vec_extract<{}>({}, {lane})",
                        scalar_type_name(*elem_ty),
                        self.fmt_expr(vec)
                    )
                }
            }
            BlockExpr::QuantRead(q) => {
                let mut s = format!(
                    "quant_read<{}>({}, {}, {}, {}, {}, {}, {}",
                    q.format,
                    q.data_buf,
                    q.scale_buf,
                    self.fmt_expr(&q.data_base),
                    self.fmt_expr(&q.scale_base),
                    self.fmt_expr(&q.block_index),
                    self.fmt_expr(&q.n_blocks),
                    self.fmt_expr(&q.elem_in_block),
                );
                if let Some(outer) = &q.outer_scale {
                    let _ = write!(s, ", outer_scale = {}", self.fmt_expr(outer));
                }
                if q.decode_mode != QuantDecodeMode::LutF32 {
                    let dm = match q.decode_mode {
                        QuantDecodeMode::BitConstructF16 => "bit_f16",
                        QuantDecodeMode::LutF32 => "lut_f32",
                        QuantDecodeMode::HardwarePtxWithFallback => "hw_ptx",
                    };
                    let _ = write!(s, ", decode = {dm}");
                }
                if !q.predicated {
                    s.push_str(", predicated = false");
                }
                if q.label != format!("quant_read_{}", q.data_buf) {
                    let _ = write!(s, ", label = {}", fmt_quoted(&q.label));
                }
                s.push(')');
                s
            }
            BlockExpr::WarpShuffleXor { value, mask } => {
                format!(
                    "warp_shuffle_xor({}, {})",
                    self.fmt_expr(value),
                    self.fmt_expr(mask)
                )
            }
            BlockExpr::WarpReduce { op, value } => {
                let name = match op {
                    BlockReduceOp::Sum => "warp_reduce_sum",
                    BlockReduceOp::Max => "warp_reduce_max",
                    BlockReduceOp::Min => "warp_reduce_min",
                };
                format!("{name}({})", self.fmt_expr(value))
            }
            BlockExpr::Dot4I8 { a, b, acc } => {
                format!(
                    "dot4_i8({}, {}, {})",
                    self.fmt_expr(a),
                    self.fmt_expr(b),
                    self.fmt_expr(acc)
                )
            }
        }
    }
}

fn fmt_block_type(ty: BlockType) -> String {
    match ty {
        BlockType::Scalar(st) => scalar_type_name(st).to_owned(),
        BlockType::Vector { elem, lanes } => format!("{}x{lanes}", scalar_type_name(elem)),
        BlockType::Array { elem, len } => format!("[{}; {len}]", scalar_type_name(elem)),
        BlockType::TileFragment { elem, rows, cols } => {
            format!("frag<{}, {rows}, {cols}>", scalar_type_name(elem))
        }
    }
}

fn fmt_swizzle_mode(mode: SwizzleMode) -> String {
    match mode {
        SwizzleMode::None => "none".to_owned(),
        SwizzleMode::Xor { bits, base, shift } => format!("xor({bits}, {base}, {shift})"),
    }
}

const fn fmt_mem_space(space: MemSpace) -> &'static str {
    match space {
        MemSpace::Global => "global",
        MemSpace::Shared => "shared",
        MemSpace::Register => "local",
        MemSpace::Constant => "constant",
    }
}

const fn fmt_access_scope(scope: AccessScope) -> &'static str {
    match scope {
        AccessScope::SingleThread => "single_thread",
        AccessScope::DisjointPerLane => "disjoint",
        AccessScope::CrossWarp => "cross_warp",
    }
}

fn fmt_align_proof(align: &AlignProof) -> String {
    match align {
        AlignProof::StaticMultiple(n) => format!("static({n})"),
        AlignProof::RuntimeGuarded {
            alignment,
            guard_expr,
        } => format!("runtime({alignment}, {})", fmt_quoted(guard_expr)),
        AlignProof::Unaligned => "unaligned".to_owned(),
    }
}

fn fmt_quoted(s: &str) -> String {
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

const fn binop_prec_sym(op: BlockBinaryOp) -> (u8, &'static str) {
    match op {
        BlockBinaryOp::Or => (1, "||"),
        BlockBinaryOp::And => (2, "&&"),
        BlockBinaryOp::Eq => (3, "=="),
        BlockBinaryOp::Ne => (3, "!="),
        BlockBinaryOp::Lt => (3, "<"),
        BlockBinaryOp::Le => (3, "<="),
        BlockBinaryOp::Gt => (3, ">"),
        BlockBinaryOp::Ge => (3, ">="),
        BlockBinaryOp::BitOr => (4, "|"),
        BlockBinaryOp::BitXor => (5, "^"),
        BlockBinaryOp::BitAnd => (6, "&"),
        BlockBinaryOp::Shl => (7, "<<"),
        BlockBinaryOp::Shr => (7, ">>"),
        BlockBinaryOp::Add => (8, "+"),
        BlockBinaryOp::Sub => (8, "-"),
        BlockBinaryOp::Mul => (9, "*"),
        BlockBinaryOp::Div => (9, "/"),
        BlockBinaryOp::Rem => (9, "%"),
        BlockBinaryOp::Min | BlockBinaryOp::Max | BlockBinaryOp::Pow => (10, ""),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lang::block_parser::parse_block_kernel_source;

    #[test]
    fn lossless_round_trip_all_intrinsics_and_control_flow() {
        let src = r#"
kernel comprehensive_block_ops(
    weight w: nvfp4,
    weight w_s: fp8_e4m3,
    act(mut, col_major) x: u32,
    state kv: f16,
    meta idx: i32,
    out y: f32,
    param n: u32,
    param n_blk: u32,
) {
    block {
        shared s_lut: [f16; 4] align 16 = [0.0, 0.5, 1.0, 1.5];
        shared s_tile: [u32; 64];
        local reg_arr: [f32; 4];

        let tid: u32 = tid_x();
        let ty: u32 = tid_y();
        let tz: u32 = tid_z();
        let bx: u32 = bid_x();
        let by: u32 = bid_y();
        let bz: u32 = bid_z();
        let bd: u32 = bdim_x();
        let gd: u32 = gdim_x();
        let gy: u32 = gdim_y();

        comptime_for u in 0u..2u {
            reg_arr[u] = f16_to_f32(s_lut[u]);
        }
        comptime_if (true) {
            comment("stage copy");
            async_copy(s_tile[tid], x[tid], 4, align = static(4));
            async_commit();
            async_wait(0);
            sync(cta, shared);
        }

        let v4: u32x4 = vec_load<u32x4>(x, tid * 4u);
        let lane0: u32 = v4.0;
        let qv: f32 = quant_read<nvfp4>(w, w_s, 0u, 0u, tid, n_blk, 0u, outer_scale = 1.0, decode = hw_ptx, predicated = true);
        let f_val: f32 = fma(silu(qv), exp(log(sqrt(rsqrt(abs(tanh(sigmoid(1.0))))))), select(tid < n, min(max(pow(2.0, 3.0), floor(ceil(round_even(sin(0.5) + cos(0.5))))), 10.0), 0.0));
        let shuf: f32 = warp_shuffle_xor(f_val, 16u);
        let wmax: f32 = warp_reduce_max(shuf);
        let wmin: f32 = warp_reduce_min(wmax);
        let b_u32: u32 = f32_bits_to_u32(wmin);
        let back: f32 = u32_bits_to_f32(b_u32);
        let c1: u8 = f32_to_e4m3(back);
        let c2: f32 = e4m3_to_f32(c1);
        let c3: u8 = f32_to_e2m1(c2);
        let c4: f32 = e2m1_to_f32(c3) + ue8m0_to_f32(127u8);
        let c5: f16 = f32_to_f16(c4);
        let c6: bf16 = f32_to_bf16(f16_to_f32(c5));

        for_uniform s in 128u..0u shr 1 unroll 4 {
            sync(warp, none);
        }

        if_uniform (bx + by + bz + bd + gd + gy > 0u) {
            lane_if (ty + tz == 0u) {
                vec_store<u32x4>(x, tid * 4u, v4);
                kv[tid] = c5;
            } else {
                y[tid] = bf16_to_f32(c6) + f32(idx[0u]) + f32(lane0);
            }
        }
    }
    schedule {
        threads: [128, 2, 1],
        grid: [4, 2, 1],
        min_blocks: 1,
        cluster: 2,
        pdl: true,
        pdl_wait_after_preload: true,
        pdl_trigger: before_epilogue,
    }
}
"#;

        let parsed = parse_block_kernel_source(src).expect("parse comprehensive block kernel");
        let printed = print_block_kernel_source(&parsed);
        let reparsed = parse_block_kernel_source(&printed)
            .unwrap_or_else(|e| panic!("reparse failed: {e}\n{printed}"));
        assert_eq!(
            parsed, reparsed,
            "comprehensive lossless round-trip mismatch"
        );
        assert_eq!(
            print_block_kernel_source(&reparsed),
            printed,
            "printer must be idempotent"
        );
    }

    #[test]
    fn round_trips_canonical_block_ir_kernels_through_lam_and_four_passes() {
        use crate::dsl::{
            block_passes::run_block_passes, canonical::canonical_core_programs,
            lower_to_block_ir::try_lower_to_block_ir,
        };

        let mut tested = 0usize;
        for prog in canonical_core_programs() {
            let Some(Ok((kernel, _))) = try_lower_to_block_ir(&prog) else {
                continue;
            };
            let printed = print_block_kernel_source(&kernel);
            let mut reparsed = parse_block_kernel_source(&printed).unwrap_or_else(|e| {
                panic!(
                    "failed to reparse canonical BlockKernel `{}`: {e}\n{printed}",
                    kernel.name
                )
            });
            // Pass 2 deterministically re-synthesizes barrier flags, so verify all 4 passes succeed
            // and printer output is idempotent after Pass 2.
            run_block_passes(&mut reparsed).unwrap_or_else(|e| {
                panic!(
                    "reparsed canonical BlockKernel `{}` failed 4-pass verification: {e}\n{printed}",
                    kernel.name
                )
            });
            assert_eq!(
                reparsed, kernel,
                "canonical BlockKernel `{}` lossless round-trip mismatch\n{printed}",
                kernel.name
            );
            assert_eq!(
                print_block_kernel_source(&reparsed),
                printed,
                "printer not idempotent for canonical BlockKernel `{}`",
                kernel.name
            );
            tested += 1;
        }
        assert!(
            tested >= 20,
            "expected >= 20 canonical BlockIr kernels round-tripped, got {tested}"
        );
    }
}
