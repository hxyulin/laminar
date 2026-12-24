//! Thin Apple Metal Shading Language (MSL 3.1/4.0) printer for
//! [`crate::dsl::block_ir::BlockKernel`].
//!
//! Emits exact Laminar Metal ABI parameter structs (`struct <sym>_params`), device buffer
//! bindings, Pass-2-synthesized `threadgroup_barrier(mem_flags::...)` flags, and
//! simdgroup-accelerated block reductions.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write as _,
};

use crate::dsl::{
    abi::KernelAbiParam,
    block_ir::{
        AsyncCopyOp, AtomicOp, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel,
        BlockQuantAccess, BlockReduceOp, BlockStmt, BlockType, BlockUnaryOp, CodecConvertOp,
        CopyTileOp, ForStep, FragStoreOp, LaneStmt, MemSpace, MmaAccumOp, MmaSourceKind,
        MmaTailGuard, MmaTileOp, PdlOp, ScalarType, SwizzleMode, SyncOp, SyncScope, TileMmaCompute,
        VecLoadStore,
    },
    memory_model::MetalMemFlags,
    spec::QuantEncoding,
};

/// Emits a verified [`BlockKernel`] as a Metal `kernel void` compute function into `out`.
///
/// Returns `kernel.launch.default_grid`.
#[expect(
    clippy::too_many_lines,
    reason = "Emits Metal parameter struct, buffer bindings, threadgroup LUT init, and kernel body."
)]
pub fn emit_block_kernel_metal(out: &mut String, kernel: &BlockKernel) -> [u32; 3] {
    let mut atomic_int_bufs = BTreeSet::new();
    let mut atomic_float_bufs = BTreeSet::new();
    scan_metal_atomic_block_stmts(&kernel.body, &mut atomic_int_bufs, &mut atomic_float_bufs);

    let mut scalar_names = BTreeSet::new();
    let mut var_types = BTreeMap::new();
    let mut scalar_fields = Vec::new();
    let mut sig_parts = Vec::new();
    let mut buf_idx = 0usize;

    for param in &kernel.abi.params {
        match param {
            KernelAbiParam::Buffer(arg) => {
                let is_atomic =
                    atomic_int_bufs.contains(&arg.name) || atomic_float_bufs.contains(&arg.name);
                if is_atomic {
                    sig_parts.push(format!(
                        "device atomic_uint* {} [[buffer({buf_idx})]]",
                        metal_safe_ident(&arg.name)
                    ));
                } else {
                    let const_q = if arg.read_only { "const " } else { "" };
                    let mty = arg.encoding.metal_storage_type();
                    sig_parts.push(format!(
                        "device {const_q}{mty}* {} [[buffer({buf_idx})]]",
                        metal_safe_ident(&arg.name)
                    ));
                }
                buf_idx += 1;
            }
            KernelAbiParam::Scalar(s) => {
                let mty = metal_abi_scalar_type(s.encoding);
                scalar_fields.push(format!("    {mty} {};", metal_safe_ident(&s.name)));
                scalar_names.insert(s.name.clone());
                var_types.insert(s.name.clone(), ScalarType::from_quant_encoding(s.encoding));
            }
        }
    }

    if !scalar_fields.is_empty() {
        let _ = writeln!(out, "\nstruct {}_params {{", kernel.name);
        for f in &scalar_fields {
            let _ = writeln!(out, "{f}");
        }
        let _ = writeln!(out, "}};\n");
        sig_parts.push(format!(
            "constant {}_params& p [[buffer({buf_idx})]]",
            kernel.name
        ));
    }

    sig_parts.push("uint3 tgid [[threadgroup_position_in_grid]]".to_owned());
    sig_parts.push("uint3 grid_size [[threadgroups_per_grid]]".to_owned());
    sig_parts.push("uint tid [[thread_index_in_threadgroup]]".to_owned());
    sig_parts.push("uint3 tpg_v [[threads_per_threadgroup]]".to_owned());
    sig_parts.push("uint sg [[simdgroup_index_in_threadgroup]]".to_owned());
    sig_parts.push("uint lane [[thread_index_in_simdgroup]]".to_owned());

    let launch_threads =
        kernel.launch.block_dim[0] * kernel.launch.block_dim[1] * kernel.launch.block_dim[2];
    let max_tg_attr = if launch_threads > 0 && launch_threads <= 1024 {
        format!("[[max_total_threads_per_threadgroup({launch_threads})]]\n")
    } else {
        String::new()
    };
    let _ = writeln!(
        out,
        "// Lowered via Laminar BlockIr (4-pass verified)\n\
         {max_tg_attr}kernel void {}(\n    {}\n) {{",
        kernel.name,
        sig_parts.join(",\n    ")
    );
    let _ = writeln!(
        out,
        "    (void)tgid; (void)grid_size; (void)tid; (void)tpg_v; (void)sg; (void)lane;"
    );

    let mut has_shared_inits = false;
    for alloc in &kernel.shared_allocs {
        let sname = metal_safe_ident(&alloc.name);
        if atomic_int_bufs.contains(&alloc.name) || atomic_float_bufs.contains(&alloc.name) {
            let _ = writeln!(out, "    threadgroup atomic_uint {sname}[{}];", alloc.count);
        } else {
            let mty = metal_scalar_type(alloc.elem_ty);
            let _ = writeln!(out, "    threadgroup {mty} {sname}[{}];", alloc.count);
        }
        if alloc.init_values.is_some() {
            has_shared_inits = true;
        }
    }
    if has_shared_inits {
        let _ = writeln!(
            out,
            "    {{\n        const uint _lam_n_threads = tpg_v.x * tpg_v.y * tpg_v.z;"
        );
        for alloc in &kernel.shared_allocs {
            if let Some(vals) = &alloc.init_values {
                let mty = metal_scalar_type(alloc.elem_ty);
                let sname = metal_safe_ident(&alloc.name);
                let lits: Vec<String> = vals
                    .iter()
                    .map(|&v| format_metal_init_lit(v, alloc.elem_ty))
                    .collect();
                let _ = writeln!(
                    out,
                    "        constexpr {mty} _lam_init_{sname}[{}] = {{ {} }};\n\
                     \x20       for (uint _lam_i = tid; _lam_i < {}u; _lam_i += _lam_n_threads) {{\n\
                     \x20           {sname}[_lam_i] = _lam_init_{sname}[_lam_i];\n\
                     \x20       }}",
                    vals.len(),
                    lits.join(", "),
                    vals.len()
                );
            }
        }
        let _ = writeln!(
            out,
            "        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }}"
        );
    }

    let launch_threads =
        kernel.launch.block_dim[0] * kernel.launch.block_dim[1] * kernel.launch.block_dim[2];
    let frag_plans = analyze_metal_frag_plans(&kernel.body, launch_threads);
    let any_sg_frag = frag_plans.values().any(|p| p.can_sg);
    if any_sg_frag {
        let num_sgs = (launch_threads / 32).max(1);
        let _ = writeln!(out, "    threadgroup float _lam_sg_tmp[{}];", num_sgs * 64);
    }

    let mut ctx = MetalPrinter {
        scalar_names,
        var_types,
        atomic_u32_bufs: atomic_int_bufs,
        atomic_f32_bufs: atomic_float_bufs,
        frag_plans,
        reduce_id: 0,
        launch_threads,
    };
    ctx.emit_block_stmts(out, &kernel.body, 1);

    let _ = writeln!(out, "}}");
    kernel.launch.default_grid
}

fn scan_metal_atomic_block_stmts(
    stmts: &[BlockStmt],
    u32_bufs: &mut BTreeSet<String>,
    f32_bufs: &mut BTreeSet<String>,
) {
    for stmt in stmts {
        match stmt {
            BlockStmt::AtomicRmw { buf, elem_ty, .. } => {
                if *elem_ty == ScalarType::F32 {
                    f32_bufs.insert(buf.clone());
                } else {
                    u32_bufs.insert(buf.clone());
                }
            }
            BlockStmt::UniformIf {
                then_body,
                else_body,
                ..
            }
            | BlockStmt::ComptimeIf {
                then_body,
                else_body,
                ..
            } => {
                scan_metal_atomic_block_stmts(then_body, u32_bufs, f32_bufs);
                scan_metal_atomic_block_stmts(else_body, u32_bufs, f32_bufs);
            }
            BlockStmt::UniformFor { body, .. } | BlockStmt::ComptimeFor { body, .. } => {
                scan_metal_atomic_block_stmts(body, u32_bufs, f32_bufs);
            }
            BlockStmt::LanePredicated { body, .. } | BlockStmt::LaneFor { body, .. } => {
                scan_metal_atomic_lane_stmts(body, u32_bufs, f32_bufs);
            }
            BlockStmt::LaneIf {
                then_body,
                else_body,
                ..
            } => {
                scan_metal_atomic_lane_stmts(then_body, u32_bufs, f32_bufs);
                scan_metal_atomic_lane_stmts(else_body, u32_bufs, f32_bufs);
            }
            BlockStmt::MmaTile(mma) => {
                scan_metal_atomic_block_stmts(&mma.fast_body, u32_bufs, f32_bufs);
                if let MmaTailGuard::UniformGuarded { tail_fallback, .. } = &mma.tail_guard {
                    scan_metal_atomic_block_stmts(tail_fallback, u32_bufs, f32_bufs);
                }
            }
            BlockStmt::FragStore(fs) => {
                if let Some(MmaTailGuard::UniformGuarded { tail_fallback, .. }) = &fs.guard {
                    scan_metal_atomic_block_stmts(tail_fallback, u32_bufs, f32_bufs);
                }
            }
            _ => {}
        }
    }
}

fn scan_metal_atomic_lane_stmts(
    stmts: &[LaneStmt],
    u32_bufs: &mut BTreeSet<String>,
    f32_bufs: &mut BTreeSet<String>,
) {
    for stmt in stmts {
        match stmt {
            LaneStmt::AtomicRmw { buf, elem_ty, .. } => {
                if *elem_ty == ScalarType::F32 {
                    f32_bufs.insert(buf.clone());
                } else {
                    u32_bufs.insert(buf.clone());
                }
            }
            LaneStmt::If {
                then_body,
                else_body,
                ..
            }
            | LaneStmt::ComptimeIf {
                then_body,
                else_body,
                ..
            } => {
                scan_metal_atomic_lane_stmts(then_body, u32_bufs, f32_bufs);
                scan_metal_atomic_lane_stmts(else_body, u32_bufs, f32_bufs);
            }
            LaneStmt::For { body, .. } | LaneStmt::ComptimeFor { body, .. } => {
                scan_metal_atomic_lane_stmts(body, u32_bufs, f32_bufs);
            }
            _ => {}
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct MetalFragPlan {
    a_ty: ScalarType,
    b_ty: ScalarType,
    m: u32,
    n: u32,
    k: u32,
    b_transposed: bool,
    can_m4: bool,
    can_sg: bool,
}

fn analyze_metal_frag_plans(
    stmts: &[BlockStmt],
    launch_threads: u32,
) -> BTreeMap<String, MetalFragPlan> {
    fn visit(
        stmts: &[BlockStmt],
        launch_threads: u32,
        plans: &mut BTreeMap<String, Option<MetalFragPlan>>,
    ) {
        for stmt in stmts {
            match stmt {
                BlockStmt::MmaAccum(ma) => {
                    let tile_m = u32::from(ma.m);
                    let tile_n = u32::from(ma.n);
                    let tile_k = u32::from(ma.k);
                    let sg_ok = launch_threads >= 32
                        && launch_threads.is_multiple_of(32)
                        && ma.a_swizzle == SwizzleMode::None
                        && ma.b_swizzle == SwizzleMode::None
                        && ma.a_ty == ma.b_ty;
                    let can_m4 = sg_ok
                        && tile_m >= 16
                        && tile_n >= 16
                        && tile_k >= 16
                        && tile_m.is_multiple_of(16)
                        && tile_n.is_multiple_of(16)
                        && tile_k.is_multiple_of(16)
                        && matches!(
                            ma.a_ty,
                            ScalarType::F16 | ScalarType::Bf16 | ScalarType::F32
                        );
                    let can_sg = sg_ok
                        && tile_m.is_multiple_of(8)
                        && tile_n.is_multiple_of(8)
                        && tile_k.is_multiple_of(8)
                        && matches!(ma.a_ty, ScalarType::F16 | ScalarType::F32);
                    let cand = (can_m4 || can_sg).then_some(MetalFragPlan {
                        a_ty: ma.a_ty,
                        b_ty: ma.b_ty,
                        m: tile_m,
                        n: tile_n,
                        k: tile_k,
                        b_transposed: ma.b_transposed,
                        can_m4,
                        can_sg,
                    });
                    match plans.get_mut(&ma.acc) {
                        None => {
                            plans.insert(ma.acc.clone(), cand);
                        }
                        Some(existing) => {
                            let compatible = matches!(
                                (*existing, cand),
                                (Some(prev), Some(next))
                                    if prev.a_ty == next.a_ty
                                        && prev.b_ty == next.b_ty
                                        && prev.m == next.m
                                        && prev.n == next.n
                                        && prev.k == next.k
                                        && prev.b_transposed == next.b_transposed
                            );
                            if !compatible {
                                *existing = None;
                            }
                        }
                    }
                }
                BlockStmt::UniformIf {
                    then_body,
                    else_body,
                    ..
                }
                | BlockStmt::ComptimeIf {
                    then_body,
                    else_body,
                    ..
                } => {
                    visit(then_body, launch_threads, plans);
                    visit(else_body, launch_threads, plans);
                }
                BlockStmt::UniformFor { body, .. } | BlockStmt::ComptimeFor { body, .. } => {
                    visit(body, launch_threads, plans);
                }
                _ => {}
            }
        }
    }
    let mut plans: BTreeMap<String, Option<MetalFragPlan>> = BTreeMap::new();
    visit(stmts, launch_threads, &mut plans);
    plans
        .into_iter()
        .filter_map(|(k, v)| v.map(|p| (k, p)))
        .collect()
}

struct MetalPrinter {
    scalar_names: BTreeSet<String>,
    var_types: BTreeMap<String, ScalarType>,
    atomic_u32_bufs: BTreeSet<String>,
    atomic_f32_bufs: BTreeSet<String>,
    frag_plans: BTreeMap<String, MetalFragPlan>,
    reduce_id: usize,
    launch_threads: u32,
}

impl MetalPrinter {
    #[expect(
        clippy::too_many_lines,
        reason = "Directly prints every BlockStmt variant to Metal MSL."
    )]
    fn emit_block_stmts(&mut self, out: &mut String, stmts: &[BlockStmt], indent: usize) {
        let pad = "    ".repeat(indent);
        for stmt in stmts {
            match stmt {
                BlockStmt::Let { name, ty, expr } => {
                    if let BlockType::Scalar(st) = ty {
                        self.var_types.insert(name.clone(), *st);
                    }
                    let mty = metal_block_type(*ty);
                    let sname = metal_safe_ident(name);
                    let rhs = self.emit_expr(expr);
                    let _ = writeln!(out, "{pad}{mty} {sname} = {rhs};");
                }
                BlockStmt::LocalArray { name, elem_ty, len } => {
                    let mty = metal_scalar_type(*elem_ty);
                    let sname = metal_safe_ident(name);
                    let _ = writeln!(out, "{pad}{mty} {sname}[{len}];");
                }
                BlockStmt::Assign { name, expr } => {
                    let sname = metal_safe_ident(name);
                    let rhs = self.emit_expr(expr);
                    let _ = writeln!(out, "{pad}{sname} = {rhs};");
                }
                BlockStmt::Store {
                    buf, index, value, ..
                } => {
                    self.emit_scalar_store(out, buf, index, value, &pad);
                }
                BlockStmt::AtomicRmw {
                    dst,
                    space,
                    buf,
                    elem_ty,
                    index,
                    value,
                    op,
                } => {
                    self.emit_atomic_rmw(
                        out,
                        dst.as_deref(),
                        *space,
                        buf,
                        *elem_ty,
                        index,
                        value,
                        *op,
                        &pad,
                    );
                }
                BlockStmt::VecStore(vs) => {
                    self.emit_vec_store(out, vs, &pad);
                }
                BlockStmt::UniformEarlyReturn { cond } => {
                    let c = self.emit_expr(cond);
                    let _ = writeln!(out, "{pad}if ({c}) return;");
                }
                BlockStmt::UniformIf {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = self.emit_expr(cond);
                    let _ = writeln!(out, "{pad}if ({c}) {{");
                    self.emit_block_stmts(out, then_body, indent + 1);
                    if !else_body.is_empty() {
                        let _ = writeln!(out, "{pad}}} else {{");
                        self.emit_block_stmts(out, else_body, indent + 1);
                    }
                    let _ = writeln!(out, "{pad}}}");
                }
                BlockStmt::UniformFor {
                    var,
                    ty,
                    start,
                    end,
                    step,
                    body,
                    ..
                } => {
                    self.var_types.insert(var.clone(), *ty);
                    let mty = metal_scalar_type(*ty);
                    let svar = metal_safe_ident(var);
                    let s = self.emit_expr(start);
                    let e = self.emit_expr(end);
                    match step {
                        ForStep::Add(st) => {
                            let st_s = self.emit_expr(st);
                            let _ = writeln!(
                                out,
                                "{pad}for ({mty} {svar} = {s}; {svar} < {e}; {svar} += {st_s}) {{"
                            );
                        }
                        ForStep::Shr(shift) => {
                            let _ = writeln!(
                                out,
                                "{pad}for ({mty} {svar} = {s}; {svar} > {e}; {svar} >>= {shift}u) {{"
                            );
                        }
                    }
                    self.emit_block_stmts(out, body, indent + 1);
                    let _ = writeln!(out, "{pad}}}");
                }
                BlockStmt::LanePredicated { cond, body } => {
                    let c = self.emit_expr(cond);
                    let _ = writeln!(out, "{pad}if ({c}) {{");
                    self.emit_lane_stmts(out, body, indent + 1);
                    let _ = writeln!(out, "{pad}}}");
                }
                BlockStmt::LaneIf {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = self.emit_expr(cond);
                    let _ = writeln!(out, "{pad}if ({c}) {{");
                    self.emit_lane_stmts(out, then_body, indent + 1);
                    if !else_body.is_empty() {
                        let _ = writeln!(out, "{pad}}} else {{");
                        self.emit_lane_stmts(out, else_body, indent + 1);
                    }
                    let _ = writeln!(out, "{pad}}}");
                }
                BlockStmt::LaneFor {
                    var,
                    ty,
                    start,
                    end,
                    step,
                    body,
                    ..
                } => {
                    self.var_types.insert(var.clone(), *ty);
                    let mty = metal_scalar_type(*ty);
                    let svar = metal_safe_ident(var);
                    let s = self.emit_expr(start);
                    let e = self.emit_expr(end);
                    match step {
                        ForStep::Add(st) => {
                            let st_s = self.emit_expr(st);
                            let _ = writeln!(
                                out,
                                "{pad}for ({mty} {svar} = {s}; {svar} < {e}; {svar} += {st_s}) {{"
                            );
                        }
                        ForStep::Shr(shift) => {
                            let _ = writeln!(
                                out,
                                "{pad}for ({mty} {svar} = {s}; {svar} > {e}; {svar} >>= {shift}u) {{"
                            );
                        }
                    }
                    self.emit_lane_stmts(out, body, indent + 1);
                    let _ = writeln!(out, "{pad}}}");
                }
                BlockStmt::Sync(op) => {
                    emit_metal_sync(out, op, &pad);
                }
                BlockStmt::BlockReduce {
                    dst,
                    op,
                    value,
                    scratch,
                    width,
                    trailing_barrier,
                } => {
                    self.var_types.insert(dst.clone(), ScalarType::F32);
                    let sdst = metal_safe_ident(dst);
                    let sscr = metal_safe_ident(scratch);
                    let val = self.emit_expr(value);
                    let rid = self.reduce_id;
                    self.reduce_id += 1;
                    let sgs = (*width).max(32).div_ceil(32);
                    let simd_fn = match op {
                        BlockReduceOp::Sum => "simd_sum",
                        BlockReduceOp::Max => "simd_max",
                        BlockReduceOp::Min => "simd_min",
                    };
                    let init_lit = match op {
                        BlockReduceOp::Sum => "0.0f",
                        BlockReduceOp::Max => "-3.402823466e38f",
                        BlockReduceOp::Min => "3.402823466e38f",
                    };
                    let comb = match op {
                        BlockReduceOp::Sum => {
                            format!("_rtot_{rid} += {sscr}[_rsg_{rid}]")
                        }
                        BlockReduceOp::Max => {
                            format!("_rtot_{rid} = max(_rtot_{rid}, {sscr}[_rsg_{rid}])")
                        }
                        BlockReduceOp::Min => {
                            format!("_rtot_{rid} = min(_rtot_{rid}, {sscr}[_rsg_{rid}])")
                        }
                    };
                    let _ = writeln!(out, "{pad}float _rv_{rid} = {simd_fn}({val});");
                    let _ = writeln!(out, "{pad}if (lane == 0u) {sscr}[sg] = _rv_{rid};");
                    let _ = writeln!(out, "{pad}threadgroup_barrier(mem_flags::mem_threadgroup);");
                    let _ = writeln!(out, "{pad}if (tid == 0u) {{");
                    let _ = writeln!(out, "{pad}    float _rtot_{rid} = {init_lit};");
                    let _ = writeln!(
                        out,
                        "{pad}    for (uint _rsg_{rid} = 0u; _rsg_{rid} < {sgs}u; ++_rsg_{rid}) {comb};"
                    );
                    let _ = writeln!(out, "{pad}    {sscr}[0] = _rtot_{rid};");
                    let _ = writeln!(out, "{pad}}}");
                    let _ = writeln!(out, "{pad}threadgroup_barrier(mem_flags::mem_threadgroup);");
                    let _ = writeln!(out, "{pad}float {sdst} = {sscr}[0];");
                    if *trailing_barrier {
                        let _ =
                            writeln!(out, "{pad}threadgroup_barrier(mem_flags::mem_threadgroup);");
                    }
                }
                BlockStmt::AsyncCopy(AsyncCopyOp::Copy {
                    dst_shared,
                    dst_index,
                    src_global,
                    src_index,
                    ..
                }) => {
                    let sd = metal_safe_ident(dst_shared);
                    let sg = metal_safe_ident(src_global);
                    let di = self.emit_expr(dst_index);
                    let si = self.emit_expr(src_index);
                    let _ = writeln!(out, "{pad}{sd}[{di}] = {sg}[{si}];");
                }
                BlockStmt::AsyncCopy(AsyncCopyOp::CommitGroup | AsyncCopyOp::WaitGroup { .. })
                | BlockStmt::Pdl(PdlOp::Wait | PdlOp::Trigger) => {}
                BlockStmt::MmaTile(mma) => match &mma.tail_guard {
                    MmaTailGuard::StaticallyFull => {
                        let _ = writeln!(
                            out,
                            "{pad}// MmaTile `{}` fast path ({}x{}x{}, A={}, B={})",
                            mma.label, mma.m, mma.n, mma.k, mma.a_buf, mma.b_buf
                        );
                        if let Some(comp) = &mma.compute {
                            self.emit_tile_mma_compute(out, mma, comp, indent);
                        }
                        if !mma.fast_body.is_empty() {
                            self.emit_block_stmts(out, &mma.fast_body, indent);
                        }
                    }
                    MmaTailGuard::UniformGuarded {
                        guard_cond,
                        tail_fallback,
                    } => {
                        let g = self.emit_expr(guard_cond);
                        let _ = writeln!(out, "{pad}if ({g}) {{");
                        let inner_pad = "    ".repeat(indent + 1);
                        let _ = writeln!(
                            out,
                            "{inner_pad}// MmaTile `{}` fast path ({}x{}x{}, A={}, B={})",
                            mma.label, mma.m, mma.n, mma.k, mma.a_buf, mma.b_buf
                        );
                        if let Some(comp) = &mma.compute {
                            self.emit_tile_mma_compute(out, mma, comp, indent + 1);
                        }
                        if !mma.fast_body.is_empty() {
                            self.emit_block_stmts(out, &mma.fast_body, indent + 1);
                        }
                        let _ = writeln!(out, "{pad}}} else {{");
                        self.emit_block_stmts(out, tail_fallback, indent + 1);
                        let _ = writeln!(out, "{pad}}}");
                    }
                },
                BlockStmt::CopyTile(ct) => {
                    self.emit_copy_tile(out, ct, indent);
                }
                BlockStmt::FragZero {
                    name,
                    rows,
                    cols,
                    elem_ty,
                } => {
                    self.emit_frag_zero(out, name, *rows, *cols, *elem_ty, indent);
                }
                BlockStmt::MmaAccum(ma) => {
                    self.emit_mma_accum(out, ma, indent);
                }
                BlockStmt::FragStore(fs) => {
                    self.emit_frag_store(out, fs, indent);
                }
                BlockStmt::ComptimeIf { .. } | BlockStmt::ComptimeFor { .. } => {
                    let _ = writeln!(out, "{pad}// [unreachable: comptime specialized by Pass 0]");
                }
                BlockStmt::Comment(c) => {
                    let _ = writeln!(out, "{pad}// {c}");
                }
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Directly prints every LaneStmt variant to Metal MSL."
    )]
    fn emit_lane_stmts(&mut self, out: &mut String, stmts: &[LaneStmt], indent: usize) {
        let pad = "    ".repeat(indent);
        for stmt in stmts {
            match stmt {
                LaneStmt::Let { name, ty, expr } => {
                    if let BlockType::Scalar(st) = ty {
                        self.var_types.insert(name.clone(), *st);
                    }
                    let mty = metal_block_type(*ty);
                    let sname = metal_safe_ident(name);
                    let rhs = self.emit_expr(expr);
                    let _ = writeln!(out, "{pad}{mty} {sname} = {rhs};");
                }
                LaneStmt::LocalArray { name, elem_ty, len } => {
                    let mty = metal_scalar_type(*elem_ty);
                    let sname = metal_safe_ident(name);
                    let _ = writeln!(out, "{pad}{mty} {sname}[{len}];");
                }
                LaneStmt::Assign { name, expr } => {
                    let sname = metal_safe_ident(name);
                    let rhs = self.emit_expr(expr);
                    let _ = writeln!(out, "{pad}{sname} = {rhs};");
                }
                LaneStmt::Store {
                    buf, index, value, ..
                } => {
                    self.emit_scalar_store(out, buf, index, value, &pad);
                }
                LaneStmt::AtomicRmw {
                    dst,
                    space,
                    buf,
                    elem_ty,
                    index,
                    value,
                    op,
                } => {
                    self.emit_atomic_rmw(
                        out,
                        dst.as_deref(),
                        *space,
                        buf,
                        *elem_ty,
                        index,
                        value,
                        *op,
                        &pad,
                    );
                }
                LaneStmt::VecStore(vs) => {
                    self.emit_vec_store(out, vs, &pad);
                }
                LaneStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = self.emit_expr(cond);
                    let _ = writeln!(out, "{pad}if ({c}) {{");
                    self.emit_lane_stmts(out, then_body, indent + 1);
                    if !else_body.is_empty() {
                        let _ = writeln!(out, "{pad}}} else {{");
                        self.emit_lane_stmts(out, else_body, indent + 1);
                    }
                    let _ = writeln!(out, "{pad}}}");
                }
                LaneStmt::For {
                    var,
                    ty,
                    start,
                    end,
                    step,
                    body,
                    ..
                } => {
                    self.var_types.insert(var.clone(), *ty);
                    let mty = metal_scalar_type(*ty);
                    let svar = metal_safe_ident(var);
                    let s = self.emit_expr(start);
                    let e = self.emit_expr(end);
                    match step {
                        ForStep::Add(st) => {
                            let st_s = self.emit_expr(st);
                            let _ = writeln!(
                                out,
                                "{pad}for ({mty} {svar} = {s}; {svar} < {e}; {svar} += {st_s}) {{"
                            );
                        }
                        ForStep::Shr(shift) => {
                            let _ = writeln!(
                                out,
                                "{pad}for ({mty} {svar} = {s}; {svar} > {e}; {svar} >>= {shift}u) {{"
                            );
                        }
                    }
                    self.emit_lane_stmts(out, body, indent + 1);
                    let _ = writeln!(out, "{pad}}}");
                }
                LaneStmt::ComptimeIf { .. } | LaneStmt::ComptimeFor { .. } => {
                    let _ = writeln!(out, "{pad}// [unreachable: comptime specialized by Pass 0]");
                }
                LaneStmt::Comment(c) => {
                    let _ = writeln!(out, "{pad}// {c}");
                }
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Emits both Apple10 Metal 4 mpp::tensor_ops::matmul2d and MSL 3.1 cooperative tiled FMA fallback."
    )]
    fn emit_tile_mma_compute(
        &self,
        out: &mut String,
        mma: &MmaTileOp,
        comp: &TileMmaCompute,
        indent: usize,
    ) {
        let pad = "    ".repeat(indent);
        let pad1 = "    ".repeat(indent + 1);
        let a_buf = metal_safe_ident(&mma.a_buf);
        let b_buf = metal_safe_ident(&mma.b_buf);
        let c_buf = metal_safe_ident(&comp.c_shared);
        let lda = self.emit_expr(&comp.lda);
        let ldb = self.emit_expr(&comp.ldb);
        let a_off = self.emit_expr(&comp.a_offset);
        let b_off = self.emit_expr(&comp.b_offset);
        let mv = self.emit_expr(&comp.m_valid);
        let nv = self.emit_expr(&comp.n_valid);
        let m = mma.m;
        let n = mma.n;
        let k = mma.k;
        let a_mty = metal_scalar_type(comp.a_ty);
        let b_mty = metal_scalar_type(comp.b_ty);
        let can_metal4 = self.launch_threads >= 32
            && self.launch_threads.is_multiple_of(32)
            && matches!(
                comp.a_ty,
                ScalarType::F16 | ScalarType::Bf16 | ScalarType::F32
            )
            && matches!(
                comp.b_ty,
                ScalarType::F16 | ScalarType::Bf16 | ScalarType::F32
            )
            && m > 0
            && n > 0
            && k > 0;

        let _ = writeln!(out, "{pad}{{");
        let _ = writeln!(out, "{pad1}const uint _lda = uint({lda});");
        let _ = writeln!(out, "{pad1}const uint _ldb = uint({ldb});");
        let _ = writeln!(out, "{pad1}const ulong _a_off = ulong({a_off});");
        let _ = writeln!(out, "{pad1}const ulong _b_off = ulong({b_off});");
        let _ = writeln!(out, "{pad1}const uint _mv = min(uint({mv}), {m}u);");
        let _ = writeln!(out, "{pad1}const uint _nv = min(uint({nv}), {n}u);");
        if let Some(d) = &comp.direct_dst {
            let ldc = self.emit_expr(&d.ldc);
            let c_off = self.emit_expr(&d.c_offset);
            let _ = writeln!(out, "{pad1}const uint _ldc = uint({ldc});");
            let _ = writeln!(out, "{pad1}const ulong _c_off = ulong({c_off});");
        }

        if can_metal4 {
            let sgs = self.launch_threads / 32;
            let a_space = match mma.a_src {
                MmaSourceKind::SharedTile => "threadgroup",
                MmaSourceKind::DeviceTensor => "device",
            };
            let b_space = match mma.b_src {
                MmaSourceKind::SharedTile => "threadgroup",
                MmaSourceKind::DeviceTensor => "device",
            };
            let a_ptr = match mma.a_src {
                MmaSourceKind::SharedTile => format!("{a_buf} + _a_off"),
                MmaSourceKind::DeviceTensor => {
                    format!("const_cast<device {a_mty}*>({a_buf}) + _a_off")
                }
            };
            let b_ptr = match mma.b_src {
                MmaSourceKind::SharedTile => format!("{b_buf} + _b_off"),
                MmaSourceKind::DeviceTensor => {
                    format!("const_cast<device {b_mty}*>({b_buf}) + _b_off")
                }
            };
            let b_ext1 = if comp.transpose_b {
                "int(_nv)".to_owned()
            } else {
                format!("{k}")
            };
            let tb_bool = if comp.transpose_b { "true" } else { "false" };
            let _ = writeln!(
                out,
                "#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)"
            );
            let _ = writeln!(
                out,
                "{pad1}constexpr auto _desc = mpp::tensor_ops::matmul2d_descriptor(\n\
                 {pad1}    {m}, {n}, {k}, false, {tb_bool}, false,\n\
                 {pad1}    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate\n\
                 {pad1});\n\
                 {pad1}mpp::tensor_ops::matmul2d<_desc, execution_simdgroups<{sgs}>> _op;\n\
                 {pad1}auto _tA0 = tensor<{a_space} {a_mty}, dextents<int, 2>, tensor_inline>(\n\
                 {pad1}    {a_ptr}, dextents<int, 2>(int(_lda), int(_mv))\n\
                 {pad1});\n\
                 {pad1}auto _tB0 = tensor<{b_space} {b_mty}, dextents<int, 2>, tensor_inline>(\n\
                 {pad1}    {b_ptr}, dextents<int, 2>(int(_ldb), {b_ext1})\n\
                 {pad1});\n\
                 {pad1}auto _tA = _tA0.slice(0, 0);\n\
                 {pad1}auto _tB = _tB0.slice(0, 0);\n\
                 {pad1}auto _c_coop = _op.get_destination_cooperative_tensor<decltype(_tA), decltype(_tB), float>();"
            );
            if comp.direct_dst.is_some() || comp.zero_init_c {
                let _ = writeln!(
                    out,
                    "{pad1}#pragma clang loop unroll(full)\n\
                     {pad1}for (int _ci = 0; _ci < _c_coop.get_capacity(); ++_ci) {{\n\
                     {pad1}    if (_c_coop.is_valid_element(_ci)) _c_coop[_ci] = 0.0f;\n\
                     {pad1}}}"
                );
            } else {
                let _ = writeln!(
                    out,
                    "{pad1}#pragma clang loop unroll(full)\n\
                     {pad1}for (int _ci = 0; _ci < _c_coop.get_capacity(); ++_ci) {{\n\
                     {pad1}    if (_c_coop.is_valid_element(_ci)) {{\n\
                     {pad1}        auto _idx = _c_coop.get_multidimensional_index(_ci);\n\
                     {pad1}        uint _r = uint(_idx[1]);\n\
                     {pad1}        uint _c = uint(_idx[0]);\n\
                     {pad1}        _c_coop[_ci] = (_r < _mv && _c < _nv) ? {c_buf}[_r * {n}u + _c] : 0.0f;\n\
                     {pad1}    }}\n\
                     {pad1}}}"
                );
            }
            let _ = writeln!(out, "{pad1}_op.run(_tA, _tB, _c_coop);");
            if let Some(d) = &comp.direct_dst {
                let d_buf = metal_safe_ident(&d.dst_buf);
                let d_ty = metal_scalar_type(d.dst_ty);
                let write_stmt = if d.add_inplace {
                    format!("{d_buf}[_di] = {d_ty}(float({d_buf}[_di]) + _c_coop[_ci]);")
                } else {
                    format!("{d_buf}[_di] = {d_ty}(_c_coop[_ci]);")
                };
                let _ = writeln!(
                    out,
                    "{pad1}#pragma clang loop unroll(full)\n\
                     {pad1}for (int _ci = 0; _ci < _c_coop.get_capacity(); ++_ci) {{\n\
                     {pad1}    if (_c_coop.is_valid_element(_ci)) {{\n\
                     {pad1}        auto _idx = _c_coop.get_multidimensional_index(_ci);\n\
                     {pad1}        uint _r = uint(_idx[1]);\n\
                     {pad1}        uint _c = uint(_idx[0]);\n\
                     {pad1}        if (_r < _mv && _c < _nv) {{\n\
                     {pad1}            ulong _di = _c_off + ulong(_r) * ulong(_ldc) + ulong(_c);\n\
                     {pad1}            {write_stmt}\n\
                     {pad1}        }}\n\
                     {pad1}    }}\n\
                     {pad1}}}"
                );
            } else {
                let else_zero = if comp.zero_init_c {
                    format!(
                        " else if (_r < {m}u && _c < {n}u) {{ {c_buf}[_r * {n}u + _c] = 0.0f; }}"
                    )
                } else {
                    String::new()
                };
                let _ = writeln!(
                    out,
                    "{pad1}#pragma clang loop unroll(full)\n\
                     {pad1}for (int _ci = 0; _ci < _c_coop.get_capacity(); ++_ci) {{\n\
                     {pad1}    if (_c_coop.is_valid_element(_ci)) {{\n\
                     {pad1}        auto _idx = _c_coop.get_multidimensional_index(_ci);\n\
                     {pad1}        uint _r = uint(_idx[1]);\n\
                     {pad1}        uint _c = uint(_idx[0]);\n\
                     {pad1}        if (_r < _mv && _c < _nv) {{\n\
                     {pad1}            {c_buf}[_r * {n}u + _c] = _c_coop[_ci];\n\
                     {pad1}        }}{else_zero}\n\
                     {pad1}    }}\n\
                     {pad1}}}"
                );
            }
            let _ = writeln!(out, "#else");
        }

        // Cooperative CTA tiled FMA (MSL 3.1 fallback / non-M4 types)
        let b_index = if comp.transpose_b {
            "_b_off + ulong(_c) * ulong(_ldb) + ulong(_kk)"
        } else {
            "_b_off + ulong(_kk) * ulong(_ldb) + ulong(_c)"
        };
        let (init_acc, store_line, oob_else) = if let Some(d) = &comp.direct_dst {
            let d_buf = metal_safe_ident(&d.dst_buf);
            let d_ty = metal_scalar_type(d.dst_ty);
            let di = "_c_off + ulong(_r) * ulong(_ldc) + ulong(_c)";
            let init = if d.add_inplace {
                format!("float({d_buf}[{di}])")
            } else {
                "0.0f".to_owned()
            };
            (
                init,
                format!("{d_buf}[{di}] = {d_ty}(_acc);"),
                String::new(),
            )
        } else {
            let init = if comp.zero_init_c {
                "0.0f".to_owned()
            } else {
                format!("{c_buf}[_mn]")
            };
            let oob = if comp.zero_init_c {
                format!(" else {{ {c_buf}[_mn] = 0.0f; }}")
            } else {
                String::new()
            };
            (init, format!("{c_buf}[_mn] = _acc;"), oob)
        };
        let mn_total = m * n;
        let _ = writeln!(
            out,
            "{pad1}const uint _n_threads = tpg_v.x * tpg_v.y * tpg_v.z;\n\
             {pad1}for (uint _mn = tid; _mn < {mn_total}u; _mn += _n_threads) {{\n\
             {pad1}    uint _r = _mn / {n}u;\n\
             {pad1}    uint _c = _mn % {n}u;\n\
             {pad1}    if (_r < _mv && _c < _nv) {{\n\
             {pad1}        float _acc = {init_acc};\n\
             {pad1}        for (uint _kk = 0u; _kk < {k}u; ++_kk) {{\n\
             {pad1}            float _av = float({a_buf}[_a_off + ulong(_r) * ulong(_lda) + ulong(_kk)]);\n\
             {pad1}            float _bv = float({b_buf}[{b_index}]);\n\
             {pad1}            _acc = fma(_av, _bv, _acc);\n\
             {pad1}        }}\n\
             {pad1}        {store_line}\n\
             {pad1}    }}{oob_else}\n\
             {pad1}}}"
        );
        if can_metal4 {
            let _ = writeln!(out, "#endif");
        }
        let _ = writeln!(out, "{pad}}}");
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Emits vectorized half4/float4/uint4 CopyTile fast path with exact XOR swizzle & scalar fallback."
    )]
    fn emit_copy_tile(&self, out: &mut String, ct: &CopyTileOp, indent: usize) {
        let pad = "    ".repeat(indent);
        let pad1 = "    ".repeat(indent + 1);
        let src_buf = metal_safe_ident(&ct.src_buf);
        let dst_buf = metal_safe_ident(&ct.dst_buf);
        let src_off = self.emit_expr(&ct.src_offset);
        let src_stride = self.emit_expr(&ct.src_stride);
        let dst_off = self.emit_expr(&ct.dst_offset);
        let dst_stride = self.emit_expr(&ct.dst_stride);
        let rlim = ct
            .row_limit
            .as_ref()
            .map_or_else(|| format!("{}u", ct.rows), |e| self.emit_expr(e));
        let clim = ct
            .col_limit
            .as_ref()
            .map_or_else(|| format!("{}u", ct.cols), |e| self.emit_expr(e));
        let total = ct.rows * ct.cols;
        let swizzle_src = ct.src_space == MemSpace::Shared && ct.dst_space != MemSpace::Shared;
        let swizzle_dst = ct.dst_space == MemSpace::Shared;
        let src_rel = if swizzle_src {
            metal_swizzle_offset(ct.swizzle, "_r", "_c", "_src_st")
        } else {
            "ulong(_r) * ulong(_src_st) + ulong(_c)".to_owned()
        };
        let dst_rel = if swizzle_dst {
            metal_swizzle_offset(ct.swizzle, "_r", "_c", "_dst_st")
        } else {
            "ulong(_r) * ulong(_dst_st) + ulong(_c)".to_owned()
        };
        let zero = format_metal_init_lit(0.0, ct.elem_ty);
        let assign_stmt = if ct.dst_space == MemSpace::Shared {
            format!(
                "{dst_buf}[_dst_off + {dst_rel}] = (_r < _rlim && _c < _clim) ? {src_buf}[_src_off + {src_rel}] : {zero};"
            )
        } else {
            format!(
                "if (_r < _rlim && _c < _clim) {{ {dst_buf}[_dst_off + {dst_rel}] = {src_buf}[_src_off + {src_rel}]; }}"
            )
        };

        // Pick widest vectorized type (`float4` / `uint4` / `half4` / `bfloat4`) compatible with tile width and swizzle.
        let elem_bytes = ct.elem_ty.byte_size();
        let vec_cfg: Option<(u32, &'static str, &'static str)> = if matches!(elem_bytes, 1 | 2 | 4)
            && (ct.cols as usize * elem_bytes).is_multiple_of(16)
            && crate::dsl::block_opt::swizzle_compatible_with_16b(ct.swizzle, elem_bytes)
        {
            match ct.elem_ty {
                ScalarType::F32 => Some((4, "float4", "float4(0.0f)")),
                _ => Some(((16 / elem_bytes) as u32, "uint4", "uint4(0u)")),
            }
        } else if ct.cols.is_multiple_of(4)
            && match ct.swizzle {
                SwizzleMode::None => true,
                SwizzleMode::Xor { shift, .. } => (1u32 << u32::from(shift)) >= 4,
            }
        {
            match ct.elem_ty {
                ScalarType::F16 => Some((4, "half4", "half4(0.0h)")),
                ScalarType::Bf16 => Some((4, "bfloat4", "bfloat4(0.0bf)")),
                ScalarType::F32 => Some((4, "float4", "float4(0.0f)")),
                _ => None,
            }
        } else {
            None
        };

        let _ = writeln!(
            out,
            "{pad}// CopyTile `{}` ({}x{}, {:?} -> {:?}, swizzle={:?})\n\
             {pad}{{\n\
             {pad1}const uint _nt = tpg_v.x * tpg_v.y * tpg_v.z;\n\
             {pad1}const ulong _src_off = ulong({src_off});\n\
             {pad1}const uint _src_st = uint({src_stride});\n\
             {pad1}const ulong _dst_off = ulong({dst_off});\n\
             {pad1}const uint _dst_st = uint({dst_stride});\n\
             {pad1}const uint _rlim = min(uint({rlim}), {}u);\n\
             {pad1}const uint _clim = min(uint({clim}), {}u);",
            ct.label, ct.rows, ct.cols, ct.src_space, ct.dst_space, ct.swizzle, ct.rows, ct.cols
        );

        if let Some((lanes, vty, vzero)) = vec_cfg {
            let mask = lanes - 1;
            let vec_cols = ct.cols / lanes;
            let total_vec = ct.rows * vec_cols;
            let src_as = if ct.src_space == MemSpace::Shared {
                "threadgroup"
            } else {
                "device"
            };
            let dst_as = if ct.dst_space == MemSpace::Shared {
                "threadgroup"
            } else {
                "device"
            };
            let vec_assign = if ct.dst_space == MemSpace::Shared {
                format!(
                    "*({dst_as} {vty}*)(&{dst_buf}[_dst_off + {dst_rel}]) = (_r < _rlim) ? *({src_as} const {vty}*)(&{src_buf}[_src_off + {src_rel}]) : {vzero};"
                )
            } else {
                format!(
                    "if (_r < _rlim) {{ *({dst_as} {vty}*)(&{dst_buf}[_dst_off + {dst_rel}]) = *({src_as} const {vty}*)(&{src_buf}[_src_off + {src_rel}]); }}"
                )
            };
            let _ = writeln!(
                out,
                "{pad1}const bool _can_vec = (_clim == {}u)\n\
                 {pad1}    && ((_src_off & {mask}ul) == 0ul) && ((_dst_off & {mask}ul) == 0ul)\n\
                 {pad1}    && ((_src_st & {mask}u) == 0u) && ((_dst_st & {mask}u) == 0u);\n\
                 {pad1}if (_can_vec) {{\n\
                 {pad1}    for (uint _vi = tid; _vi < {total_vec}u; _vi += _nt) {{\n\
                 {pad1}        const uint _r = _vi / {vec_cols}u;\n\
                 {pad1}        const uint _c = (_vi % {vec_cols}u) * {lanes}u;\n\
                 {pad1}        {vec_assign}\n\
                 {pad1}    }}\n\
                 {pad1}}} else {{\n\
                 {pad1}    for (uint _i = tid; _i < {total}u; _i += _nt) {{\n\
                 {pad1}        const uint _r = _i / {}u;\n\
                 {pad1}        const uint _c = _i % {}u;\n\
                 {pad1}        {assign_stmt}\n\
                 {pad1}    }}\n\
                 {pad1}}}\n\
                 {pad}}}",
                ct.cols, ct.cols, ct.cols
            );
        } else {
            let _ = writeln!(
                out,
                "{pad1}for (uint _i = tid; _i < {total}u; _i += _nt) {{\n\
                 {pad1}    const uint _r = _i / {}u;\n\
                 {pad1}    const uint _c = _i % {}u;\n\
                 {pad1}    {assign_stmt}\n\
                 {pad1}}}\n\
                 {pad}}}",
                ct.cols, ct.cols
            );
        }
    }

    fn emit_frag_zero(
        &self,
        out: &mut String,
        name: &str,
        rows: u8,
        cols: u8,
        elem_ty: ScalarType,
        indent: usize,
    ) {
        let pad = "    ".repeat(indent);
        let sname = metal_safe_ident(name);
        let total_elems = u32::from(rows) * u32::from(cols);
        let elems_per_thread = total_elems.div_ceil(self.launch_threads.max(1)).max(1);
        let plan = self.frag_plans.get(name).copied();
        let _ = writeln!(
            out,
            "{pad}// FragZero `{name}` ({rows}x{cols} {elem_ty:?}, register-resident tile accumulator)"
        );

        let emit_m4_zero = |out: &mut String, p: MetalFragPlan| {
            let sgs = (self.launch_threads / 32).max(1);
            let a_mty = metal_scalar_type(p.a_ty);
            let b_mty = metal_scalar_type(p.b_ty);
            let tb = if p.b_transposed { "true" } else { "false" };
            let _ = writeln!(
                out,
                "{pad}constexpr auto _m4_desc_{sname} = mpp::tensor_ops::matmul2d_descriptor(\n\
                 {pad}    {}, {}, {}, false, {tb}, false,\n\
                 {pad}    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);\n\
                 {pad}mpp::tensor_ops::matmul2d<_m4_desc_{sname}, execution_simdgroups<{sgs}>> _m4_op_{sname};\n\
                 {pad}auto {sname} = _m4_op_{sname}.template get_destination_cooperative_tensor<\n\
                 {pad}    tensor<threadgroup {a_mty}, dextents<int, 2>, tensor_inline>,\n\
                 {pad}    tensor<threadgroup {b_mty}, dextents<int, 2>, tensor_inline>,\n\
                 {pad}    float>();\n\
                 {pad}#pragma clang loop unroll(full)\n\
                 {pad}for (int _ci = 0; _ci < {sname}.get_capacity(); ++_ci) {{\n\
                 {pad}    if ({sname}.is_valid_element(_ci)) {sname}[_ci] = 0.0f;\n\
                 {pad}}}",
                p.m, p.n, p.k
            );
        };
        let emit_sg_zero = |out: &mut String, p: MetalFragPlan| {
            let tiles = (p.m / 8) * (p.n / 8);
            let num_sgs = (self.launch_threads / 32).max(1);
            let tiles_per_sg = tiles.div_ceil(num_sgs).max(1);
            let _ = writeln!(
                out,
                "{pad}simdgroup_float8x8 {sname}[{tiles_per_sg}];\n\
                 {pad}#pragma unroll\n\
                 {pad}for (uint _ti = 0u; _ti < {tiles_per_sg}u; ++_ti) {{\n\
                 {pad}    {sname}[_ti] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n\
                 {pad}}}"
            );
        };

        match plan {
            Some(p) if p.can_m4 && p.can_sg => {
                let _ = writeln!(
                    out,
                    "#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)"
                );
                emit_m4_zero(out, p);
                let _ = writeln!(
                    out,
                    "#elif defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310"
                );
                emit_sg_zero(out, p);
                let _ = writeln!(out, "#else");
                let _ = writeln!(out, "{pad}float {sname}[{elems_per_thread}] = {{0.0f}};");
                let _ = writeln!(out, "#endif");
            }
            Some(p) if p.can_m4 => {
                let _ = writeln!(
                    out,
                    "#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)"
                );
                emit_m4_zero(out, p);
                let _ = writeln!(out, "#else");
                let _ = writeln!(out, "{pad}float {sname}[{elems_per_thread}] = {{0.0f}};");
                let _ = writeln!(out, "#endif");
            }
            Some(p) if p.can_sg => {
                let _ = writeln!(
                    out,
                    "#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310"
                );
                emit_sg_zero(out, p);
                let _ = writeln!(out, "#else");
                let _ = writeln!(out, "{pad}float {sname}[{elems_per_thread}] = {{0.0f}};");
                let _ = writeln!(out, "#endif");
            }
            _ => {
                let _ = writeln!(out, "{pad}float {sname}[{elems_per_thread}] = {{0.0f}};");
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Emits Metal 4 mpp::tensor_ops::matmul2d, MSL 3.1 simdgroup_multiply_accumulate, and scalar FMA fallback."
    )]
    fn emit_mma_accum(&self, out: &mut String, ma: &MmaAccumOp, indent: usize) {
        let pad = "    ".repeat(indent);
        let pad1 = "    ".repeat(indent + 1);
        let acc = metal_safe_ident(&ma.acc);
        let a_buf = metal_safe_ident(&ma.a_buf);
        let b_buf = metal_safe_ident(&ma.b_buf);
        let a_off = self.emit_expr(&ma.a_offset);
        let a_st = self.emit_expr(&ma.a_stride);
        let b_off = self.emit_expr(&ma.b_offset);
        let b_st = self.emit_expr(&ma.b_stride);
        let m = u32::from(ma.m);
        let n = u32::from(ma.n);
        let k = u32::from(ma.k);
        let mn_total = m * n;
        let elems_per_thread = mn_total.div_ceil(self.launch_threads.max(1)).max(1);
        let a_rel = metal_swizzle_offset(ma.a_swizzle, "_r", "_kk", "_a_st");
        let b_rel = if ma.b_transposed {
            metal_swizzle_offset(ma.b_swizzle, "_c", "_kk", "_b_st")
        } else {
            metal_swizzle_offset(ma.b_swizzle, "_kk", "_c", "_b_st")
        };
        let a_elem = if ma.a_ty == ScalarType::Fp8E4m3 {
            format!("::e4m3_to_f32(uchar({a_buf}[_a_off + {a_rel}]))")
        } else {
            format!("float({a_buf}[_a_off + {a_rel}])")
        };
        let b_elem = if ma.b_ty == ScalarType::Fp8E4m3 {
            format!("::e4m3_to_f32(uchar({b_buf}[_b_off + {b_rel}]))")
        } else {
            format!("float({b_buf}[_b_off + {b_rel}])")
        };
        let plan = self.frag_plans.get(&ma.acc).copied();

        let _ = writeln!(
            out,
            "{pad}// MmaAccum `{}` ({m}x{n}x{k}, acc={}, A={}, B={})\n\
             {pad}{{\n\
             {pad1}const uint _nt = tpg_v.x * tpg_v.y * tpg_v.z;\n\
             {pad1}const ulong _a_off = ulong({a_off});\n\
             {pad1}const uint _a_st = uint({a_st});\n\
             {pad1}const ulong _b_off = ulong({b_off});\n\
             {pad1}const uint _b_st = uint({b_st});",
            ma.label, ma.acc, ma.a_buf, ma.b_buf
        );

        let emit_m4_mma = |out: &mut String, p: MetalFragPlan| {
            let a_mty = metal_scalar_type(p.a_ty);
            let b_mty = metal_scalar_type(p.b_ty);
            let b_rows = if p.b_transposed { p.n } else { p.k };
            let _ = writeln!(
                out,
                "{pad1}auto _tA = tensor<threadgroup {a_mty}, dextents<int, 2>, tensor_inline>(\n\
                 {pad1}    {a_buf} + _a_off, dextents<int, 2>(int(_a_st), {}));\n\
                 {pad1}auto _tB = tensor<threadgroup {b_mty}, dextents<int, 2>, tensor_inline>(\n\
                 {pad1}    {b_buf} + _b_off, dextents<int, 2>(int(_b_st), {b_rows}));\n\
                 {pad1}_m4_op_{acc}.run(_tA, _tB, {acc});",
                p.m
            );
        };
        let emit_sg_mma = |out: &mut String, p: MetalFragPlan| {
            let tiles_m = p.m / 8;
            let tiles_n = p.n / 8;
            let total_tiles = tiles_m * tiles_n;
            let num_sgs = (self.launch_threads / 32).max(1);
            let tiles_per_sg = total_tiles.div_ceil(num_sgs).max(1);
            let mat_ty = if p.a_ty == ScalarType::F16 {
                "simdgroup_half8x8"
            } else {
                "simdgroup_float8x8"
            };
            let b_load = if p.b_transposed {
                format!(
                    "simdgroup_load(_mb, {b_buf} + _b_off + ulong(_tn) * ulong(_b_st) + ulong(_ks), ulong(_b_st), ulong2(0), true);"
                )
            } else {
                format!(
                    "simdgroup_load(_mb, {b_buf} + _b_off + ulong(_ks) * ulong(_b_st) + ulong(_tn), ulong(_b_st), ulong2(0), false);"
                )
            };
            let _ = writeln!(
                out,
                "{pad1}const uint _nsg = (_nt + 31u) >> 5u;\n\
                 {pad1}for (uint _ti = 0u; _ti < {tiles_per_sg}u; ++_ti) {{\n\
                 {pad1}    const uint _tile = sg + _ti * _nsg;\n\
                 {pad1}    if (_tile >= {total_tiles}u) break;\n\
                 {pad1}    const uint _tm = (_tile / {tiles_n}u) * 8u;\n\
                 {pad1}    const uint _tn = (_tile % {tiles_n}u) * 8u;\n\
                 {pad1}    #pragma unroll\n\
                 {pad1}    for (uint _ks = 0u; _ks < {k}u; _ks += 8u) {{\n\
                 {pad1}        {mat_ty} _ma, _mb;\n\
                 {pad1}        simdgroup_load(_ma, {a_buf} + _a_off + ulong(_tm) * ulong(_a_st) + ulong(_ks), ulong(_a_st), ulong2(0), false);\n\
                 {pad1}        {b_load}\n\
                 {pad1}        simdgroup_multiply_accumulate({acc}[_ti], _ma, _mb, {acc}[_ti]);\n\
                 {pad1}    }}\n\
                 {pad1}}}"
            );
        };
        let emit_scalar_mma = |out: &mut String| {
            let _ = writeln!(
                out,
                "{pad1}for (uint _ei = 0u; _ei < {elems_per_thread}u; ++_ei) {{\n\
                 {pad1}    const uint _mn = tid + _ei * _nt;\n\
                 {pad1}    if (_mn >= {mn_total}u) break;\n\
                 {pad1}    const uint _r = _mn / {n}u;\n\
                 {pad1}    const uint _c = _mn % {n}u;\n\
                 {pad1}    float _sum = {acc}[_ei];\n\
                 {pad1}    for (uint _kk = 0u; _kk < {k}u; ++_kk) {{\n\
                 {pad1}        _sum = fma({a_elem}, {b_elem}, _sum);\n\
                 {pad1}    }}\n\
                 {pad1}    {acc}[_ei] = _sum;\n\
                 {pad1}}}"
            );
        };

        match plan {
            Some(p) if p.can_m4 && p.can_sg => {
                let _ = writeln!(
                    out,
                    "#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)"
                );
                emit_m4_mma(out, p);
                let _ = writeln!(
                    out,
                    "#elif defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310"
                );
                emit_sg_mma(out, p);
                let _ = writeln!(out, "#else");
                emit_scalar_mma(out);
                let _ = writeln!(out, "#endif");
            }
            Some(p) if p.can_m4 => {
                let _ = writeln!(
                    out,
                    "#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)"
                );
                emit_m4_mma(out, p);
                let _ = writeln!(out, "#else");
                emit_scalar_mma(out);
                let _ = writeln!(out, "#endif");
            }
            Some(p) if p.can_sg => {
                let _ = writeln!(
                    out,
                    "#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310"
                );
                emit_sg_mma(out, p);
                let _ = writeln!(out, "#else");
                emit_scalar_mma(out);
                let _ = writeln!(out, "#endif");
            }
            _ => emit_scalar_mma(out),
        }
        let _ = writeln!(out, "{pad}}}");
    }

    fn emit_frag_store(&mut self, out: &mut String, fs: &FragStoreOp, indent: usize) {
        let pad = "    ".repeat(indent);
        if let Some(MmaTailGuard::UniformGuarded {
            guard_cond,
            tail_fallback,
        }) = &fs.guard
        {
            let g = self.emit_expr(guard_cond);
            let _ = writeln!(out, "{pad}if ({g}) {{");
            self.emit_frag_store_body(out, fs, indent + 1);
            let _ = writeln!(out, "{pad}}} else {{");
            self.emit_block_stmts(out, tail_fallback, indent + 1);
            let _ = writeln!(out, "{pad}}}");
        } else {
            self.emit_frag_store_body(out, fs, indent);
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Emits Metal 4 cooperative tensor, MSL 3.1 simdgroup_float8x8, and scalar FragStore paths."
    )]
    fn emit_frag_store_body(&self, out: &mut String, fs: &FragStoreOp, indent: usize) {
        let pad = "    ".repeat(indent);
        let pad1 = "    ".repeat(indent + 1);
        let src = metal_safe_ident(&fs.src);
        let dst = metal_safe_ident(&fs.dst_buf);
        let dst_off = self.emit_expr(&fs.dst_offset);
        let dst_st = self.emit_expr(&fs.dst_stride);
        let m = u32::from(fs.m);
        let n = u32::from(fs.n);
        let mn_total = m * n;
        let elems_per_thread = mn_total.div_ceil(self.launch_threads.max(1)).max(1);
        let rlim = fs
            .row_limit
            .as_ref()
            .map_or_else(|| format!("{m}u"), |e| self.emit_expr(e));
        let clim = fs
            .col_limit
            .as_ref()
            .map_or_else(|| format!("{n}u"), |e| self.emit_expr(e));
        let dst_mty = metal_scalar_type(fs.dst_ty);
        let cast_val = |v: &str| {
            if fs.dst_ty == ScalarType::F32 {
                v.to_owned()
            } else {
                format!("{dst_mty}({v})")
            }
        };
        let plan = self.frag_plans.get(&fs.src).copied();

        let _ = writeln!(
            out,
            "{pad}// FragStore `{}` ({m}x{n}, src={} -> dst={})\n\
             {pad}{{\n\
             {pad1}const uint _nt = tpg_v.x * tpg_v.y * tpg_v.z;\n\
             {pad1}const ulong _dst_off = ulong({dst_off});\n\
             {pad1}const uint _dst_st = uint({dst_st});\n\
             {pad1}const uint _rlim = min(uint({rlim}), {m}u);\n\
             {pad1}const uint _clim = min(uint({clim}), {n}u);",
            fs.label, fs.src, fs.dst_buf
        );

        let emit_m4_store = |out: &mut String| {
            let sv = cast_val(&format!("{src}[_ci]"));
            let _ = writeln!(
                out,
                "{pad1}#pragma clang loop unroll(full)\n\
                 {pad1}for (int _ci = 0; _ci < {src}.get_capacity(); ++_ci) {{\n\
                 {pad1}    if ({src}.is_valid_element(_ci)) {{\n\
                 {pad1}        auto _idx = {src}.get_multidimensional_index(_ci);\n\
                 {pad1}        const uint _r = uint(_idx[1]);\n\
                 {pad1}        const uint _c = uint(_idx[0]);\n\
                 {pad1}        if (_r < _rlim && _c < _clim) {dst}[_dst_off + ulong(_r) * ulong(_dst_st) + ulong(_c)] = {sv};\n\
                 {pad1}    }}\n\
                 {pad1}}}"
            );
        };
        let emit_sg_store = |out: &mut String, p: MetalFragPlan| {
            let tiles_m = p.m / 8;
            let tiles_n = p.n / 8;
            let total_tiles = tiles_m * tiles_n;
            let num_sgs = (self.launch_threads / 32).max(1);
            let tiles_per_sg = total_tiles.div_ceil(num_sgs).max(1);
            let sv = cast_val("_lam_sg_tmp[sg * 64u + _k]");
            let _ = writeln!(
                out,
                "{pad1}const uint _nsg = (_nt + 31u) >> 5u;\n\
                 {pad1}for (uint _ti = 0u; _ti < {tiles_per_sg}u; ++_ti) {{\n\
                 {pad1}    const uint _tile = sg + _ti * _nsg;\n\
                 {pad1}    if (_tile >= {total_tiles}u) break;\n\
                 {pad1}    const uint _tm = (_tile / {tiles_n}u) * 8u;\n\
                 {pad1}    const uint _tn = (_tile % {tiles_n}u) * 8u;"
            );
            if fs.dst_ty == ScalarType::F32 {
                let _ = writeln!(
                    out,
                    "{pad1}    if (_tm + 8u <= _rlim && _tn + 8u <= _clim) {{\n\
                     {pad1}        simdgroup_store({src}[_ti], {dst} + _dst_off + ulong(_tm) * ulong(_dst_st) + ulong(_tn), ulong(_dst_st));\n\
                     {pad1}    }} else {{\n\
                     {pad1}        simdgroup_store({src}[_ti], _lam_sg_tmp + sg * 64u, 8ul);\n\
                     {pad1}        simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                     {pad1}        for (uint _k = lane; _k < 64u; _k += 32u) {{\n\
                     {pad1}            const uint _r = _tm + (_k >> 3u);\n\
                     {pad1}            const uint _c = _tn + (_k & 7u);\n\
                     {pad1}            if (_r < _rlim && _c < _clim) {dst}[_dst_off + ulong(_r) * ulong(_dst_st) + ulong(_c)] = {sv};\n\
                     {pad1}        }}\n\
                     {pad1}        simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                     {pad1}    }}"
                );
            } else {
                let _ = writeln!(
                    out,
                    "{pad1}    simdgroup_store({src}[_ti], _lam_sg_tmp + sg * 64u, 8ul);\n\
                     {pad1}    simdgroup_barrier(mem_flags::mem_threadgroup);\n\
                     {pad1}    for (uint _k = lane; _k < 64u; _k += 32u) {{\n\
                     {pad1}        const uint _r = _tm + (_k >> 3u);\n\
                     {pad1}        const uint _c = _tn + (_k & 7u);\n\
                     {pad1}        if (_r < _rlim && _c < _clim) {dst}[_dst_off + ulong(_r) * ulong(_dst_st) + ulong(_c)] = {sv};\n\
                     {pad1}    }}\n\
                     {pad1}    simdgroup_barrier(mem_flags::mem_threadgroup);"
                );
            }
            let _ = writeln!(out, "{pad1}}}");
        };
        let emit_scalar_store = |out: &mut String| {
            let sv = cast_val(&format!("{src}[_ei]"));
            let _ = writeln!(
                out,
                "{pad1}for (uint _ei = 0u; _ei < {elems_per_thread}u; ++_ei) {{\n\
                 {pad1}    const uint _mn = tid + _ei * _nt;\n\
                 {pad1}    if (_mn >= {mn_total}u) break;\n\
                 {pad1}    const uint _r = _mn / {n}u;\n\
                 {pad1}    const uint _c = _mn % {n}u;\n\
                 {pad1}    if (_r < _rlim && _c < _clim) {dst}[_dst_off + ulong(_r) * ulong(_dst_st) + ulong(_c)] = {sv};\n\
                 {pad1}}}"
            );
        };

        match plan {
            Some(p) if p.can_m4 && p.can_sg => {
                let _ = writeln!(
                    out,
                    "#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)"
                );
                emit_m4_store(out);
                let _ = writeln!(
                    out,
                    "#elif defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310"
                );
                emit_sg_store(out, p);
                let _ = writeln!(out, "#else");
                emit_scalar_store(out);
                let _ = writeln!(out, "#endif");
            }
            Some(p) if p.can_m4 => {
                let _ = writeln!(
                    out,
                    "#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)"
                );
                emit_m4_store(out);
                let _ = writeln!(out, "#else");
                emit_scalar_store(out);
                let _ = writeln!(out, "#endif");
            }
            Some(p) if p.can_sg => {
                let _ = writeln!(
                    out,
                    "#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 310"
                );
                emit_sg_store(out, p);
                let _ = writeln!(out, "#else");
                emit_scalar_store(out);
                let _ = writeln!(out, "#endif");
            }
            _ => emit_scalar_store(out),
        }
        let _ = writeln!(out, "{pad}}}");
    }

    fn emit_vec_store(&self, out: &mut String, vs: &VecLoadStore, pad: &str) {
        let vty = metal_vec_type(vs.elem_ty, vs.lanes);
        let sbuf = metal_safe_ident(&vs.buf);
        let idx = self.emit_expr(&vs.index);
        let val = vs
            .value
            .as_ref()
            .map_or_else(|| "{}".to_owned(), |v| self.emit_expr(v));
        let _ = writeln!(out, "{pad}*(device {vty}*)(&{sbuf}[{idx}]) = {val};");
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Directly prints every BlockExpr variant to Metal MSL."
    )]
    fn emit_expr(&self, expr: &BlockExpr) -> String {
        match expr {
            BlockExpr::IntLit(v, ScalarType::I64) => format!("{v}l"),
            BlockExpr::IntLit(v, _) => format!("{v}"),
            BlockExpr::UIntLit(v, ScalarType::U64) => format!("{v}ul"),
            BlockExpr::UIntLit(v, _) => format!("{v}u"),
            BlockExpr::FloatLit(v, ScalarType::F16) => format!("half({})", format_f32_lit(*v)),
            BlockExpr::FloatLit(v, ScalarType::Bf16) => format!("bfloat({})", format_f32_lit(*v)),
            BlockExpr::FloatLit(v, _) => format_f32_lit(*v),
            BlockExpr::BoolLit(b) => if *b { "true" } else { "false" }.to_owned(),
            BlockExpr::Var(name) => {
                let sname = metal_safe_ident(name);
                if self.scalar_names.contains(name) {
                    format!("p.{sname}")
                } else {
                    sname
                }
            }
            BlockExpr::Builtin(b) => match b {
                BlockBuiltin::BlockIdxX => "tgid.x".to_owned(),
                BlockBuiltin::BlockIdxY => "tgid.y".to_owned(),
                BlockBuiltin::BlockIdxZ => "tgid.z".to_owned(),
                BlockBuiltin::ThreadIdxX => "tid".to_owned(),
                BlockBuiltin::ThreadIdxY | BlockBuiltin::ThreadIdxZ => "0u".to_owned(),
                BlockBuiltin::BlockDimX => "tpg_v.x".to_owned(),
                BlockBuiltin::GridDimX => "grid_size.x".to_owned(),
                BlockBuiltin::GridDimY => "grid_size.y".to_owned(),
                BlockBuiltin::WarpId => "sg".to_owned(),
                BlockBuiltin::LaneId => "lane".to_owned(),
            },
            BlockExpr::Cast { expr, to } => {
                format!("{}({})", metal_scalar_type(*to), self.emit_expr(expr))
            }
            BlockExpr::CodecConvert { op, expr } => {
                let x = self.emit_expr(expr);
                match op {
                    CodecConvertOp::Bf16ToF32 | CodecConvertOp::F16ToF32 => format!("float({x})"),
                    CodecConvertOp::F32ToBf16 => format!("bfloat({x})"),
                    CodecConvertOp::F32ToF16 => format!("half({x})"),
                    CodecConvertOp::E4m3ToF32 => format!("::e4m3_to_f32(uchar({x}))"),
                    CodecConvertOp::F32ToE4m3 => format!("::f32_to_fp8_e4m3_bits({x})"),
                    CodecConvertOp::E2m1NibbleToF32 => {
                        format!("laminar_metal::E2M1_LUT[uint({x}) & 0xFu]")
                    }
                    CodecConvertOp::F32ToE2m1Nibble => format!("::f32_to_e2m1_nibble({x})"),
                    CodecConvertOp::Ue8m0ToF32 => format!(
                        "as_type<float>((uint({x}) == 0u) ? 0x00400000u : (uint({x}) << 23u))"
                    ),
                    CodecConvertOp::F32BitsToU32 => format!("as_type<uint>(float({x}))"),
                    CodecConvertOp::U32BitsToF32 => format!("as_type<float>(uint({x}))"),
                    CodecConvertOp::F32ToOrderedU32 => {
                        format!("laminar_metal::float_to_ordered_u32(float({x}))")
                    }
                }
            }
            BlockExpr::Unary { op, expr } => {
                let x = self.emit_expr(expr);
                match op {
                    BlockUnaryOp::Neg => format!("(-({x}))"),
                    BlockUnaryOp::Not => format!("(!({x}))"),
                    BlockUnaryOp::Abs => format!("fabs({x})"),
                    BlockUnaryOp::Sqrt => format!("sqrt({x})"),
                    BlockUnaryOp::Rsqrt => format!("rsqrt({x})"),
                    BlockUnaryOp::Exp => format!("exp({x})"),
                    BlockUnaryOp::FastExp2 => format!("laminar_metal::fast_exp2_f32({x})"),
                    BlockUnaryOp::Log => format!("log({x})"),
                    BlockUnaryOp::Tanh => format!("tanh({x})"),
                    BlockUnaryOp::Sigmoid => format!("::sigmoid_f32({x})"),
                    BlockUnaryOp::Silu => format!("::silu_f32({x})"),
                    BlockUnaryOp::Floor => format!("floor({x})"),
                    BlockUnaryOp::Ceil => format!("ceil({x})"),
                    BlockUnaryOp::RoundEven => format!("rint({x})"),
                    BlockUnaryOp::Sin => format!("sin({x})"),
                    BlockUnaryOp::Cos => format!("cos({x})"),
                }
            }
            BlockExpr::Binary { op, lhs, rhs } => {
                let l = self.emit_expr(lhs);
                let r = self.emit_expr(rhs);
                match op {
                    BlockBinaryOp::Min => format!("min({l}, {r})"),
                    BlockBinaryOp::Max => format!("max({l}, {r})"),
                    BlockBinaryOp::Pow => format!("pow({l}, {r})"),
                    other => format!("({l} {} {r})", binary_op_token(*other)),
                }
            }
            BlockExpr::Fma { a, b, c } => format!(
                "fma({}, {}, {})",
                self.emit_expr(a),
                self.emit_expr(b),
                self.emit_expr(c)
            ),
            BlockExpr::Dot4I8 { a, b, acc } => format!(
                "laminar_metal::dot4_i8(int({}), int({}), int({}))",
                self.emit_expr(a),
                self.emit_expr(b),
                self.emit_expr(acc)
            ),
            BlockExpr::Select {
                cond,
                then_val,
                else_val,
            } => format!(
                "(({}) ? ({}) : ({}))",
                self.emit_expr(cond),
                self.emit_expr(then_val),
                self.emit_expr(else_val)
            ),
            BlockExpr::Load { buf, index, .. } => {
                let sbuf = metal_safe_ident(buf);
                let idx = self.emit_expr(index);
                if self.atomic_f32_bufs.contains(buf) {
                    format!(
                        "as_type<float>(atomic_load_explicit(&{sbuf}[{idx}], memory_order_relaxed))"
                    )
                } else if self.atomic_u32_bufs.contains(buf) {
                    format!("atomic_load_explicit(&{sbuf}[{idx}], memory_order_relaxed)")
                } else {
                    format!("{sbuf}[{idx}]")
                }
            }
            BlockExpr::VecLoad(vl) => {
                let vty = metal_vec_type(vl.elem_ty, vl.lanes);
                format!(
                    "(*(device const {vty}*)(&{}[{}]))",
                    metal_safe_ident(&vl.buf),
                    self.emit_expr(&vl.index)
                )
            }
            BlockExpr::VecExtract { vec, lane, .. } => {
                let v = self.emit_expr(vec);
                let comp = match *lane {
                    0 => "x",
                    1 => "y",
                    2 => "z",
                    _ => "w",
                };
                format!("(({v}).{comp})")
            }
            BlockExpr::QuantRead(q) => self.emit_quant_read(q),
            BlockExpr::WarpShuffleXor { value, mask } => format!(
                "simd_shuffle_xor({}, ushort({}))",
                self.emit_expr(value),
                self.emit_expr(mask)
            ),
            BlockExpr::WarpReduce { op, value } => {
                let f = match op {
                    BlockReduceOp::Sum => "simd_sum",
                    BlockReduceOp::Max => "simd_max",
                    BlockReduceOp::Min => "simd_min",
                };
                format!("{f}({})", self.emit_expr(value))
            }
        }
    }

    fn emit_scalar_store(
        &self,
        out: &mut String,
        buf: &str,
        index: &BlockExpr,
        value: &BlockExpr,
        pad: &str,
    ) {
        let sbuf = metal_safe_ident(buf);
        let idx = self.emit_expr(index);
        let val = self.emit_expr(value);
        if self.atomic_f32_bufs.contains(buf) {
            let _ = writeln!(
                out,
                "{pad}atomic_store_explicit(&{sbuf}[{idx}], as_type<uint>(float({val})), memory_order_relaxed);"
            );
        } else if self.atomic_u32_bufs.contains(buf) {
            let _ = writeln!(
                out,
                "{pad}atomic_store_explicit(&{sbuf}[{idx}], uint({val}), memory_order_relaxed);"
            );
        } else {
            let _ = writeln!(out, "{pad}{sbuf}[{idx}] = {val};");
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Emits MSL atomic_fetch_add_explicit or CAS float atomicAdd for BlockStmt/LaneStmt."
    )]
    fn emit_atomic_rmw(
        &self,
        out: &mut String,
        dst: Option<&str>,
        space: MemSpace,
        buf: &str,
        elem_ty: ScalarType,
        index: &BlockExpr,
        value: &BlockExpr,
        op: AtomicOp,
        pad: &str,
    ) {
        let sbuf = metal_safe_ident(buf);
        let idx = self.emit_expr(index);
        let val = self.emit_expr(value);
        let call = match (op, elem_ty) {
            (AtomicOp::Add, ScalarType::F32) => {
                let helper = match space {
                    MemSpace::Shared => "laminar_metal::atomic_add_f32_tg",
                    _ => "laminar_metal::atomic_add_f32_dev",
                };
                format!("{helper}(&{sbuf}[{idx}], float({val}))")
            }
            (AtomicOp::Add, _) => {
                format!(
                    "atomic_fetch_add_explicit(&{sbuf}[{idx}], uint({val}), memory_order_relaxed)"
                )
            }
        };
        if let Some(d) = dst {
            let sd = metal_safe_ident(d);
            let _ = writeln!(out, "{pad}{sd} = {call};");
        } else {
            let _ = writeln!(out, "{pad}(void){call};");
        }
    }

    fn emit_quant_read(&self, q: &BlockQuantAccess) -> String {
        let dbase = self.emit_expr(&q.data_base);
        let sbase = self.emit_expr(&q.scale_base);
        let bi = self.emit_expr(&q.block_index);
        let nb = self.emit_expr(&q.n_blocks);
        let eib = self.emit_expr(&q.elem_in_block);
        let byte_idx = format!("({dbase} + ulong({bi}) * 8ul + ulong(({eib}) >> 1u))");
        let shift = format!("((({eib}) & 1u) << 2u)");
        let nib = format!(
            "((uint({}[{byte_idx}]) >> {shift}) & 0xFu)",
            metal_safe_ident(&q.data_buf)
        );
        let sc = format!(
            "::e4m3_to_f32({}[{sbase} + ulong({bi})])",
            metal_safe_ident(&q.scale_buf)
        );
        let full_sc = match &q.outer_scale {
            Some(os) => format!("({sc} * ({}))", self.emit_expr(os)),
            None => sc,
        };
        let val = format!("(laminar_metal::E2M1_LUT[{nib}] * {full_sc})");
        if q.predicated {
            format!("((({bi}) < ({nb})) ? {val} : 0.0f)")
        } else {
            val
        }
    }
}

fn emit_metal_sync(out: &mut String, op: &SyncOp, pad: &str) {
    let flag = match op.synthesized.metal_flags {
        MetalMemFlags::None => "mem_flags::mem_none",
        MetalMemFlags::Threadgroup => "mem_flags::mem_threadgroup",
        MetalMemFlags::Device => "mem_flags::mem_device",
        MetalMemFlags::DeviceAndThreadgroup => "mem_flags::mem_device | mem_flags::mem_threadgroup",
    };
    match op.scope {
        SyncScope::Warp => {
            let _ = writeln!(out, "{pad}simdgroup_barrier({flag});");
        }
        SyncScope::Cta | SyncScope::Cluster | SyncScope::Device => {
            let _ = writeln!(out, "{pad}threadgroup_barrier({flag});");
        }
    }
}

fn metal_safe_ident(name: &str) -> String {
    match name {
        "device" | "threadgroup" | "constant" | "kernel" | "half" | "half2" | "half4"
        | "bfloat" | "bfloat2" | "bfloat4" | "texture" | "sampler" | "thread" | "vertex"
        | "fragment" | "metal" | "mesh" | "object" | "p" | "tid" | "tgid" | "grid_size"
        | "tpg_v" | "sg" | "lane" => format!("{name}_v"),
        other => other.to_owned(),
    }
}

const fn metal_abi_scalar_type(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::I32 => "int",
        QuantEncoding::U32 => "uint",
        QuantEncoding::F32 => "float",
        other => other.metal_storage_type(),
    }
}

const fn metal_scalar_type(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::Bool => "bool",
        ScalarType::I8 => "char",
        ScalarType::U8 | ScalarType::Fp8E4m3 => "uchar",
        ScalarType::I16 => "short",
        ScalarType::U16 => "ushort",
        ScalarType::I32 => "int",
        ScalarType::U32 => "uint",
        ScalarType::I64 => "long",
        ScalarType::U64 => "ulong",
        ScalarType::F16 => "half",
        ScalarType::Bf16 => "bfloat",
        ScalarType::F32 | ScalarType::F64 => "float",
    }
}

fn metal_block_type(ty: BlockType) -> String {
    match ty {
        BlockType::Scalar(s) => metal_scalar_type(s).to_owned(),
        BlockType::Vector { elem, lanes } => metal_vec_type(elem, lanes).to_owned(),
        BlockType::Array { elem, .. } | BlockType::TileFragment { elem, .. } => {
            metal_scalar_type(elem).to_owned()
        }
    }
}

fn metal_swizzle_offset(swizzle: SwizzleMode, row: &str, col: &str, stride: &str) -> String {
    match swizzle {
        SwizzleMode::None => format!("(ulong({row}) * ulong({stride}) + ulong({col}))"),
        SwizzleMode::Xor { bits, base, shift } => {
            let mask = (1u32 << bits) - 1;
            format!(
                "((ulong({row}) * ulong({stride}) + ulong({col})) ^ (((ulong({row}) >> {base}u) & {mask}u) << {shift}u))"
            )
        }
    }
}

const fn metal_vec_type(elem: ScalarType, lanes: u8) -> &'static str {
    match (elem, lanes) {
        (ScalarType::F32, 2) => "float2",
        (ScalarType::F32, 4) => "float4",
        (ScalarType::Bf16, 4) => "bfloat4",
        (ScalarType::F16, 4) => "half4",
        (ScalarType::U32, 2) => "uint2",
        (ScalarType::U8 | ScalarType::Fp8E4m3, 4) => "uchar4",
        (ScalarType::I8, 4) => "char4",
        _ => "uint4",
    }
}

const fn binary_op_token(op: BlockBinaryOp) -> &'static str {
    match op {
        BlockBinaryOp::Add => "+",
        BlockBinaryOp::Sub => "-",
        BlockBinaryOp::Mul => "*",
        BlockBinaryOp::Div => "/",
        BlockBinaryOp::Rem => "%",
        BlockBinaryOp::BitAnd => "&",
        BlockBinaryOp::BitOr => "|",
        BlockBinaryOp::BitXor => "^",
        BlockBinaryOp::Shl => "<<",
        BlockBinaryOp::Shr => ">>",
        BlockBinaryOp::Eq => "==",
        BlockBinaryOp::Ne => "!=",
        BlockBinaryOp::Lt => "<",
        BlockBinaryOp::Le => "<=",
        BlockBinaryOp::Gt => ">",
        BlockBinaryOp::Ge => ">=",
        BlockBinaryOp::And => "&&",
        BlockBinaryOp::Or => "||",
        BlockBinaryOp::Min | BlockBinaryOp::Max | BlockBinaryOp::Pow => "",
    }
}

fn format_metal_init_lit(v: f64, ty: ScalarType) -> String {
    match ty {
        ScalarType::Bool => if v == 0.0 { "false" } else { "true" }.to_owned(),
        ScalarType::F16 => format!("half({})", format_f32_lit(v)),
        ScalarType::Bf16 => format!("bfloat({})", format_f32_lit(v)),
        ScalarType::F32 | ScalarType::F64 => format_f32_lit(v),
        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 | ScalarType::I64 => {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "Static LUT integer literal"
            )]
            let iv = v as i64;
            format!("{iv}")
        }
        ScalarType::U8
        | ScalarType::Fp8E4m3
        | ScalarType::U16
        | ScalarType::U32
        | ScalarType::U64 => {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "Static LUT unsigned literal"
            )]
            let uv = v as u64;
            format!("{uv}u")
        }
    }
}

fn format_f32_lit(v: f64) -> String {
    if v.is_infinite() {
        return if v.is_sign_negative() {
            "-3.402823466e38f".to_owned()
        } else {
            "3.402823466e38f".to_owned()
        };
    }
    if v != 0.0 && (v.abs() >= 1e12 || v.abs() < 1e-6) {
        return format!("{v:e}f");
    }
    let s = format!("{v}");
    if s.contains('.') || s.contains('e') || s.contains('E') {
        format!("{s}f")
    } else {
        format!("{s}.0f")
    }
}
