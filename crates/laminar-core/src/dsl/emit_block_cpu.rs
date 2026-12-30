//! C++20 host CPU backend printer for [`crate::dsl::block_ir::BlockKernel`].
//!
//! Lowers any 4-pass-verified `BlockIr` kernel (including all inline `.lam` `ScalarKernel`s
//! and `Fwht256`) into a standalone `extern "C"` C++20 function with exact ABI parity against
//! `emit_cpu_bundle_thunk`, supporting CTA reductions, warp reductions/XOR shuffles, shared
//! memory, `bf16`/`f16`/`fp8_e4m3`/`u64`/`i64`, and multi-dimensional grids.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write as _,
};

use crate::dsl::emit_block_common::c_swizzle_offset as cpu_swizzle_offset;
use crate::dsl::{
    abi::KernelAbiParam,
    block_ir::{
        AsyncCopyOp, AtomicOp, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel, BlockReduceOp,
        BlockStmt, BlockType, BlockUnaryOp, CodecConvertOp, CopyTileOp, ForStep, FragStoreOp,
        LaneStmt, MemSpace, MmaAccumOp, MmaTailGuard, MmaTileOp, ScalarType, TileMmaCompute,
        VecLoadStore,
    },
    scalar_ir::{
        ScalarBinaryOp, ScalarBound, ScalarDomain, ScalarExpr, ScalarKernelSpec, ScalarUnaryOp,
    },
    schedule::ReduceScope,
    spec::QuantEncoding,
};

/// The schedule limit applies to the product, including Y and Z lanes.
pub(super) fn block_thread_count([x, y, z]: [u32; 3]) -> Option<u32> {
    x.checked_mul(y)?
        .checked_mul(z)
        .filter(|n| (1..=1024).contains(n))
}

/// Emits a verified [`BlockKernel`] as an `extern "C" void` C++20 CPU function into `out`.
///
/// `grid_exprs` specifies the C++ expressions for `[gx, gy, gz]` computed from scalar ABI
/// arguments (e.g. `["(n_elems + 255u) / 256u", "1u", "1u"]` or `["rows", "groups", "1u"]`).
/// Returns `kernel.launch.default_grid`.
pub fn emit_block_kernel_cpu(
    out: &mut String,
    kernel: &BlockKernel,
    grid_exprs: [&str; 3],
) -> [u32; 3] {
    let block_dim = kernel.launch.block_dim;
    let Some(threads) = block_thread_count(block_dim) else {
        // Direct callers can bypass the fallible CPU lowering entry point.
        out.push_str("\n#error Laminar CPU block must contain 1 to 1024 threads\n");
        return kernel.launch.default_grid;
    };
    let mut scalar_vars: BTreeSet<String> = BTreeSet::new();
    let mut var_types: BTreeMap<String, ScalarType> = BTreeMap::new();
    let mut sig_params = Vec::with_capacity(kernel.abi.params.len());

    for param in &kernel.abi.params {
        match param {
            KernelAbiParam::Buffer(arg) => {
                let cty = cpu_buf_storage_type(arg.encoding);
                let const_q = if arg.read_only { "const " } else { "" };
                sig_params.push(format!(
                    "[[maybe_unused]] {const_q}{cty}* {}",
                    cpp_safe_ident(&arg.name)
                ));
            }
            KernelAbiParam::Scalar(s) => {
                scalar_vars.insert(s.name.clone());
                var_types.insert(s.name.clone(), ScalarType::from_quant_encoding(s.encoding));
                sig_params.push(format!(
                    "[[maybe_unused]] {} {}",
                    cpu_scalar_param_type(s.encoding),
                    cpp_safe_ident(&s.name)
                ));
            }
        }
    }

    // A zero inner extent must not leave a potentially large outer loop.
    let empty_grid_guard = if kernel.grid_exprs.is_some() {
        "if (_gx == 0u || _gy == 0u || _gz == 0u) return;\n"
    } else {
        ""
    };
    let _ = writeln!(
        out,
        "\n// Lowered via Laminar BlockIr -> C++20 CPU (4-pass verified)\n\
         extern \"C\" void {}(\n    {}\n) {{\n\
             constexpr uint32_t _kThreads = {threads}u;\n\
             const uint32_t _gx = static_cast<uint32_t>({});\n\
             const uint32_t _gy = static_cast<uint32_t>({});\n\
             const uint32_t _gz = static_cast<uint32_t>({});\n\
             {empty_grid_guard}(void)_kThreads;\n\
         #if defined(LAMINAR_HAS_ROW_SLICE)\n\
             const uint32_t _bx_lo = (tl_row_slice.row_lo >= 0) ? static_cast<uint32_t>(tl_row_slice.row_lo) : 0u;\n\
             const uint32_t _bx_hi = (tl_row_slice.row_lo >= 0) ? std::min(static_cast<uint32_t>(tl_row_slice.row_hi), _gx) : _gx;\n\
         #else\n\
             const uint32_t _bx_lo = 0u;\n\
             const uint32_t _bx_hi = _gx;\n\
         #endif\n\
             for (uint32_t _bz = 0u; _bz < _gz; ++_bz) {{\n\
                 for (uint32_t _by = 0u; _by < _gy; ++_by) {{\n\
                     for (uint32_t _bx = _bx_lo; _bx < _bx_hi; ++_bx) {{\n\
                         (void)_bx; (void)_by; (void)_bz;",
        kernel.name,
        sig_params.join(",\n    "),
        grid_exprs[0],
        grid_exprs[1],
        grid_exprs[2]
    );

    for alloc in &kernel.shared_allocs {
        let ty = cpu_scalar_type(alloc.elem_ty);
        let sname = cpp_safe_ident(&alloc.name);
        if let Some(vals) = &alloc.init_values {
            let lits: Vec<String> = vals
                .iter()
                .map(|&v| format_cpu_init_lit(v, alloc.elem_ty))
                .collect();
            let _ = writeln!(
                out,
                "                [[maybe_unused]] {ty} {sname}[{}] = {{ {} }};",
                alloc.count,
                lits.join(", ")
            );
        } else {
            let _ = writeln!(
                out,
                "                [[maybe_unused]] {ty} {sname}[{}] = {{}};",
                alloc.count
            );
        }
    }

    let mut ctx = CpuPrinter {
        scalar_vars,
        var_types,
        block_dim,
        tmp_id: 0,
    };
    ctx.emit_block_stmts(out, &kernel.body, 4);

    let _ = writeln!(
        out,
        "            }}\n\
                 }}\n\
             }}\n\
         }}"
    );
    kernel.launch.default_grid
}

/// Derives C++ `[gx, gy, gz]` grid expressions from a [`ScalarKernelSpec`] and [`ReduceScope`].
#[must_use]
pub fn scalar_kernel_cpu_grid_exprs(
    spec: &ScalarKernelSpec,
    block_threads: u32,
    reduce_scope: ReduceScope,
) -> [String; 3] {
    let min_threads = if reduce_scope == ReduceScope::Warp {
        32
    } else {
        16
    };
    let threads = block_threads.max(min_threads);
    match &spec.domain {
        ScalarDomain::Map { bound, .. } => {
            let b = format_bound_cpp(bound);
            [
                format!(
                    "((static_cast<uint32_t>({b}) + {}u) / {threads}u)",
                    threads - 1
                ),
                "1u".to_owned(),
                "1u".to_owned(),
            ]
        }
        ScalarDomain::ReduceRows {
            groups_bound,
            rows_bound,
            ..
        } => {
            let rows_s = format_bound_cpp(rows_bound);
            let gy = groups_bound
                .as_ref()
                .map_or_else(|| "1u".to_owned(), format_bound_cpp);
            let gx = if reduce_scope == ReduceScope::Warp {
                let warps = (threads / 32).max(1);
                format!(
                    "((static_cast<uint32_t>({rows_s}) + {}u) / {warps}u)",
                    warps - 1
                )
            } else {
                format!("static_cast<uint32_t>({rows_s})")
            };
            [gx, gy, "1u".to_owned()]
        }
    }
}

fn format_bound_cpp(bound: &ScalarBound) -> String {
    match bound {
        ScalarBound::Lit(n) => format!("{n}u"),
        ScalarBound::Param(p) => cpp_safe_ident(p),
        ScalarBound::GridX | ScalarBound::GridY => "1u".to_owned(),
        ScalarBound::Expr(expr) => format_scalar_bound_expr_cpp(expr),
    }
}

fn format_scalar_bound_expr_cpp(expr: &ScalarExpr) -> String {
    match expr {
        ScalarExpr::Int(v) => format!("{v}ULL"),
        ScalarExpr::Float(v) => format!("({v:.9e}f)"),
        ScalarExpr::Bool(b) => if *b { "true" } else { "false" }.to_owned(),
        ScalarExpr::Var(name) => {
            if name == "grid_rows" || name == "grid_groups" {
                "1u".to_owned()
            } else {
                cpp_safe_ident(name)
            }
        }
        ScalarExpr::Unary { op, expr: inner } => {
            let x = format_scalar_bound_expr_cpp(inner);
            match op {
                ScalarUnaryOp::Neg => format!("(-({x}))"),
                ScalarUnaryOp::Not => format!("(!({x}))"),
                ScalarUnaryOp::CastU32 => format!("static_cast<uint32_t>({x})"),
                ScalarUnaryOp::CastI32 => format!("static_cast<int32_t>({x})"),
                ScalarUnaryOp::CastU64 => format!("static_cast<uint64_t>({x})"),
                ScalarUnaryOp::CastI64 => format!("static_cast<int64_t>({x})"),
                _ => x,
            }
        }
        ScalarExpr::Binary { op, lhs, rhs } => {
            let l = format_scalar_bound_expr_cpp(lhs);
            let r = format_scalar_bound_expr_cpp(rhs);
            match op {
                ScalarBinaryOp::Max => format!("std::max(({l}), ({r}))"),
                ScalarBinaryOp::Min => format!("std::min(({l}), ({r}))"),
                _ => {
                    let tok = op.infix_token().unwrap_or("+");
                    format!("(({l}) {tok} ({r}))")
                }
            }
        }
        ScalarExpr::Select {
            cond,
            then_val,
            else_val,
        } => format!(
            "(({}) ? ({}) : ({}))",
            format_scalar_bound_expr_cpp(cond),
            format_scalar_bound_expr_cpp(then_val),
            format_scalar_bound_expr_cpp(else_val)
        ),
        ScalarExpr::Clamp { x, lo, hi } => format!(
            "std::clamp(({}), ({}), ({}))",
            format_scalar_bound_expr_cpp(x),
            format_scalar_bound_expr_cpp(lo),
            format_scalar_bound_expr_cpp(hi)
        ),
        _ => "1u".to_owned(),
    }
}

struct CpuPrinter {
    scalar_vars: BTreeSet<String>,
    var_types: BTreeMap<String, ScalarType>,
    block_dim: [u32; 3],
    tmp_id: usize,
}

impl CpuPrinter {
    fn next_tmp(&mut self) -> usize {
        let id = self.tmp_id;
        self.tmp_id += 1;
        id
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Directly prints every CTA-level BlockStmt variant into lockstep C++20 loops."
    )]
    fn emit_block_stmts(&mut self, out: &mut String, stmts: &[BlockStmt], indent: usize) {
        let pad = "    ".repeat(indent);
        for stmt in stmts {
            match stmt {
                BlockStmt::Let { name, ty, expr } => {
                    let (cty, st) = cpu_local_type(*ty);
                    self.var_types.insert(name.clone(), st);
                    self.scalar_vars.remove(name);
                    let sname = cpp_safe_ident(name);
                    let _ = writeln!(out, "{pad}[[maybe_unused]] {cty} {sname}[_kThreads];");
                    self.emit_per_lane_write(out, &sname, st, expr, indent);
                }
                BlockStmt::LocalArray { name, elem_ty, len } => {
                    self.scalar_vars.remove(name);
                    let cty = cpu_scalar_type(*elem_ty);
                    let sname = cpp_safe_ident(name);
                    let _ = writeln!(
                        out,
                        "{pad}[[maybe_unused]] {cty} {sname}[_kThreads][{len}] = {{}};"
                    );
                }
                BlockStmt::Assign { name, expr } => {
                    let st = self.var_types.get(name).copied().unwrap_or(ScalarType::F32);
                    let sname = cpp_safe_ident(name);
                    if self.scalar_vars.contains(name) {
                        let rhs = self.emit_expr(expr, false);
                        let _ = writeln!(out, "{pad}{sname} = {rhs};");
                    } else {
                        self.emit_per_lane_write(out, &sname, st, expr, indent);
                    }
                }
                BlockStmt::Store {
                    space,
                    buf,
                    index,
                    value,
                    ..
                } => {
                    let sbuf = cpp_safe_ident(buf);
                    let idx = self.emit_expr(index, true);
                    let val = self.emit_expr(value, true);
                    let _ = writeln!(
                        out,
                        "{pad}for (uint32_t _tid = 0u; _tid < _kThreads; ++_tid) {{"
                    );
                    if *space == MemSpace::Register {
                        let _ = writeln!(out, "{pad}    {sbuf}[_tid][{idx}] = {val};");
                    } else {
                        let _ = writeln!(out, "{pad}    {sbuf}[{idx}] = {val};");
                    }
                    let _ = writeln!(out, "{pad}}}");
                }
                BlockStmt::AtomicRmw {
                    dst,
                    buf,
                    elem_ty,
                    index,
                    value,
                    op,
                    ..
                } => {
                    let sbuf = cpp_safe_ident(buf);
                    let idx = self.emit_expr(index, true);
                    let val = self.emit_expr(value, true);
                    let cty = cpu_scalar_type(*elem_ty);
                    let _ = writeln!(
                        out,
                        "{pad}for (uint32_t _tid = 0u; _tid < _kThreads; ++_tid) {{"
                    );
                    let _ = writeln!(out, "{pad}    const auto _aidx = ({idx});");
                    let _ = writeln!(out, "{pad}    const {cty} _aold = {sbuf}[_aidx];");
                    match op {
                        AtomicOp::Add => {
                            let _ = writeln!(
                                out,
                                "{pad}    {sbuf}[_aidx] = _aold + static_cast<{cty}>({val});"
                            );
                        }
                    }
                    if let Some(d) = dst {
                        let sd = cpp_safe_ident(d);
                        if self.scalar_vars.contains(d) {
                            let _ = writeln!(out, "{pad}    {sd} = _aold;");
                        } else {
                            let _ = writeln!(out, "{pad}    {sd}[_tid] = _aold;");
                        }
                    }
                    let _ = writeln!(out, "{pad}}}");
                }
                BlockStmt::UniformEarlyReturn { cond } => {
                    let c = self.emit_expr(cond, true);
                    let _ = writeln!(
                        out,
                        "{pad}{{ uint32_t _tid = 0u; (void)_tid; if (static_cast<bool>({c})) continue; }}"
                    );
                }
                BlockStmt::UniformIf {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let id = self.next_tmp();
                    let c = self.emit_expr(cond, true);
                    let _ = writeln!(
                        out,
                        "{pad}bool _ucond_{id} = false;\n\
                         {pad}{{ uint32_t _tid = 0u; (void)_tid; _ucond_{id} = ({c}); }}\n\
                         {pad}if (_ucond_{id}) {{"
                    );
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
                    let cty = cpu_scalar_type(*ty);
                    let svar = cpp_safe_ident(var);
                    let s_expr = self.emit_expr(start, false);
                    let e_expr = self.emit_expr(end, false);
                    let (cmp, inc) = match step {
                        ForStep::Add(s) => ("<", format!("{svar} += {}", self.emit_expr(s, false))),
                        ForStep::Shr(sh) => (">", format!("{svar} >>= {sh}u")),
                    };
                    let was_scalar = self.scalar_vars.insert(var.clone());
                    let prev_ty = self.var_types.insert(var.clone(), *ty);
                    let _ = writeln!(
                        out,
                        "{pad}for ({cty} {svar} = {s_expr}; {svar} {cmp} {e_expr}; {inc}) {{"
                    );
                    self.emit_block_stmts(out, body, indent + 1);
                    let _ = writeln!(out, "{pad}}}");
                    if !was_scalar {
                        self.scalar_vars.remove(var);
                    }
                    if let Some(pt) = prev_ty {
                        self.var_types.insert(var.clone(), pt);
                    }
                }
                BlockStmt::LanePredicated { cond, body } => {
                    let c = self.emit_expr(cond, true);
                    let _ = writeln!(
                        out,
                        "{pad}for (uint32_t _tid = 0u; _tid < _kThreads; ++_tid) {{\n\
                         {pad}    if (static_cast<bool>({c})) {{"
                    );
                    self.emit_lane_stmts(out, body, indent + 2);
                    let _ = writeln!(out, "{pad}    }}\n{pad}}}");
                }
                BlockStmt::LaneIf {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = self.emit_expr(cond, true);
                    let _ = writeln!(
                        out,
                        "{pad}for (uint32_t _tid = 0u; _tid < _kThreads; ++_tid) {{\n\
                         {pad}    if (static_cast<bool>({c})) {{"
                    );
                    self.emit_lane_stmts(out, then_body, indent + 2);
                    if !else_body.is_empty() {
                        let _ = writeln!(out, "{pad}    }} else {{");
                        self.emit_lane_stmts(out, else_body, indent + 2);
                    }
                    let _ = writeln!(out, "{pad}    }}\n{pad}}}");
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
                    let cty = cpu_scalar_type(*ty);
                    let svar = cpp_safe_ident(var);
                    let s_expr = self.emit_expr(start, true);
                    let e_expr = self.emit_expr(end, true);
                    let (cmp, inc) = match step {
                        ForStep::Add(s) => ("<", format!("{svar} += {}", self.emit_expr(s, true))),
                        ForStep::Shr(sh) => (">", format!("{svar} >>= {sh}u")),
                    };
                    let was_scalar = self.scalar_vars.insert(var.clone());
                    let prev_ty = self.var_types.insert(var.clone(), *ty);
                    let _ = writeln!(
                        out,
                        "{pad}for (uint32_t _tid = 0u; _tid < _kThreads; ++_tid) {{\n\
                         {pad}    for ({cty} {svar} = {s_expr}; {svar} {cmp} {e_expr}; {inc}) {{"
                    );
                    self.emit_lane_stmts(out, body, indent + 2);
                    let _ = writeln!(out, "{pad}    }}\n{pad}}}");
                    if !was_scalar {
                        self.scalar_vars.remove(var);
                    }
                    if let Some(pt) = prev_ty {
                        self.var_types.insert(var.clone(), pt);
                    }
                }
                BlockStmt::BlockReduce { dst, op, value, .. } => {
                    self.var_types.insert(dst.clone(), ScalarType::F32);
                    self.scalar_vars.remove(dst);
                    let sdst = cpp_safe_ident(dst);
                    let id = self.next_tmp();
                    let val = self.emit_expr(value, true);
                    let (init, combine) = match op {
                        BlockReduceOp::Sum => ("0.0f", format!("_red_{id} += ({val});")),
                        BlockReduceOp::Max => (
                            "-3.402823466e38f",
                            format!("_red_{id} = std::max(_red_{id}, static_cast<float>({val}));"),
                        ),
                        BlockReduceOp::Min => (
                            "3.402823466e38f",
                            format!("_red_{id} = std::min(_red_{id}, static_cast<float>({val}));"),
                        ),
                    };
                    let _ = writeln!(
                        out,
                        "{pad}[[maybe_unused]] float {sdst}[_kThreads];\n\
                         {pad}{{\n\
                         {pad}    float _red_{id} = {init};\n\
                         {pad}    for (uint32_t _tid = 0u; _tid < _kThreads; ++_tid) {{ {combine} }}\n\
                         {pad}    for (uint32_t _tid = 0u; _tid < _kThreads; ++_tid) {sdst}[_tid] = _red_{id};\n\
                         {pad}}}"
                    );
                }
                BlockStmt::MmaTile(mma) => match &mma.tail_guard {
                    MmaTailGuard::StaticallyFull => {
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
                        let g = self.emit_expr(guard_cond, false);
                        let _ = writeln!(out, "{pad}if ({g}) {{");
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
                    let sname = cpp_safe_ident(name);
                    let total = usize::from(*rows) * usize::from(*cols);
                    let _ = writeln!(
                        out,
                        "{pad}// FragZero `{name}` ({rows}x{cols} {elem_ty:?})\n\
                         {pad}float {sname}[{total}] = {{0.0f}};"
                    );
                }
                BlockStmt::MmaAccum(ma) => {
                    self.emit_mma_accum(out, ma, indent);
                }
                BlockStmt::FragStore(fs) => {
                    self.emit_frag_store(out, fs, indent);
                }
                BlockStmt::VecStore(vs) => {
                    let store = self.emit_vec_store(vs);
                    let _ = writeln!(
                        out,
                        "{pad}for (uint32_t _tid = 0u; _tid < _kThreads; ++_tid) {store}"
                    );
                }
                // Lockstep execution finishes every lane's copy before the next
                // statement. Group commit and wait therefore have no work left.
                BlockStmt::AsyncCopy(AsyncCopyOp::Copy {
                    dst_shared,
                    dst_index,
                    src_global,
                    src_index,
                    bytes,
                    ..
                }) => {
                    let dst = cpp_safe_ident(dst_shared);
                    let src = cpp_safe_ident(src_global);
                    let di = self.emit_expr(dst_index, true);
                    let si = self.emit_expr(src_index, true);
                    let _ = writeln!(
                        out,
                        "{pad}for (uint32_t _tid = 0u; _tid < _kThreads; ++_tid) std::memcpy(&{dst}[{di}], &{src}[{si}], {bytes}u);"
                    );
                }
                BlockStmt::Sync(_)
                | BlockStmt::AsyncCopy(AsyncCopyOp::CommitGroup | AsyncCopyOp::WaitGroup { .. })
                | BlockStmt::Pdl(_)
                | BlockStmt::ComptimeIf { .. }
                | BlockStmt::ComptimeFor { .. }
                | BlockStmt::Comment(_) => {}
            }
        }
    }

    fn emit_per_lane_write(
        &mut self,
        out: &mut String,
        target_ident: &str,
        st: ScalarType,
        expr: &BlockExpr,
        indent: usize,
    ) {
        let pad = "    ".repeat(indent);
        match expr {
            BlockExpr::WarpReduce { op, value } => {
                let id = self.next_tmp();
                let val = self.emit_expr(value, true);
                let (init, combine) = match op {
                    BlockReduceOp::Sum => ("0.0f", format!("_wr_{id} += _wsrc_{id}[_wb + _wl];")),
                    BlockReduceOp::Max => (
                        "-3.402823466e38f",
                        format!("_wr_{id} = std::max(_wr_{id}, _wsrc_{id}[_wb + _wl]);"),
                    ),
                    BlockReduceOp::Min => (
                        "3.402823466e38f",
                        format!("_wr_{id} = std::min(_wr_{id}, _wsrc_{id}[_wb + _wl]);"),
                    ),
                };
                let _ = writeln!(
                    out,
                    "{pad}{{\n\
                     {pad}    float _wsrc_{id}[_kThreads];\n\
                     {pad}    for (uint32_t _tid = 0u; _tid < _kThreads; ++_tid) _wsrc_{id}[_tid] = static_cast<float>({val});\n\
                     {pad}    for (uint32_t _wb = 0u; _wb < _kThreads; _wb += 32u) {{\n\
                     {pad}        const uint32_t _wn = (_kThreads - _wb < 32u) ? (_kThreads - _wb) : 32u;\n\
                     {pad}        float _wr_{id} = {init};\n\
                     {pad}        for (uint32_t _wl = 0u; _wl < _wn; ++_wl) {{ {combine} }}\n\
                     {pad}        for (uint32_t _wl = 0u; _wl < _wn; ++_wl) {target_ident}[_wb + _wl] = _wr_{id};\n\
                     {pad}    }}\n\
                     {pad}}}"
                );
            }
            BlockExpr::WarpShuffleXor { value, mask } => {
                let id = self.next_tmp();
                let cty = cpu_scalar_type(st);
                let val = self.emit_expr(value, true);
                let m = self.emit_expr(mask, true);
                let _ = writeln!(
                    out,
                    "{pad}{{\n\
                     {pad}    {cty} _wsrc_{id}[_kThreads];\n\
                     {pad}    for (uint32_t _tid = 0u; _tid < _kThreads; ++_tid) _wsrc_{id}[_tid] = ({val});\n\
                     {pad}    for (uint32_t _tid = 0u; _tid < _kThreads; ++_tid) {{\n\
                     {pad}        const uint32_t _peer = (_tid & ~31u) | ((_tid & 31u) ^ static_cast<uint32_t>({m}));\n\
                     {pad}        {target_ident}[_tid] = _wsrc_{id}[_peer < _kThreads ? _peer : _tid];\n\
                     {pad}    }}\n\
                     {pad}}}"
                );
            }
            other => {
                let rhs = self.emit_expr(other, true);
                let _ = writeln!(
                    out,
                    "{pad}for (uint32_t _tid = 0u; _tid < _kThreads; ++_tid) {target_ident}[_tid] = {rhs};"
                );
            }
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Directly prints every lane-level LaneStmt variant into C++20."
    )]
    fn emit_lane_stmts(&mut self, out: &mut String, stmts: &[LaneStmt], indent: usize) {
        let pad = "    ".repeat(indent);
        let mut scoped_scalars: Vec<(String, bool)> = Vec::new();
        for stmt in stmts {
            match stmt {
                LaneStmt::Let { name, ty, expr } => {
                    let (cty, st) = cpu_local_type(*ty);
                    let rhs = self.emit_expr(expr, true);
                    let existed = self.scalar_vars.contains(name);
                    self.scalar_vars.insert(name.clone());
                    self.var_types.insert(name.clone(), st);
                    scoped_scalars.push((name.clone(), existed));
                    let sname = cpp_safe_ident(name);
                    let _ = writeln!(out, "{pad}[[maybe_unused]] {cty} {sname} = {rhs};");
                }
                LaneStmt::LocalArray { name, elem_ty, len } => {
                    let existed = self.scalar_vars.contains(name);
                    self.scalar_vars.insert(name.clone());
                    scoped_scalars.push((name.clone(), existed));
                    let cty = cpu_scalar_type(*elem_ty);
                    let sname = cpp_safe_ident(name);
                    let _ = writeln!(out, "{pad}[[maybe_unused]] {cty} {sname}[{len}] = {{}};");
                }
                LaneStmt::Assign { name, expr } => {
                    let rhs = self.emit_expr(expr, true);
                    let sname = cpp_safe_ident(name);
                    if self.scalar_vars.contains(name) {
                        let _ = writeln!(out, "{pad}{sname} = {rhs};");
                    } else {
                        let _ = writeln!(out, "{pad}{sname}[_tid] = {rhs};");
                    }
                }
                LaneStmt::Store {
                    space,
                    buf,
                    index,
                    value,
                    ..
                } => {
                    let sbuf = cpp_safe_ident(buf);
                    let idx = self.emit_expr(index, true);
                    let val = self.emit_expr(value, true);
                    if *space == MemSpace::Register && !self.scalar_vars.contains(buf) {
                        let _ = writeln!(out, "{pad}{sbuf}[_tid][{idx}] = {val};");
                    } else {
                        let _ = writeln!(out, "{pad}{sbuf}[{idx}] = {val};");
                    }
                }
                LaneStmt::AtomicRmw {
                    dst,
                    buf,
                    elem_ty,
                    index,
                    value,
                    op,
                    ..
                } => {
                    let sbuf = cpp_safe_ident(buf);
                    let idx = self.emit_expr(index, true);
                    let val = self.emit_expr(value, true);
                    let cty = cpu_scalar_type(*elem_ty);
                    let _ = writeln!(out, "{pad}{{");
                    let _ = writeln!(out, "{pad}    const auto _aidx = ({idx});");
                    let _ = writeln!(out, "{pad}    const {cty} _aold = {sbuf}[_aidx];");
                    match op {
                        AtomicOp::Add => {
                            let _ = writeln!(
                                out,
                                "{pad}    {sbuf}[_aidx] = _aold + static_cast<{cty}>({val});"
                            );
                        }
                    }
                    if let Some(d) = dst {
                        let sd = cpp_safe_ident(d);
                        if self.scalar_vars.contains(d) {
                            let _ = writeln!(out, "{pad}    {sd} = _aold;");
                        } else {
                            let _ = writeln!(out, "{pad}    {sd}[_tid] = _aold;");
                        }
                    }
                    let _ = writeln!(out, "{pad}}}");
                }
                LaneStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let c = self.emit_expr(cond, true);
                    let _ = writeln!(out, "{pad}if (static_cast<bool>({c})) {{");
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
                    let cty = cpu_scalar_type(*ty);
                    let svar = cpp_safe_ident(var);
                    let s_expr = self.emit_expr(start, true);
                    let e_expr = self.emit_expr(end, true);
                    let (cmp, inc) = match step {
                        ForStep::Add(s) => ("<", format!("{svar} += {}", self.emit_expr(s, true))),
                        ForStep::Shr(sh) => (">", format!("{svar} >>= {sh}u")),
                    };
                    let existed = self.scalar_vars.contains(var);
                    self.scalar_vars.insert(var.clone());
                    self.var_types.insert(var.clone(), *ty);
                    let _ = writeln!(
                        out,
                        "{pad}for ({cty} {svar} = {s_expr}; {svar} {cmp} {e_expr}; {inc}) {{"
                    );
                    self.emit_lane_stmts(out, body, indent + 1);
                    let _ = writeln!(out, "{pad}}}");
                    if !existed {
                        self.scalar_vars.remove(var);
                    }
                }
                LaneStmt::VecStore(vs) => {
                    let _ = writeln!(out, "{pad}{}", self.emit_vec_store(vs));
                }
                LaneStmt::ComptimeIf { .. }
                | LaneStmt::ComptimeFor { .. }
                | LaneStmt::Comment(_) => {}
            }
        }
        for (name, existed) in scoped_scalars {
            if !existed {
                self.scalar_vars.remove(&name);
            }
        }
    }

    fn emit_copy_tile(&self, out: &mut String, ct: &CopyTileOp, indent: usize) {
        let pad = "    ".repeat(indent);
        let pad1 = "    ".repeat(indent + 1);
        let src_buf = cpp_safe_ident(&ct.src_buf);
        let dst_buf = cpp_safe_ident(&ct.dst_buf);
        let src_off = self.emit_expr(&ct.src_offset, false);
        let src_st = self.emit_expr(&ct.src_stride, false);
        let dst_off = self.emit_expr(&ct.dst_offset, false);
        let dst_st = self.emit_expr(&ct.dst_stride, false);
        let rlim = ct
            .row_limit
            .as_ref()
            .map_or_else(|| format!("{}u", ct.rows), |e| self.emit_expr(e, false));
        let clim = ct
            .col_limit
            .as_ref()
            .map_or_else(|| format!("{}u", ct.cols), |e| self.emit_expr(e, false));
        let swizzle_src = ct.src_space == MemSpace::Shared && ct.dst_space != MemSpace::Shared;
        let swizzle_dst = ct.dst_space == MemSpace::Shared;
        let src_rel = if swizzle_src {
            cpu_swizzle_offset(ct.swizzle, "_r", "_c", "_src_st")
        } else {
            "(static_cast<size_t>(_r) * _src_st + _c)".to_owned()
        };
        let dst_rel = if swizzle_dst {
            cpu_swizzle_offset(ct.swizzle, "_r", "_c", "_dst_st")
        } else {
            "(static_cast<size_t>(_r) * _dst_st + _c)".to_owned()
        };
        let zero = format!("static_cast<{}>(0)", cpu_scalar_type(ct.elem_ty));
        let assign_stmt = if ct.dst_space == MemSpace::Shared {
            format!(
                "{dst_buf}[_dst_off + {dst_rel}] = (_r < _rlim && _c < _clim) ? {src_buf}[_src_off + {src_rel}] : {zero};"
            )
        } else {
            format!(
                "if (_r < _rlim && _c < _clim) {{ {dst_buf}[_dst_off + {dst_rel}] = {src_buf}[_src_off + {src_rel}]; }}"
            )
        };
        let _ = writeln!(
            out,
            "{pad}// CopyTile `{}` ({}x{}, swizzle={:?})\n\
             {pad}{{\n\
             {pad1}const size_t _src_off = static_cast<size_t>({src_off});\n\
             {pad1}const size_t _src_st = static_cast<size_t>({src_st});\n\
             {pad1}const size_t _dst_off = static_cast<size_t>({dst_off});\n\
             {pad1}const size_t _dst_st = static_cast<size_t>({dst_st});\n\
             {pad1}const uint32_t _rlim = std::min<uint32_t>(static_cast<uint32_t>({rlim}), {}u);\n\
             {pad1}const uint32_t _clim = std::min<uint32_t>(static_cast<uint32_t>({clim}), {}u);\n\
             {pad1}for (uint32_t _r = 0u; _r < {}u; ++_r) {{\n\
             {pad1}    for (uint32_t _c = 0u; _c < {}u; ++_c) {{\n\
             {pad1}        {assign_stmt}\n\
             {pad1}    }}\n\
             {pad1}}}\n\
             {pad}}}",
            ct.label, ct.rows, ct.cols, ct.swizzle, ct.rows, ct.cols, ct.rows, ct.cols
        );
    }

    fn emit_mma_accum(&self, out: &mut String, ma: &MmaAccumOp, indent: usize) {
        let pad = "    ".repeat(indent);
        let pad1 = "    ".repeat(indent + 1);
        let acc = cpp_safe_ident(&ma.acc);
        let a_buf = cpp_safe_ident(&ma.a_buf);
        let b_buf = cpp_safe_ident(&ma.b_buf);
        let a_off = self.emit_expr(&ma.a_offset, false);
        let a_st = self.emit_expr(&ma.a_stride, false);
        let b_off = self.emit_expr(&ma.b_offset, false);
        let b_st = self.emit_expr(&ma.b_stride, false);
        let m = u32::from(ma.m);
        let n = u32::from(ma.n);
        let k = u32::from(ma.k);
        let to_f32 = |expr: &str, ty: ScalarType| match ty {
            ScalarType::F16 => format!("f16_to_f32(static_cast<uint16_t>({expr}))"),
            ScalarType::Bf16 => format!("bf16_to_f32(static_cast<uint16_t>({expr}))"),
            _ => format!("static_cast<float>({expr})"),
        };
        let a_rel = cpu_swizzle_offset(ma.a_swizzle, "_r", "_kk", "_a_st");
        let b_rel = if ma.b_transposed {
            cpu_swizzle_offset(ma.b_swizzle, "_c", "_kk", "_b_st")
        } else {
            cpu_swizzle_offset(ma.b_swizzle, "_kk", "_c", "_b_st")
        };
        let a_elem = to_f32(&format!("{a_buf}[_a_off + {a_rel}]"), ma.a_ty);
        let b_elem = to_f32(&format!("{b_buf}[_b_off + {b_rel}]"), ma.b_ty);
        let _ = writeln!(
            out,
            "{pad}// MmaAccum `{}` ({m}x{n}x{k}, acc={}, A={}, B={})\n\
             {pad}{{\n\
             {pad1}const size_t _a_off = static_cast<size_t>({a_off});\n\
             {pad1}const size_t _a_st = static_cast<size_t>({a_st});\n\
             {pad1}const size_t _b_off = static_cast<size_t>({b_off});\n\
             {pad1}const size_t _b_st = static_cast<size_t>({b_st});\n\
             {pad1}for (uint32_t _r = 0u; _r < {m}u; ++_r) {{\n\
             {pad1}    for (uint32_t _c = 0u; _c < {n}u; ++_c) {{\n\
             {pad1}        float _sum = {acc}[_r * {n}u + _c];\n\
             {pad1}        for (uint32_t _kk = 0u; _kk < {k}u; ++_kk) {{\n\
             {pad1}            _sum = std::fma({a_elem}, {b_elem}, _sum);\n\
             {pad1}        }}\n\
             {pad1}        {acc}[_r * {n}u + _c] = _sum;\n\
             {pad1}    }}\n\
             {pad1}}}\n\
             {pad}}}",
            ma.label, ma.acc, ma.a_buf, ma.b_buf
        );
    }

    fn emit_frag_store(&mut self, out: &mut String, fs: &FragStoreOp, indent: usize) {
        let pad = "    ".repeat(indent);
        if let Some(MmaTailGuard::UniformGuarded {
            guard_cond,
            tail_fallback,
        }) = &fs.guard
        {
            let g = self.emit_expr(guard_cond, false);
            let _ = writeln!(out, "{pad}if ({g}) {{");
            self.emit_frag_store_body(out, fs, indent + 1);
            let _ = writeln!(out, "{pad}}} else {{");
            self.emit_block_stmts(out, tail_fallback, indent + 1);
            let _ = writeln!(out, "{pad}}}");
        } else {
            self.emit_frag_store_body(out, fs, indent);
        }
    }

    fn emit_frag_store_body(&self, out: &mut String, fs: &FragStoreOp, indent: usize) {
        let pad = "    ".repeat(indent);
        let pad1 = "    ".repeat(indent + 1);
        let src = cpp_safe_ident(&fs.src);
        let dst = cpp_safe_ident(&fs.dst_buf);
        let dst_off = self.emit_expr(&fs.dst_offset, false);
        let dst_st = self.emit_expr(&fs.dst_stride, false);
        let m = u32::from(fs.m);
        let n = u32::from(fs.n);
        let rlim = fs
            .row_limit
            .as_ref()
            .map_or_else(|| format!("{m}u"), |e| self.emit_expr(e, false));
        let clim = fs
            .col_limit
            .as_ref()
            .map_or_else(|| format!("{n}u"), |e| self.emit_expr(e, false));
        let store_val = match fs.dst_ty {
            ScalarType::F16 => format!("f32_to_f16({src}[_r * {n}u + _c])"),
            ScalarType::Bf16 => format!("f32_to_bf16({src}[_r * {n}u + _c])"),
            ScalarType::F32 => format!("{src}[_r * {n}u + _c]"),
            other => format!(
                "static_cast<{}>({src}[_r * {n}u + _c])",
                cpu_scalar_type(other)
            ),
        };
        let _ = writeln!(
            out,
            "{pad}// FragStore `{}` ({m}x{n}, src={} -> dst={})\n\
             {pad}{{\n\
             {pad1}const size_t _dst_off = static_cast<size_t>({dst_off});\n\
             {pad1}const size_t _dst_st = static_cast<size_t>({dst_st});\n\
             {pad1}const uint32_t _rlim = std::min<uint32_t>(static_cast<uint32_t>({rlim}), {m}u);\n\
             {pad1}const uint32_t _clim = std::min<uint32_t>(static_cast<uint32_t>({clim}), {n}u);\n\
             {pad1}for (uint32_t _r = 0u; _r < _rlim; ++_r) {{\n\
             {pad1}    for (uint32_t _c = 0u; _c < _clim; ++_c) {{\n\
             {pad1}        {dst}[_dst_off + static_cast<size_t>(_r) * _dst_st + _c] = {store_val};\n\
             {pad1}    }}\n\
             {pad1}}}\n\
             {pad}}}",
            fs.label, fs.src, fs.dst_buf
        );
    }

    fn emit_tile_mma_compute(
        &self,
        out: &mut String,
        mma: &MmaTileOp,
        comp: &TileMmaCompute,
        indent: usize,
    ) {
        let pad = "    ".repeat(indent);
        let pad1 = "    ".repeat(indent + 1);
        let a_buf = cpp_safe_ident(&mma.a_buf);
        let b_buf = cpp_safe_ident(&mma.b_buf);
        let c_buf = cpp_safe_ident(&comp.c_shared);
        let lda = self.emit_expr(&comp.lda, false);
        let ldb = self.emit_expr(&comp.ldb, false);
        let a_off = self.emit_expr(&comp.a_offset, false);
        let b_off = self.emit_expr(&comp.b_offset, false);
        let mv = self.emit_expr(&comp.m_valid, false);
        let nv = self.emit_expr(&comp.n_valid, false);
        let m = mma.m;
        let n = mma.n;
        let k = mma.k;
        let to_f32 = |expr: &str, ty: ScalarType| match ty {
            ScalarType::F16 => format!("f16_to_f32(static_cast<uint16_t>({expr}))"),
            ScalarType::Bf16 => format!("bf16_to_f32(static_cast<uint16_t>({expr}))"),
            _ => format!("static_cast<float>({expr})"),
        };
        let a_elem = to_f32(
            &format!("{a_buf}[_a_off + static_cast<size_t>(_r) * _lda + _kk]"),
            comp.a_ty,
        );
        let b_idx = if comp.transpose_b {
            "_b_off + static_cast<size_t>(_c) * _ldb + _kk"
        } else {
            "_b_off + static_cast<size_t>(_kk) * _ldb + _c"
        };
        let b_elem = to_f32(&format!("{b_buf}[{b_idx}]"), comp.b_ty);
        let init_acc = if comp.zero_init_c {
            "0.0f".to_owned()
        } else {
            format!("{c_buf}[_r * {n}u + _c]")
        };
        let oob_else = if comp.zero_init_c {
            format!(" else {{ {c_buf}[_r * {n}u + _c] = 0.0f; }}")
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "{pad}{{\n\
             {pad1}const size_t _lda = static_cast<size_t>({lda});\n\
             {pad1}const size_t _ldb = static_cast<size_t>({ldb});\n\
             {pad1}const size_t _a_off = static_cast<size_t>({a_off});\n\
             {pad1}const size_t _b_off = static_cast<size_t>({b_off});\n\
             {pad1}const uint32_t _mv = std::min<uint32_t>(static_cast<uint32_t>({mv}), {m}u);\n\
             {pad1}const uint32_t _nv = std::min<uint32_t>(static_cast<uint32_t>({nv}), {n}u);"
        );
        let (init_acc, store_stmt, oob_else) = if let Some(d) = &comp.direct_dst {
            let ldc = self.emit_expr(&d.ldc, false);
            let c_off = self.emit_expr(&d.c_offset, false);
            let _ = writeln!(out, "{pad1}const size_t _ldc = static_cast<size_t>({ldc});");
            let _ = writeln!(
                out,
                "{pad1}const size_t _c_off = static_cast<size_t>({c_off});"
            );
            let d_buf = cpp_safe_ident(&d.dst_buf);
            let di = "_c_off + static_cast<size_t>(_r) * _ldc + _c";
            let init = if d.add_inplace {
                to_f32(&format!("{d_buf}[{di}]"), d.dst_ty)
            } else {
                "0.0f".to_owned()
            };
            let store = match d.dst_ty {
                ScalarType::F16 => format!("{d_buf}[{di}] = f32_to_f16(_acc);"),
                ScalarType::Bf16 => format!("{d_buf}[{di}] = f32_to_bf16(_acc);"),
                _ => format!("{d_buf}[{di}] = _acc;"),
            };
            (init, store, String::new())
        } else {
            (
                init_acc,
                format!("{c_buf}[_r * {n}u + _c] = _acc;"),
                oob_else,
            )
        };
        let _ = writeln!(
            out,
            "{pad1}for (uint32_t _r = 0u; _r < {m}u; ++_r) {{\n\
             {pad1}    for (uint32_t _c = 0u; _c < {n}u; ++_c) {{\n\
             {pad1}        if (_r < _mv && _c < _nv) {{\n\
             {pad1}            float _acc = {init_acc};\n\
             {pad1}            for (uint32_t _kk = 0u; _kk < {k}u; ++_kk) {{\n\
             {pad1}                _acc = std::fma({a_elem}, {b_elem}, _acc);\n\
             {pad1}            }}\n\
             {pad1}            {store_stmt}\n\
             {pad1}        }}{oob_else}\n\
             {pad1}    }}\n\
             {pad1}}}\n\
             {pad}}}"
        );
    }

    fn vector_address(&self, v: &VecLoadStore, in_lane: bool) -> String {
        let buf = cpp_safe_ident(&v.buf);
        let idx = self.emit_expr(&v.index, in_lane);
        if v.space == MemSpace::Register && !self.scalar_vars.contains(&v.buf) {
            let lane = if in_lane { "_tid" } else { "0" };
            format!("&{buf}[{lane}][{idx}]")
        } else {
            format!("&{buf}[{idx}]")
        }
    }

    // Materialize the value before writing so even overlapping source and
    // destination ranges have load-then-store semantics. The fixed array type
    // checks the width without assuming a SIMD alignment or aliasing type.
    fn emit_vec_store(&self, v: &VecLoadStore) -> String {
        let Some(value) = &v.value else {
            return "static_assert(false, \"Laminar vector store requires a value\");".to_owned();
        };
        let dst = self.vector_address(v, true);
        let ty = cpu_vector_type(v.elem_ty, v.lanes);
        let rhs = self.emit_expr(value, true);
        format!(
            "[](auto* _dst, {ty} _v) {{ std::copy(_v.begin(), _v.end(), _dst); }}({dst}, {rhs});"
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Directly prints every BlockExpr variant into C++20."
    )]
    fn emit_expr(&self, expr: &BlockExpr, in_lane: bool) -> String {
        match expr {
            BlockExpr::BoolLit(b) => if *b { "true" } else { "false" }.to_owned(),
            BlockExpr::IntLit(v, ScalarType::I64) => format!("{v}LL"),
            BlockExpr::IntLit(v, _) => format!("{v}"),
            BlockExpr::UIntLit(v, ScalarType::U64) => format!("{v}ULL"),
            BlockExpr::UIntLit(v, _) => format!("{v}u"),
            BlockExpr::FloatLit(v, ScalarType::F64) => format!("({v:.17e})"),
            BlockExpr::FloatLit(v, _) => format!("({:.9e}f)", *v as f32),
            BlockExpr::Var(name) => {
                let sname = cpp_safe_ident(name);
                if self.scalar_vars.contains(name) {
                    sname
                } else if in_lane {
                    format!("{sname}[_tid]")
                } else {
                    format!("{sname}[0]")
                }
            }
            BlockExpr::Builtin(b) => match b {
                BlockBuiltin::BlockIdxX => "_bx".to_owned(),
                BlockBuiltin::BlockIdxY => "_by".to_owned(),
                BlockBuiltin::BlockIdxZ => "_bz".to_owned(),
                // Storage, warps and lanes use linear _tid. Only the coordinate
                // builtins unpack it, with X varying fastest.
                BlockBuiltin::ThreadIdxX if in_lane => match self.block_dim {
                    [_, 1, 1] => "_tid".to_owned(),
                    [x, _, _] => format!("(_tid % {x}u)"),
                },
                BlockBuiltin::ThreadIdxY if in_lane && self.block_dim[1] > 1 => {
                    let [x, y, _] = self.block_dim;
                    format!("((_tid / {x}u) % {y}u)")
                }
                BlockBuiltin::ThreadIdxZ if in_lane && self.block_dim[2] > 1 => {
                    let [x, y, _] = self.block_dim;
                    format!("(_tid / {}u)", x * y)
                }
                BlockBuiltin::ThreadIdxX | BlockBuiltin::ThreadIdxY | BlockBuiltin::ThreadIdxZ => {
                    "0u".to_owned()
                }
                BlockBuiltin::BlockDimX => format!("{}u", self.block_dim[0]),
                BlockBuiltin::GridDimX => "_gx".to_owned(),
                BlockBuiltin::GridDimY => "_gy".to_owned(),
                BlockBuiltin::WarpId => if in_lane { "(_tid >> 5u)" } else { "0u" }.to_owned(),
                BlockBuiltin::LaneId => if in_lane { "(_tid & 31u)" } else { "0u" }.to_owned(),
            },
            BlockExpr::Load {
                space, buf, index, ..
            } => {
                let sbuf = cpp_safe_ident(buf);
                let idx = self.emit_expr(index, in_lane);
                if *space == MemSpace::Register && !self.scalar_vars.contains(buf) {
                    format!("{sbuf}[_tid][{idx}]")
                } else {
                    format!("{sbuf}[{idx}]")
                }
            }
            BlockExpr::Cast { expr, to } => {
                format!(
                    "static_cast<{}>({})",
                    cpu_scalar_type(*to),
                    self.emit_expr(expr, in_lane)
                )
            }
            BlockExpr::CodecConvert { op, expr } => {
                let x = self.emit_expr(expr, in_lane);
                match op {
                    CodecConvertOp::Bf16ToF32 => format!("bf16_to_f32(static_cast<uint16_t>({x}))"),
                    CodecConvertOp::F32ToBf16 => {
                        format!("f32_to_bf16_bits(static_cast<float>({x}))")
                    }
                    CodecConvertOp::F16ToF32 => format!("f16_to_f32(static_cast<uint16_t>({x}))"),
                    CodecConvertOp::F32ToF16 => format!("f32_to_f16_bits(static_cast<float>({x}))"),
                    CodecConvertOp::E4m3ToF32 => format!("e4m3_to_f32(static_cast<uint8_t>({x}))"),
                    CodecConvertOp::F32ToE4m3 => {
                        format!("f32_to_fp8_e4m3_bits(static_cast<float>({x}))")
                    }
                    CodecConvertOp::E2m1NibbleToF32 => {
                        format!("kE2m1Lut[static_cast<uint32_t>({x}) & 0xFu]")
                    }
                    CodecConvertOp::F32ToE2m1Nibble => {
                        format!(
                            "static_cast<uint8_t>(std::clamp(static_cast<int>(std::nearbyint(static_cast<float>({x}))), 0, 15))"
                        )
                    }
                    CodecConvertOp::Ue8m0ToF32 => {
                        format!("ue8m0_to_f32(static_cast<uint8_t>({x}))")
                    }
                    CodecConvertOp::F32BitsToU32 => format!(
                        "([](float _v) -> uint32_t {{ uint32_t _u; std::memcpy(&_u, &_v, 4); return _u; }}(static_cast<float>({x})))"
                    ),
                    CodecConvertOp::U32BitsToF32 => format!(
                        "([](uint32_t _u) -> float {{ float _f; std::memcpy(&_f, &_u, 4); return _f; }}(static_cast<uint32_t>({x})))"
                    ),
                    CodecConvertOp::F32ToOrderedU32 => format!(
                        "([](float _v) -> uint32_t {{ uint32_t _u; std::memcpy(&_u, &_v, 4); return _u ^ ((_u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u); }}(static_cast<float>({x})))"
                    ),
                }
            }
            BlockExpr::Unary { op, expr } => {
                let x = self.emit_expr(expr, in_lane);
                match op {
                    BlockUnaryOp::Neg => format!("(-({x}))"),
                    BlockUnaryOp::Not => format!("(!({x}))"),
                    BlockUnaryOp::Abs => format!("std::fabs(static_cast<float>({x}))"),
                    BlockUnaryOp::Sqrt => format!("std::sqrt(static_cast<float>({x}))"),
                    BlockUnaryOp::Rsqrt => format!("(1.0f / std::sqrt(static_cast<float>({x})))"),
                    BlockUnaryOp::Exp => format!("std::exp(static_cast<float>({x}))"),
                    BlockUnaryOp::FastExp2 => format!("std::exp2(static_cast<float>({x}))"),
                    BlockUnaryOp::Log => format!("std::log(static_cast<float>({x}))"),
                    BlockUnaryOp::Tanh => format!("std::tanh(static_cast<float>({x}))"),
                    BlockUnaryOp::Sigmoid => {
                        format!("(1.0f / (1.0f + std::exp(-static_cast<float>({x}))))")
                    }
                    BlockUnaryOp::Silu => {
                        format!(
                            "([](float _v) {{ return _v / (1.0f + std::exp(-_v)); }}(static_cast<float>({x})))"
                        )
                    }
                    BlockUnaryOp::Floor => format!("std::floor(static_cast<float>({x}))"),
                    BlockUnaryOp::Ceil => format!("std::ceil(static_cast<float>({x}))"),
                    BlockUnaryOp::RoundEven => format!("std::nearbyint(static_cast<float>({x}))"),
                    BlockUnaryOp::Sin => format!("std::sin(static_cast<float>({x}))"),
                    BlockUnaryOp::Cos => format!("std::cos(static_cast<float>({x}))"),
                }
            }
            BlockExpr::Binary { op, lhs, rhs } => {
                let l = self.emit_expr(lhs, in_lane);
                let r = self.emit_expr(rhs, in_lane);
                match op {
                    BlockBinaryOp::Min => format!("((({l}) < ({r})) ? ({l}) : ({r}))"),
                    BlockBinaryOp::Max => format!("((({l}) > ({r})) ? ({l}) : ({r}))"),
                    BlockBinaryOp::Pow => {
                        format!("std::pow(static_cast<float>({l}), static_cast<float>({r}))")
                    }
                    _ => {
                        let tok = match op {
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
                            BlockBinaryOp::Min | BlockBinaryOp::Max | BlockBinaryOp::Pow => {
                                unreachable!()
                            }
                        };
                        format!("(({l}) {tok} ({r}))")
                    }
                }
            }
            BlockExpr::Fma { a, b, c } => format!(
                "std::fma(static_cast<float>({}), static_cast<float>({}), static_cast<float>({}))",
                self.emit_expr(a, in_lane),
                self.emit_expr(b, in_lane),
                self.emit_expr(c, in_lane)
            ),
            BlockExpr::Dot4I8 { a, b, acc } => format!(
                "([](uint32_t _a, uint32_t _b, int32_t _acc) -> int32_t {{ \
                 return _acc \
                 + static_cast<int32_t>(static_cast<int8_t>(_a & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>(_b & 0xFFu)) \
                 + static_cast<int32_t>(static_cast<int8_t>((_a >> 8) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((_b >> 8) & 0xFFu)) \
                 + static_cast<int32_t>(static_cast<int8_t>((_a >> 16) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((_b >> 16) & 0xFFu)) \
                 + static_cast<int32_t>(static_cast<int8_t>((_a >> 24) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((_b >> 24) & 0xFFu)); \
                 }}(static_cast<uint32_t>({}), static_cast<uint32_t>({}), static_cast<int32_t>({})))",
                self.emit_expr(a, in_lane),
                self.emit_expr(b, in_lane),
                self.emit_expr(acc, in_lane)
            ),
            BlockExpr::Select {
                cond,
                then_val,
                else_val,
            } => format!(
                "(({}) ? ({}) : ({}))",
                self.emit_expr(cond, in_lane),
                self.emit_expr(then_val, in_lane),
                self.emit_expr(else_val, in_lane)
            ),
            BlockExpr::VecExtract { vec, lane, .. } => {
                format!("(({})[{lane}])", self.emit_expr(vec, in_lane))
            }
            BlockExpr::VecLoad(v) => {
                let src = self.vector_address(v, in_lane);
                let ty = cpu_vector_type(v.elem_ty, v.lanes);
                format!(
                    "([](const auto* _src) {{ {ty} _v; std::copy_n(_src, _v.size(), _v.begin()); return _v; }}({src}))"
                )
            }
            BlockExpr::QuantRead(_)
            | BlockExpr::WarpShuffleXor { .. }
            | BlockExpr::WarpReduce { .. } => "0.0f".to_owned(),
        }
    }
}

fn cpu_vector_type(elem: ScalarType, lanes: u8) -> String {
    format!("std::array<{}, {lanes}>", cpu_scalar_type(elem))
}

fn cpu_local_type(ty: BlockType) -> (String, ScalarType) {
    match ty {
        BlockType::Vector { elem, lanes } => (cpu_vector_type(elem, lanes), elem),
        BlockType::Scalar(s) => (cpu_scalar_type(s).to_owned(), s),
        _ => ("float".to_owned(), ScalarType::F32),
    }
}

const fn cpu_buf_storage_type(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::Bf16 | QuantEncoding::F16 | QuantEncoding::U16 => "uint16_t",
        QuantEncoding::F32 => "float",
        QuantEncoding::F64 => "double",
        QuantEncoding::I32 => "int",
        QuantEncoding::U32 => "uint32_t",
        QuantEncoding::I64 => "int64_t",
        QuantEncoding::U64 => "uint64_t",
        QuantEncoding::Int8 => "int8_t",
        _ => "uint8_t",
    }
}

const fn cpu_scalar_param_type(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::F32 => "float",
        QuantEncoding::F64 => "double",
        QuantEncoding::I32 => "int",
        QuantEncoding::U32 => "uint32_t",
        QuantEncoding::I64 => "int64_t",
        QuantEncoding::U64 => "uint64_t",
        other => other.cpp_storage_type(),
    }
}

fn format_cpu_init_lit(v: f64, ty: ScalarType) -> String {
    match ty {
        ScalarType::Bool => if v == 0.0 { "false" } else { "true" }.to_owned(),
        ScalarType::F16 => format!(
            "static_cast<uint16_t>({}u)",
            crate::dsl::scalar_codec::f64_to_f16(v)
        ),
        ScalarType::Bf16 => format!(
            "static_cast<uint16_t>({}u)",
            crate::dsl::scalar_codec::f64_to_bf16(v)
        ),
        ScalarType::F32 => format!("{v:.9}f"),
        ScalarType::F64 => format!("{v:.17}"),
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

const fn cpu_scalar_type(ty: ScalarType) -> &'static str {
    match ty {
        ScalarType::Bool => "bool",
        ScalarType::I8 => "int8_t",
        ScalarType::U8 | ScalarType::Fp8E4m3 => "uint8_t",
        ScalarType::I16 => "int16_t",
        ScalarType::U16 | ScalarType::Bf16 | ScalarType::F16 => "uint16_t",
        ScalarType::I32 => "int32_t",
        ScalarType::U32 => "uint32_t",
        ScalarType::I64 => "int64_t",
        ScalarType::U64 => "uint64_t",
        ScalarType::F32 => "float",
        ScalarType::F64 => "double",
    }
}

pub(super) fn cpp_safe_ident(name: &str) -> String {
    match name {
        "alignas" | "alignof" | "and" | "and_eq" | "asm" | "auto" | "bitand" | "bitor" | "bool"
        | "break" | "case" | "catch" | "char" | "class" | "compl" | "const" | "constexpr"
        | "continue" | "default" | "delete" | "do" | "double" | "else" | "enum" | "explicit"
        | "export" | "extern" | "false" | "float" | "for" | "friend" | "goto" | "if" | "inline"
        | "int" | "long" | "mutable" | "namespace" | "new" | "noexcept" | "not" | "nullptr"
        | "operator" | "or" | "private" | "protected" | "public" | "register" | "return"
        | "short" | "signed" | "sizeof" | "static" | "struct" | "switch" | "template" | "this"
        | "throw" | "true" | "try" | "typedef" | "typename" | "union" | "unsigned" | "using"
        | "virtual" | "void" | "volatile" | "while" | "xor" => format!("l_{name}"),
        _ => name.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::emit_block_kernel_cpu;
    use crate::dsl::{
        KernelAbi, LaunchGeometry,
        block_dsl::{bdim_x, lane_id, let_u32, mk_kernel, tid_x, tid_y, tid_z, warp_id},
    };

    fn emit(block_dim: [u32; 3]) -> String {
        let kernel = mk_kernel(
            "coordinates",
            KernelAbi::default(),
            LaunchGeometry {
                block_dim,
                ..LaunchGeometry::default()
            },
            vec![],
            vec![
                let_u32("x", tid_x()),
                let_u32("y", tid_y()),
                let_u32("z", tid_z()),
                let_u32("width", bdim_x()),
                let_u32("warp", warp_id()),
                let_u32("lane", lane_id()),
            ],
        );
        let mut out = String::new();
        emit_block_kernel_cpu(&mut out, &kernel, ["1u"; 3]);
        out
    }

    #[test]
    fn coordinates_unpack_linear_lanes_with_x_fastest() {
        let cpp = emit([4, 8, 3]);
        for fragment in [
            "_kThreads = 96u;",
            "x[_tid] = (_tid % 4u);",
            "y[_tid] = ((_tid / 4u) % 8u);",
            "z[_tid] = (_tid / 32u);",
            "width[_tid] = 4u;",
            "warp[_tid] = (_tid >> 5u);",
            "lane[_tid] = (_tid & 31u);",
        ] {
            assert!(cpp.contains(fragment), "{fragment}");
        }
        let linear = emit([32, 1, 1]);
        assert!(linear.contains("x[_tid] = _tid;"));
        assert!(linear.contains("y[_tid] = 0u;"));
        assert!(linear.contains("z[_tid] = 0u;"));
    }

    #[test]
    fn direct_emission_rejects_invalid_block_sizes() {
        assert!(emit([16, 16, 4]).contains("_kThreads = 1024u;"));
        for dims in [[0, 1, 1], [4, 0, 1], [16, 16, 5], [u32::MAX, 2, 2]] {
            assert!(emit(dims).contains("#error"));
        }
    }
}
