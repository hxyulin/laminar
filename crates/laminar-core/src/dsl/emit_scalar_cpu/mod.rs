//! Native multi-threaded C++20 SIMD host CPU lowering for [`crate::dsl::scalar_ir::ScalarKernelSpec`].
//!
//! All `ScalarKernel`s are still 4-pass verified through `try_lower_to_block_ir` before reaching
//! this emitter. Rather than simulating a 256-thread GPU CTA with stack arrays on CPU, this
//! emitter generates native row-parallel C++20 with:
//! - `KernelHybridPool::parallel_for` / `tl_row_slice` multi-threading (`LAMINAR_HAS_ROW_SLICE`),
//! - row-uniform scalar hoisting (zero `[256]` stack arrays),
//! - stack-cached materialization for multi-use/transcendental per-column bindings,
//! - contiguous inner-column loop interchange for auto-vectorization, and
//! - hardware SIMD fast paths (`AVX2`/`NEON` `u8` linear-combination, 4-pixel-unrolled
//!   `simd_dot4_{u8_f32,f32}`, and `simd_dot_{u8_f32,f32}` dot reductions).

mod analysis;
mod simd_patterns;

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write as _,
};

use crate::dsl::{
    block_ir::ScalarType,
    epilogue_expr::TileParam,
    scalar_ir::{
        ScalarBinaryOp, ScalarBound, ScalarDomain, ScalarExpr, ScalarIndex, ScalarKernelSpec,
        ScalarReduceOp, ScalarStmt, ScalarUnaryOp,
    },
    spec::{KernelProgram, QuantEncoding},
};

use self::analysis::{
    bound_depends_on_any, can_interchange_for_outside_col, common_scalar_type,
    count_var_uses_stmts, cpp_safe_ident, cpu_buf_storage_type, cpu_scalar_param_type,
    cpu_scalar_type, expr_depends_on_any, expr_has_expensive_op, expr_reads_any_written_buf,
    index_depends_on_any, stmt_has_reduction, subst_expr_vars,
};

/// Emits a 4-pass-verified [`ScalarKernelSpec`] as a native multi-threaded C++20 SIMD
/// `extern "C" void` function into `out`, returning its default launch grid.
pub fn emit_scalar_kernel_cpu(
    out: &mut String,
    entry_symbol: &str,
    spec: &ScalarKernelSpec,
    program: &KernelProgram,
) -> [u32; 3] {
    let mut emitter = ScalarCpuEmitter::new(spec);
    emitter.emit_kernel(out, entry_symbol, spec);
    let min_threads = if program.schedule.reduce_scope == crate::dsl::ReduceScope::Warp {
        32
    } else {
        16
    };
    spec.default_grid_with_reduce(
        program.schedule.block_threads.max(min_threads),
        program.schedule.reduce_scope,
    )
}

pub(super) struct ScalarCpuEmitter {
    pub(super) buf_encs: BTreeMap<String, QuantEncoding>,
    pub(super) var_types: BTreeMap<String, ScalarType>,
    /// Col-varying variables materialized into `T*` arrays indexed by `[col_var]`.
    pub(super) mat_vars: BTreeSet<String>,
    /// Col-varying immutable variables kept as inline expressions.
    pub(super) inline_defs: BTreeMap<String, ScalarExpr>,
    /// Active column variable name inside `reduce_rows` (if any).
    pub(super) col_var: Option<String>,
    /// Name of the C++ local holding the column count `_cols` inside `reduce_rows`.
    pub(super) cols_ident: Option<String>,
    /// Unique counter for temporary C++ identifiers.
    pub(super) tmp_id: usize,
}

impl ScalarCpuEmitter {
    fn new(spec: &ScalarKernelSpec) -> Self {
        let mut buf_encs = BTreeMap::new();
        let mut var_types = BTreeMap::new();
        for p in &spec.params {
            match p {
                TileParam::Buffer { name, encoding, .. } => {
                    buf_encs.insert(name.clone(), *encoding);
                }
                TileParam::Scalar { name, encoding } => {
                    var_types.insert(name.clone(), ScalarType::from_quant_encoding(*encoding));
                }
            }
        }
        Self {
            buf_encs,
            var_types,
            mat_vars: BTreeSet::new(),
            inline_defs: BTreeMap::new(),
            col_var: None,
            cols_ident: None,
            tmp_id: 0,
        }
    }

    fn next_tmp(&mut self) -> usize {
        let id = self.tmp_id;
        self.tmp_id += 1;
        id
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Emits Map and ReduceRows (with optional group axis) top-level parallel wrappers."
    )]
    fn emit_kernel(&mut self, out: &mut String, sym: &str, spec: &ScalarKernelSpec) {
        let mut sig_params = Vec::with_capacity(spec.params.len());
        for p in &spec.params {
            match p {
                TileParam::Buffer {
                    name,
                    encoding,
                    read_only,
                    ..
                } => {
                    let cty = cpu_buf_storage_type(*encoding);
                    let const_q = if *read_only { "const " } else { "" };
                    sig_params.push(format!(
                        "{const_q}{cty}* __restrict__ {}",
                        cpp_safe_ident(name)
                    ));
                }
                TileParam::Scalar { name, encoding } => {
                    sig_params.push(format!(
                        "{} {}",
                        cpu_scalar_param_type(*encoding),
                        cpp_safe_ident(name)
                    ));
                }
            }
        }

        let _ = writeln!(
            out,
            "\n// Lowered via Laminar ScalarKernel -> Native C++20 SIMD CPU (4-pass BlockIr verified)\n\
             extern \"C\" void {sym}(\n    {}\n) {{",
            sig_params.join(",\n    ")
        );

        match &spec.domain {
            ScalarDomain::Map { var, bound } => {
                self.var_types.insert(var.clone(), ScalarType::U32);
                let n_expr = self.emit_bound_u32(bound);
                let svar = cpp_safe_ident(var);
                let _ = writeln!(out, "    const uint32_t _n = {n_expr};");
                let _ = writeln!(
                    out,
                    "    auto _run_range = [&](int32_t _rb, int32_t _re) {{"
                );
                let _ = writeln!(
                    out,
                    "        for (uint32_t {svar} = static_cast<uint32_t>(_rb); {svar} < static_cast<uint32_t>(_re); ++{svar}) {{"
                );
                self.emit_lane_stmts(out, &spec.stmts, 3);
                let _ = writeln!(out, "        }}\n    }};");
                let _ = writeln!(
                    out,
                    "#if defined(LAMINAR_HAS_ROW_SLICE)\n\
                     \x20   if (tl_row_slice.row_lo >= 0) {{\n\
                     \x20       const int32_t _lo = tl_row_slice.row_lo;\n\
                     \x20       const int32_t _hi = std::min(tl_row_slice.row_hi, static_cast<int32_t>(_n));\n\
                     \x20       if (_hi > _lo) _run_range(_lo, _hi);\n\
                     \x20   }} else if ((tl_active_graph_ctx != nullptr && _n > 0u && _n <= 2147483647u) || (_n >= 16384u && _n <= 2147483647u)) {{\n\
                     \x20       const int32_t _ni = static_cast<int32_t>(_n);\n\
                     \x20       const int32_t _p_chunk = (_ni >= 4096) ? 256 : ((_ni >= 512) ? 64 : 16);\n\
                     \x20       get_kernel_hybrid_pool().parallel_for(_ni, _p_chunk, std::min(_ni / 4, 256), _n >= 262144u, _run_range);\n\
                     \x20   }} else if (_n > 0u) {{\n\
                     \x20       _run_range(0, static_cast<int32_t>(_n));\n\
                     \x20   }}\n\
                     #else\n\
                     \x20   if (_n > 0u) _run_range(0, static_cast<int32_t>(_n));\n\
                     #endif\n\
                     }}"
                );
            }
            ScalarDomain::ReduceRows {
                group_var,
                groups_bound,
                row_var,
                rows_bound,
                col_var,
                cols_bound,
            } => {
                if let Some(gv) = group_var {
                    self.var_types.insert(gv.clone(), ScalarType::U32);
                }
                self.var_types.insert(row_var.clone(), ScalarType::U32);
                self.var_types.insert(col_var.clone(), ScalarType::U32);
                self.col_var = Some(col_var.clone());
                self.cols_ident = Some("_cols".to_owned());

                let rows_expr = self.emit_bound_u32(rows_bound);
                let cols_expr = self.emit_bound_u32(cols_bound);
                let srow = cpp_safe_ident(row_var);

                let _ = writeln!(out, "    const uint32_t _rows = {rows_expr};");
                let _ = writeln!(out, "    const uint32_t _cols = {cols_expr};");
                let _ = writeln!(out, "    (void)_cols;");

                let has_groups = group_var.is_some() && groups_bound.is_some();
                if let (Some(gv), Some(gb)) = (group_var, groups_bound) {
                    let g_expr = self.emit_bound_u32(gb);
                    let sg = cpp_safe_ident(gv);
                    let _ = writeln!(out, "    const uint32_t _groups = {g_expr};");
                    let _ = writeln!(out, "    auto _run_rows = [&](int32_t _rb, int32_t _re) {{");
                    let _ = writeln!(
                        out,
                        "        for (uint32_t {srow} = static_cast<uint32_t>(_rb); {srow} < static_cast<uint32_t>(_re); ++{srow}) {{\n\
                         \x20           for (uint32_t {sg} = 0u; {sg} < _groups; ++{sg}) {{"
                    );
                    self.emit_reduce_rows_body(out, &spec.stmts, 4);
                    let _ = writeln!(out, "            }}\n        }}\n    }};");
                } else {
                    let _ = writeln!(out, "    auto _run_rows = [&](int32_t _rb, int32_t _re) {{");
                    let _ = writeln!(
                        out,
                        "        for (uint32_t {srow} = static_cast<uint32_t>(_rb); {srow} < static_cast<uint32_t>(_re); ++{srow}) {{"
                    );
                    self.emit_reduce_rows_body(out, &spec.stmts, 3);
                    let _ = writeln!(out, "        }}\n    }};");
                }

                let work_expr = if has_groups {
                    "static_cast<uint64_t>(_rows) * static_cast<uint64_t>(_groups) * static_cast<uint64_t>(_cols)"
                } else {
                    "static_cast<uint64_t>(_rows) * static_cast<uint64_t>(_cols)"
                };
                let _ = writeln!(
                    out,
                    "#if defined(LAMINAR_HAS_ROW_SLICE)\n\
                     \x20   if (tl_row_slice.row_lo >= 0) {{\n\
                     \x20       const int32_t _lo = tl_row_slice.row_lo;\n\
                     \x20       const int32_t _hi = std::min(tl_row_slice.row_hi, static_cast<int32_t>(_rows));\n\
                     \x20       if (_hi > _lo) _run_rows(_lo, _hi);\n\
                     \x20   }} else if ((tl_active_graph_ctx != nullptr && _rows > 0u && _rows <= 2147483647u) || (_rows >= 4u && {work_expr} >= 16384ULL && _rows <= 2147483647u)) {{\n\
                     \x20       const int32_t _n = static_cast<int32_t>(_rows);\n\
                     \x20       const int32_t _p_chunk = (_n >= 64) ? 4 : ((_n >= 32) ? 2 : 1);\n\
                     \x20       const bool _use_e = ({work_expr} >= 262144ULL);\n\
                     \x20       get_kernel_hybrid_pool().parallel_for(_n, _p_chunk, std::min(_n / 3, 12), _use_e, _run_rows);\n\
                     \x20   }} else if (_rows > 0u) {{\n\
                     \x20       _run_rows(0, static_cast<int32_t>(_rows));\n\
                     \x20   }}\n\
                     #else\n\
                     \x20   if (_rows > 0u) _run_rows(0, static_cast<int32_t>(_rows));\n\
                     #endif\n\
                     }}"
                );
            }
        }
    }

    /// Emits statements at the row level of a `reduce_rows` body.
    ///
    /// Keeps row-uniform bindings as plain C++ scalars, materializes multi-use/transcendental/mutable
    /// col-varying bindings into stack-cached arrays, hoists `reduce_*` reductions (with `simd_dot`
    /// fast paths), interchanges contiguous `for` loops to keep `col` innermost, and matches
    /// AVX2 `u8` linear-combination and 4-pixel-unrolled `simd_dot4` patterns.
    #[expect(
        clippy::too_many_lines,
        reason = "Dispatches row-uniform vs col-varying ScalarStmt lowering with SIMD fast paths."
    )]
    fn emit_reduce_rows_body(&mut self, out: &mut String, stmts: &[ScalarStmt], indent: usize) {
        let pad = "    ".repeat(indent);
        let col_var = self.col_var.clone().expect("col_var set in reduce_rows");
        let scol = cpp_safe_ident(&col_var);

        let mut col_vars: BTreeSet<String> = BTreeSet::new();
        col_vars.insert(col_var.clone());
        for m in &self.mat_vars {
            col_vars.insert(m.clone());
        }
        for k in self.inline_defs.keys() {
            col_vars.insert(k.clone());
        }

        let mut i = 0usize;
        while i < stmts.len() {
            let stmt = &stmts[i];
            let mut hoisted = Vec::new();
            let mut rewritten = stmt.clone();
            if stmt_has_reduction(stmt) {
                self.hoist_reductions_in_stmt(&mut rewritten, &mut hoisted);
                for (red_id, op, inner_expr) in hoisted {
                    self.emit_reduction_pass(out, indent, &col_var, red_id, op, &inner_expr);
                }
            }

            match &rewritten {
                ScalarStmt::Let { name, expr } => {
                    let ty = self.infer_type(expr);
                    self.var_types.insert(name.clone(), ty);
                    if expr_depends_on_any(expr, &col_vars) {
                        col_vars.insert(name.clone());
                        let rem = &stmts[i + 1..];
                        let uses = count_var_uses_stmts(rem, name);
                        let rem_has_reduction = rem.iter().any(stmt_has_reduction);
                        let has_expensive = expr_has_expensive_op(expr);
                        let reads_written_buf = expr_reads_any_written_buf(expr, rem);
                        let reads_mat_mut = expr_depends_on_any(expr, &self.mat_vars);
                        let used_in_dot4 = rem.iter().any(|s| {
                            matches!(s, ScalarStmt::For { var, bound, body } if self.match_dot4_loop(var, bound, body).is_some())
                        });
                        // Materialize when consumed across reduction passes, expensive (e.g. `exp`),
                        // or reading a buffer mutated later — never materialize pure index/load
                        // subexpressions inside non-reducing SIMD loops (e.g. `upsample_add_u8`).
                        let should_materialize = !used_in_dot4
                            && ((uses >= 2 && rem_has_reduction)
                                || has_expensive
                                || reads_written_buf
                                || (reads_mat_mut && rem_has_reduction));
                        if should_materialize {
                            self.emit_materialized_col_array(out, indent, name, ty, Some(expr));
                            self.mat_vars.insert(name.clone());
                            self.inline_defs.remove(name);
                        } else {
                            let inlined = self.inline_expr_vars(expr);
                            self.inline_defs.insert(name.clone(), inlined);
                            self.mat_vars.remove(name);
                        }
                    } else {
                        let cty = cpu_scalar_type(ty);
                        let sname = cpp_safe_ident(name);
                        let rhs = self.emit_expr(expr, None);
                        let _ = writeln!(out, "{pad}[[maybe_unused]] const {cty} {sname} = {rhs};");
                        col_vars.remove(name);
                        self.mat_vars.remove(name);
                        self.inline_defs.remove(name);
                    }
                }
                ScalarStmt::LetMut { name, expr } => {
                    let ty = self.infer_type(expr);
                    self.var_types.insert(name.clone(), ty);
                    col_vars.insert(name.clone());
                    self.emit_materialized_col_array(out, indent, name, ty, Some(expr));
                    self.mat_vars.insert(name.clone());
                    self.inline_defs.remove(name);
                }
                ScalarStmt::Assign { name, expr } => {
                    let sname = cpp_safe_ident(name);
                    if self.mat_vars.contains(name) {
                        let rhs = self.emit_expr(expr, Some(&col_var));
                        let _ = writeln!(
                            out,
                            "{pad}#if defined(__GNUC__) && !defined(__clang__)\n\
                             {pad}#pragma GCC ivdep\n\
                             {pad}#endif\n\
                             {pad}for (uint32_t {scol} = 0u; {scol} < _cols; ++{scol}) {{\n\
                             {pad}    {sname}[{scol}] = {rhs};\n\
                             {pad}}}"
                        );
                    } else {
                        let rhs = self.emit_expr(expr, None);
                        let _ = writeln!(out, "{pad}{sname} = {rhs};");
                    }
                }
                ScalarStmt::Store { buf, index, value } => {
                    if !index_depends_on_any(index, &col_vars)
                        && !expr_depends_on_any(value, &col_vars)
                    {
                        self.emit_scalar_store(out, indent, buf, index, value, None);
                    } else if !self
                        .try_emit_avx2_u8_linear_store(out, indent, buf, index, value, &col_var)
                    {
                        let _ = writeln!(
                            out,
                            "{pad}#if defined(__GNUC__) && !defined(__clang__)\n\
                             {pad}#pragma GCC ivdep\n\
                             {pad}#endif\n\
                             {pad}for (uint32_t {scol} = 0u; {scol} < _cols; ++{scol}) {{"
                        );
                        self.emit_scalar_store(out, indent + 1, buf, index, value, Some(&col_var));
                        let _ = writeln!(out, "{pad}}}");
                    }
                }
                ScalarStmt::AtomicAdd { buf, index, value } => {
                    if !index_depends_on_any(index, &col_vars)
                        && !expr_depends_on_any(value, &col_vars)
                    {
                        self.emit_scalar_atomic_add(out, indent, buf, index, value, None);
                    } else {
                        let _ = writeln!(
                            out,
                            "{pad}for (uint32_t {scol} = 0u; {scol} < _cols; ++{scol}) {{"
                        );
                        self.emit_scalar_atomic_add(
                            out,
                            indent + 1,
                            buf,
                            index,
                            value,
                            Some(&col_var),
                        );
                        let _ = writeln!(out, "{pad}}}");
                    }
                }
                ScalarStmt::Once { body } => {
                    self.emit_lane_stmts(out, body, indent);
                }
                ScalarStmt::If {
                    cond,
                    then_stmts,
                    else_stmts,
                } => {
                    if expr_depends_on_any(cond, &col_vars) {
                        let _ = writeln!(
                            out,
                            "{pad}for (uint32_t {scol} = 0u; {scol} < _cols; ++{scol}) {{"
                        );
                        self.emit_lane_stmt(out, &rewritten, indent + 1, Some(&col_var));
                        let _ = writeln!(out, "{pad}}}");
                    } else {
                        let c_cpp = self.emit_expr(cond, None);
                        let _ = writeln!(out, "{pad}if (static_cast<bool>({c_cpp})) {{");
                        self.emit_reduce_rows_body(out, then_stmts, indent + 1);
                        if !else_stmts.is_empty() {
                            let _ = writeln!(out, "{pad}}} else {{");
                            self.emit_reduce_rows_body(out, else_stmts, indent + 1);
                        }
                        let _ = writeln!(out, "{pad}}}");
                    }
                }
                ScalarStmt::For { var, bound, body } => {
                    let bound_dep = bound_depends_on_any(bound, &col_vars);
                    let dot4 = if bound_dep {
                        None
                    } else {
                        self.match_dot4_loop(var, bound, body)
                    };
                    if let Some(m) = dot4 {
                        // Outer `col` (`oc`) loop, inner 4-pixel-unrolled `simd_dot4` loop!
                        let _ = writeln!(
                            out,
                            "{pad}for (uint32_t {scol} = 0u; {scol} < _cols; ++{scol}) {{"
                        );
                        self.emit_dot4_loop(out, indent + 1, &m, Some(&col_var));
                        let _ = writeln!(out, "{pad}}}");
                    } else if !bound_dep && can_interchange_for_outside_col(body, &col_var) {
                        // Outer `for (var = 0..bound)`, inner contiguous `col = 0.._cols`!
                        let b_cpp = self.emit_bound_u32(bound);
                        let svar = cpp_safe_ident(var);
                        let prev_ty = self.var_types.insert(var.clone(), ScalarType::U32);
                        let _ = writeln!(
                            out,
                            "{pad}for (uint32_t {svar} = 0u; {svar} < {b_cpp}; ++{svar}) {{"
                        );
                        let saved_inline = self.inline_defs.clone();
                        self.emit_reduce_rows_body(out, body, indent + 1);
                        self.inline_defs = saved_inline;
                        let _ = writeln!(out, "{pad}}}");
                        if let Some(pt) = prev_ty {
                            self.var_types.insert(var.clone(), pt);
                        } else {
                            self.var_types.remove(var);
                        }
                    } else {
                        let _ = writeln!(
                            out,
                            "{pad}for (uint32_t {scol} = 0u; {scol} < _cols; ++{scol}) {{"
                        );
                        self.emit_lane_stmt(out, &rewritten, indent + 1, Some(&col_var));
                        let _ = writeln!(out, "{pad}}}");
                    }
                }
            }
            i += 1;
        }
    }

    fn emit_materialized_col_array(
        &mut self,
        out: &mut String,
        indent: usize,
        name: &str,
        ty: ScalarType,
        init_expr: Option<&ScalarExpr>,
    ) {
        let pad = "    ".repeat(indent);
        let cty = cpu_scalar_type(ty);
        let sname = cpp_safe_ident(name);
        let col_var = self.col_var.clone().expect("col_var set");
        let scol = cpp_safe_ident(&col_var);
        let _ = writeln!(
            out,
            "{pad}alignas(32) {cty} _stk_{sname}[512];\n\
             {pad}{cty}* __restrict__ {sname} = _stk_{sname};\n\
             {pad}if (__builtin_expect(_cols > 512u, 0)) {{\n\
             {pad}    thread_local std::vector<{cty}> _heap_{sname};\n\
             {pad}    if (_heap_{sname}.size() < static_cast<size_t>(_cols)) _heap_{sname}.resize(static_cast<size_t>(_cols));\n\
             {pad}    {sname} = _heap_{sname}.data();\n\
             {pad}}}"
        );
        if let Some(expr) = init_expr {
            let rhs = self.emit_expr(expr, Some(&col_var));
            let _ = writeln!(
                out,
                "{pad}#if defined(__GNUC__) && !defined(__clang__)\n\
                 {pad}#pragma GCC ivdep\n\
                 {pad}#endif\n\
                 {pad}for (uint32_t {scol} = 0u; {scol} < _cols; ++{scol}) {{\n\
                 {pad}    {sname}[{scol}] = {rhs};\n\
                 {pad}}}"
            );
        }
    }

    fn emit_reduction_pass(
        &mut self,
        out: &mut String,
        indent: usize,
        col_var: &str,
        red_id: usize,
        op: ScalarReduceOp,
        inner_expr: &ScalarExpr,
    ) {
        let pad = "    ".repeat(indent);
        let scol = cpp_safe_ident(col_var);
        let is_mean = op == ScalarReduceOp::Mean;

        // Fast path: `sum(a * b)` where both operands are contiguous `col`-indexed f32/u8 loads or
        // materialized f32 arrays -> dispatch to AVX2/NEON `simd_dot_f32` / `simd_dot_u8_f32`.
        if matches!(op, ScalarReduceOp::Sum | ScalarReduceOp::Mean) {
            let inlined = self.inline_expr_vars(inner_expr);
            if let ScalarExpr::Binary {
                op: ScalarBinaryOp::Mul,
                lhs,
                rhs,
            } = &inlined
                && let (Some((ea, pa)), Some((eb, pb))) = (
                    self.as_contiguous_ptr(lhs, col_var),
                    self.as_contiguous_ptr(rhs, col_var),
                )
            {
                let simd_call = match (ea, eb) {
                    (QuantEncoding::F32, QuantEncoding::F32) => Some(format!(
                        "simd_dot_f32({pa}, {pb}, static_cast<int32_t>(_cols))"
                    )),
                    (QuantEncoding::U8, QuantEncoding::F32) => Some(format!(
                        "simd_dot_u8_f32({pa}, {pb}, static_cast<int32_t>(_cols))"
                    )),
                    (QuantEncoding::F32, QuantEncoding::U8) => Some(format!(
                        "simd_dot_u8_f32({pb}, {pa}, static_cast<int32_t>(_cols))"
                    )),
                    _ => None,
                };
                if let Some(call) = simd_call {
                    let val_cpp = self.emit_expr(inner_expr, Some(col_var));
                    let _ = writeln!(
                        out,
                        "{pad}float _acc_{red_id} = 0.0f;\n\
                         {pad}#if defined(LAMINAR_HAS_SIMD_DOT)\n\
                         {pad}_acc_{red_id} = {call};\n\
                         {pad}#else\n\
                         {pad}for (uint32_t {scol} = 0u; {scol} < _cols; ++{scol}) {{\n\
                         {pad}    _acc_{red_id} += static_cast<float>({val_cpp});\n\
                         {pad}}}\n\
                         {pad}#endif"
                    );
                    if is_mean {
                        let _ = writeln!(
                            out,
                            "{pad}const float _red_{red_id} = _acc_{red_id} / static_cast<float>(_cols);"
                        );
                    } else {
                        let _ = writeln!(out, "{pad}const float _red_{red_id} = _acc_{red_id};");
                    }
                    return;
                }
            }
        }

        let init = match op {
            ScalarReduceOp::Sum | ScalarReduceOp::Mean => "0.0f",
            ScalarReduceOp::Max => "-3.402823466e38f",
            ScalarReduceOp::Min => "3.402823466e38f",
        };
        let val_cpp = self.emit_expr(inner_expr, Some(col_var));
        let _ = writeln!(
            out,
            "{pad}float _acc_{red_id} = {init};\n\
             {pad}for (uint32_t {scol} = 0u; {scol} < _cols; ++{scol}) {{"
        );
        match op {
            ScalarReduceOp::Sum | ScalarReduceOp::Mean => {
                let _ = writeln!(
                    out,
                    "{pad}    _acc_{red_id} += static_cast<float>({val_cpp});"
                );
            }
            ScalarReduceOp::Max => {
                let _ = writeln!(
                    out,
                    "{pad}    const float _rv = static_cast<float>({val_cpp});\n\
                     {pad}    if (_rv > _acc_{red_id}) _acc_{red_id} = _rv;"
                );
            }
            ScalarReduceOp::Min => {
                let _ = writeln!(
                    out,
                    "{pad}    const float _rv = static_cast<float>({val_cpp});\n\
                     {pad}    if (_rv < _acc_{red_id}) _acc_{red_id} = _rv;"
                );
            }
        }
        let _ = writeln!(out, "{pad}}}");
        if is_mean {
            let _ = writeln!(
                out,
                "{pad}const float _red_{red_id} = _acc_{red_id} / static_cast<float>(_cols);"
            );
        } else {
            let _ = writeln!(out, "{pad}const float _red_{red_id} = _acc_{red_id};");
        }
    }

    fn emit_lane_stmts(&mut self, out: &mut String, stmts: &[ScalarStmt], indent: usize) {
        let active_col = self.col_var.clone();
        for s in stmts {
            self.emit_lane_stmt(out, s, indent, active_col.as_deref());
        }
    }

    fn emit_lane_stmt(
        &mut self,
        out: &mut String,
        stmt: &ScalarStmt,
        indent: usize,
        active_col: Option<&str>,
    ) {
        let pad = "    ".repeat(indent);
        match stmt {
            ScalarStmt::Let { name, expr } => {
                let ty = self.infer_type(expr);
                let prev = self.var_types.insert(name.clone(), ty);
                let cty = cpu_scalar_type(ty);
                let sname = cpp_safe_ident(name);
                let rhs = self.emit_expr(expr, active_col);
                let _ = writeln!(out, "{pad}[[maybe_unused]] const {cty} {sname} = {rhs};");
                let _ = prev;
            }
            ScalarStmt::LetMut { name, expr } => {
                let ty = self.infer_type(expr);
                self.var_types.insert(name.clone(), ty);
                let cty = cpu_scalar_type(ty);
                let sname = cpp_safe_ident(name);
                let rhs = self.emit_expr(expr, active_col);
                let _ = writeln!(out, "{pad}[[maybe_unused]] {cty} {sname} = {rhs};");
            }
            ScalarStmt::Assign { name, expr } => {
                let sname = cpp_safe_ident(name);
                let rhs = self.emit_expr(expr, active_col);
                if let Some(cv) = active_col
                    && self.mat_vars.contains(name)
                {
                    let _ = writeln!(out, "{pad}{sname}[{}] = {rhs};", cpp_safe_ident(cv));
                } else {
                    let _ = writeln!(out, "{pad}{sname} = {rhs};");
                }
            }
            ScalarStmt::Store { buf, index, value } => {
                self.emit_scalar_store(out, indent, buf, index, value, active_col);
            }
            ScalarStmt::AtomicAdd { buf, index, value } => {
                self.emit_scalar_atomic_add(out, indent, buf, index, value, active_col);
            }
            ScalarStmt::Once { body } => {
                for s in body {
                    self.emit_lane_stmt(out, s, indent, active_col);
                }
            }
            ScalarStmt::If {
                cond,
                then_stmts,
                else_stmts,
            } => {
                let c_cpp = self.emit_expr(cond, active_col);
                let _ = writeln!(out, "{pad}if (static_cast<bool>({c_cpp})) {{");
                for s in then_stmts {
                    self.emit_lane_stmt(out, s, indent + 1, active_col);
                }
                if !else_stmts.is_empty() {
                    let _ = writeln!(out, "{pad}}} else {{");
                    for s in else_stmts {
                        self.emit_lane_stmt(out, s, indent + 1, active_col);
                    }
                }
                let _ = writeln!(out, "{pad}}}");
            }
            ScalarStmt::For { var, bound, body } => {
                if let Some(m) = self.match_dot4_loop(var, bound, body) {
                    self.emit_dot4_loop(out, indent, &m, active_col);
                    return;
                }
                let b_cpp = self.emit_bound_u32(bound);
                let svar = cpp_safe_ident(var);
                let prev = self.var_types.insert(var.clone(), ScalarType::U32);
                let _ = writeln!(
                    out,
                    "{pad}for (uint32_t {svar} = 0u; {svar} < {b_cpp}; ++{svar}) {{"
                );
                for s in body {
                    self.emit_lane_stmt(out, s, indent + 1, active_col);
                }
                let _ = writeln!(out, "{pad}}}");
                if let Some(pt) = prev {
                    self.var_types.insert(var.clone(), pt);
                } else {
                    self.var_types.remove(var);
                }
            }
        }
    }

    fn emit_scalar_store(
        &self,
        out: &mut String,
        indent: usize,
        buf: &str,
        index: &ScalarIndex,
        value: &ScalarExpr,
        active_col: Option<&str>,
    ) {
        let pad = "    ".repeat(indent);
        let enc = self
            .buf_encs
            .get(buf)
            .copied()
            .unwrap_or(QuantEncoding::F32);
        let idx_cpp = self.emit_index(index, active_col);
        let val_cpp = self.emit_expr(value, active_col);
        let encoded = match enc {
            QuantEncoding::Bf16 => format!("f32_to_bf16_bits(static_cast<float>({val_cpp}))"),
            QuantEncoding::F16 => format!("f32_to_f16_bits(static_cast<float>({val_cpp}))"),
            QuantEncoding::Fp8E4m3 => {
                format!("f32_to_fp8_e4m3_bits(static_cast<float>({val_cpp}))")
            }
            QuantEncoding::F32 => format!("static_cast<float>({val_cpp})"),
            QuantEncoding::F64 => format!("static_cast<double>({val_cpp})"),
            other => format!("static_cast<{}>({val_cpp})", cpu_buf_storage_type(other)),
        };
        let _ = writeln!(
            out,
            "{pad}{}[static_cast<size_t>({idx_cpp})] = {encoded};",
            cpp_safe_ident(buf)
        );
    }

    fn emit_scalar_atomic_add(
        &self,
        out: &mut String,
        indent: usize,
        buf: &str,
        index: &ScalarIndex,
        value: &ScalarExpr,
        active_col: Option<&str>,
    ) {
        let pad = "    ".repeat(indent);
        let enc = self
            .buf_encs
            .get(buf)
            .copied()
            .unwrap_or(QuantEncoding::F32);
        let idx_cpp = self.emit_index(index, active_col);
        let val_cpp = self.emit_expr(value, active_col);
        let cast_val = match enc {
            QuantEncoding::F32 => format!("static_cast<float>({val_cpp})"),
            other => format!("static_cast<{}>({val_cpp})", cpu_buf_storage_type(other)),
        };
        let _ = writeln!(
            out,
            "{pad}{}[static_cast<size_t>({idx_cpp})] += {cast_val};",
            cpp_safe_ident(buf)
        );
    }

    fn emit_index(&self, idx: &ScalarIndex, active_col: Option<&str>) -> String {
        match idx {
            ScalarIndex::Idx1(e) => self.emit_expr(e, active_col),
            ScalarIndex::Idx2(r_e, c_e) => {
                let r_cpp = self.emit_expr(r_e, active_col);
                let c_cpp = self.emit_expr(c_e, active_col);
                let cols = self.cols_ident.as_deref().unwrap_or("1u");
                format!(
                    "(static_cast<size_t>({r_cpp}) * static_cast<size_t>({cols}) + static_cast<size_t>({c_cpp}))"
                )
            }
        }
    }

    pub(super) fn emit_bound_u32(&self, bound: &ScalarBound) -> String {
        match bound {
            ScalarBound::Lit(n) => format!("{n}u"),
            ScalarBound::Param(p) => format!("static_cast<uint32_t>({})", cpp_safe_ident(p)),
            ScalarBound::GridX | ScalarBound::GridY => "1u".to_owned(),
            ScalarBound::Expr(e) => format!("static_cast<uint32_t>({})", self.emit_expr(e, None)),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Directly lowers every ScalarExpr variant to typed C++20."
    )]
    pub(super) fn emit_expr(&self, expr: &ScalarExpr, active_col: Option<&str>) -> String {
        match expr {
            ScalarExpr::Float(v) => format!("({:.9e}f)", *v as f32),
            ScalarExpr::Int(v) => {
                if u32::try_from(*v).is_ok() {
                    format!("{v}u")
                } else {
                    format!("{v}ULL")
                }
            }
            ScalarExpr::Bool(b) => if *b { "true" } else { "false" }.to_owned(),
            ScalarExpr::Var(name) => {
                if let Some(inlined) = self.inline_defs.get(name) {
                    return self.emit_expr(inlined, active_col);
                }
                if name == "grid_rows" || name == "grid_groups" {
                    return "1u".to_owned();
                }
                let sname = cpp_safe_ident(name);
                if let Some(cv) = active_col
                    && self.mat_vars.contains(name)
                {
                    format!("{sname}[{}]", cpp_safe_ident(cv))
                } else {
                    sname
                }
            }
            ScalarExpr::Load { buf, index } => {
                let enc = self
                    .buf_encs
                    .get(buf)
                    .copied()
                    .unwrap_or(QuantEncoding::F32);
                let raw = format!(
                    "{}[static_cast<size_t>({})]",
                    cpp_safe_ident(buf),
                    self.emit_index(index, active_col)
                );
                match enc {
                    QuantEncoding::Bf16 => format!("bf16_to_f32({raw})"),
                    QuantEncoding::F16 => format!("f16_to_f32({raw})"),
                    QuantEncoding::Fp8E4m3 => format!("e4m3_to_f32({raw})"),
                    _ => raw,
                }
            }
            ScalarExpr::Unary { op, expr: inner } => {
                let x = self.emit_expr(inner, active_col);
                match op {
                    ScalarUnaryOp::Neg => format!("(-({x}))"),
                    ScalarUnaryOp::Not => format!("(!({x}))"),
                    ScalarUnaryOp::Relu => format!("std::max(static_cast<float>({x}), 0.0f)"),
                    ScalarUnaryOp::Relu2 => format!(
                        "([](float _v) {{ float _p = std::max(_v, 0.0f); return _p * _p; }}(static_cast<float>({x})))"
                    ),
                    ScalarUnaryOp::Sign => format!(
                        "([](float _v) {{ return (_v > 0.0f) ? 1.0f : ((_v < 0.0f) ? -1.0f : 0.0f); }}(static_cast<float>({x})))"
                    ),
                    ScalarUnaryOp::Sigmoid => {
                        format!("(1.0f / (1.0f + std::exp(-static_cast<float>({x}))))")
                    }
                    ScalarUnaryOp::Silu => format!(
                        "([](float _v) {{ return _v / (1.0f + std::exp(-_v)); }}(static_cast<float>({x})))"
                    ),
                    ScalarUnaryOp::Gelu => format!(
                        "([](float _v) {{ return 0.5f * _v * (1.0f + std::tanh(0.7978845608f * (_v + 0.044715f * _v * _v * _v))); }}(static_cast<float>({x})))"
                    ),
                    ScalarUnaryOp::Erf => format!("std::erf(static_cast<float>({x}))"),
                    ScalarUnaryOp::Exp => format!("std::exp(static_cast<float>({x}))"),
                    ScalarUnaryOp::Log => format!("std::log(static_cast<float>({x}))"),
                    ScalarUnaryOp::Sqrt => format!("std::sqrt(static_cast<float>({x}))"),
                    ScalarUnaryOp::Rsqrt => {
                        format!("(1.0f / std::sqrt(static_cast<float>({x})))")
                    }
                    ScalarUnaryOp::Abs => format!("std::fabs(static_cast<float>({x}))"),
                    ScalarUnaryOp::Tanh => format!("std::tanh(static_cast<float>({x}))"),
                    ScalarUnaryOp::Floor => format!("std::floor(static_cast<float>({x}))"),
                    ScalarUnaryOp::Ceil => format!("std::ceil(static_cast<float>({x}))"),
                    ScalarUnaryOp::Sin => format!("std::sin(static_cast<float>({x}))"),
                    ScalarUnaryOp::Cos => format!("std::cos(static_cast<float>({x}))"),
                    ScalarUnaryOp::CastF32 => format!("static_cast<float>({x})"),
                    ScalarUnaryOp::CastU32 => format!("static_cast<uint32_t>({x})"),
                    ScalarUnaryOp::CastI32 => format!("static_cast<int32_t>({x})"),
                    ScalarUnaryOp::CastU64 => format!("static_cast<uint64_t>({x})"),
                    ScalarUnaryOp::CastI64 => format!("static_cast<int64_t>({x})"),
                    ScalarUnaryOp::RoundToBf16 => {
                        format!("bf16_to_f32(f32_to_bf16_bits(static_cast<float>({x})))")
                    }
                    ScalarUnaryOp::RoundToF16 => {
                        format!("f16_to_f32(f32_to_f16_bits(static_cast<float>({x})))")
                    }
                }
            }
            ScalarExpr::Binary { op, lhs, rhs } => {
                let lt = self.infer_type(lhs);
                let rt = self.infer_type(rhs);
                let l = self.emit_expr(lhs, active_col);
                let r = self.emit_expr(rhs, active_col);
                match op {
                    ScalarBinaryOp::Max => {
                        let ct = common_scalar_type(lt, rt);
                        let cty = cpu_scalar_type(ct);
                        format!("std::max(static_cast<{cty}>({l}), static_cast<{cty}>({r}))")
                    }
                    ScalarBinaryOp::Min => {
                        let ct = common_scalar_type(lt, rt);
                        let cty = cpu_scalar_type(ct);
                        format!("std::min(static_cast<{cty}>({l}), static_cast<{cty}>({r}))")
                    }
                    ScalarBinaryOp::Pow => {
                        format!("std::pow(static_cast<float>({l}), static_cast<float>({r}))")
                    }
                    _ => {
                        let tok = op.infix_token().unwrap_or("+");
                        if matches!(
                            op,
                            ScalarBinaryOp::Eq
                                | ScalarBinaryOp::Ne
                                | ScalarBinaryOp::Lt
                                | ScalarBinaryOp::Le
                                | ScalarBinaryOp::Gt
                                | ScalarBinaryOp::Ge
                        ) && lt != rt
                        {
                            let ct = common_scalar_type(lt, rt);
                            let cty = cpu_scalar_type(ct);
                            format!("(static_cast<{cty}>({l}) {tok} static_cast<{cty}>({r}))")
                        } else if matches!(
                            op,
                            ScalarBinaryOp::Add
                                | ScalarBinaryOp::Sub
                                | ScalarBinaryOp::Mul
                                | ScalarBinaryOp::Div
                        ) && (lt == ScalarType::F32 || rt == ScalarType::F32)
                        {
                            format!("(static_cast<float>({l}) {tok} static_cast<float>({r}))")
                        } else if matches!(
                            op,
                            ScalarBinaryOp::Add
                                | ScalarBinaryOp::Sub
                                | ScalarBinaryOp::Mul
                                | ScalarBinaryOp::Div
                                | ScalarBinaryOp::Rem
                        ) && lt != rt
                        {
                            let ct = common_scalar_type(lt, rt);
                            let cty = cpu_scalar_type(ct);
                            format!("(static_cast<{cty}>({l}) {tok} static_cast<{cty}>({r}))")
                        } else {
                            format!("(({l}) {tok} ({r}))")
                        }
                    }
                }
            }
            ScalarExpr::Clamp { x, lo, hi } => {
                let x_cpp = self.emit_expr(x, active_col);
                let lo_cpp = self.emit_expr(lo, active_col);
                let hi_cpp = self.emit_expr(hi, active_col);
                format!(
                    "std::min(std::max(static_cast<float>({x_cpp}), static_cast<float>({lo_cpp})), static_cast<float>({hi_cpp}))"
                )
            }
            ScalarExpr::Fma { a, b, c } => format!(
                "(static_cast<float>({}) * static_cast<float>({}) + static_cast<float>({}))",
                self.emit_expr(a, active_col),
                self.emit_expr(b, active_col),
                self.emit_expr(c, active_col)
            ),
            ScalarExpr::Select {
                cond,
                then_val,
                else_val,
            } => {
                let ct = common_scalar_type(self.infer_type(then_val), self.infer_type(else_val));
                let cty = cpu_scalar_type(ct);
                format!(
                    "(static_cast<bool>({}) ? static_cast<{cty}>({}) : static_cast<{cty}>({}))",
                    self.emit_expr(cond, active_col),
                    self.emit_expr(then_val, active_col),
                    self.emit_expr(else_val, active_col)
                )
            }
            ScalarExpr::Reduce { .. } => "0.0f".to_owned(),
        }
    }

    fn infer_type(&self, expr: &ScalarExpr) -> ScalarType {
        match expr {
            ScalarExpr::Float(_)
            | ScalarExpr::Clamp { .. }
            | ScalarExpr::Fma { .. }
            | ScalarExpr::Reduce { .. } => ScalarType::F32,
            ScalarExpr::Int(v) => {
                if u32::try_from(*v).is_ok() {
                    ScalarType::U32
                } else {
                    ScalarType::U64
                }
            }
            ScalarExpr::Bool(_) => ScalarType::Bool,
            ScalarExpr::Var(name) => {
                if let Some(inlined) = self.inline_defs.get(name) {
                    return self.infer_type(inlined);
                }
                if name.starts_with("_red_") {
                    return ScalarType::F32;
                }
                self.var_types.get(name).copied().unwrap_or(ScalarType::U32)
            }
            ScalarExpr::Load { buf, .. } => {
                match self
                    .buf_encs
                    .get(buf)
                    .copied()
                    .unwrap_or(QuantEncoding::F32)
                {
                    QuantEncoding::Bf16
                    | QuantEncoding::F16
                    | QuantEncoding::Fp8E4m3
                    | QuantEncoding::F32 => ScalarType::F32,
                    QuantEncoding::F64 => ScalarType::F64,
                    other => ScalarType::from_quant_encoding(other),
                }
            }
            ScalarExpr::Unary { op, expr: inner } => match op {
                ScalarUnaryOp::Neg => self.infer_type(inner),
                ScalarUnaryOp::Not => ScalarType::Bool,
                ScalarUnaryOp::CastF32
                | ScalarUnaryOp::Silu
                | ScalarUnaryOp::Sigmoid
                | ScalarUnaryOp::Gelu
                | ScalarUnaryOp::Erf
                | ScalarUnaryOp::Relu
                | ScalarUnaryOp::Relu2
                | ScalarUnaryOp::Sign
                | ScalarUnaryOp::Exp
                | ScalarUnaryOp::Log
                | ScalarUnaryOp::Sqrt
                | ScalarUnaryOp::Rsqrt
                | ScalarUnaryOp::Abs
                | ScalarUnaryOp::Tanh
                | ScalarUnaryOp::Floor
                | ScalarUnaryOp::Ceil
                | ScalarUnaryOp::Sin
                | ScalarUnaryOp::Cos
                | ScalarUnaryOp::RoundToBf16
                | ScalarUnaryOp::RoundToF16 => ScalarType::F32,
                ScalarUnaryOp::CastU32 => ScalarType::U32,
                ScalarUnaryOp::CastI32 => ScalarType::I32,
                ScalarUnaryOp::CastU64 => ScalarType::U64,
                ScalarUnaryOp::CastI64 => ScalarType::I64,
            },
            ScalarExpr::Binary { op, lhs, rhs } => match op {
                ScalarBinaryOp::Eq
                | ScalarBinaryOp::Ne
                | ScalarBinaryOp::Lt
                | ScalarBinaryOp::Le
                | ScalarBinaryOp::Gt
                | ScalarBinaryOp::Ge
                | ScalarBinaryOp::And
                | ScalarBinaryOp::Or => ScalarType::Bool,
                ScalarBinaryOp::Pow => ScalarType::F32,
                _ => common_scalar_type(self.infer_type(lhs), self.infer_type(rhs)),
            },
            ScalarExpr::Select {
                then_val, else_val, ..
            } => common_scalar_type(self.infer_type(then_val), self.infer_type(else_val)),
        }
    }

    pub(super) fn inline_expr_vars(&self, expr: &ScalarExpr) -> ScalarExpr {
        subst_expr_vars(expr, &self.inline_defs)
    }

    fn hoist_reductions_in_stmt(
        &mut self,
        stmt: &mut ScalarStmt,
        out: &mut Vec<(usize, ScalarReduceOp, ScalarExpr)>,
    ) {
        match stmt {
            ScalarStmt::Let { expr, .. }
            | ScalarStmt::LetMut { expr, .. }
            | ScalarStmt::Assign { expr, .. } => self.hoist_reductions_in_expr(expr, out),
            ScalarStmt::Store { value, .. } | ScalarStmt::AtomicAdd { value, .. } => {
                self.hoist_reductions_in_expr(value, out);
            }
            ScalarStmt::If {
                cond,
                then_stmts,
                else_stmts,
            } => {
                self.hoist_reductions_in_expr(cond, out);
                for s in then_stmts {
                    self.hoist_reductions_in_stmt(s, out);
                }
                for s in else_stmts {
                    self.hoist_reductions_in_stmt(s, out);
                }
            }
            ScalarStmt::Once { body } | ScalarStmt::For { body, .. } => {
                for s in body {
                    self.hoist_reductions_in_stmt(s, out);
                }
            }
        }
    }

    fn hoist_reductions_in_expr(
        &mut self,
        expr: &mut ScalarExpr,
        out: &mut Vec<(usize, ScalarReduceOp, ScalarExpr)>,
    ) {
        match expr {
            ScalarExpr::Reduce { op, expr: inner } => {
                self.hoist_reductions_in_expr(inner, out);
                let id = self.next_tmp();
                let inner_owned = (**inner).clone();
                let op_v = *op;
                out.push((id, op_v, inner_owned));
                *expr = ScalarExpr::Var(format!("_red_{id}"));
            }
            ScalarExpr::Unary { expr: inner, .. } => self.hoist_reductions_in_expr(inner, out),
            ScalarExpr::Binary { lhs, rhs, .. } => {
                self.hoist_reductions_in_expr(lhs, out);
                self.hoist_reductions_in_expr(rhs, out);
            }
            ScalarExpr::Clamp { x, lo, hi } => {
                self.hoist_reductions_in_expr(x, out);
                self.hoist_reductions_in_expr(lo, out);
                self.hoist_reductions_in_expr(hi, out);
            }
            ScalarExpr::Fma { a, b, c } => {
                self.hoist_reductions_in_expr(a, out);
                self.hoist_reductions_in_expr(b, out);
                self.hoist_reductions_in_expr(c, out);
            }
            ScalarExpr::Select {
                cond,
                then_val,
                else_val,
            } => {
                self.hoist_reductions_in_expr(cond, out);
                self.hoist_reductions_in_expr(then_val, out);
                self.hoist_reductions_in_expr(else_val, out);
            }
            _ => {}
        }
    }
}
