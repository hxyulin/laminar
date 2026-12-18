//! Apple Silicon Metal Shading Language (MSL 3.1) lowering for [`crate::dsl::tile_ir::TileProgramSpec`].
//!
//! Emits clean, vectorized MSL compute kernels using:
//! - `bfloat4` / `half4` / `float4` 64-bit & 128-bit coalesced vector loads/stores
//! - `simd_sum` / `simd_max` / `simd_min` + single-barrier `threadgroup` reductions
//! - Single-pass register-resident fast paths + general vectorized & scalar fallbacks

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::dsl::{
    spec::{KernelProgram, QuantEncoding},
    tile_ir::{
        IndexCond, IndexExpr, TileBinaryOp, TileDomain, TileExpr, TileParam, TileProgramSpec,
        TileReduceKind, TileStmt, TileStoreOp, TileUnaryOp, ValueKind,
    },
};

/// Emits a [`TileProgramSpec`] as a Metal `kernel void` function into `out`.
///
/// Returns the default launch grid `[gx, gy, gz]`.
#[expect(
    clippy::too_many_lines,
    reason = "Coordinates MSL parameter structs, buffer bindings, vectorized single-pass and multi-pass paths, and simdgroup reductions."
)]
pub fn emit_tile_program_metal(
    out: &mut String,
    sym: &str,
    spec: &TileProgramSpec,
    program: &KernelProgram,
) -> [u32; 3] {
    let lowered = spec.lowered_form();
    let spec = &lowered;
    let sched = &program.schedule;
    let threads = sched.block_threads.max(32);
    let sgs = threads.div_ceil(32);
    let kinds = spec.infer_value_kinds();
    let has_reduce = spec.has_reduction();
    let need_trailing_barrier = spec.count_reductions() > 1 || spec.has_reduction_in_loop();

    let tile_encs = spec.tile_buffer_encodings();
    let all_16bit = !tile_encs.is_empty()
        && tile_encs
            .iter()
            .all(|e| matches!(e, QuantEncoding::Bf16 | QuantEncoding::F16));
    let fast_vec: usize = if all_16bit {
        match sched.vec_bytes {
            8 => 4,
            _ => 8,
        }
    } else {
        4
    };

    // Collect scalar params into a constant parameter struct (matching Laminar Metal ABI convention).
    let mut scalar_fields = Vec::new();
    let mut scalar_names = BTreeSet::new();
    for p in &spec.params {
        if let TileParam::Scalar { name, encoding } = p {
            scalar_fields.push(format!("{} {name};", metal_scalar_type(*encoding)));
            scalar_names.insert(name.clone());
        }
    }
    if !scalar_fields.is_empty() {
        let _ = writeln!(
            out,
            "\nstruct {sym}_params {{ {} }};",
            scalar_fields.join(" ")
        );
    }

    let mut sig_params = Vec::new();
    let mut buf_idx = 0usize;
    for p in &spec.params {
        if let TileParam::Buffer {
            name,
            encoding,
            read_only,
            ..
        } = p
        {
            let m_ty = encoding.metal_storage_type();
            let const_q = if *read_only { "const " } else { "" };
            sig_params.push(format!(
                "device {const_q}{m_ty}* {name} [[buffer({buf_idx})]]"
            ));
            buf_idx += 1;
        }
    }
    if !scalar_fields.is_empty() {
        sig_params.push(format!("constant {sym}_params& p [[buffer({buf_idx})]]"));
    }
    sig_params.push("uint3 tgid [[threadgroup_position_in_grid]]".to_owned());
    sig_params.push("uint3 grid_size [[threadgroups_per_grid]]".to_owned());
    sig_params.push("uint tid [[thread_index_in_threadgroup]]".to_owned());
    sig_params.push("uint3 tpg_v [[threads_per_threadgroup]]".to_owned());
    let is_warp_domain = matches!(spec.domain, TileDomain::WarpRowParallel { .. });
    if has_reduce && sgs > 1 && !is_warp_domain {
        sig_params.push("uint sg [[simdgroup_index_in_threadgroup]]".to_owned());
        sig_params.push("uint lane [[thread_index_in_simdgroup]]".to_owned());
    }

    let _ = writeln!(
        out,
        "\nkernel void {sym}(\n    {}\n) {{",
        sig_params.join(",\n    ")
    );
    let _ = writeln!(out, "    constexpr int kThreads = {threads};");
    let _ = writeln!(out, "    const int tid_i = int(tid);");
    let _ = writeln!(out, "    const uint tpg = tpg_v.x;");
    let _ = writeln!(out, "    const int _tpg = int(tpg);");
    let _ = writeln!(out, "    (void)kThreads; (void)_tpg;");
    if has_reduce && sgs > 1 && !is_warp_domain {
        let _ = writeln!(out, "    constexpr uint kSgs = {sgs}u;");
        let _ = writeln!(
            out,
            "    const uint _active_sgs = min(kSgs, (tpg + 31u) >> 5);"
        );
        let _ = writeln!(out, "    threadgroup float tile_tg[kSgs];");
    }

    let ctx = MetalLowerCtx {
        spec,
        kinds: &kinds,
        scalar_names: &scalar_names,
        threads: threads as usize,
        sgs: sgs as usize,
        is_warp_domain,
        is_element_domain: matches!(spec.domain, TileDomain::ElementParallel { .. }),
        need_trailing_barrier,
    };

    match &spec.domain {
        TileDomain::RowParallel { rows, width } => {
            let _ = writeln!(out, "    const int row = int(tgid.x);");
            if !matches!(rows, IndexExpr::GridRows) {
                let rows_m = ctx.emit_index(rows);
                let _ = writeln!(out, "    if (row >= int({rows_m})) return;");
            }
            ctx.emit_row_or_group_body(out, width, fast_vec);
        }
        TileDomain::WarpRowParallel { rows, width } => {
            let _ = writeln!(out, "    const int warp = tid_i >> 5;");
            let _ = writeln!(out, "    const int lane = tid_i & 31;");
            let _ = writeln!(out, "    const int row = int(tgid.x) * (_tpg >> 5) + warp;");
            if !matches!(rows, IndexExpr::GridRows) {
                let rows_m = ctx.emit_index(rows);
                let _ = writeln!(out, "    if (row >= int({rows_m})) return;");
            }
            ctx.emit_row_or_group_body(out, width, 1);
        }
        TileDomain::GroupRowParallel {
            rows,
            groups,
            group_width,
        } => {
            let _ = writeln!(out, "    const int row = int(tgid.x);");
            let _ = writeln!(out, "    const int group = int(tgid.y);");
            let groups_m = ctx.emit_index(groups);
            if matches!(rows, IndexExpr::GridRows) {
                let _ = writeln!(out, "    if (group >= int({groups_m})) return;");
            } else {
                let rows_m = ctx.emit_index(rows);
                let _ = writeln!(
                    out,
                    "    if (row >= int({rows_m}) || group >= int({groups_m})) return;"
                );
            }
            ctx.emit_row_or_group_body(out, group_width, fast_vec);
        }
        TileDomain::ElementParallel { count } => {
            let count_m = ctx.emit_index(count);
            let _ = writeln!(out, "    const long _tile_total_elems = long({count_m});");
            ctx.emit_element_parallel_body(out, fast_vec);
        }
    }

    let _ = writeln!(out, "}}");
    spec.default_grid(threads)
}

struct MetalLowerCtx<'a> {
    spec: &'a TileProgramSpec,
    kinds: &'a BTreeMap<String, ValueKind>,
    scalar_names: &'a BTreeSet<String>,
    threads: usize,
    sgs: usize,
    is_warp_domain: bool,
    is_element_domain: bool,
    need_trailing_barrier: bool,
}

impl MetalLowerCtx<'_> {
    fn emit_row_or_group_body(&self, out: &mut String, width: &IndexExpr, fast_vec: usize) {
        if let Some(w_const) = width.eval_const().and_then(|v| usize::try_from(v).ok())
            && w_const > 0
            && w_const.is_multiple_of(self.threads)
        {
            let items = w_const / self.threads;
            if matches!(items, 1 | 2 | 4 | 8)
                && (self.all_tile_bases_statically_aligned(i64::try_from(items).unwrap_or(1))
                    || (self.spec.has_fwht256() && items == 8))
            {
                let _ = writeln!(out, "    constexpr int kWidth = {w_const};");
                let mut red_id = 0usize;
                for stmt in &self.spec.stmts {
                    self.emit_single_stmt(
                        out,
                        "    ",
                        stmt,
                        items,
                        "tid_i",
                        "float(kWidth)",
                        &mut red_id,
                    );
                }
                return;
            }
        }

        let width_m = self.emit_index(width);
        let _ = writeln!(out, "    const int width_val = int({width_m});");
        let _ = writeln!(out, "    const float width_f = float(width_val);");
        let align_cond = self.runtime_alignment_check(fast_vec);
        let fast_width = self.threads * fast_vec;

        if fast_vec > 1 {
            let _ = writeln!(
                out,
                "    if (width_val == {fast_width} && _tpg == kThreads && ({align_cond})) {{"
            );
            let mut red_id = 0usize;
            for stmt in &self.spec.stmts {
                self.emit_single_stmt(
                    out,
                    "        ",
                    stmt,
                    fast_vec,
                    "tid_i",
                    "width_f",
                    &mut red_id,
                );
            }
            let _ = writeln!(out, "        return;");
            let _ = writeln!(out, "    }}");

            let _ = writeln!(
                out,
                "    if ((width_val & {}) == 0 && ({align_cond})) {{",
                fast_vec - 1
            );
            self.emit_general_loop_path(out, "        ", fast_vec);
            let _ = writeln!(out, "        return;");
            let _ = writeln!(out, "    }}");
        }

        self.emit_general_loop_path(out, "    ", 1);
    }

    fn emit_element_parallel_body(&self, out: &mut String, fast_vec: usize) {
        let align_cond = self.runtime_alignment_check(fast_vec);
        if fast_vec > 1 {
            let _ = writeln!(
                out,
                "    if ((_tile_total_elems & {}) == 0 && ({align_cond})) {{",
                fast_vec - 1
            );
            let _ = writeln!(
                out,
                "        const long _tile_vec_n = _tile_total_elems / {fast_vec};"
            );
            let _ = writeln!(
                out,
                "        const long _tile_stride = long(grid_size.x) * long(_tpg);"
            );
            let _ = writeln!(
                out,
                "        for (long _vi = long(tgid.x) * long(_tpg) + long(tid_i); _vi < _tile_vec_n; _vi += _tile_stride) {{"
            );
            let mut red_id = 0usize;
            for stmt in &self.spec.stmts {
                self.emit_single_stmt(
                    out,
                    "            ",
                    stmt,
                    fast_vec,
                    "_vi",
                    "1.0f",
                    &mut red_id,
                );
            }
            let _ = writeln!(out, "        }}");
            let _ = writeln!(out, "        return;");
            let _ = writeln!(out, "    }}");
        }
        let _ = writeln!(
            out,
            "    const long _tile_stride = long(grid_size.x) * long(_tpg);"
        );
        let _ = writeln!(
            out,
            "    for (long _e = long(tgid.x) * long(_tpg) + long(tid_i); _e < _tile_total_elems; _e += _tile_stride) {{"
        );
        let mut red_id = 0usize;
        for stmt in &self.spec.stmts {
            self.emit_single_stmt(out, "        ", stmt, 1, "_e", "1.0f", &mut red_id);
        }
        let _ = writeln!(out, "    }}");
    }

    fn all_tile_bases_statically_aligned(&self, align: i64) -> bool {
        self.spec
            .all_tile_accesses()
            .into_iter()
            .all(|(_, base)| !base.uses_elem() && base.is_statically_aligned(align))
    }

    fn runtime_alignment_check(&self, align: usize) -> String {
        let mask = align - 1;
        let mut checks = Vec::new();
        let mut seen = BTreeSet::new();
        for (_, base) in self.spec.all_tile_accesses() {
            if base.uses_elem() {
                return "false".to_owned();
            }
            if base.uses_loop_var() {
                let s1 = self.emit_index_with_loop_const(base, 1);
                if seen.insert(s1.clone()) {
                    checks.push(format!("((long({s1}) & {mask}) == 0)"));
                }
                let s0 = self.emit_index_with_loop_const(base, 0);
                if seen.insert(s0.clone()) {
                    checks.push(format!("((long({s0}) & {mask}) == 0)"));
                }
            } else if !base.is_statically_aligned(i64::try_from(align).unwrap_or(1)) {
                let s = self.emit_index(base);
                if seen.insert(s.clone()) {
                    checks.push(format!("((long({s}) & {mask}) == 0)"));
                }
            }
        }
        if checks.is_empty() {
            "true".to_owned()
        } else {
            checks.join(" && ")
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Handles phase splitting across reductions for arbitrary dynamic widths in Metal."
    )]
    fn emit_general_loop_path(&self, out: &mut String, indent: &str, vec_elems: usize) {
        let loop_limit = if vec_elems > 1 {
            let _ = writeln!(out, "{indent}const int _vec_n = width_val / {vec_elems};");
            "_vec_n"
        } else {
            "width_val"
        };
        let iter_var = if vec_elems > 1 { "_vi" } else { "_e" };

        let mut segments: Vec<(usize, usize, bool)> = Vec::new();
        let mut start = 0usize;
        for (idx, stmt) in self.spec.stmts.iter().enumerate() {
            if stmt_contains_reduction(stmt) {
                segments.push((start, idx, true));
                start = idx + 1;
            }
        }
        if start < self.spec.stmts.len() {
            segments.push((start, self.spec.stmts.len(), false));
        }

        let mut stored_var_source: BTreeMap<String, (String, IndexExpr)> = BTreeMap::new();
        let mut prior_defs: Vec<&TileStmt> = Vec::new();
        let mut scalar_vars_defined: BTreeSet<String> = BTreeSet::new();
        let mut red_id = 0usize;

        for &(seg_start, seg_end, ends_with_red) in &segments {
            if ends_with_red {
                let red_stmt = &self.spec.stmts[seg_end];
                let pre_stmts = &self.spec.stmts[seg_start..seg_end];

                let mut extracted = Vec::new();
                let rewritten_red_expr = match red_stmt {
                    TileStmt::Let { expr, .. } | TileStmt::Assign { expr, .. } => {
                        extract_reductions(expr, &mut extracted, &mut red_id)
                    }
                    TileStmt::Store { value, .. }
                    | TileStmt::StoreScalar { value, .. }
                    | TileStmt::StorePtrTile { value, .. } => {
                        extract_reductions(value, &mut extracted, &mut red_id)
                    }
                    TileStmt::LetInt { .. }
                    | TileStmt::AssignInt { .. }
                    | TileStmt::StoreInt { .. }
                    | TileStmt::StorePtrInt { .. }
                    | TileStmt::If { .. }
                    | TileStmt::Once { .. }
                    | TileStmt::ForUnroll { .. } => TileExpr::ConstF32(0.0),
                };

                for ex in &extracted {
                    let _ = writeln!(
                        out,
                        "{indent}float _acc_{} = {};",
                        ex.id,
                        reduce_identity(ex.kind)
                    );
                }

                let mut needed_vars = BTreeSet::new();
                for ex in &extracted {
                    ex.inner.collect_vars(&mut needed_vars);
                }
                for st in pre_stmts {
                    if matches!(
                        st,
                        TileStmt::Store { .. }
                            | TileStmt::StoreScalar { .. }
                            | TileStmt::StoreInt { .. }
                            | TileStmt::StorePtrInt { .. }
                            | TileStmt::StorePtrTile { .. }
                    ) {
                        collect_stmt_vars(st, &mut needed_vars);
                    }
                }
                for st in pre_stmts.iter().rev() {
                    match st {
                        TileStmt::ForUnroll { body, .. } | TileStmt::Once { body }
                            if body_has_store(body) || body_mutates_any(body, &needed_vars) =>
                        {
                            collect_stmt_vars(st, &mut needed_vars);
                        }
                        TileStmt::If {
                            then_body,
                            else_body,
                            ..
                        } if body_has_store(then_body)
                            || body_has_store(else_body)
                            || body_mutates_any(then_body, &needed_vars)
                            || body_mutates_any(else_body, &needed_vars) =>
                        {
                            collect_stmt_vars(st, &mut needed_vars);
                        }
                        _ => {
                            if let Some(def_name) = stmt_defined_or_mutated_var(st)
                                && needed_vars.contains(def_name)
                            {
                                collect_stmt_vars(st, &mut needed_vars);
                            }
                        }
                    }
                }

                // Hoist loop-invariant `LetInt` and immutable scalar `Let` bindings outside the loop
                // so they are computed once per threadgroup and stay in scope across later segments.
                let mut hoisted_indices: BTreeSet<usize> = BTreeSet::new();
                for (pi, st) in pre_stmts.iter().enumerate() {
                    match st {
                        TileStmt::LetInt {
                            mutable: false,
                            expr,
                            ..
                        } if !expr.uses_elem() && !expr.uses_loop_var() => {
                            self.emit_single_stmt(
                                out,
                                indent,
                                st,
                                vec_elems,
                                "0",
                                "width_f",
                                &mut red_id,
                            );
                            hoisted_indices.insert(pi);
                        }
                        TileStmt::Let {
                            name,
                            mutable: false,
                            expr,
                        } if self.kinds.get(name).copied().unwrap_or(ValueKind::Tile)
                            == ValueKind::Scalar
                            && !expr.contains_reduction() =>
                        {
                            self.emit_single_stmt(
                                out,
                                indent,
                                st,
                                vec_elems,
                                "0",
                                "width_f",
                                &mut red_id,
                            );
                            scalar_vars_defined.insert(name.clone());
                            hoisted_indices.insert(pi);
                        }
                        _ => {}
                    }
                }

                let (m_init, m_step) = if self.is_warp_domain {
                    ("lane", "32")
                } else {
                    ("tid_i", "_tpg")
                };
                let _ = writeln!(
                    out,
                    "{indent}for (int {iter_var} = {m_init}; {iter_var} < {loop_limit}; {iter_var} += {m_step}) {{"
                );
                let inner_ind = format!("{indent}    ");
                self.emit_rematerialized_vars(
                    out,
                    &inner_ind,
                    &needed_vars,
                    &scalar_vars_defined,
                    &stored_var_source,
                    &prior_defs,
                    vec_elems,
                    iter_var,
                );
                for (pi, st) in pre_stmts.iter().enumerate() {
                    if hoisted_indices.contains(&pi) {
                        continue;
                    }
                    let should_emit = match st {
                        TileStmt::Store { .. }
                        | TileStmt::StoreScalar { .. }
                        | TileStmt::LetInt { .. }
                        | TileStmt::AssignInt { .. }
                        | TileStmt::StoreInt { .. }
                        | TileStmt::StorePtrInt { .. }
                        | TileStmt::StorePtrTile { .. } => true,
                        TileStmt::Let { name, .. } | TileStmt::Assign { name, .. } => {
                            needed_vars.contains(name)
                        }
                        TileStmt::ForUnroll { body, .. } | TileStmt::Once { body } => {
                            body_has_store(body) || body_mutates_any(body, &needed_vars)
                        }
                        TileStmt::If {
                            then_body,
                            else_body,
                            ..
                        } => {
                            body_has_store(then_body)
                                || body_has_store(else_body)
                                || body_mutates_any(then_body, &needed_vars)
                                || body_mutates_any(else_body, &needed_vars)
                        }
                    };
                    if should_emit {
                        self.emit_single_stmt(
                            out,
                            &inner_ind,
                            st,
                            vec_elems,
                            iter_var,
                            "width_f",
                            &mut red_id,
                        );
                    }
                }
                for ex in &extracted {
                    self.emit_reduce_accum(out, &inner_ind, ex, vec_elems, iter_var);
                }
                let _ = writeln!(out, "{indent}}}");

                for st in pre_stmts {
                    if let TileStmt::Store {
                        buf,
                        base,
                        value,
                        op,
                    } = st
                    {
                        stored_var_source.retain(|_, (b, _)| b != buf);
                        if *op == TileStoreOp::Assign
                            && let TileExpr::Var(vname) = value
                        {
                            stored_var_source.insert(vname.clone(), (buf.clone(), base.clone()));
                        }
                    }
                    prior_defs.push(st);
                }

                for ex in &extracted {
                    self.emit_reduce_finalize(out, indent, ex, "width_f");
                }

                if let TileStmt::Let { name, mutable, .. } = red_stmt {
                    let const_q = if *mutable { "" } else { "const " };
                    let rhs_m = self.emit_scalar_expr(&rewritten_red_expr);
                    let _ = writeln!(out, "{indent}{const_q}float {name} = {rhs_m};");
                    scalar_vars_defined.insert(name.clone());
                } else if let TileStmt::Assign { name, op, .. } = red_stmt {
                    let rhs_m = self.emit_scalar_expr(&rewritten_red_expr);
                    match op {
                        TileStoreOp::Assign => {
                            let _ = writeln!(out, "{indent}{name} = {rhs_m};");
                        }
                        TileStoreOp::AddAssign => {
                            let _ = writeln!(out, "{indent}{name} += {rhs_m};");
                        }
                    }
                } else if let TileStmt::StoreScalar { buf, index, op, .. } = red_stmt {
                    self.emit_store_scalar_stmt(out, indent, buf, index, &rewritten_red_expr, *op);
                }
            } else {
                let seg_stmts = &self.spec.stmts[seg_start..seg_end];
                let mut needed_vars = BTreeSet::new();
                for st in seg_stmts {
                    collect_stmt_vars(st, &mut needed_vars);
                }
                for st in seg_stmts {
                    if let TileStmt::Let { name, .. } = st {
                        needed_vars.remove(name);
                    }
                }
                let (m_init, m_step) = if self.is_warp_domain {
                    ("lane", "32")
                } else {
                    ("tid_i", "_tpg")
                };
                let _ = writeln!(
                    out,
                    "{indent}for (int {iter_var} = {m_init}; {iter_var} < {loop_limit}; {iter_var} += {m_step}) {{"
                );
                let inner_ind = format!("{indent}    ");
                self.emit_rematerialized_vars(
                    out,
                    &inner_ind,
                    &needed_vars,
                    &scalar_vars_defined,
                    &stored_var_source,
                    &prior_defs,
                    vec_elems,
                    iter_var,
                );
                for st in seg_stmts {
                    self.emit_single_stmt(
                        out,
                        &inner_ind,
                        st,
                        vec_elems,
                        iter_var,
                        "width_f",
                        &mut red_id,
                    );
                }
                let _ = writeln!(out, "{indent}}}");
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Rematerializes cross-reduction tile variables in Metal dynamic-width loops."
    )]
    fn emit_rematerialized_vars(
        &self,
        out: &mut String,
        indent: &str,
        needed_vars: &BTreeSet<String>,
        already_defined: &BTreeSet<String>,
        stored_var_source: &BTreeMap<String, (String, IndexExpr)>,
        prior_defs: &[&TileStmt],
        vec_elems: usize,
        vec_idx_expr: &str,
    ) {
        let mut to_resolve: BTreeSet<String> = needed_vars
            .iter()
            .filter(|v| !already_defined.contains(*v))
            .cloned()
            .collect();
        if to_resolve.is_empty() {
            return;
        }
        let mut reload_from_buf: BTreeMap<String, (String, IndexExpr)> = BTreeMap::new();
        for v in to_resolve.clone() {
            if let Some((buf, base)) = stored_var_source.get(&v) {
                reload_from_buf.insert(v.clone(), (buf.clone(), base.clone()));
                to_resolve.remove(&v);
            }
        }
        let mut need_recompute = to_resolve;
        for st in prior_defs.iter().rev() {
            match st {
                TileStmt::Let { name, .. } | TileStmt::Assign { name, .. }
                    if need_recompute.contains(name) =>
                {
                    collect_stmt_vars(st, &mut need_recompute);
                }
                TileStmt::ForUnroll { body, .. } if body_mutates_any(body, &need_recompute) => {
                    collect_stmt_vars(st, &mut need_recompute);
                }
                TileStmt::If {
                    then_body,
                    else_body,
                    ..
                } if !body_has_store(then_body)
                    && !body_has_store(else_body)
                    && (body_mutates_any(then_body, &need_recompute)
                        || body_mutates_any(else_body, &need_recompute)) =>
                {
                    collect_stmt_vars(st, &mut need_recompute);
                }
                _ => {}
            }
        }
        for v in already_defined {
            need_recompute.remove(v);
        }
        for v in reload_from_buf.keys() {
            need_recompute.remove(v);
        }

        for (vname, (buf, base)) in &reload_from_buf {
            if let Some((_, enc, _, _)) = self.spec.buffer_param(buf) {
                let base_m = self.emit_index(base);
                self.emit_load_tile(
                    out,
                    indent,
                    vname,
                    buf,
                    enc,
                    &base_m,
                    vec_elems,
                    vec_idx_expr,
                );
            }
        }

        let mut dummy_red = 0usize;
        for st in prior_defs {
            match st {
                TileStmt::Let { name, .. } | TileStmt::Assign { name, .. }
                    if need_recompute.contains(name) =>
                {
                    self.emit_single_stmt(
                        out,
                        indent,
                        st,
                        vec_elems,
                        vec_idx_expr,
                        "width_f",
                        &mut dummy_red,
                    );
                }
                TileStmt::ForUnroll { body, .. } if body_mutates_any(body, &need_recompute) => {
                    self.emit_single_stmt(
                        out,
                        indent,
                        st,
                        vec_elems,
                        vec_idx_expr,
                        "width_f",
                        &mut dummy_red,
                    );
                }
                TileStmt::If {
                    then_body,
                    else_body,
                    ..
                } if !body_has_store(then_body)
                    && !body_has_store(else_body)
                    && (body_mutates_any(then_body, &need_recompute)
                        || body_mutates_any(else_body, &need_recompute)) =>
                {
                    self.emit_single_stmt(
                        out,
                        indent,
                        st,
                        vec_elems,
                        vec_idx_expr,
                        "width_f",
                        &mut dummy_red,
                    );
                }
                _ => {}
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Emits Let, Assign, Store, and ForUnroll statements in MSL."
    )]
    fn emit_single_stmt(
        &self,
        out: &mut String,
        indent: &str,
        stmt: &TileStmt,
        vec_elems: usize,
        vec_idx_expr: &str,
        width_f_expr: &str,
        red_id: &mut usize,
    ) {
        match stmt {
            TileStmt::Let {
                name,
                mutable,
                expr,
            } => {
                let mut extracted = Vec::new();
                let rewritten = extract_reductions(expr, &mut extracted, red_id);
                for ex in &extracted {
                    let _ = writeln!(
                        out,
                        "{indent}float _acc_{} = {};",
                        ex.id,
                        reduce_identity(ex.kind)
                    );
                    self.emit_reduce_accum(out, indent, ex, vec_elems, vec_idx_expr);
                    self.emit_reduce_finalize(out, indent, ex, width_f_expr);
                }

                let vkind = self.kinds.get(name).copied().unwrap_or(ValueKind::Scalar);
                match (&rewritten, vkind) {
                    (TileExpr::LoadTile { buf, base }, ValueKind::Tile) => {
                        if let Some((_, enc, _, _)) = self.spec.buffer_param(buf) {
                            let base_m = self.emit_index(base);
                            self.emit_load_tile(
                                out,
                                indent,
                                name,
                                buf,
                                enc,
                                &base_m,
                                vec_elems,
                                vec_idx_expr,
                            );
                        }
                    }
                    (TileExpr::Fwht256(inner), ValueKind::Tile) => {
                        let _ = writeln!(out, "{indent}float {name}[{vec_elems}];");
                        if vec_elems == 1 {
                            let val_m = self.emit_elem_expr(inner, "0", vec_elems, vec_idx_expr);
                            let _ = writeln!(out, "{indent}{name}[0] = {val_m};");
                        } else {
                            let _ = writeln!(
                                out,
                                "{indent}for (int _j = 0; _j < {vec_elems}; ++_j) {{"
                            );
                            let val_m = self.emit_elem_expr(inner, "_j", vec_elems, vec_idx_expr);
                            let _ = writeln!(out, "{indent}    {name}[_j] = {val_m};");
                            let _ = writeln!(out, "{indent}}}");
                        }
                        if vec_elems == 8 {
                            let _ = writeln!(
                                out,
                                "{indent}{{\n\
                                 {indent}    const uint _fw_lane = tid & 31u;\n\
                                 {indent}    for (int _i = 0; _i < 8; _i += 2) {{\n\
                                 {indent}        float _a = {name}[_i], _b = {name}[_i + 1];\n\
                                 {indent}        {name}[_i] = _a + _b; {name}[_i + 1] = _a - _b;\n\
                                 {indent}    }}\n\
                                 {indent}    for (int _i = 0; _i < 8; _i += 4) {{\n\
                                 {indent}        float _a0 = {name}[_i], _a1 = {name}[_i + 1];\n\
                                 {indent}        float _b0 = {name}[_i + 2], _b1 = {name}[_i + 3];\n\
                                 {indent}        {name}[_i] = _a0 + _b0; {name}[_i + 1] = _a1 + _b1;\n\
                                 {indent}        {name}[_i + 2] = _a0 - _b0; {name}[_i + 3] = _a1 - _b1;\n\
                                 {indent}    }}\n\
                                 {indent}    for (int _i = 0; _i < 4; ++_i) {{\n\
                                 {indent}        float _a = {name}[_i], _b = {name}[_i + 4];\n\
                                 {indent}        {name}[_i] = _a + _b; {name}[_i + 4] = _a - _b;\n\
                                 {indent}    }}\n\
                                 {indent}    for (uint _bit = 1u; _bit <= 16u; _bit <<= 1u) {{\n\
                                 {indent}        bool _lo = ((_fw_lane & _bit) == 0u);\n\
                                 {indent}        for (int _i = 0; _i < 8; ++_i) {{\n\
                                 {indent}            float _o = simd_shuffle_xor({name}[_i], ushort(_bit));\n\
                                 {indent}            {name}[_i] = _lo ? ({name}[_i] + _o) : (_o - {name}[_i]);\n\
                                 {indent}        }}\n\
                                 {indent}    }}\n\
                                 {indent}    for (int _i = 0; _i < 8; ++_i) {name}[_i] *= 0.0625f;\n\
                                 {indent}}}"
                            );
                        }
                    }
                    (_, ValueKind::Tile) => {
                        let _ = writeln!(out, "{indent}float {name}[{vec_elems}];");
                        if vec_elems == 1 {
                            let val_m =
                                self.emit_elem_expr(&rewritten, "0", vec_elems, vec_idx_expr);
                            let _ = writeln!(out, "{indent}{name}[0] = {val_m};");
                        } else {
                            let _ = writeln!(
                                out,
                                "{indent}for (int _j = 0; _j < {vec_elems}; ++_j) {{"
                            );
                            let val_m =
                                self.emit_elem_expr(&rewritten, "_j", vec_elems, vec_idx_expr);
                            let _ = writeln!(out, "{indent}    {name}[_j] = {val_m};");
                            let _ = writeln!(out, "{indent}}}");
                        }
                    }
                    (_, ValueKind::Scalar) => {
                        let const_q = if *mutable { "" } else { "const " };
                        let val_m = self.emit_scalar_expr(&rewritten);
                        let _ = writeln!(out, "{indent}{const_q}float {name} = {val_m};");
                    }
                }
            }
            TileStmt::Assign { name, expr, op } => {
                let mut extracted = Vec::new();
                let rewritten = extract_reductions(expr, &mut extracted, red_id);
                for ex in &extracted {
                    let _ = writeln!(
                        out,
                        "{indent}float _acc_{} = {};",
                        ex.id,
                        reduce_identity(ex.kind)
                    );
                    self.emit_reduce_accum(out, indent, ex, vec_elems, vec_idx_expr);
                    self.emit_reduce_finalize(out, indent, ex, width_f_expr);
                }

                let vkind = self.kinds.get(name).copied().unwrap_or(ValueKind::Scalar);
                if vkind == ValueKind::Tile {
                    let _ = writeln!(out, "{indent}for (int _j = 0; _j < {vec_elems}; ++_j) {{");
                    match (op, &rewritten) {
                        (
                            TileStoreOp::AddAssign,
                            TileExpr::Binary {
                                op: TileBinaryOp::Mul,
                                lhs,
                                rhs,
                            },
                        ) => {
                            let a = self.emit_elem_expr(lhs, "_j", vec_elems, vec_idx_expr);
                            let b = self.emit_elem_expr(rhs, "_j", vec_elems, vec_idx_expr);
                            let _ = writeln!(
                                out,
                                "{indent}    {name}[_j] = fma({a}, {b}, {name}[_j]);"
                            );
                        }
                        (TileStoreOp::AddAssign, _) => {
                            let rhs_m =
                                self.emit_elem_expr(&rewritten, "_j", vec_elems, vec_idx_expr);
                            let _ = writeln!(out, "{indent}    {name}[_j] += {rhs_m};");
                        }
                        (TileStoreOp::Assign, _) => {
                            let rhs_m =
                                self.emit_elem_expr(&rewritten, "_j", vec_elems, vec_idx_expr);
                            let _ = writeln!(out, "{indent}    {name}[_j] = {rhs_m};");
                        }
                    }
                    let _ = writeln!(out, "{indent}}}");
                } else {
                    let rhs_m = self.emit_scalar_expr(&rewritten);
                    match op {
                        TileStoreOp::Assign => {
                            let _ = writeln!(out, "{indent}{name} = {rhs_m};");
                        }
                        TileStoreOp::AddAssign => {
                            let _ = writeln!(out, "{indent}{name} += {rhs_m};");
                        }
                    }
                }
            }
            TileStmt::Store {
                buf,
                base,
                value,
                op,
            } => {
                let mut extracted = Vec::new();
                let rewritten = extract_reductions(value, &mut extracted, red_id);
                for ex in &extracted {
                    let _ = writeln!(
                        out,
                        "{indent}float _acc_{} = {};",
                        ex.id,
                        reduce_identity(ex.kind)
                    );
                    self.emit_reduce_accum(out, indent, ex, vec_elems, vec_idx_expr);
                    self.emit_reduce_finalize(out, indent, ex, width_f_expr);
                }

                let Some((_, enc, _, _)) = self.spec.buffer_param(buf) else {
                    return;
                };
                let base_m = self.emit_index(base);
                self.emit_store_tile(
                    out,
                    indent,
                    buf,
                    enc,
                    &base_m,
                    &rewritten,
                    *op,
                    vec_elems,
                    vec_idx_expr,
                );
            }
            TileStmt::StoreScalar {
                buf,
                index,
                value,
                op,
            } => {
                let mut extracted = Vec::new();
                let rewritten = extract_reductions(value, &mut extracted, red_id);
                for ex in &extracted {
                    let _ = writeln!(
                        out,
                        "{indent}float _acc_{} = {};",
                        ex.id,
                        reduce_identity(ex.kind)
                    );
                    self.emit_reduce_accum(out, indent, ex, vec_elems, vec_idx_expr);
                    self.emit_reduce_finalize(out, indent, ex, width_f_expr);
                }
                self.emit_store_scalar_stmt(out, indent, buf, index, &rewritten, *op);
            }
            TileStmt::LetInt {
                name,
                mutable,
                expr,
            } => {
                let const_q = if *mutable { "" } else { "const " };
                let val_m = self.emit_index_with_elem(expr, vec_idx_expr);
                let _ = writeln!(out, "{indent}{const_q}long {name} = {val_m};");
            }
            TileStmt::AssignInt { name, expr } => {
                let val_m = self.emit_index_with_elem(expr, vec_idx_expr);
                let _ = writeln!(out, "{indent}{name} = {val_m};");
            }
            TileStmt::StoreInt { buf, index, value } => {
                let Some((_, enc, _, _)) = self.spec.buffer_param(buf) else {
                    return;
                };
                let idx_m = self.emit_index_with_elem(index, vec_idx_expr);
                let val_m = self.emit_index_with_elem(value, vec_idx_expr);
                let m_ty = metal_scalar_type(enc);
                let _ = writeln!(out, "{indent}{buf}[ulong({idx_m})] = {m_ty}({val_m});");
            }
            TileStmt::StorePtrInt {
                ptr,
                encoding,
                index,
                value,
            } => {
                let ptr_m = self.emit_index_with_elem(ptr, vec_idx_expr);
                let idx_m = self.emit_index_with_elem(index, vec_idx_expr);
                let val_m = self.emit_index_with_elem(value, vec_idx_expr);
                let m_ty = metal_scalar_type(*encoding);
                let _ = writeln!(
                    out,
                    "{indent}((device {m_ty}*)(ulong({ptr_m})))[ulong({idx_m})] = {m_ty}({val_m});"
                );
            }
            TileStmt::StorePtrTile {
                ptr,
                encoding,
                base,
                value,
                op,
            } => {
                let mut extracted = Vec::new();
                let rewritten = extract_reductions(value, &mut extracted, red_id);
                for ex in &extracted {
                    let _ = writeln!(
                        out,
                        "{indent}float _acc_{} = {};",
                        ex.id,
                        reduce_identity(ex.kind)
                    );
                    self.emit_reduce_accum(out, indent, ex, vec_elems, vec_idx_expr);
                    self.emit_reduce_finalize(out, indent, ex, width_f_expr);
                }
                let ptr_m = self.emit_index_with_elem(ptr, vec_idx_expr);
                let buf_expr = format!(
                    "((device {}*)(ulong({ptr_m})))",
                    encoding.metal_storage_type()
                );
                let base_m = self.emit_index(base);
                self.emit_store_tile(
                    out,
                    indent,
                    &buf_expr,
                    *encoding,
                    &base_m,
                    &rewritten,
                    *op,
                    vec_elems,
                    vec_idx_expr,
                );
            }
            TileStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cond_m = self.emit_index_cond_with_elem(cond, vec_idx_expr);
                let _ = writeln!(out, "{indent}if ({cond_m}) {{");
                let inner_ind = format!("{indent}    ");
                for inner in then_body {
                    self.emit_single_stmt(
                        out,
                        &inner_ind,
                        inner,
                        vec_elems,
                        vec_idx_expr,
                        width_f_expr,
                        red_id,
                    );
                }
                if !else_body.is_empty() {
                    let _ = writeln!(out, "{indent}}} else {{");
                    for inner in else_body {
                        self.emit_single_stmt(
                            out,
                            &inner_ind,
                            inner,
                            vec_elems,
                            vec_idx_expr,
                            width_f_expr,
                            red_id,
                        );
                    }
                }
                let _ = writeln!(out, "{indent}}}");
            }
            TileStmt::Once { body } => {
                let _ = writeln!(out, "{indent}if (({vec_idx_expr}) == 0) {{");
                let inner_ind = format!("{indent}    ");
                for inner in body {
                    self.emit_single_stmt(
                        out,
                        &inner_ind,
                        inner,
                        vec_elems,
                        vec_idx_expr,
                        width_f_expr,
                        red_id,
                    );
                }
                let _ = writeln!(out, "{indent}}}");
            }
            TileStmt::ForUnroll {
                var,
                start,
                bound,
                body,
            } => {
                let start_m = start.as_ref().map_or_else(
                    || "0".to_owned(),
                    |s| format!("int({})", self.emit_index_with_elem(s, vec_idx_expr)),
                );
                let bound_m = self.emit_index_with_elem(bound, vec_idx_expr);
                let _ = writeln!(
                    out,
                    "{indent}for (int {var} = {start_m}; {var} < int({bound_m}); ++{var}) {{"
                );
                let inner_ind = format!("{indent}    ");
                for inner in body {
                    self.emit_single_stmt(
                        out,
                        &inner_ind,
                        inner,
                        vec_elems,
                        vec_idx_expr,
                        width_f_expr,
                        red_id,
                    );
                }
                let _ = writeln!(out, "{indent}}}");
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Emits vectorized or scalar MSL tile load into float registers."
    )]
    fn emit_load_tile(
        &self,
        out: &mut String,
        indent: &str,
        dst_name: &str,
        buf: &str,
        enc: QuantEncoding,
        base_m: &str,
        vec_elems: usize,
        vec_idx_expr: &str,
    ) {
        let _ = self;
        let m_ty = enc.metal_storage_type();
        let can_vec4 = matches!(
            enc,
            QuantEncoding::Bf16 | QuantEncoding::F16 | QuantEncoding::F32
        );
        match (can_vec4, vec_elems) {
            (true, 8) => {
                let _ = writeln!(
                    out,
                    "{indent}const device {m_ty}4* {dst_name}_p = (const device {m_ty}4*)({buf} + ulong({base_m}) + ulong({vec_idx_expr}) * 8ul);"
                );
                let _ = writeln!(
                    out,
                    "{indent}const float4 {dst_name}_lo = float4({dst_name}_p[0]);"
                );
                let _ = writeln!(
                    out,
                    "{indent}const float4 {dst_name}_hi = float4({dst_name}_p[1]);"
                );
                let _ = writeln!(
                    out,
                    "{indent}float {dst_name}[8] = {{{dst_name}_lo.x, {dst_name}_lo.y, {dst_name}_lo.z, {dst_name}_lo.w, {dst_name}_hi.x, {dst_name}_hi.y, {dst_name}_hi.z, {dst_name}_hi.w}};"
                );
            }
            (true, 4) => {
                let _ = writeln!(
                    out,
                    "{indent}const float4 {dst_name}_v = float4(*((const device {m_ty}4*)({buf} + ulong({base_m}) + ulong({vec_idx_expr}) * 4ul)));"
                );
                let _ = writeln!(
                    out,
                    "{indent}float {dst_name}[4] = {{{dst_name}_v.x, {dst_name}_v.y, {dst_name}_v.z, {dst_name}_v.w}};"
                );
            }
            (true, 2) => {
                let _ = writeln!(
                    out,
                    "{indent}const float2 {dst_name}_v = float2(*((const device {m_ty}2*)({buf} + ulong({base_m}) + ulong({vec_idx_expr}) * 2ul)));"
                );
                let _ = writeln!(
                    out,
                    "{indent}float {dst_name}[2] = {{{dst_name}_v.x, {dst_name}_v.y}};"
                );
            }
            (_, 1) => {
                let raw = format!("{buf}[ulong({base_m}) + ulong({vec_idx_expr})]");
                let conv = if enc == QuantEncoding::Fp8E4m3 {
                    format!("e4m3_to_f32({raw})")
                } else {
                    format!("float({raw})")
                };
                let _ = writeln!(out, "{indent}float {dst_name}[1] = {{{conv}}};");
            }
            _ => {
                let _ = writeln!(out, "{indent}float {dst_name}[{vec_elems}];");
                let _ = writeln!(out, "{indent}for (int _j = 0; _j < {vec_elems}; ++_j) {{");
                let raw = format!(
                    "{buf}[ulong({base_m}) + ulong({vec_idx_expr}) * {vec_elems}ul + ulong(_j)]"
                );
                let conv = if enc == QuantEncoding::Fp8E4m3 {
                    format!("e4m3_to_f32({raw})")
                } else {
                    format!("float({raw})")
                };
                let _ = writeln!(out, "{indent}    {dst_name}[_j] = {conv};");
                let _ = writeln!(out, "{indent}}}");
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Emits vectorized or scalar MSL tile store from float registers."
    )]
    fn emit_store_tile(
        &self,
        out: &mut String,
        indent: &str,
        buf: &str,
        enc: QuantEncoding,
        base_m: &str,
        value: &TileExpr,
        op: TileStoreOp,
        vec_elems: usize,
        vec_idx_expr: &str,
    ) {
        let m_ty = enc.metal_storage_type();
        let can_vec4 = matches!(
            enc,
            QuantEncoding::Bf16 | QuantEncoding::F16 | QuantEncoding::F32
        );
        let _ = writeln!(out, "{indent}{{");
        let ind = format!("{indent}    ");
        if op == TileStoreOp::AddAssign {
            self.emit_load_tile(out, &ind, "_cur", buf, enc, base_m, vec_elems, vec_idx_expr);
        }
        let _ = writeln!(out, "{ind}float _st[{vec_elems}];");
        if vec_elems == 1 {
            let rhs = self.emit_store_rhs_elem(value, op, "0", vec_elems, vec_idx_expr);
            let _ = writeln!(out, "{ind}_st[0] = {rhs};");
        } else {
            let _ = writeln!(out, "{ind}for (int _j = 0; _j < {vec_elems}; ++_j) {{");
            let rhs = self.emit_store_rhs_elem(value, op, "_j", vec_elems, vec_idx_expr);
            let _ = writeln!(out, "{ind}    _st[_j] = {rhs};");
            let _ = writeln!(out, "{ind}}}");
        }

        match (can_vec4, vec_elems) {
            (true, 8) => {
                let _ = writeln!(
                    out,
                    "{ind}device {m_ty}4* _dst_p = (device {m_ty}4*)({buf} + ulong({base_m}) + ulong({vec_idx_expr}) * 8ul);"
                );
                let _ = writeln!(
                    out,
                    "{ind}_dst_p[0] = {m_ty}4(float4(_st[0], _st[1], _st[2], _st[3]));"
                );
                let _ = writeln!(
                    out,
                    "{ind}_dst_p[1] = {m_ty}4(float4(_st[4], _st[5], _st[6], _st[7]));"
                );
            }
            (true, 4) => {
                let _ = writeln!(
                    out,
                    "{ind}*((device {m_ty}4*)({buf} + ulong({base_m}) + ulong({vec_idx_expr}) * 4ul)) = {m_ty}4(float4(_st[0], _st[1], _st[2], _st[3]));"
                );
            }
            (true, 2) => {
                let _ = writeln!(
                    out,
                    "{ind}*((device {m_ty}2*)({buf} + ulong({base_m}) + ulong({vec_idx_expr}) * 2ul)) = {m_ty}2(float2(_st[0], _st[1]));"
                );
            }
            (_, 1) => {
                let conv = if enc == QuantEncoding::Fp8E4m3 {
                    "f32_to_fp8_e4m3_bits(_st[0])".to_owned()
                } else {
                    format!("{m_ty}(_st[0])")
                };
                let _ = writeln!(
                    out,
                    "{ind}{buf}[ulong({base_m}) + ulong({vec_idx_expr})] = {conv};"
                );
            }
            _ => {
                let _ = writeln!(out, "{ind}for (int _j = 0; _j < {vec_elems}; ++_j) {{");
                let conv = if enc == QuantEncoding::Fp8E4m3 {
                    "f32_to_fp8_e4m3_bits(_st[_j])".to_owned()
                } else {
                    format!("{m_ty}(_st[_j])")
                };
                let _ = writeln!(
                    out,
                    "{ind}    {buf}[ulong({base_m}) + ulong({vec_idx_expr}) * {vec_elems}ul + ulong(_j)] = {conv};"
                );
                let _ = writeln!(out, "{ind}}}");
            }
        }
        let _ = writeln!(out, "{indent}}}");
    }

    fn emit_store_rhs_elem(
        &self,
        value: &TileExpr,
        op: TileStoreOp,
        j_expr: &str,
        vec_elems: usize,
        vec_idx_expr: &str,
    ) -> String {
        match (op, value) {
            (
                TileStoreOp::AddAssign,
                TileExpr::Binary {
                    op: TileBinaryOp::Mul,
                    lhs,
                    rhs,
                },
            ) => {
                let a = self.emit_elem_expr(lhs, j_expr, vec_elems, vec_idx_expr);
                let b = self.emit_elem_expr(rhs, j_expr, vec_elems, vec_idx_expr);
                format!("fma({a}, {b}, _cur[{j_expr}])")
            }
            (TileStoreOp::AddAssign, _) => {
                let v = self.emit_elem_expr(value, j_expr, vec_elems, vec_idx_expr);
                format!("(_cur[{j_expr}] + {v})")
            }
            (TileStoreOp::Assign, _) => self.emit_elem_expr(value, j_expr, vec_elems, vec_idx_expr),
        }
    }

    fn emit_reduce_accum(
        &self,
        out: &mut String,
        indent: &str,
        ex: &ExtractedReduce,
        vec_elems: usize,
        vec_idx_expr: &str,
    ) {
        if vec_elems == 1 {
            self.emit_reduce_accum_elem(out, indent, ex, "0", vec_elems, vec_idx_expr);
        } else {
            let _ = writeln!(out, "{indent}for (int _j = 0; _j < {vec_elems}; ++_j) {{");
            let ind = format!("{indent}    ");
            self.emit_reduce_accum_elem(out, &ind, ex, "_j", vec_elems, vec_idx_expr);
            let _ = writeln!(out, "{indent}}}");
        }
    }

    fn emit_reduce_accum_elem(
        &self,
        out: &mut String,
        indent: &str,
        ex: &ExtractedReduce,
        j_expr: &str,
        vec_elems: usize,
        vec_idx_expr: &str,
    ) {
        let acc = format!("_acc_{}", ex.id);
        match (ex.kind, &ex.inner) {
            (
                TileReduceKind::Sum,
                TileExpr::Binary {
                    op: TileBinaryOp::Mul,
                    lhs,
                    rhs,
                },
            ) => {
                let a = self.emit_elem_expr(lhs, j_expr, vec_elems, vec_idx_expr);
                let b = self.emit_elem_expr(rhs, j_expr, vec_elems, vec_idx_expr);
                let _ = writeln!(out, "{indent}{acc} = fma({a}, {b}, {acc});");
            }
            (TileReduceKind::Sum, _) => {
                let v = self.emit_elem_expr(&ex.inner, j_expr, vec_elems, vec_idx_expr);
                let _ = writeln!(out, "{indent}{acc} += {v};");
            }
            (TileReduceKind::Max, _) => {
                let v = self.emit_elem_expr(&ex.inner, j_expr, vec_elems, vec_idx_expr);
                let _ = writeln!(out, "{indent}{acc} = max({acc}, {v});");
            }
            (TileReduceKind::Min, _) => {
                let v = self.emit_elem_expr(&ex.inner, j_expr, vec_elems, vec_idx_expr);
                let _ = writeln!(out, "{indent}{acc} = min({acc}, {v});");
            }
        }
    }

    fn emit_reduce_finalize(
        &self,
        out: &mut String,
        indent: &str,
        ex: &ExtractedReduce,
        width_f_expr: &str,
    ) {
        let id = ex.id;
        let acc = format!("_acc_{id}");
        let simd_fn = match ex.kind {
            TileReduceKind::Sum => "simd_sum",
            TileReduceKind::Max => "simd_max",
            TileReduceKind::Min => "simd_min",
        };
        let _ = writeln!(out, "{indent}{acc} = {simd_fn}({acc});");
        if self.sgs > 1 && !self.is_warp_domain {
            let identity = reduce_identity(ex.kind);
            let _ = writeln!(out, "{indent}if (lane == 0u) {{ tile_tg[sg] = {acc}; }}");
            let _ = writeln!(
                out,
                "{indent}threadgroup_barrier(mem_flags::mem_threadgroup);"
            );
            let _ = writeln!(
                out,
                "{indent}float _tot_{id} = {simd_fn}((lane < _active_sgs) ? tile_tg[lane] : {identity});"
            );
            if self.need_trailing_barrier {
                let _ = writeln!(
                    out,
                    "{indent}threadgroup_barrier(mem_flags::mem_threadgroup);"
                );
            }
            if ex.is_mean {
                let _ = writeln!(
                    out,
                    "{indent}const float _red_{id} = _tot_{id} / ({width_f_expr});"
                );
            } else {
                let _ = writeln!(out, "{indent}const float _red_{id} = _tot_{id};");
            }
        } else if ex.is_mean {
            let _ = writeln!(
                out,
                "{indent}const float _red_{id} = {acc} / ({width_f_expr});"
            );
        } else {
            let _ = writeln!(out, "{indent}const float _red_{id} = {acc};");
        }
    }

    fn emit_store_scalar_stmt(
        &self,
        out: &mut String,
        indent: &str,
        buf: &str,
        index: &IndexExpr,
        value: &TileExpr,
        op: TileStoreOp,
    ) {
        let Some((_, enc, _, _)) = self.spec.buffer_param(buf) else {
            return;
        };
        let idx_m = self.emit_index(index);
        let m_ty = enc.metal_storage_type();
        let guard = if self.is_element_domain {
            None
        } else if self.is_warp_domain {
            Some("lane == 0")
        } else {
            Some("tid_i == 0")
        };
        let inner_ind = if let Some(cond) = guard {
            let _ = writeln!(out, "{indent}if ({cond}) {{");
            format!("{indent}    ")
        } else {
            indent.to_owned()
        };
        let rhs_m = self.emit_scalar_expr(value);
        let target = format!("{buf}[ulong({idx_m})]");
        match op {
            TileStoreOp::Assign => {
                let conv = if enc == QuantEncoding::Fp8E4m3 {
                    format!("f32_to_fp8_e4m3_bits({rhs_m})")
                } else {
                    format!("{m_ty}({rhs_m})")
                };
                let _ = writeln!(out, "{inner_ind}{target} = {conv};");
            }
            TileStoreOp::AddAssign => {
                if enc == QuantEncoding::F32 {
                    let _ = writeln!(out, "{inner_ind}{target} += {rhs_m};");
                } else if enc == QuantEncoding::Fp8E4m3 {
                    let _ = writeln!(
                        out,
                        "{inner_ind}{target} = f32_to_fp8_e4m3_bits(e4m3_to_f32({target}) + ({rhs_m}));"
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "{inner_ind}{target} = {m_ty}(float({target}) + ({rhs_m}));"
                    );
                }
            }
        }
        if guard.is_some() {
            let _ = writeln!(out, "{indent}}}");
        }
    }

    fn emit_scalar_expr(&self, expr: &TileExpr) -> String {
        match expr {
            TileExpr::LoadScalar { buf, index } => {
                let idx_m = self.emit_index(index);
                format!("float({buf}[ulong({idx_m})])")
            }
            TileExpr::LoadScalarOpt {
                buf,
                index,
                default,
            } => {
                let idx_m = self.emit_index(index);
                let def = self.emit_scalar_expr(default);
                format!("((({buf}) != nullptr) ? float({buf}[ulong({idx_m})]) : ({def}))")
            }
            TileExpr::Select {
                cond,
                then_val,
                else_val,
            } => format!(
                "((({}) != 0.0f) ? ({}) : ({}))",
                self.emit_scalar_expr(cond),
                self.emit_scalar_expr(then_val),
                self.emit_scalar_expr(else_val)
            ),
            TileExpr::Param(name) => {
                if self.scalar_names.contains(name) {
                    format!("float(p.{name})")
                } else {
                    format!("float({name})")
                }
            }
            TileExpr::Var(name) => name.clone(),
            TileExpr::ConstF32(v) => format_msl_f32(*v),
            TileExpr::ConstI32(v) => format!("{v}.0f"),
            TileExpr::IndexAsF32(idx) => format!("float({})", self.emit_index(idx)),
            TileExpr::Unary { op, operand } => emit_unary_msl(*op, &self.emit_scalar_expr(operand)),
            TileExpr::Binary { op, lhs, rhs } => emit_binary_msl(
                *op,
                &self.emit_scalar_expr(lhs),
                &self.emit_scalar_expr(rhs),
            ),
            TileExpr::Fma { a, b, c } => format!(
                "fma({}, {}, {})",
                self.emit_scalar_expr(a),
                self.emit_scalar_expr(b),
                self.emit_scalar_expr(c)
            ),
            TileExpr::LoadTile { .. }
            | TileExpr::LoadPtrTile { .. }
            | TileExpr::Reduce { .. }
            | TileExpr::Mean(_)
            | TileExpr::Fwht256(_)
            | TileExpr::Macro { .. } => "0.0f".to_owned(),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Lowers all TileExpr variants into Metal per-element expressions."
    )]
    fn emit_elem_expr(
        &self,
        expr: &TileExpr,
        j_expr: &str,
        vec_elems: usize,
        vec_idx_expr: &str,
    ) -> String {
        match expr {
            TileExpr::LoadTile { buf, base } => {
                let base_m = self.emit_index(base);
                let elem_m = if vec_elems == 1 {
                    format!("ulong({vec_idx_expr})")
                } else {
                    format!("ulong({vec_idx_expr}) * {vec_elems}ul + ulong({j_expr})")
                };
                format!("float({buf}[ulong({base_m}) + {elem_m}])")
            }
            TileExpr::LoadPtrTile {
                ptr,
                encoding,
                base,
            } => {
                let ptr_m = self.emit_index_with_elem(ptr, vec_idx_expr);
                let base_m = self.emit_index(base);
                let elem_m = if vec_elems == 1 {
                    format!("ulong({vec_idx_expr})")
                } else {
                    format!("ulong({vec_idx_expr}) * {vec_elems}ul + ulong({j_expr})")
                };
                let m_ty = encoding.metal_storage_type();
                format!(
                    "float(((const device {m_ty}*)(ulong({ptr_m})))[ulong({base_m}) + {elem_m}])"
                )
            }
            TileExpr::LoadScalar { buf, index } => {
                let elem_m = if vec_elems == 1 {
                    vec_idx_expr.to_owned()
                } else {
                    format!("(({vec_idx_expr}) * {vec_elems} + ({j_expr}))")
                };
                let idx_m = self.emit_index_with_elem(index, &elem_m);
                format!("float({buf}[ulong({idx_m})])")
            }
            TileExpr::LoadScalarOpt {
                buf,
                index,
                default,
            } => {
                let elem_m = if vec_elems == 1 {
                    vec_idx_expr.to_owned()
                } else {
                    format!("(({vec_idx_expr}) * {vec_elems} + ({j_expr}))")
                };
                let idx_m = self.emit_index_with_elem(index, &elem_m);
                let def = self.emit_elem_expr(default, j_expr, vec_elems, vec_idx_expr);
                format!("((({buf}) != nullptr) ? float({buf}[ulong({idx_m})]) : ({def}))")
            }
            TileExpr::Select {
                cond,
                then_val,
                else_val,
            } => format!(
                "((({}) != 0.0f) ? ({}) : ({}))",
                self.emit_elem_expr(cond, j_expr, vec_elems, vec_idx_expr),
                self.emit_elem_expr(then_val, j_expr, vec_elems, vec_idx_expr),
                self.emit_elem_expr(else_val, j_expr, vec_elems, vec_idx_expr)
            ),
            TileExpr::Param(name) => {
                if self.scalar_names.contains(name) {
                    format!("float(p.{name})")
                } else {
                    format!("float({name})")
                }
            }
            TileExpr::Var(name) => {
                if self.kinds.get(name).copied() == Some(ValueKind::Tile) {
                    format!("{name}[{j_expr}]")
                } else {
                    name.clone()
                }
            }
            TileExpr::ConstF32(v) => format_msl_f32(*v),
            TileExpr::ConstI32(v) => format!("{v}.0f"),
            TileExpr::IndexAsF32(idx) => {
                let elem_m = if vec_elems == 1 {
                    vec_idx_expr.to_owned()
                } else {
                    format!("(({vec_idx_expr}) * {vec_elems} + ({j_expr}))")
                };
                format!("float({})", self.emit_index_with_elem(idx, &elem_m))
            }
            TileExpr::Unary { op, operand } => emit_unary_msl(
                *op,
                &self.emit_elem_expr(operand, j_expr, vec_elems, vec_idx_expr),
            ),
            TileExpr::Binary { op, lhs, rhs } => emit_binary_msl(
                *op,
                &self.emit_elem_expr(lhs, j_expr, vec_elems, vec_idx_expr),
                &self.emit_elem_expr(rhs, j_expr, vec_elems, vec_idx_expr),
            ),
            TileExpr::Fma { a, b, c } => format!(
                "fma({}, {}, {})",
                self.emit_elem_expr(a, j_expr, vec_elems, vec_idx_expr),
                self.emit_elem_expr(b, j_expr, vec_elems, vec_idx_expr),
                self.emit_elem_expr(c, j_expr, vec_elems, vec_idx_expr)
            ),
            TileExpr::Reduce { .. }
            | TileExpr::Mean(_)
            | TileExpr::Fwht256(_)
            | TileExpr::Macro { .. } => "0.0f".to_owned(),
        }
    }

    fn emit_index_cond_with_elem(&self, cond: &IndexCond, elem_m: &str) -> String {
        match cond {
            IndexCond::NonNull(buf) => format!("(({buf}) != nullptr)"),
            IndexCond::Cmp { op, lhs, rhs } => format!(
                "({} {} {})",
                self.emit_index_with_elem(lhs, elem_m),
                op.as_str(),
                self.emit_index_with_elem(rhs, elem_m)
            ),
            IndexCond::And(a, b) => format!(
                "({} && {})",
                self.emit_index_cond_with_elem(a, elem_m),
                self.emit_index_cond_with_elem(b, elem_m)
            ),
            IndexCond::Or(a, b) => format!(
                "({} || {})",
                self.emit_index_cond_with_elem(a, elem_m),
                self.emit_index_cond_with_elem(b, elem_m)
            ),
        }
    }

    fn emit_index_cond_with_loop_const(&self, cond: &IndexCond, loop_val: i64) -> String {
        match cond {
            IndexCond::NonNull(buf) => format!("(({buf}) != nullptr)"),
            IndexCond::Cmp { op, lhs, rhs } => format!(
                "({} {} {})",
                self.emit_index_with_loop_const(lhs, loop_val),
                op.as_str(),
                self.emit_index_with_loop_const(rhs, loop_val)
            ),
            IndexCond::And(a, b) => format!(
                "({} && {})",
                self.emit_index_cond_with_loop_const(a, loop_val),
                self.emit_index_cond_with_loop_const(b, loop_val)
            ),
            IndexCond::Or(a, b) => format!(
                "({} || {})",
                self.emit_index_cond_with_loop_const(a, loop_val),
                self.emit_index_cond_with_loop_const(b, loop_val)
            ),
        }
    }

    fn emit_index(&self, expr: &IndexExpr) -> String {
        self.emit_index_with_elem(expr, "0")
    }

    fn emit_index_with_elem(&self, expr: &IndexExpr, elem_m: &str) -> String {
        match expr {
            IndexExpr::Const(v) => format!("{v}l"),
            IndexExpr::Param(name) => {
                if self.scalar_names.contains(name) {
                    format!("long(p.{name})")
                } else {
                    format!("long({name})")
                }
            }
            IndexExpr::GridRows => "long(grid_size.x)".to_owned(),
            IndexExpr::GridGroups => "long(grid_size.y)".to_owned(),
            IndexExpr::Row => "long(row)".to_owned(),
            IndexExpr::Group => "long(group)".to_owned(),
            IndexExpr::Elem => format!("long({elem_m})"),
            IndexExpr::LoopVar(name) => format!("long({name})"),
            IndexExpr::LoadInt { buf, index } => {
                let idx_m = self.emit_index_with_elem(index, elem_m);
                format!("long({buf}[ulong({idx_m})])")
            }
            IndexExpr::LoadPtrInt {
                ptr,
                encoding,
                index,
            } => {
                let ptr_m = self.emit_index_with_elem(ptr, elem_m);
                let idx_m = self.emit_index_with_elem(index, elem_m);
                let m_ty = metal_scalar_type(*encoding);
                format!("long(((const device {m_ty}*)(ulong({ptr_m})))[ulong({idx_m})])")
            }
            IndexExpr::Select {
                cond,
                then_val,
                else_val,
            } => format!(
                "({} ? {} : {})",
                self.emit_index_cond_with_elem(cond, elem_m),
                self.emit_index_with_elem(then_val, elem_m),
                self.emit_index_with_elem(else_val, elem_m)
            ),
            IndexExpr::Add(a, b) => format!(
                "({} + {})",
                self.emit_index_with_elem(a, elem_m),
                self.emit_index_with_elem(b, elem_m)
            ),
            IndexExpr::Sub(a, b) => format!(
                "({} - {})",
                self.emit_index_with_elem(a, elem_m),
                self.emit_index_with_elem(b, elem_m)
            ),
            IndexExpr::Mul(a, b) => format!(
                "({} * {})",
                self.emit_index_with_elem(a, elem_m),
                self.emit_index_with_elem(b, elem_m)
            ),
            IndexExpr::Div(a, b) => format!(
                "({} / {})",
                self.emit_index_with_elem(a, elem_m),
                self.emit_index_with_elem(b, elem_m)
            ),
            IndexExpr::Mod(a, b) => format!(
                "({} % {})",
                self.emit_index_with_elem(a, elem_m),
                self.emit_index_with_elem(b, elem_m)
            ),
        }
    }

    fn emit_index_with_loop_const(&self, expr: &IndexExpr, loop_val: i64) -> String {
        match expr {
            IndexExpr::Const(v) => format!("{v}l"),
            IndexExpr::Param(name) => {
                if self.scalar_names.contains(name) {
                    format!("long(p.{name})")
                } else {
                    format!("long({name})")
                }
            }
            IndexExpr::GridRows => "long(grid_size.x)".to_owned(),
            IndexExpr::GridGroups => "long(grid_size.y)".to_owned(),
            IndexExpr::Row => "long(row)".to_owned(),
            IndexExpr::Group => "long(group)".to_owned(),
            IndexExpr::Elem => "0l".to_owned(),
            IndexExpr::LoopVar(_) => format!("{loop_val}l"),
            IndexExpr::LoadInt { buf, index } => {
                let idx_m = self.emit_index_with_loop_const(index, loop_val);
                format!("long({buf}[ulong({idx_m})])")
            }
            IndexExpr::LoadPtrInt {
                ptr,
                encoding,
                index,
            } => {
                let ptr_m = self.emit_index_with_loop_const(ptr, loop_val);
                let idx_m = self.emit_index_with_loop_const(index, loop_val);
                let m_ty = metal_scalar_type(*encoding);
                format!("long(((const device {m_ty}*)(ulong({ptr_m})))[ulong({idx_m})])")
            }
            IndexExpr::Select {
                cond,
                then_val,
                else_val,
            } => format!(
                "({} ? {} : {})",
                self.emit_index_cond_with_loop_const(cond, loop_val),
                self.emit_index_with_loop_const(then_val, loop_val),
                self.emit_index_with_loop_const(else_val, loop_val)
            ),
            IndexExpr::Add(a, b) => format!(
                "({} + {})",
                self.emit_index_with_loop_const(a, loop_val),
                self.emit_index_with_loop_const(b, loop_val)
            ),
            IndexExpr::Sub(a, b) => format!(
                "({} - {})",
                self.emit_index_with_loop_const(a, loop_val),
                self.emit_index_with_loop_const(b, loop_val)
            ),
            IndexExpr::Mul(a, b) => format!(
                "({} * {})",
                self.emit_index_with_loop_const(a, loop_val),
                self.emit_index_with_loop_const(b, loop_val)
            ),
            IndexExpr::Div(a, b) => format!(
                "({} / {})",
                self.emit_index_with_loop_const(a, loop_val),
                self.emit_index_with_loop_const(b, loop_val)
            ),
            IndexExpr::Mod(a, b) => format!(
                "({} % {})",
                self.emit_index_with_loop_const(a, loop_val),
                self.emit_index_with_loop_const(b, loop_val)
            ),
        }
    }
}

struct ExtractedReduce {
    id: usize,
    kind: TileReduceKind,
    is_mean: bool,
    inner: TileExpr,
}

fn extract_reductions(
    expr: &TileExpr,
    out: &mut Vec<ExtractedReduce>,
    next_id: &mut usize,
) -> TileExpr {
    match expr {
        TileExpr::Reduce { kind, expr: inner } => {
            let id = *next_id;
            *next_id += 1;
            out.push(ExtractedReduce {
                id,
                kind: *kind,
                is_mean: false,
                inner: (**inner).clone(),
            });
            TileExpr::Var(format!("_red_{id}"))
        }
        TileExpr::Mean(inner) => {
            let id = *next_id;
            *next_id += 1;
            out.push(ExtractedReduce {
                id,
                kind: TileReduceKind::Sum,
                is_mean: true,
                inner: (**inner).clone(),
            });
            TileExpr::Var(format!("_red_{id}"))
        }
        TileExpr::Fwht256(inner) => TileExpr::fwht256(extract_reductions(inner, out, next_id)),
        TileExpr::Unary { op, operand } => TileExpr::Unary {
            op: *op,
            operand: Box::new(extract_reductions(operand, out, next_id)),
        },
        TileExpr::Binary { op, lhs, rhs } => TileExpr::Binary {
            op: *op,
            lhs: Box::new(extract_reductions(lhs, out, next_id)),
            rhs: Box::new(extract_reductions(rhs, out, next_id)),
        },
        TileExpr::Fma { a, b, c } => TileExpr::Fma {
            a: Box::new(extract_reductions(a, out, next_id)),
            b: Box::new(extract_reductions(b, out, next_id)),
            c: Box::new(extract_reductions(c, out, next_id)),
        },
        TileExpr::LoadScalarOpt {
            buf,
            index,
            default,
        } => TileExpr::LoadScalarOpt {
            buf: buf.clone(),
            index: index.clone(),
            default: Box::new(extract_reductions(default, out, next_id)),
        },
        TileExpr::Select {
            cond,
            then_val,
            else_val,
        } => TileExpr::Select {
            cond: Box::new(extract_reductions(cond, out, next_id)),
            then_val: Box::new(extract_reductions(then_val, out, next_id)),
            else_val: Box::new(extract_reductions(else_val, out, next_id)),
        },
        other => other.clone(),
    }
}

const fn metal_scalar_type(enc: QuantEncoding) -> &'static str {
    match enc {
        QuantEncoding::U32 => "uint",
        QuantEncoding::I64 => "long",
        QuantEncoding::U64 => "ulong",
        QuantEncoding::F32 | QuantEncoding::F64 => "float",
        QuantEncoding::U8 => "uchar",
        QuantEncoding::Int8 => "char",
        QuantEncoding::U16 => "ushort",
        _ => "int",
    }
}

fn emit_unary_msl(op: TileUnaryOp, x: &str) -> String {
    match op {
        TileUnaryOp::Neg => format!("(-({x}))"),
        TileUnaryOp::Abs => format!("abs({x})"),
        TileUnaryOp::Sqrt => format!("sqrt({x})"),
        TileUnaryOp::Rsqrt => format!("rsqrt({x})"),
        TileUnaryOp::Exp => format!("exp({x})"),
        TileUnaryOp::Sigmoid => format!("(1.0f / (1.0f + exp(-({x}))))"),
        TileUnaryOp::Silu => format!("(({x}) / (1.0f + exp(-({x}))))"),
        TileUnaryOp::Tanh => format!("tanh({x})"),
        TileUnaryOp::GeluTanh => format!("gelu_tanh_f32({x})"),
        TileUnaryOp::GeluErf => format!("gelu_erf_f32({x})"),
        TileUnaryOp::Log => format!("log({x})"),
        TileUnaryOp::Relu2 => format!("relu2_f32({x})"),
        TileUnaryOp::Sign => format!("sign_f32({x})"),
        TileUnaryOp::RoundTo(QuantEncoding::Bf16) => format!("float(bfloat({x}))"),
        TileUnaryOp::RoundTo(QuantEncoding::F16) => format!("float(half({x}))"),
        TileUnaryOp::RoundTo(QuantEncoding::Fp8E4m3) => {
            format!("e4m3_to_f32(f32_to_fp8_e4m3_bits({x}))")
        }
        TileUnaryOp::RoundTo(_) => x.to_owned(),
    }
}

fn emit_binary_msl(op: TileBinaryOp, lhs: &str, rhs: &str) -> String {
    match op {
        TileBinaryOp::Add => format!("({lhs} + {rhs})"),
        TileBinaryOp::Sub => format!("({lhs} - {rhs})"),
        TileBinaryOp::Mul => format!("({lhs} * {rhs})"),
        TileBinaryOp::Div => format!("({lhs} / {rhs})"),
        TileBinaryOp::Max => format!("max({lhs}, {rhs})"),
        TileBinaryOp::Min => format!("min({lhs}, {rhs})"),
    }
}

const fn reduce_identity(kind: TileReduceKind) -> &'static str {
    match kind {
        TileReduceKind::Sum => "0.0f",
        TileReduceKind::Max => "-3.402823466e+38f",
        TileReduceKind::Min => "3.402823466e+38f",
    }
}

fn format_msl_f32(v: f32) -> String {
    if v.fract() == 0.0 && v.abs() < 1e7 {
        format!("{v:.1}f")
    } else {
        format!("{v:.8e}f")
    }
}

fn stmt_contains_reduction(stmt: &TileStmt) -> bool {
    match stmt {
        TileStmt::Let { expr, .. } | TileStmt::Assign { expr, .. } => expr.contains_reduction(),
        TileStmt::Store { value, .. }
        | TileStmt::StoreScalar { value, .. }
        | TileStmt::StorePtrTile { value, .. } => value.contains_reduction(),
        TileStmt::LetInt { .. }
        | TileStmt::AssignInt { .. }
        | TileStmt::StoreInt { .. }
        | TileStmt::StorePtrInt { .. } => false,
        TileStmt::If {
            then_body,
            else_body,
            ..
        } => {
            then_body.iter().any(stmt_contains_reduction)
                || else_body.iter().any(stmt_contains_reduction)
        }
        TileStmt::Once { body } | TileStmt::ForUnroll { body, .. } => {
            body.iter().any(stmt_contains_reduction)
        }
    }
}

fn collect_stmt_vars(stmt: &TileStmt, out: &mut BTreeSet<String>) {
    match stmt {
        TileStmt::Let { expr, .. } => expr.collect_vars(out),
        TileStmt::Assign { name, expr, .. } => {
            out.insert(name.clone());
            expr.collect_vars(out);
        }
        TileStmt::Store { value, .. }
        | TileStmt::StoreScalar { value, .. }
        | TileStmt::StorePtrTile { value, .. } => {
            value.collect_vars(out);
        }
        TileStmt::LetInt { .. }
        | TileStmt::AssignInt { .. }
        | TileStmt::StoreInt { .. }
        | TileStmt::StorePtrInt { .. } => {}
        TileStmt::If {
            then_body,
            else_body,
            ..
        } => {
            for s in then_body {
                collect_stmt_vars(s, out);
            }
            for s in else_body {
                collect_stmt_vars(s, out);
            }
        }
        TileStmt::Once { body } | TileStmt::ForUnroll { body, .. } => {
            for s in body {
                collect_stmt_vars(s, out);
            }
        }
    }
}

fn stmt_defined_or_mutated_var(stmt: &TileStmt) -> Option<&str> {
    match stmt {
        TileStmt::Let { name, .. } | TileStmt::Assign { name, .. } => Some(name.as_str()),
        TileStmt::Store { .. }
        | TileStmt::StoreScalar { .. }
        | TileStmt::LetInt { .. }
        | TileStmt::AssignInt { .. }
        | TileStmt::StoreInt { .. }
        | TileStmt::StorePtrInt { .. }
        | TileStmt::StorePtrTile { .. }
        | TileStmt::If { .. }
        | TileStmt::Once { .. }
        | TileStmt::ForUnroll { .. } => None,
    }
}

fn body_has_store(body: &[TileStmt]) -> bool {
    body.iter().any(|s| match s {
        TileStmt::Store { .. }
        | TileStmt::StoreScalar { .. }
        | TileStmt::StoreInt { .. }
        | TileStmt::StorePtrInt { .. }
        | TileStmt::StorePtrTile { .. } => true,
        TileStmt::If {
            then_body,
            else_body,
            ..
        } => body_has_store(then_body) || body_has_store(else_body),
        TileStmt::Once { body: inner } | TileStmt::ForUnroll { body: inner, .. } => {
            body_has_store(inner)
        }
        _ => false,
    })
}

fn body_mutates_any(body: &[TileStmt], vars: &BTreeSet<String>) -> bool {
    body.iter().any(|s| match s {
        TileStmt::Assign { name, .. } | TileStmt::Let { name, .. } => vars.contains(name),
        TileStmt::If {
            then_body,
            else_body,
            ..
        } => body_mutates_any(then_body, vars) || body_mutates_any(else_body, vars),
        TileStmt::Once { body: inner } | TileStmt::ForUnroll { body: inner, .. } => {
            body_mutates_any(inner, vars)
        }
        TileStmt::Store { .. }
        | TileStmt::StoreScalar { .. }
        | TileStmt::LetInt { .. }
        | TileStmt::AssignInt { .. }
        | TileStmt::StoreInt { .. }
        | TileStmt::StorePtrInt { .. }
        | TileStmt::StorePtrTile { .. } => false,
    })
}
