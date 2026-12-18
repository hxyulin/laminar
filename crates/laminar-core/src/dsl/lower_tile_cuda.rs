//! Zero-overhead CUDA C++ lowering for [`crate::dsl::tile_ir::TileProgramSpec`].
//!
//! Emits standalone, register-resident, zero-spill, PDL-safe CUDA kernels supporting:
//! - Strict PDL `__restrict__` hygiene via [`ArgRole::allows_cuda_restrict`]
//! - Automatic `ReadOnlyWeight` preload hoisting ahead of `siphon_dsl::pdl_wait()`
//! - Automatic `siphon_dsl::pdl_trigger()` placement per [`PdlTrigger`]
//! - 128-bit `uint4` / 64-bit `uint2` / `float4` single-pass register fast paths for static
//!   widths and `width == kThreads * kVec`, plus vectorized multi-pass & scalar fallbacks
//! - Single-barrier warp-shuffle + SMEM block reductions (with trailing barrier when reused)

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::dsl::{
    schedule::{PdlTrigger, ReduceScope, TargetArch, TileSchedule},
    spec::{ArgRole, KernelProgram, QuantEncoding},
    tile_ir::{
        IndexCond, IndexExpr, TileBinaryOp, TileDomain, TileExpr, TileParam, TileProgramSpec,
        TileReduceKind, TileStmt, TileStoreOp, TileUnaryOp, ValueKind,
    },
};

/// Emits a [`TileProgramSpec`] as a zero-overhead CUDA `__global__` kernel into `out`.
///
/// Returns the default launch grid `[gx, gy, gz]`.
#[expect(
    clippy::too_many_lines,
    reason = "Coordinates signature emission, PDL preload hoisting, static/fast/vector/scalar paths, and block reductions."
)]
pub fn emit_tile_program_cuda(
    out: &mut String,
    sym: &str,
    spec: &TileProgramSpec,
    program: &KernelProgram,
    arch: TargetArch,
    is_sm89: bool,
    pdl_enabled: bool,
) -> [u32; 3] {
    let lowered = spec.lowered_form();
    let spec = &lowered;
    let sched = &program.schedule;
    let threads = sched.block_threads.max(32);
    let warps = threads.div_ceil(32);
    let kinds = spec.infer_value_kinds();
    let has_reduce = spec.has_reduction();
    let need_trailing_barrier = spec.count_reductions() > 1 || spec.has_reduction_in_loop();
    let emit_trigger = arch.has_hopper_isa() && sched.pdl.trigger != PdlTrigger::None;

    // Determine optimal vector width for tile buffers.
    let tile_encs = spec.tile_buffer_encodings();
    let all_16bit = !tile_encs.is_empty()
        && tile_encs
            .iter()
            .all(|e| matches!(e, QuantEncoding::Bf16 | QuantEncoding::F16));
    let fast_vec: usize = if all_16bit {
        match sched.vec_bytes {
            4 => 2,
            8 => 4,
            _ => 8,
        }
    } else if !tile_encs.is_empty() && tile_encs.iter().all(|e| matches!(e, QuantEncoding::F32)) {
        match sched.vec_bytes {
            8 => 2,
            _ => 4,
        }
    } else {
        4
    };

    // Emit function signature preserving exact ABI order and strict PDL __restrict__ hygiene.
    let mut sig_params = Vec::with_capacity(spec.params.len());
    for param in &spec.params {
        match param {
            TileParam::Buffer {
                name,
                role,
                encoding,
                read_only,
                ..
            } => {
                let c_ty = encoding.cuda_storage_type();
                let const_q = if *read_only { "const " } else { "" };
                let restrict_q = if role.allows_cuda_restrict(pdl_enabled) {
                    " __restrict__"
                } else {
                    ""
                };
                sig_params.push(format!("{const_q}{c_ty}*{restrict_q} {name}"));
            }
            TileParam::Scalar { name, encoding } => {
                let c_ty = match encoding {
                    QuantEncoding::I32 => "int",
                    other => other.cuda_storage_type(),
                };
                sig_params.push(format!("{c_ty} {name}"));
            }
        }
    }

    let cluster_attr = if is_sm89 {
        String::new()
    } else if let ReduceScope::Cluster { size } = sched.reduce_scope {
        if size > 8 {
            format!("SIPHON_CLUSTER16_DIMS({size}) ")
        } else {
            format!("SIPHON_CLUSTER_DIMS({size}) ")
        }
    } else {
        String::new()
    };
    let launch_bounds = if sched.occupancy.min_blocks_per_sm > 0 {
        format!(
            "__launch_bounds__({}, {})",
            threads, sched.occupancy.min_blocks_per_sm
        )
    } else {
        format!("__launch_bounds__({threads})")
    };

    let _ = writeln!(
        out,
        "\nextern \"C\" __global__ {cluster_attr}{launch_bounds}\nvoid {sym}(\n    {}\n) {{",
        sig_params.join(",\n    ")
    );
    let _ = writeln!(out, "    constexpr int kThreads = {threads};");
    let _ = writeln!(out, "    (void)kThreads;");
    let _ = writeln!(out, "    const int tid = static_cast<int>(threadIdx.x);");

    if tile_encs.contains(&QuantEncoding::Bf16) {
        let _ = writeln!(
            out,
            "    auto pack_bf16x2 = [](float lo, float hi) -> uint32_t {{\n\
             \x20       const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);\n\
             \x20       return *reinterpret_cast<const uint32_t*>(&p);\n\
             \x20   }};"
        );
    }
    if tile_encs.contains(&QuantEncoding::F16) {
        let _ = writeln!(
            out,
            "    auto pack_f16x2 = [](float lo, float hi) -> uint32_t {{\n\
             \x20       const __half2 h = __floats2half2_rn(lo, hi);\n\
             \x20       return *reinterpret_cast<const uint32_t*>(&h);\n\
             \x20   }};"
        );
    }

    let is_warp_domain = matches!(spec.domain, TileDomain::WarpRowParallel { .. });
    if has_reduce && warps > 1 && !is_warp_domain {
        let _ = writeln!(out, "    constexpr int kWarps = {warps};");
        let _ = writeln!(out, "    __shared__ float tile_smem[kWarps];");
        let _ = writeln!(out, "    const int warp = tid >> 5;");
        let _ = writeln!(out, "    const int lane = tid & 31;");
    }

    let mut ctx = CudaLowerCtx {
        spec,
        sched,
        kinds: &kinds,
        threads: threads as usize,
        warps: warps as usize,
        is_warp_domain,
        is_element_domain: matches!(spec.domain, TileDomain::ElementParallel { .. }),
        allow_grid_y_cols: matches!(spec.domain, TileDomain::RowParallel { .. })
            && !spec.has_reduction(),
        pdl_enabled,
        pdl_waited: false,
        emit_trigger,
        need_trailing_barrier,
        base_cse: BTreeMap::new(),
    };

    match &spec.domain {
        TileDomain::RowParallel { rows, width } => {
            let _ = writeln!(out, "    const int row = static_cast<int>(blockIdx.x);");
            if !matches!(rows, IndexExpr::GridRows) {
                let rows_c = emit_index_expr(rows);
                let _ = writeln!(out, "    if (row >= static_cast<int>({rows_c})) return;");
            }
            ctx.emit_row_or_group_body(out, width, fast_vec);
        }
        TileDomain::WarpRowParallel { rows, width } => {
            let _ = writeln!(out, "    const int warp = tid >> 5;");
            let _ = writeln!(out, "    const int lane = tid & 31;");
            let _ = writeln!(
                out,
                "    const int row = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + warp;"
            );
            if !matches!(rows, IndexExpr::GridRows) {
                let rows_c = emit_index_expr(rows);
                let _ = writeln!(out, "    if (row >= static_cast<int>({rows_c})) return;");
            }
            ctx.emit_warp_row_body(out, width);
        }
        TileDomain::GroupRowParallel {
            rows,
            groups,
            group_width,
        } => {
            let _ = writeln!(out, "    const int row = static_cast<int>(blockIdx.x);");
            let _ = writeln!(out, "    const int group = static_cast<int>(blockIdx.y);");
            let check_rows = !matches!(rows, IndexExpr::GridRows);
            let check_groups = !matches!(groups, IndexExpr::GridGroups);
            match (check_rows, check_groups) {
                (true, true) => {
                    let rows_c = emit_index_expr(rows);
                    let groups_c = emit_index_expr(groups);
                    let _ = writeln!(
                        out,
                        "    if (row >= static_cast<int>({rows_c}) || group >= static_cast<int>({groups_c})) return;"
                    );
                }
                (true, false) => {
                    let rows_c = emit_index_expr(rows);
                    let _ = writeln!(out, "    if (row >= static_cast<int>({rows_c})) return;");
                }
                (false, true) => {
                    let groups_c = emit_index_expr(groups);
                    let _ = writeln!(
                        out,
                        "    if (group >= static_cast<int>({groups_c})) return;"
                    );
                }
                (false, false) => {}
            }
            ctx.emit_row_or_group_body(out, group_width, fast_vec);
        }
        TileDomain::ElementParallel { count } => {
            let count_c = emit_index_expr(count);
            let _ = writeln!(
                out,
                "    const int64_t _tile_total_elems = static_cast<int64_t>({count_c});"
            );
            ctx.emit_element_parallel_body(out, fast_vec);
        }
    }

    let _ = writeln!(out, "}}");
    spec.default_grid(threads)
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "Tracks independent domain, PDL state, and barrier emission flags during TileProgram CUDA lowering."
)]
struct CudaLowerCtx<'a> {
    spec: &'a TileProgramSpec,
    sched: &'a TileSchedule,
    kinds: &'a BTreeMap<String, ValueKind>,
    threads: usize,
    warps: usize,
    is_warp_domain: bool,
    is_element_domain: bool,
    allow_grid_y_cols: bool,
    pdl_enabled: bool,
    pdl_waited: bool,
    emit_trigger: bool,
    need_trailing_barrier: bool,
    base_cse: BTreeMap<String, String>,
}

/// A `Let` binding hoisted ahead of `pdl_wait()` on the single-pass fast path.
#[derive(Clone, Debug)]
struct HoistedPreload {
    stmt_idx: usize,
    name: String,
    buf: String,
    enc: QuantEncoding,
    is_tile: bool,
    base_or_idx: IndexExpr,
}

impl CudaLowerCtx<'_> {
    fn base_c(&self, base: &IndexExpr) -> String {
        if !base.uses_elem() && !base.uses_loop_var() && base.eval_const().is_none() {
            let raw = emit_index_expr_u64(base);
            if let Some(var) = self.base_cse.get(&raw) {
                return var.clone();
            }
            return raw;
        }
        emit_index_expr_u64(base)
    }

    fn emit_warp_row_body(&mut self, out: &mut String, width: &IndexExpr) {
        let width_c = emit_index_expr(width);
        let any_load_int = self
            .spec
            .all_tile_accesses()
            .iter()
            .any(|(_, b)| index_uses_load_int(b));
        if any_load_int && self.pdl_enabled && !self.pdl_waited {
            let _ = writeln!(out, "    siphon_dsl::pdl_wait();");
            self.pdl_waited = true;
        }
        if let Some(w_const) = width.eval_const().and_then(|v| usize::try_from(v).ok())
            && w_const > 0
            && w_const.is_multiple_of(32)
        {
            let items = w_const / 32;
            if matches!(items, 1 | 2 | 4 | 8)
                && (self.all_tile_bases_statically_aligned(i64::try_from(items).unwrap_or(1))
                    || (self.spec.has_fwht256() && items == 8))
            {
                let _ = writeln!(out, "    constexpr int kWidth = {w_const};");
                self.emit_single_pass_block(
                    out,
                    "    ",
                    items,
                    "lane",
                    "static_cast<float>(kWidth)",
                );
                return;
            }
        }
        let _ = writeln!(
            out,
            "    const int width_val = static_cast<int>({width_c});"
        );
        if self.spec.has_reduction() {
            let _ = writeln!(
                out,
                "    const float width_f = static_cast<float>(width_val);"
            );
        }
        self.emit_general_loop_path(out, "    ", 1);
    }

    fn emit_row_or_group_body(&mut self, out: &mut String, width: &IndexExpr, fast_vec: usize) {
        let width_c = emit_index_expr(width);
        let any_load_int = self
            .spec
            .all_tile_accesses()
            .iter()
            .any(|(_, b)| index_uses_load_int(b));
        if any_load_int && self.pdl_enabled && !self.pdl_waited {
            let _ = writeln!(out, "    siphon_dsl::pdl_wait();");
            self.pdl_waited = true;
        }

        // Check if width is statically known and evenly divisible by threads with clean register count.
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
                if self.allow_grid_y_cols {
                    let _ = writeln!(out, "    if (gridDim.y == 1 && blockDim.x == kThreads) {{");
                    self.emit_single_pass_block(
                        out,
                        "        ",
                        items,
                        "tid",
                        "static_cast<float>(kWidth)",
                    );
                    let _ = writeln!(out, "        return;");
                    let _ = writeln!(out, "    }}");
                } else {
                    self.emit_single_pass_block(
                        out,
                        "    ",
                        items,
                        "tid",
                        "static_cast<float>(kWidth)",
                    );
                    return;
                }
            }
        }

        let _ = writeln!(
            out,
            "    const int width_val = static_cast<int>({width_c});"
        );
        if self.spec.has_reduction() {
            let _ = writeln!(
                out,
                "    const float width_f = static_cast<float>(width_val);"
            );
        }

        // CSE loop-invariant non-constant tile base expressions once in unsigned `uint64_t`
        // so expensive `%` modulos (e.g. `(group * hidden) % weight_len`) execute at most once.
        for (_, base) in self.spec.all_tile_accesses() {
            if !base.uses_elem() && !base.uses_loop_var() && base.eval_const().is_none() {
                let raw = emit_index_expr_u64(base);
                if !self.base_cse.contains_key(&raw) {
                    let var_name = format!("_base_{}", self.base_cse.len());
                    let _ = writeln!(out, "    const uint64_t {var_name} = {raw};");
                    self.base_cse.insert(raw, var_name);
                }
            }
        }

        let eff_fast_vec = if self.spec.has_elem_dependent_scalar_ops() {
            1
        } else {
            fast_vec
        };
        let align_cond = self.runtime_alignment_check(eff_fast_vec);
        let fast_width = self.threads * eff_fast_vec;

        // 1. Zero-overhead single-pass register-resident fast path (`width == kThreads * fast_vec`).
        if eff_fast_vec > 1 {
            let grid_guard = if self.allow_grid_y_cols {
                " && gridDim.y == 1 && blockDim.x == kThreads"
            } else {
                ""
            };
            let _ = writeln!(
                out,
                "    if (width_val == {fast_width}{grid_guard} && ({align_cond})) {{"
            );
            self.emit_single_pass_block(out, "        ", eff_fast_vec, "tid", "width_f");
            let _ = writeln!(out, "        return;");
            let _ = writeln!(out, "    }}");

            // 2. General vectorized loop path (`width % fast_vec == 0` and all tile bases aligned).
            let _ = writeln!(
                out,
                "    if ((width_val & {}) == 0 && ({align_cond})) {{",
                eff_fast_vec - 1
            );
            self.emit_general_loop_path(out, "        ", eff_fast_vec);
            let _ = writeln!(out, "        return;");
            let _ = writeln!(out, "    }}");
        }

        // 3. Scalar fallback path for arbitrary unaligned widths/bases.
        self.emit_general_loop_path(out, "    ", 1);
    }

    fn emit_element_parallel_body(&self, out: &mut String, fast_vec: usize) {
        if self.pdl_enabled && !self.pdl_waited {
            let _ = writeln!(out, "    siphon_dsl::pdl_wait();");
        }
        if self.emit_trigger && matches!(self.sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
        let effective_vec =
            if self.spec.has_elem_dependent_scalar_ops() || !self.spec.has_tile_ops() {
                1
            } else {
                fast_vec
            };
        let align_cond = self.runtime_alignment_check(effective_vec);
        if effective_vec > 1 {
            let _ = writeln!(
                out,
                "    if ((_tile_total_elems & {}) == 0 && ({align_cond})) {{",
                effective_vec - 1
            );
            let _ = writeln!(
                out,
                "        const int64_t _tile_vec_n = _tile_total_elems / {effective_vec};"
            );
            let _ = writeln!(
                out,
                "        const int64_t _tile_stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);"
            );
            let _ = writeln!(
                out,
                "        for (int64_t _vi = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + tid; _vi < _tile_vec_n; _vi += _tile_stride) {{"
            );
            let mut red_id = 0usize;
            for stmt in &self.spec.stmts {
                self.emit_single_stmt(
                    out,
                    "            ",
                    stmt,
                    effective_vec,
                    "_vi",
                    "1.0f",
                    &mut red_id,
                );
            }
            let _ = writeln!(out, "        }}");
            if self.emit_trigger
                && matches!(
                    self.sched.pdl.trigger,
                    PdlTrigger::BeforeEpilogue | PdlTrigger::AfterStore
                )
            {
                let _ = writeln!(out, "        siphon_dsl::pdl_trigger();");
            }
            let _ = writeln!(out, "        return;");
            let _ = writeln!(out, "    }}");
        }

        let _ = writeln!(
            out,
            "    const int64_t _tile_stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);"
        );
        let _ = writeln!(
            out,
            "    for (int64_t _e = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + tid; _e < _tile_total_elems; _e += _tile_stride) {{"
        );
        let mut red_id = 0usize;
        for stmt in &self.spec.stmts {
            self.emit_single_stmt(out, "        ", stmt, 1, "_e", "1.0f", &mut red_id);
        }
        let _ = writeln!(out, "    }}");
        if self.emit_trigger
            && matches!(
                self.sched.pdl.trigger,
                PdlTrigger::BeforeEpilogue | PdlTrigger::AfterStore
            )
        {
            let _ = writeln!(out, "    siphon_dsl::pdl_trigger();");
        }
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
            if base.uses_elem() || base.uses_loop_var() {
                // If base uses a loop var (e.g. `(row * 4 + s) * hidden`), check alignment via
                // setting loop var = 1 (sufficient when multiplied by `hidden` which is checked by width)
                // or check with loop var = 0 and 1.
                if base.uses_elem() {
                    return "false".to_owned();
                }
                let expr_s = emit_index_expr_with_loop_const(base, 1);
                if seen.insert(expr_s.clone()) {
                    checks.push(format!("((static_cast<int64_t>({expr_s}) & {mask}) == 0)"));
                }
                let expr_z = emit_index_expr_with_loop_const(base, 0);
                if seen.insert(expr_z.clone()) {
                    checks.push(format!("((static_cast<int64_t>({expr_z}) & {mask}) == 0)"));
                }
            } else if !base.is_statically_aligned(i64::try_from(align).unwrap_or(1)) {
                let expr_s = self.base_c(base);
                if seen.insert(expr_s.clone()) {
                    checks.push(format!("(({expr_s} & {mask}ULL) == 0ULL)"));
                }
            }
        }
        if checks.is_empty() {
            "true".to_owned()
        } else {
            checks.join(" && ")
        }
    }

    /// Identifies top-level immutable `Let` bindings that load solely from `ArgRole::ReadOnlyWeight`
    /// buffers and can be hoisted before `pdl_wait()` (or ahead of block reductions on single-pass paths).
    fn find_hoistable_preloads(&self) -> Vec<HoistedPreload> {
        let hoist_for_pdl = self.pdl_enabled && self.sched.pdl.wait_after_preload;
        let hoist_for_latency = !self.pdl_enabled && self.spec.has_reduction();
        if !(hoist_for_pdl || hoist_for_latency) {
            return Vec::new();
        }
        let mut preloads = Vec::new();
        for (idx, stmt) in self.spec.stmts.iter().enumerate() {
            let TileStmt::Let {
                name,
                mutable: false,
                expr,
            } = stmt
            else {
                continue;
            };
            match expr {
                TileExpr::LoadTile { buf, base }
                    if !base.uses_elem() && !base.uses_loop_var() && !index_uses_load_int(base) =>
                {
                    if let Some((ArgRole::ReadOnlyWeight, enc, _, _)) = self.spec.buffer_param(buf)
                    {
                        preloads.push(HoistedPreload {
                            stmt_idx: idx,
                            name: name.clone(),
                            buf: buf.clone(),
                            enc,
                            is_tile: true,
                            base_or_idx: base.clone(),
                        });
                    }
                }
                TileExpr::LoadScalar { buf, index }
                    if !index.uses_elem()
                        && !index.uses_loop_var()
                        && !index_uses_load_int(index) =>
                {
                    if let Some((ArgRole::ReadOnlyWeight, enc, _, _)) = self.spec.buffer_param(buf)
                    {
                        preloads.push(HoistedPreload {
                            stmt_idx: idx,
                            name: name.clone(),
                            buf: buf.clone(),
                            enc,
                            is_tile: false,
                            base_or_idx: index.clone(),
                        });
                    }
                }
                _ => {}
            }
        }
        preloads
    }

    /// Emits the zero-overhead single-pass register-resident path for `vec_elems` items/thread.
    #[expect(
        clippy::too_many_lines,
        reason = "Coordinates hoisted ReadOnlyWeight preloads, +r PDL anchors, lazy unpack, and statement emission."
    )]
    fn emit_single_pass_block(
        &self,
        out: &mut String,
        indent: &str,
        vec_elems: usize,
        vec_idx_expr: &str,
        width_f_expr: &str,
    ) {
        let preloads = self.find_hoistable_preloads();
        let mut hoisted_indices = BTreeSet::new();
        let mut lazy_packed_weights: BTreeMap<String, (QuantEncoding, usize)> = BTreeMap::new();
        let mut anchor_operands: Vec<String> = Vec::new();

        // 1. Emit hoisted ReadOnlyWeight preloads BEFORE pdl_wait().
        for p in &preloads {
            hoisted_indices.insert(p.stmt_idx);
            let base_c = self.base_c(&p.base_or_idx);
            if p.is_tile {
                if p.enc == QuantEncoding::Bf16 && vec_elems == 8 {
                    let _ = writeln!(
                        out,
                        "{indent}uint4 {}_raw = siphon_dsl::load_weight_ca(reinterpret_cast<const uint4*>({} + {base_c}) + {vec_idx_expr});",
                        p.name, p.buf
                    );
                    anchor_operands.push(format!(
                        "\"+r\"({0}_raw.x), \"+r\"({0}_raw.y), \"+r\"({0}_raw.z), \"+r\"({0}_raw.w)",
                        p.name
                    ));
                    lazy_packed_weights.insert(p.name.clone(), (p.enc, vec_elems));
                } else if p.enc == QuantEncoding::Bf16 && vec_elems == 4 {
                    let _ = writeln!(
                        out,
                        "{indent}uint2 {}_raw = siphon_dsl::load_global_ca_u2(reinterpret_cast<const uint2*>({} + {base_c}) + {vec_idx_expr});",
                        p.name, p.buf
                    );
                    anchor_operands.push(format!("\"+r\"({0}_raw.x), \"+r\"({0}_raw.y)", p.name));
                    lazy_packed_weights.insert(p.name.clone(), (p.enc, vec_elems));
                } else {
                    self.emit_load_tile(
                        out,
                        indent,
                        &p.name,
                        &p.buf,
                        p.enc,
                        &base_c,
                        vec_elems,
                        vec_idx_expr,
                    );
                    anchor_operands.push(format!("\"+f\"({}[0])", p.name));
                }
            } else {
                let load_expr = emit_scalar_load_expr(&p.buf, p.enc, &base_c);
                let _ = writeln!(out, "{indent}float {} = {load_expr};", p.name);
                anchor_operands.push(format!("\"+f\"({})", p.name));
            }
        }

        if self.pdl_enabled && !anchor_operands.is_empty() {
            let _ = writeln!(
                out,
                "{indent}asm volatile(\"\" : {} : : \"memory\");",
                anchor_operands.join(", ")
            );
        }

        // 2. Emit pdl_wait() immediately after preloads (before any mutable access).
        if self.pdl_enabled && !self.pdl_waited {
            let _ = writeln!(out, "{indent}siphon_dsl::pdl_wait();");
        }
        if self.emit_trigger && matches!(self.sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
            let _ = writeln!(out, "{indent}siphon_dsl::pdl_trigger();");
        }

        // Find index of last top-level Store for BeforeEpilogue / AfterStore trigger placement.
        let last_store_idx = self.spec.stmts.iter().rposition(|s| {
            matches!(
                s,
                TileStmt::Store { .. }
                    | TileStmt::StoreScalar { .. }
                    | TileStmt::StoreInt { .. }
                    | TileStmt::StorePtrInt { .. }
                    | TileStmt::StorePtrTile { .. }
                    | TileStmt::If { .. }
                    | TileStmt::Once { .. }
            )
        });

        let mut red_id = 0usize;
        let mut unpacked_weights = BTreeSet::new();
        for (idx, stmt) in self.spec.stmts.iter().enumerate() {
            if hoisted_indices.contains(&idx) {
                continue;
            }
            // Lazily unpack any hoisted packed weight right before the first statement that uses it.
            let mut used = BTreeSet::new();
            collect_stmt_vars(stmt, &mut used);
            for var_name in &used {
                if let Some(&(enc, ve)) = lazy_packed_weights.get(var_name)
                    && unpacked_weights.insert(var_name.clone())
                {
                    emit_unpack_packed_bf16(out, indent, var_name, enc, ve);
                }
            }

            if self.emit_trigger
                && matches!(self.sched.pdl.trigger, PdlTrigger::BeforeEpilogue)
                && Some(idx) == last_store_idx
            {
                let _ = writeln!(out, "{indent}siphon_dsl::pdl_trigger();");
            }

            self.emit_single_stmt(
                out,
                indent,
                stmt,
                vec_elems,
                vec_idx_expr,
                width_f_expr,
                &mut red_id,
            );

            if self.emit_trigger
                && matches!(self.sched.pdl.trigger, PdlTrigger::AfterStore)
                && Some(idx) == last_store_idx
            {
                let _ = writeln!(out, "{indent}siphon_dsl::pdl_trigger();");
            }
        }
    }

    /// Emits the general arbitrary-width loop path (`vec_elems == 8/4` or `1`).
    /// Splits around `Reduce`/`Mean` into multi-pass loops with zero stack spills.
    #[expect(
        clippy::too_many_lines,
        reason = "Handles phase splitting across reductions with Rule 1 (reload stored buffer) and Rule 2 (rematerialize) for arbitrary dynamic widths."
    )]
    fn emit_general_loop_path(&self, out: &mut String, indent: &str, vec_elems: usize) {
        if self.pdl_enabled && !self.pdl_waited {
            let _ = writeln!(out, "{indent}siphon_dsl::pdl_wait();");
        }
        if self.emit_trigger && matches!(self.sched.pdl.trigger, PdlTrigger::EarlyStage(_)) {
            let _ = writeln!(out, "{indent}siphon_dsl::pdl_trigger();");
        }

        let loop_limit = if vec_elems > 1 {
            let _ = writeln!(out, "{indent}const int _vec_n = width_val / {vec_elems};");
            "_vec_n"
        } else {
            "width_val"
        };
        let iter_var = if vec_elems > 1 { "_vi" } else { "_e" };
        let (loop_init, loop_step) = if self.is_warp_domain {
            ("lane".to_owned(), "32".to_owned())
        } else if self.allow_grid_y_cols {
            (
                "static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) + tid".to_owned(),
                "static_cast<int>(gridDim.y) * static_cast<int>(blockDim.x)".to_owned(),
            )
        } else {
            ("tid".to_owned(), "kThreads".to_owned())
        };

        // Split top-level statements into segments ending at each statement containing a reduction.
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

        // Track cross-segment definitions for Rule 1 (reload from stored buffer) & Rule 2 (rematerialize).
        // `stored_var_source[var_name] = (buf_name, base_expr)` when `Store(buf, base, Var(var_name), Assign)` ran.
        let mut stored_var_source: BTreeMap<String, (String, IndexExpr)> = BTreeMap::new();
        let mut mutated_buffers: BTreeSet<String> = BTreeSet::new();
        let mut prior_defs: Vec<&TileStmt> = Vec::new();
        let mut scalar_vars_defined: BTreeSet<String> = BTreeSet::new();
        let mut red_id = 0usize;

        for (seg_idx, &(seg_start, seg_end, ends_with_red)) in segments.iter().enumerate() {
            let is_last_seg = seg_idx + 1 == segments.len();
            if ends_with_red {
                let red_stmt = &self.spec.stmts[seg_end];
                let pre_stmts = &self.spec.stmts[seg_start..seg_end];

                // Extract reductions from `red_stmt`.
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
                    | TileStmt::ForUnroll { .. } => {
                        // Fallback: run directly inside single-pass style if a reduction is in control flow.
                        TileExpr::ConstF32(0.0)
                    }
                };

                // Declare accumulators before the loop.
                for ex in &extracted {
                    let init = reduce_identity(ex.kind);
                    let _ = writeln!(out, "{indent}float _acc_{} = {init};", ex.id);
                }

                // Determine which statements in `pre_stmts` are needed for this segment (stores + vars used by stores or reductions).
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
                // Propagate backwards through `pre_stmts`.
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
                // so they are computed once per CTA and remain in scope across subsequent segments.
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

                let _ = writeln!(
                    out,
                    "{indent}for (int {iter_var} = {loop_init}; {iter_var} < {loop_limit}; {iter_var} += {loop_step}) {{"
                );
                let inner_ind = format!("{indent}    ");
                // Rematerialize any tile variables from prior segments needed here.
                let mut emitted_here = scalar_vars_defined.clone();
                self.emit_rematerialized_vars(
                    out,
                    &inner_ind,
                    &needed_vars,
                    &emitted_here,
                    &stored_var_source,
                    &mutated_buffers,
                    &prior_defs,
                    vec_elems,
                    iter_var,
                );
                for v in &needed_vars {
                    emitted_here.insert(v.clone());
                }

                // Emit needed pre_stmts in this loop.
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

                // Accumulate reductions inside the loop.
                for ex in &extracted {
                    self.emit_reduce_accum(out, &inner_ind, ex, vec_elems, iter_var);
                }
                let _ = writeln!(out, "{indent}}}");

                // Update stored_var_source & mutated_buffers from pre_stmts.
                for st in pre_stmts {
                    if let TileStmt::Store {
                        buf,
                        base,
                        value,
                        op,
                    } = st
                    {
                        mutated_buffers.insert(buf.clone());
                        // Invalidate any previous stored_var_source pointing to `buf`.
                        stored_var_source.retain(|_, (b, _)| b != buf);
                        if *op == TileStoreOp::Assign
                            && let TileExpr::Var(vname) = value
                        {
                            stored_var_source.insert(vname.clone(), (buf.clone(), base.clone()));
                        }
                    }
                    prior_defs.push(st);
                }

                // Finish block reductions after the loop.
                for ex in &extracted {
                    self.emit_reduce_finalize(out, indent, ex, "width_f");
                }

                // Emit the reduction statement's outer binding (scalar).
                if let TileStmt::Let { name, mutable, .. } = red_stmt {
                    let const_q = if *mutable { "" } else { "const " };
                    let rhs_c = self.emit_scalar_expr(&rewritten_red_expr);
                    let _ = writeln!(out, "{indent}{const_q}float {name} = {rhs_c};");
                    scalar_vars_defined.insert(name.clone());
                } else if let TileStmt::Assign { name, op, .. } = red_stmt {
                    let rhs_c = self.emit_scalar_expr(&rewritten_red_expr);
                    match op {
                        TileStoreOp::Assign => {
                            let _ = writeln!(out, "{indent}{name} = {rhs_c};");
                        }
                        TileStoreOp::AddAssign => {
                            let _ = writeln!(out, "{indent}{name} += {rhs_c};");
                        }
                    }
                } else if let TileStmt::StoreScalar { buf, index, op, .. } = red_stmt {
                    self.emit_store_scalar_stmt(
                        out,
                        indent,
                        buf,
                        index,
                        &rewritten_red_expr,
                        *op,
                        1,
                        "tid",
                    );
                }
            } else {
                // Final (or only) reduction-free segment.
                let seg_stmts = &self.spec.stmts[seg_start..seg_end];
                let mut needed_vars = BTreeSet::new();
                for st in seg_stmts {
                    collect_stmt_vars(st, &mut needed_vars);
                }
                // Remove variables defined inside `seg_stmts` themselves.
                for st in seg_stmts {
                    if let TileStmt::Let { name, .. } = st {
                        needed_vars.remove(name);
                    }
                }

                if is_last_seg
                    && self.emit_trigger
                    && matches!(self.sched.pdl.trigger, PdlTrigger::BeforeEpilogue)
                {
                    let _ = writeln!(out, "{indent}siphon_dsl::pdl_trigger();");
                }

                let _ = writeln!(
                    out,
                    "{indent}for (int {iter_var} = {loop_init}; {iter_var} < {loop_limit}; {iter_var} += {loop_step}) {{"
                );
                let inner_ind = format!("{indent}    ");
                self.emit_rematerialized_vars(
                    out,
                    &inner_ind,
                    &needed_vars,
                    &scalar_vars_defined,
                    &stored_var_source,
                    &mutated_buffers,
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

                if is_last_seg
                    && self.emit_trigger
                    && matches!(self.sched.pdl.trigger, PdlTrigger::AfterStore)
                {
                    let _ = writeln!(out, "{indent}siphon_dsl::pdl_trigger();");
                }
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Rematerializes cross-reduction tile variables using Rule 1 (reload from stored buffer) or Rule 2 (recompute from non-mutated buffers)."
    )]
    fn emit_rematerialized_vars(
        &self,
        out: &mut String,
        indent: &str,
        needed_vars: &BTreeSet<String>,
        already_defined: &BTreeSet<String>,
        stored_var_source: &BTreeMap<String, (String, IndexExpr)>,
        mutated_buffers: &BTreeSet<String>,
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
        // Rule 1: variables stored verbatim into a buffer can be reloaded directly.
        let mut reload_from_buf: BTreeMap<String, (String, IndexExpr)> = BTreeMap::new();
        for v in to_resolve.clone() {
            if let Some((buf, base)) = stored_var_source.get(&v) {
                reload_from_buf.insert(v.clone(), (buf.clone(), base.clone()));
                to_resolve.remove(&v);
            }
        }

        // Rule 2: expand transitive dependencies in `prior_defs` for remaining `to_resolve` vars.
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
        // Remove already_defined and Rule-1 reloaded vars from recompute dependencies.
        for v in already_defined {
            need_recompute.remove(v);
        }
        for v in reload_from_buf.keys() {
            need_recompute.remove(v);
        }

        // Emit Rule 1 reloads first.
        for (vname, (buf, base)) in &reload_from_buf {
            if let Some((_, enc, _, _)) = self.spec.buffer_param(buf) {
                let base_c = self.base_c(base);
                self.emit_load_tile(
                    out,
                    indent,
                    vname,
                    buf,
                    enc,
                    &base_c,
                    vec_elems,
                    vec_idx_expr,
                );
            }
        }

        // Emit Rule 2 recomputations in original declaration order (skipping Stores).
        let mut dummy_red = 0usize;
        for st in prior_defs {
            match st {
                TileStmt::Let { name, expr, .. } if need_recompute.contains(name) => {
                    let mut read_bufs = BTreeSet::new();
                    expr.collect_read_buffers(&mut read_bufs);
                    let _ = mutated_buffers; // validated structurally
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
                TileStmt::Assign { name, .. } if need_recompute.contains(name) => {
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
        reason = "Emits Let, Assign, Store, and ForUnroll statements with full vectorization and reduction support."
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
                // First extract any Reduce/Mean subexpressions.
                let mut extracted = Vec::new();
                let rewritten = extract_reductions(expr, &mut extracted, red_id);
                for ex in &extracted {
                    let init = reduce_identity(ex.kind);
                    let _ = writeln!(out, "{indent}float _acc_{} = {init};", ex.id);
                    self.emit_reduce_accum(out, indent, ex, vec_elems, vec_idx_expr);
                    self.emit_reduce_finalize(out, indent, ex, width_f_expr);
                }

                let vkind = self.kinds.get(name).copied().unwrap_or(ValueKind::Scalar);
                match (&rewritten, vkind) {
                    (TileExpr::LoadTile { buf, base }, ValueKind::Tile) => {
                        if let Some((_, enc, _, _)) = self.spec.buffer_param(buf) {
                            let base_c = self.base_c(base);
                            self.emit_load_tile(
                                out,
                                indent,
                                name,
                                buf,
                                enc,
                                &base_c,
                                vec_elems,
                                vec_idx_expr,
                            );
                        }
                    }
                    (
                        TileExpr::LoadPtrTile {
                            ptr,
                            encoding,
                            base,
                        },
                        ValueKind::Tile,
                    ) => {
                        let ptr_c = emit_index_expr_with_elem(ptr, vec_idx_expr);
                        let buf_expr = format!(
                            "reinterpret_cast<const {}*>(static_cast<uintptr_t>({ptr_c}))",
                            encoding.cuda_storage_type()
                        );
                        let base_c = self.base_c(base);
                        self.emit_load_tile(
                            out,
                            indent,
                            name,
                            &buf_expr,
                            *encoding,
                            &base_c,
                            vec_elems,
                            vec_idx_expr,
                        );
                    }
                    (
                        TileExpr::LoadScalar {
                            buf,
                            index: IndexExpr::Mod(a, b),
                        },
                        ValueKind::Tile,
                    ) if vec_elems > 1
                        && matches!(a.as_ref(), IndexExpr::Elem)
                        && !b.uses_elem() =>
                    {
                        if let Some((_, enc, _, _)) = self.spec.buffer_param(buf) {
                            let div_c = emit_index_expr_u64(b);
                            let inner_ind = format!("{indent}    ");
                            let tmp = format!("_{name}_v");
                            let _ = writeln!(out, "{indent}float {name}[{vec_elems}];");
                            let _ = writeln!(out, "{indent}{{");
                            let _ = writeln!(out, "{inner_ind}const uint64_t _div = {div_c};");
                            let _ = writeln!(
                                out,
                                "{inner_ind}if ((_div & {}ull) == 0ull) {{",
                                vec_elems - 1
                            );
                            let _ = writeln!(
                                out,
                                "{inner_ind}    const uint64_t _mod_base = (static_cast<uint64_t>({vec_idx_expr}) * {vec_elems}ull) % _div;"
                            );
                            self.emit_load_tile(
                                out,
                                &format!("{inner_ind}    "),
                                &tmp,
                                buf,
                                enc,
                                "_mod_base",
                                vec_elems,
                                "0",
                            );
                            let _ = writeln!(out, "{inner_ind}    #pragma unroll");
                            let _ = writeln!(
                                out,
                                "{inner_ind}    for (int _j = 0; _j < {vec_elems}; ++_j) {name}[_j] = {tmp}[_j];"
                            );
                            let _ = writeln!(out, "{inner_ind}}} else {{");
                            let _ = writeln!(out, "{inner_ind}    #pragma unroll");
                            let _ = writeln!(
                                out,
                                "{inner_ind}    for (int _j = 0; _j < {vec_elems}; ++_j) {{"
                            );
                            let val_c =
                                self.emit_elem_expr(&rewritten, "_j", vec_elems, vec_idx_expr);
                            let _ = writeln!(out, "{inner_ind}        {name}[_j] = {val_c};");
                            let _ = writeln!(out, "{inner_ind}    }}");
                            let _ = writeln!(out, "{inner_ind}}}");
                            let _ = writeln!(out, "{indent}}}");
                        }
                    }
                    (
                        TileExpr::LoadScalarOpt {
                            buf,
                            index: IndexExpr::Mod(a, b),
                            default,
                        },
                        ValueKind::Tile,
                    ) if vec_elems > 1
                        && matches!(a.as_ref(), IndexExpr::Elem)
                        && !b.uses_elem() =>
                    {
                        if let Some((_, enc, _, _)) = self.spec.buffer_param(buf) {
                            let div_c = emit_index_expr_u64(b);
                            let inner_ind = format!("{indent}    ");
                            let tmp = format!("_{name}_v");
                            let _ = writeln!(out, "{indent}float {name}[{vec_elems}];");
                            let _ = writeln!(out, "{indent}if ({buf} != nullptr) {{");
                            let _ = writeln!(out, "{inner_ind}const uint64_t _div = {div_c};");
                            let _ = writeln!(
                                out,
                                "{inner_ind}if ((_div & {}ull) == 0ull) {{",
                                vec_elems - 1
                            );
                            let _ = writeln!(
                                out,
                                "{inner_ind}    const uint64_t _mod_base = (static_cast<uint64_t>({vec_idx_expr}) * {vec_elems}ull) % _div;"
                            );
                            self.emit_load_tile(
                                out,
                                &format!("{inner_ind}    "),
                                &tmp,
                                buf,
                                enc,
                                "_mod_base",
                                vec_elems,
                                "0",
                            );
                            let _ = writeln!(out, "{inner_ind}    #pragma unroll");
                            let _ = writeln!(
                                out,
                                "{inner_ind}    for (int _j = 0; _j < {vec_elems}; ++_j) {name}[_j] = {tmp}[_j];"
                            );
                            let _ = writeln!(out, "{inner_ind}}} else {{");
                            let _ = writeln!(out, "{inner_ind}    #pragma unroll");
                            let _ = writeln!(
                                out,
                                "{inner_ind}    for (int _j = 0; _j < {vec_elems}; ++_j) {{"
                            );
                            let val_c =
                                self.emit_elem_expr(&rewritten, "_j", vec_elems, vec_idx_expr);
                            let _ = writeln!(out, "{inner_ind}        {name}[_j] = {val_c};");
                            let _ = writeln!(out, "{inner_ind}    }}");
                            let _ = writeln!(out, "{inner_ind}}}");
                            let _ = writeln!(out, "{indent}}} else {{");
                            let _ = writeln!(out, "{inner_ind}#pragma unroll");
                            let _ = writeln!(
                                out,
                                "{inner_ind}for (int _j = 0; _j < {vec_elems}; ++_j) {{"
                            );
                            let def_c = self.emit_elem_expr(default, "_j", vec_elems, vec_idx_expr);
                            let _ = writeln!(out, "{inner_ind}    {name}[_j] = {def_c};");
                            let _ = writeln!(out, "{inner_ind}}}");
                            let _ = writeln!(out, "{indent}}}");
                        }
                    }
                    (
                        TileExpr::LoadScalar {
                            buf,
                            index: IndexExpr::Div(a, b),
                        },
                        ValueKind::Tile,
                    ) if vec_elems > 1
                        && matches!(a.as_ref(), IndexExpr::Elem)
                        && !b.uses_elem() =>
                    {
                        if let Some((_, enc, _, _)) = self.spec.buffer_param(buf) {
                            let div_c = emit_index_expr_u64(b);
                            let inner_ind = format!("{indent}    ");
                            let load_one = emit_scalar_load_expr(
                                buf,
                                enc,
                                &format!(
                                    "(static_cast<uint64_t>({vec_idx_expr}) * {vec_elems}ull) / _div"
                                ),
                            );
                            let _ = writeln!(out, "{indent}float {name}[{vec_elems}];");
                            let _ = writeln!(out, "{indent}{{");
                            let _ = writeln!(out, "{inner_ind}const uint64_t _div = {div_c};");
                            let _ = writeln!(
                                out,
                                "{inner_ind}if ((_div & {}ull) == 0ull) {{",
                                vec_elems - 1
                            );
                            let _ = writeln!(out, "{inner_ind}    const float _v = {load_one};");
                            let _ = writeln!(out, "{inner_ind}    #pragma unroll");
                            let _ = writeln!(
                                out,
                                "{inner_ind}    for (int _j = 0; _j < {vec_elems}; ++_j) {name}[_j] = _v;"
                            );
                            let _ = writeln!(out, "{inner_ind}}} else {{");
                            let _ = writeln!(out, "{inner_ind}    #pragma unroll");
                            let _ = writeln!(
                                out,
                                "{inner_ind}    for (int _j = 0; _j < {vec_elems}; ++_j) {{"
                            );
                            let val_c =
                                self.emit_elem_expr(&rewritten, "_j", vec_elems, vec_idx_expr);
                            let _ = writeln!(out, "{inner_ind}        {name}[_j] = {val_c};");
                            let _ = writeln!(out, "{inner_ind}    }}");
                            let _ = writeln!(out, "{inner_ind}}}");
                            let _ = writeln!(out, "{indent}}}");
                        }
                    }
                    (TileExpr::Fwht256(inner), ValueKind::Tile) => {
                        let _ = writeln!(out, "{indent}float {name}[{vec_elems}];");
                        if vec_elems == 1 {
                            let val_c = self.emit_elem_expr(inner, "0", vec_elems, vec_idx_expr);
                            let _ = writeln!(out, "{indent}{name}[0] = {val_c};");
                        } else {
                            let _ = writeln!(out, "{indent}#pragma unroll");
                            let _ = writeln!(
                                out,
                                "{indent}for (int _j = 0; _j < {vec_elems}; ++_j) {{"
                            );
                            let val_c = self.emit_elem_expr(inner, "_j", vec_elems, vec_idx_expr);
                            let _ = writeln!(out, "{indent}    {name}[_j] = {val_c};");
                            let _ = writeln!(out, "{indent}}}");
                        }
                        if vec_elems == 8 {
                            let _ = writeln!(
                                out,
                                "{indent}{{\n\
                                 {indent}    const uint32_t _fw_lane = static_cast<uint32_t>(tid) & 31u;\n\
                                 {indent}    #pragma unroll\n\
                                 {indent}    for (int _i = 0; _i < 8; _i += 2) {{\n\
                                 {indent}        const float _a = {name}[_i], _b = {name}[_i + 1];\n\
                                 {indent}        {name}[_i] = _a + _b; {name}[_i + 1] = _a - _b;\n\
                                 {indent}    }}\n\
                                 {indent}    #pragma unroll\n\
                                 {indent}    for (int _i = 0; _i < 8; _i += 4) {{\n\
                                 {indent}        const float _a0 = {name}[_i], _a1 = {name}[_i + 1];\n\
                                 {indent}        const float _b0 = {name}[_i + 2], _b1 = {name}[_i + 3];\n\
                                 {indent}        {name}[_i] = _a0 + _b0; {name}[_i + 1] = _a1 + _b1;\n\
                                 {indent}        {name}[_i + 2] = _a0 - _b0; {name}[_i + 3] = _a1 - _b1;\n\
                                 {indent}    }}\n\
                                 {indent}    #pragma unroll\n\
                                 {indent}    for (int _i = 0; _i < 4; ++_i) {{\n\
                                 {indent}        const float _a = {name}[_i], _b = {name}[_i + 4];\n\
                                 {indent}        {name}[_i] = _a + _b; {name}[_i + 4] = _a - _b;\n\
                                 {indent}    }}\n\
                                 {indent}    #pragma unroll\n\
                                 {indent}    for (uint32_t _bit = 1u; _bit <= 16u; _bit <<= 1u) {{\n\
                                 {indent}        const bool _lo = ((_fw_lane & _bit) == 0u);\n\
                                 {indent}        #pragma unroll\n\
                                 {indent}        for (int _i = 0; _i < 8; ++_i) {{\n\
                                 {indent}            const float _o = __shfl_xor_sync(0xffffffffu, {name}[_i], static_cast<int>(_bit));\n\
                                 {indent}            {name}[_i] = _lo ? ({name}[_i] + _o) : (_o - {name}[_i]);\n\
                                 {indent}        }}\n\
                                 {indent}    }}\n\
                                 {indent}    #pragma unroll\n\
                                 {indent}    for (int _i = 0; _i < 8; ++_i) {name}[_i] *= 0.0625f;\n\
                                 {indent}}}"
                            );
                        }
                    }
                    (_, ValueKind::Tile) => {
                        let _ = writeln!(out, "{indent}float {name}[{vec_elems}];");
                        if vec_elems == 1 {
                            let val_c =
                                self.emit_elem_expr(&rewritten, "0", vec_elems, vec_idx_expr);
                            let _ = writeln!(out, "{indent}{name}[0] = {val_c};");
                        } else {
                            let _ = writeln!(out, "{indent}#pragma unroll");
                            let _ = writeln!(
                                out,
                                "{indent}for (int _j = 0; _j < {vec_elems}; ++_j) {{"
                            );
                            let val_c =
                                self.emit_elem_expr(&rewritten, "_j", vec_elems, vec_idx_expr);
                            let _ = writeln!(out, "{indent}    {name}[_j] = {val_c};");
                            let _ = writeln!(out, "{indent}}}");
                        }
                    }
                    (_, ValueKind::Scalar) => {
                        let const_q = if *mutable { "" } else { "const " };
                        let val_c = self.emit_scalar_expr(&rewritten);
                        let _ = writeln!(out, "{indent}{const_q}float {name} = {val_c};");
                    }
                }
            }
            TileStmt::Assign { name, expr, op } => {
                let mut extracted = Vec::new();
                let rewritten = extract_reductions(expr, &mut extracted, red_id);
                for ex in &extracted {
                    let init = reduce_identity(ex.kind);
                    let _ = writeln!(out, "{indent}float _acc_{} = {init};", ex.id);
                    self.emit_reduce_accum(out, indent, ex, vec_elems, vec_idx_expr);
                    self.emit_reduce_finalize(out, indent, ex, width_f_expr);
                }

                let vkind = self.kinds.get(name).copied().unwrap_or(ValueKind::Scalar);
                if vkind == ValueKind::Tile {
                    if *op == TileStoreOp::AddAssign
                        && vec_elems > 1
                        && let TileExpr::LoadTile { buf, base } = &rewritten
                        && let Some((_, enc, _, _)) = self.spec.buffer_param(buf)
                        && matches!(enc, QuantEncoding::Bf16 | QuantEncoding::F32)
                    {
                        let base_c = self.base_c(base);
                        let _ = writeln!(out, "{indent}{{");
                        let ind = format!("{indent}    ");
                        match (enc, vec_elems) {
                            (QuantEncoding::Bf16, 8) => {
                                let _ = writeln!(
                                    out,
                                    "{ind}const uint4 _q = reinterpret_cast<const uint4*>({buf} + static_cast<uint64_t>({base_c}))[{vec_idx_expr}];"
                                );
                                let _ = writeln!(
                                    out,
                                    "{ind}{name}[0] += siphon_dsl::bf16_lo(_q.x); {name}[1] += siphon_dsl::bf16_hi(_q.x);"
                                );
                                let _ = writeln!(
                                    out,
                                    "{ind}{name}[2] += siphon_dsl::bf16_lo(_q.y); {name}[3] += siphon_dsl::bf16_hi(_q.y);"
                                );
                                let _ = writeln!(
                                    out,
                                    "{ind}{name}[4] += siphon_dsl::bf16_lo(_q.z); {name}[5] += siphon_dsl::bf16_hi(_q.z);"
                                );
                                let _ = writeln!(
                                    out,
                                    "{ind}{name}[6] += siphon_dsl::bf16_lo(_q.w); {name}[7] += siphon_dsl::bf16_hi(_q.w);"
                                );
                            }
                            (QuantEncoding::Bf16, 4) => {
                                let _ = writeln!(
                                    out,
                                    "{ind}const uint2 _q = reinterpret_cast<const uint2*>({buf} + static_cast<uint64_t>({base_c}))[{vec_idx_expr}];"
                                );
                                let _ = writeln!(
                                    out,
                                    "{ind}{name}[0] += siphon_dsl::bf16_lo(_q.x); {name}[1] += siphon_dsl::bf16_hi(_q.x);"
                                );
                                let _ = writeln!(
                                    out,
                                    "{ind}{name}[2] += siphon_dsl::bf16_lo(_q.y); {name}[3] += siphon_dsl::bf16_hi(_q.y);"
                                );
                            }
                            (QuantEncoding::F32, 4) => {
                                let _ = writeln!(
                                    out,
                                    "{ind}const float4 _q = reinterpret_cast<const float4*>({buf} + static_cast<uint64_t>({base_c}))[{vec_idx_expr}];"
                                );
                                let _ = writeln!(
                                    out,
                                    "{ind}{name}[0] += _q.x; {name}[1] += _q.y; {name}[2] += _q.z; {name}[3] += _q.w;"
                                );
                            }
                            _ => {
                                let _ = writeln!(out, "{ind}#pragma unroll");
                                let _ = writeln!(
                                    out,
                                    "{ind}for (int _j = 0; _j < {vec_elems}; ++_j) {{"
                                );
                                let rhs_c =
                                    self.emit_elem_expr(&rewritten, "_j", vec_elems, vec_idx_expr);
                                let _ = writeln!(out, "{ind}    {name}[_j] += {rhs_c};");
                                let _ = writeln!(out, "{ind}}}");
                            }
                        }
                        let _ = writeln!(out, "{indent}}}");
                    } else if *op == TileStoreOp::Assign
                        && vec_elems > 1
                        && let TileExpr::LoadTile { buf, base } = &rewritten
                        && let Some((_, enc, _, _)) = self.spec.buffer_param(buf)
                        && matches!(enc, QuantEncoding::Bf16 | QuantEncoding::F32)
                    {
                        let base_c = self.base_c(base);
                        let _ = writeln!(out, "{indent}{{");
                        let ind = format!("{indent}    ");
                        self.emit_load_tile(
                            out,
                            &ind,
                            "_ld",
                            buf,
                            enc,
                            &base_c,
                            vec_elems,
                            vec_idx_expr,
                        );
                        let _ = writeln!(out, "{ind}#pragma unroll");
                        let _ = writeln!(
                            out,
                            "{ind}for (int _j = 0; _j < {vec_elems}; ++_j) {name}[_j] = _ld[_j];"
                        );
                        let _ = writeln!(out, "{indent}}}");
                    } else if vec_elems == 1 {
                        let rhs_c = self.emit_elem_expr(&rewritten, "0", vec_elems, vec_idx_expr);
                        match op {
                            TileStoreOp::Assign => {
                                let _ = writeln!(out, "{indent}{name}[0] = {rhs_c};");
                            }
                            TileStoreOp::AddAssign => {
                                let _ = writeln!(out, "{indent}{name}[0] += {rhs_c};");
                            }
                        }
                    } else {
                        let _ = writeln!(out, "{indent}#pragma unroll");
                        let _ =
                            writeln!(out, "{indent}for (int _j = 0; _j < {vec_elems}; ++_j) {{");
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
                                    "{indent}    {name}[_j] = fmaf({a}, {b}, {name}[_j]);"
                                );
                            }
                            (TileStoreOp::AddAssign, _) => {
                                let rhs_c =
                                    self.emit_elem_expr(&rewritten, "_j", vec_elems, vec_idx_expr);
                                let _ = writeln!(out, "{indent}    {name}[_j] += {rhs_c};");
                            }
                            (TileStoreOp::Assign, _) => {
                                let rhs_c =
                                    self.emit_elem_expr(&rewritten, "_j", vec_elems, vec_idx_expr);
                                let _ = writeln!(out, "{indent}    {name}[_j] = {rhs_c};");
                            }
                        }
                        let _ = writeln!(out, "{indent}}}");
                    }
                } else {
                    let rhs_c = self.emit_scalar_expr(&rewritten);
                    match op {
                        TileStoreOp::Assign => {
                            let _ = writeln!(out, "{indent}{name} = {rhs_c};");
                        }
                        TileStoreOp::AddAssign => {
                            let _ = writeln!(out, "{indent}{name} += {rhs_c};");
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
                    let init = reduce_identity(ex.kind);
                    let _ = writeln!(out, "{indent}float _acc_{} = {init};", ex.id);
                    self.emit_reduce_accum(out, indent, ex, vec_elems, vec_idx_expr);
                    self.emit_reduce_finalize(out, indent, ex, width_f_expr);
                }

                let Some((_, enc, _, _)) = self.spec.buffer_param(buf) else {
                    return;
                };
                let base_c = self.base_c(base);
                self.emit_store_tile(
                    out,
                    indent,
                    buf,
                    enc,
                    &base_c,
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
                    let init = reduce_identity(ex.kind);
                    let _ = writeln!(out, "{indent}float _acc_{} = {init};", ex.id);
                    self.emit_reduce_accum(out, indent, ex, vec_elems, vec_idx_expr);
                    self.emit_reduce_finalize(out, indent, ex, width_f_expr);
                }
                self.emit_store_scalar_stmt(
                    out,
                    indent,
                    buf,
                    index,
                    &rewritten,
                    *op,
                    vec_elems,
                    vec_idx_expr,
                );
            }
            TileStmt::LetInt {
                name,
                mutable,
                expr,
            } => {
                let const_q = if *mutable { "" } else { "const " };
                let val_c = emit_index_expr_with_elem(expr, vec_idx_expr);
                let _ = writeln!(out, "{indent}{const_q}int64_t {name} = {val_c};");
            }
            TileStmt::AssignInt { name, expr } => {
                let val_c = emit_index_expr_with_elem(expr, vec_idx_expr);
                let _ = writeln!(out, "{indent}{name} = {val_c};");
            }
            TileStmt::StoreInt { buf, index, value } => {
                let Some((_, enc, _, _)) = self.spec.buffer_param(buf) else {
                    return;
                };
                let idx_c = emit_index_expr_with_elem(index, vec_idx_expr);
                let val_c = emit_index_expr_with_elem(value, vec_idx_expr);
                let _ = writeln!(
                    out,
                    "{indent}{buf}[static_cast<uint64_t>({idx_c})] = static_cast<{}>({val_c});",
                    enc.cuda_storage_type()
                );
            }
            TileStmt::StorePtrInt {
                ptr,
                encoding,
                index,
                value,
            } => {
                let ptr_c = emit_index_expr_with_elem(ptr, vec_idx_expr);
                let idx_c = emit_index_expr_with_elem(index, vec_idx_expr);
                let val_c = emit_index_expr_with_elem(value, vec_idx_expr);
                let c_ty = encoding.cuda_storage_type();
                let _ = writeln!(
                    out,
                    "{indent}reinterpret_cast<{c_ty}*>(static_cast<uintptr_t>({ptr_c}))[static_cast<uint64_t>({idx_c})] = static_cast<{c_ty}>({val_c});"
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
                    let init = reduce_identity(ex.kind);
                    let _ = writeln!(out, "{indent}float _acc_{} = {init};", ex.id);
                    self.emit_reduce_accum(out, indent, ex, vec_elems, vec_idx_expr);
                    self.emit_reduce_finalize(out, indent, ex, width_f_expr);
                }
                let ptr_c = emit_index_expr_with_elem(ptr, vec_idx_expr);
                let buf_expr = format!(
                    "reinterpret_cast<{}*>(static_cast<uintptr_t>({ptr_c}))",
                    encoding.cuda_storage_type()
                );
                let base_c = self.base_c(base);
                self.emit_store_tile(
                    out,
                    indent,
                    &buf_expr,
                    *encoding,
                    &base_c,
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
                let cond_c = emit_index_cond_with_elem(cond, vec_idx_expr);
                let _ = writeln!(out, "{indent}if ({cond_c}) {{");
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
                let start_c = start.as_ref().map_or_else(
                    || "0".to_owned(),
                    |s| {
                        format!(
                            "static_cast<int>({})",
                            emit_index_expr_with_elem(s, vec_idx_expr)
                        )
                    },
                );
                let bound_c = emit_index_expr_with_elem(bound, vec_idx_expr);
                if start.is_none() && bound.eval_const().is_some() {
                    let _ = writeln!(out, "{indent}#pragma unroll");
                }
                let _ = writeln!(
                    out,
                    "{indent}for (int {var} = {start_c}; {var} < static_cast<int>({bound_c}); ++{var}) {{"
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
        clippy::too_many_lines,
        reason = "Emits vectorized or scalar tile load into lane-local float registers."
    )]
    fn emit_load_tile(
        &self,
        out: &mut String,
        indent: &str,
        dst_name: &str,
        buf: &str,
        enc: QuantEncoding,
        base_c: &str,
        vec_elems: usize,
        vec_idx_expr: &str,
    ) {
        let _ = self;
        match (enc, vec_elems) {
            (QuantEncoding::Bf16, 8) => {
                let _ = writeln!(
                    out,
                    "{indent}const uint4 {dst_name}_q = reinterpret_cast<const uint4*>({buf} + static_cast<uint64_t>({base_c}))[{vec_idx_expr}];"
                );
                let _ = writeln!(out, "{indent}float {dst_name}[8];");
                let _ = writeln!(
                    out,
                    "{indent}{dst_name}[0] = siphon_dsl::bf16_lo({dst_name}_q.x); {dst_name}[1] = siphon_dsl::bf16_hi({dst_name}_q.x);"
                );
                let _ = writeln!(
                    out,
                    "{indent}{dst_name}[2] = siphon_dsl::bf16_lo({dst_name}_q.y); {dst_name}[3] = siphon_dsl::bf16_hi({dst_name}_q.y);"
                );
                let _ = writeln!(
                    out,
                    "{indent}{dst_name}[4] = siphon_dsl::bf16_lo({dst_name}_q.z); {dst_name}[5] = siphon_dsl::bf16_hi({dst_name}_q.z);"
                );
                let _ = writeln!(
                    out,
                    "{indent}{dst_name}[6] = siphon_dsl::bf16_lo({dst_name}_q.w); {dst_name}[7] = siphon_dsl::bf16_hi({dst_name}_q.w);"
                );
            }
            (QuantEncoding::Bf16, 4) => {
                let _ = writeln!(
                    out,
                    "{indent}const uint2 {dst_name}_q = reinterpret_cast<const uint2*>({buf} + static_cast<uint64_t>({base_c}))[{vec_idx_expr}];"
                );
                let _ = writeln!(out, "{indent}float {dst_name}[4];");
                let _ = writeln!(
                    out,
                    "{indent}{dst_name}[0] = siphon_dsl::bf16_lo({dst_name}_q.x); {dst_name}[1] = siphon_dsl::bf16_hi({dst_name}_q.x);"
                );
                let _ = writeln!(
                    out,
                    "{indent}{dst_name}[2] = siphon_dsl::bf16_lo({dst_name}_q.y); {dst_name}[3] = siphon_dsl::bf16_hi({dst_name}_q.y);"
                );
            }
            (QuantEncoding::Bf16, 2) => {
                let _ = writeln!(
                    out,
                    "{indent}const uint32_t {dst_name}_q = reinterpret_cast<const uint32_t*>({buf} + static_cast<uint64_t>({base_c}))[{vec_idx_expr}];"
                );
                let _ = writeln!(out, "{indent}float {dst_name}[2];");
                let _ = writeln!(
                    out,
                    "{indent}{dst_name}[0] = siphon_dsl::bf16_lo({dst_name}_q); {dst_name}[1] = siphon_dsl::bf16_hi({dst_name}_q);"
                );
            }
            (QuantEncoding::F16, 8) => {
                let _ = writeln!(
                    out,
                    "{indent}const uint4 {dst_name}_q = reinterpret_cast<const uint4*>({buf} + static_cast<uint64_t>({base_c}))[{vec_idx_expr}];"
                );
                let _ = writeln!(out, "{indent}float {dst_name}[8];");
                for (k, f) in ["x", "y", "z", "w"].iter().enumerate() {
                    let _ = writeln!(
                        out,
                        "{indent}{{ const float2 _p = __half22float2(*reinterpret_cast<const __half2*>(&{dst_name}_q.{f})); {dst_name}[{}] = _p.x; {dst_name}[{}] = _p.y; }}",
                        k * 2,
                        k * 2 + 1
                    );
                }
            }
            (QuantEncoding::F16, 4) => {
                let _ = writeln!(
                    out,
                    "{indent}const uint2 {dst_name}_q = reinterpret_cast<const uint2*>({buf} + static_cast<uint64_t>({base_c}))[{vec_idx_expr}];"
                );
                let _ = writeln!(out, "{indent}float {dst_name}[4];");
                for (k, f) in ["x", "y"].iter().enumerate() {
                    let _ = writeln!(
                        out,
                        "{indent}{{ const float2 _p = __half22float2(*reinterpret_cast<const __half2*>(&{dst_name}_q.{f})); {dst_name}[{}] = _p.x; {dst_name}[{}] = _p.y; }}",
                        k * 2,
                        k * 2 + 1
                    );
                }
            }
            (QuantEncoding::F32, 8) => {
                let _ = writeln!(
                    out,
                    "{indent}const float4* {dst_name}_p = reinterpret_cast<const float4*>({buf} + static_cast<uint64_t>({base_c}) + static_cast<uint64_t>({vec_idx_expr}) * 8ull);"
                );
                let _ = writeln!(out, "{indent}const float4 {dst_name}_lo = {dst_name}_p[0];");
                let _ = writeln!(out, "{indent}const float4 {dst_name}_hi = {dst_name}_p[1];");
                let _ = writeln!(
                    out,
                    "{indent}float {dst_name}[8] = {{{dst_name}_lo.x, {dst_name}_lo.y, {dst_name}_lo.z, {dst_name}_lo.w, {dst_name}_hi.x, {dst_name}_hi.y, {dst_name}_hi.z, {dst_name}_hi.w}};"
                );
            }
            (QuantEncoding::F32, 4) => {
                let _ = writeln!(
                    out,
                    "{indent}const float4 {dst_name}_q = reinterpret_cast<const float4*>({buf} + static_cast<uint64_t>({base_c}))[{vec_idx_expr}];"
                );
                let _ = writeln!(
                    out,
                    "{indent}float {dst_name}[4] = {{{dst_name}_q.x, {dst_name}_q.y, {dst_name}_q.z, {dst_name}_q.w}};"
                );
            }
            (QuantEncoding::F32, 2) => {
                let _ = writeln!(
                    out,
                    "{indent}const float2 {dst_name}_q = reinterpret_cast<const float2*>({buf} + static_cast<uint64_t>({base_c}))[{vec_idx_expr}];"
                );
                let _ = writeln!(
                    out,
                    "{indent}float {dst_name}[2] = {{{dst_name}_q.x, {dst_name}_q.y}};"
                );
            }
            (QuantEncoding::Fp8E4m3, 4) => {
                let _ = writeln!(
                    out,
                    "{indent}const uint32_t {dst_name}_q = reinterpret_cast<const uint32_t*>({buf} + static_cast<uint64_t>({base_c}))[{vec_idx_expr}];"
                );
                let _ = writeln!(out, "{indent}float {dst_name}[4];");
                let _ = writeln!(
                    out,
                    "{indent}{dst_name}[0] = siphon_dsl::e4m3_to_f32(static_cast<uint8_t>({dst_name}_q & 0xffu));"
                );
                let _ = writeln!(
                    out,
                    "{indent}{dst_name}[1] = siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(({dst_name}_q >> 8) & 0xffu));"
                );
                let _ = writeln!(
                    out,
                    "{indent}{dst_name}[2] = siphon_dsl::e4m3_to_f32(static_cast<uint8_t>(({dst_name}_q >> 16) & 0xffu));"
                );
                let _ = writeln!(
                    out,
                    "{indent}{dst_name}[3] = siphon_dsl::e4m3_to_f32(static_cast<uint8_t>({dst_name}_q >> 24));"
                );
            }
            (_, 1) => {
                let idx_expr = format!(
                    "static_cast<uint64_t>({base_c}) + static_cast<uint64_t>({vec_idx_expr})"
                );
                let load_c = emit_scalar_load_expr(buf, enc, &idx_expr);
                let _ = writeln!(out, "{indent}float {dst_name}[1] = {{{load_c}}};");
            }
            _ => {
                let _ = writeln!(out, "{indent}float {dst_name}[{vec_elems}];");
                let _ = writeln!(out, "{indent}#pragma unroll");
                let _ = writeln!(out, "{indent}for (int _j = 0; _j < {vec_elems}; ++_j) {{");
                let idx_expr = format!(
                    "static_cast<uint64_t>({base_c}) + static_cast<uint64_t>({vec_idx_expr}) * {vec_elems} + _j"
                );
                let load_c = emit_scalar_load_expr(buf, enc, &idx_expr);
                let _ = writeln!(out, "{indent}    {dst_name}[_j] = {load_c};");
                let _ = writeln!(out, "{indent}}}");
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "Emits vectorized or scalar tile store (Assign or AddAssign) from float registers."
    )]
    fn emit_store_tile(
        &self,
        out: &mut String,
        indent: &str,
        buf: &str,
        enc: QuantEncoding,
        base_c: &str,
        value: &TileExpr,
        op: TileStoreOp,
        vec_elems: usize,
        vec_idx_expr: &str,
    ) {
        let _ = writeln!(out, "{indent}{{");
        let ind = format!("{indent}    ");

        // Compute output values into `_st[vec_elems]`.
        if op == TileStoreOp::AddAssign {
            self.emit_load_tile(out, &ind, "_cur", buf, enc, base_c, vec_elems, vec_idx_expr);
        }
        let _ = writeln!(out, "{ind}float _st[{vec_elems}];");
        if vec_elems == 1 {
            let expr_c = self.emit_store_rhs_elem(value, op, "0", vec_elems, vec_idx_expr);
            let _ = writeln!(out, "{ind}_st[0] = {expr_c};");
        } else {
            let _ = writeln!(out, "{ind}#pragma unroll");
            let _ = writeln!(out, "{ind}for (int _j = 0; _j < {vec_elems}; ++_j) {{");
            let expr_c = self.emit_store_rhs_elem(value, op, "_j", vec_elems, vec_idx_expr);
            let _ = writeln!(out, "{ind}    _st[_j] = {expr_c};");
            let _ = writeln!(out, "{ind}}}");
        }

        // Pack and store.
        match (enc, vec_elems) {
            (QuantEncoding::Bf16, 8) => {
                let _ = writeln!(out, "{ind}uint4 _out_q;");
                let _ = writeln!(out, "{ind}_out_q.x = pack_bf16x2(_st[0], _st[1]);");
                let _ = writeln!(out, "{ind}_out_q.y = pack_bf16x2(_st[2], _st[3]);");
                let _ = writeln!(out, "{ind}_out_q.z = pack_bf16x2(_st[4], _st[5]);");
                let _ = writeln!(out, "{ind}_out_q.w = pack_bf16x2(_st[6], _st[7]);");
                let _ = writeln!(
                    out,
                    "{ind}reinterpret_cast<uint4*>({buf} + static_cast<uint64_t>({base_c}))[{vec_idx_expr}] = _out_q;"
                );
            }
            (QuantEncoding::Bf16, 4) => {
                let _ = writeln!(out, "{ind}uint2 _out_q;");
                let _ = writeln!(out, "{ind}_out_q.x = pack_bf16x2(_st[0], _st[1]);");
                let _ = writeln!(out, "{ind}_out_q.y = pack_bf16x2(_st[2], _st[3]);");
                let _ = writeln!(
                    out,
                    "{ind}reinterpret_cast<uint2*>({buf} + static_cast<uint64_t>({base_c}))[{vec_idx_expr}] = _out_q;"
                );
            }
            (QuantEncoding::Bf16, 2) => {
                let _ = writeln!(
                    out,
                    "{ind}reinterpret_cast<uint32_t*>({buf} + static_cast<uint64_t>({base_c}))[{vec_idx_expr}] = pack_bf16x2(_st[0], _st[1]);"
                );
            }
            (QuantEncoding::F16, 8) => {
                let _ = writeln!(out, "{ind}uint4 _out_q;");
                let _ = writeln!(out, "{ind}_out_q.x = pack_f16x2(_st[0], _st[1]);");
                let _ = writeln!(out, "{ind}_out_q.y = pack_f16x2(_st[2], _st[3]);");
                let _ = writeln!(out, "{ind}_out_q.z = pack_f16x2(_st[4], _st[5]);");
                let _ = writeln!(out, "{ind}_out_q.w = pack_f16x2(_st[6], _st[7]);");
                let _ = writeln!(
                    out,
                    "{ind}reinterpret_cast<uint4*>({buf} + static_cast<uint64_t>({base_c}))[{vec_idx_expr}] = _out_q;"
                );
            }
            (QuantEncoding::F16, 4) => {
                let _ = writeln!(out, "{ind}uint2 _out_q;");
                let _ = writeln!(out, "{ind}_out_q.x = pack_f16x2(_st[0], _st[1]);");
                let _ = writeln!(out, "{ind}_out_q.y = pack_f16x2(_st[2], _st[3]);");
                let _ = writeln!(
                    out,
                    "{ind}reinterpret_cast<uint2*>({buf} + static_cast<uint64_t>({base_c}))[{vec_idx_expr}] = _out_q;"
                );
            }
            (QuantEncoding::F32, 8) => {
                let _ = writeln!(
                    out,
                    "{ind}float4* _dst_f4 = reinterpret_cast<float4*>({buf} + static_cast<uint64_t>({base_c}) + static_cast<uint64_t>({vec_idx_expr}) * 8ull);"
                );
                let _ = writeln!(
                    out,
                    "{ind}_dst_f4[0] = make_float4(_st[0], _st[1], _st[2], _st[3]);"
                );
                let _ = writeln!(
                    out,
                    "{ind}_dst_f4[1] = make_float4(_st[4], _st[5], _st[6], _st[7]);"
                );
            }
            (QuantEncoding::F32, 4) => {
                let _ = writeln!(
                    out,
                    "{ind}reinterpret_cast<float4*>({buf} + static_cast<uint64_t>({base_c}))[{vec_idx_expr}] = make_float4(_st[0], _st[1], _st[2], _st[3]);"
                );
            }
            (QuantEncoding::F32, 2) => {
                let _ = writeln!(
                    out,
                    "{ind}reinterpret_cast<float2*>({buf} + static_cast<uint64_t>({base_c}))[{vec_idx_expr}] = make_float2(_st[0], _st[1]);"
                );
            }
            (_, 1) => {
                let conv = emit_f32_to_storage("_st[0]", enc);
                let _ = writeln!(
                    out,
                    "{ind}{buf}[static_cast<uint64_t>({base_c}) + static_cast<uint64_t>({vec_idx_expr})] = {conv};"
                );
            }
            _ => {
                let _ = writeln!(out, "{ind}#pragma unroll");
                let _ = writeln!(out, "{ind}for (int _j = 0; _j < {vec_elems}; ++_j) {{");
                let conv = emit_f32_to_storage("_st[_j]", enc);
                let _ = writeln!(
                    out,
                    "{ind}    {buf}[static_cast<uint64_t>({base_c}) + static_cast<uint64_t>({vec_idx_expr}) * {vec_elems} + _j] = {conv};"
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
                format!("fmaf({a}, {b}, _cur[{j_expr}])")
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
            let _ = writeln!(out, "{indent}#pragma unroll");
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
                let _ = writeln!(out, "{indent}{acc} = fmaf({a}, {b}, {acc});");
            }
            (TileReduceKind::Sum, _) => {
                let v = self.emit_elem_expr(&ex.inner, j_expr, vec_elems, vec_idx_expr);
                let _ = writeln!(out, "{indent}{acc} += {v};");
            }
            (TileReduceKind::Max, _) => {
                let v = self.emit_elem_expr(&ex.inner, j_expr, vec_elems, vec_idx_expr);
                let _ = writeln!(out, "{indent}{acc} = fmaxf({acc}, {v});");
            }
            (TileReduceKind::Min, _) => {
                let v = self.emit_elem_expr(&ex.inner, j_expr, vec_elems, vec_idx_expr);
                let _ = writeln!(out, "{indent}{acc} = fminf({acc}, {v});");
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
        let comb = |lhs: &str, rhs: &str| match ex.kind {
            TileReduceKind::Sum => format!("({lhs} + {rhs})"),
            TileReduceKind::Max => format!("fmaxf({lhs}, {rhs})"),
            TileReduceKind::Min => format!("fminf({lhs}, {rhs})"),
        };

        // Warp-level butterfly reduction.
        let _ = writeln!(out, "{indent}#pragma unroll");
        let _ = writeln!(out, "{indent}for (int _off = 16; _off > 0; _off >>= 1) {{");
        let shfl = format!("__shfl_xor_sync(0xffffffffu, {acc}, _off)");
        let _ = writeln!(out, "{indent}    {acc} = {};", comb(&acc, &shfl));
        let _ = writeln!(out, "{indent}}}");

        if self.warps > 1 && !self.is_warp_domain {
            let identity = reduce_identity(ex.kind);
            let _ = writeln!(out, "{indent}if (lane == 0) {{ tile_smem[warp] = {acc}; }}");
            let _ = writeln!(out, "{indent}__syncthreads();");
            let _ = writeln!(
                out,
                "{indent}float _tot_{id} = (lane < kWarps) ? tile_smem[lane] : {identity};"
            );
            let _ = writeln!(out, "{indent}#pragma unroll");
            let _ = writeln!(out, "{indent}for (int _off = 16; _off > 0; _off >>= 1) {{");
            let shfl2 = format!("__shfl_xor_sync(0xffffffffu, _tot_{id}, _off)");
            let _ = writeln!(
                out,
                "{indent}    _tot_{id} = {};",
                comb(&format!("_tot_{id}"), &shfl2)
            );
            let _ = writeln!(out, "{indent}}}");
            if self.need_trailing_barrier {
                let _ = writeln!(out, "{indent}__syncthreads();");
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

    #[expect(
        clippy::too_many_arguments,
        reason = "Handles scalar and element-indexed scalar stores across Row/Warp/Element domains."
    )]
    fn emit_store_scalar_stmt(
        &self,
        out: &mut String,
        indent: &str,
        buf: &str,
        index: &IndexExpr,
        value: &TileExpr,
        op: TileStoreOp,
        vec_elems: usize,
        vec_idx_expr: &str,
    ) {
        let Some((_, enc, _, _)) = self.spec.buffer_param(buf) else {
            return;
        };
        let uses_elem = index.uses_elem()
            || TileProgramSpec::expr_value_kind(value, self.kinds) == ValueKind::Tile;
        let idx_c = if uses_elem {
            emit_index_expr_with_elem(index, vec_idx_expr)
        } else {
            emit_index_expr(index)
        };
        let is_int_buf = matches!(
            enc,
            QuantEncoding::I32
                | QuantEncoding::U32
                | QuantEncoding::I64
                | QuantEncoding::U64
                | QuantEncoding::U8
                | QuantEncoding::Int8
                | QuantEncoding::U16
        );
        let guard = if self.is_element_domain || uses_elem {
            None
        } else if self.is_warp_domain {
            Some("lane == 0")
        } else {
            Some("tid == 0")
        };
        let inner_ind = if let Some(cond) = guard {
            let _ = writeln!(out, "{indent}if ({cond}) {{");
            format!("{indent}    ")
        } else {
            indent.to_owned()
        };
        if is_int_buf {
            let rhs_int = match value {
                TileExpr::Param(p) => format!("static_cast<{}>({p})", enc.cuda_storage_type()),
                TileExpr::ConstI32(v) => format!("static_cast<{}>({v})", enc.cuda_storage_type()),
                other => format!(
                    "static_cast<{}>({})",
                    enc.cuda_storage_type(),
                    if uses_elem {
                        self.emit_elem_expr(other, "0", vec_elems, vec_idx_expr)
                    } else {
                        self.emit_scalar_expr(other)
                    }
                ),
            };
            match op {
                TileStoreOp::Assign => {
                    let _ = writeln!(
                        out,
                        "{inner_ind}{buf}[static_cast<uint64_t>({idx_c})] = {rhs_int};"
                    );
                }
                TileStoreOp::AddAssign => {
                    let _ = writeln!(
                        out,
                        "{inner_ind}{buf}[static_cast<uint64_t>({idx_c})] += {rhs_int};"
                    );
                }
            }
        } else {
            let rhs_f = if uses_elem {
                self.emit_elem_expr(value, "0", vec_elems, vec_idx_expr)
            } else {
                self.emit_scalar_expr(value)
            };
            let target = format!("{buf}[static_cast<uint64_t>({idx_c})]");
            match op {
                TileStoreOp::Assign => {
                    let encoded = emit_f32_to_storage(&rhs_f, enc);
                    let _ = writeln!(out, "{inner_ind}{target} = {encoded};");
                }
                TileStoreOp::AddAssign => {
                    if enc == QuantEncoding::F32 {
                        let _ = writeln!(out, "{inner_ind}{target} += {rhs_f};");
                    } else {
                        let prev = emit_scalar_load_expr(buf, enc, &idx_c);
                        let encoded = emit_f32_to_storage(&format!("({prev} + ({rhs_f}))"), enc);
                        let _ = writeln!(out, "{inner_ind}{target} = {encoded};");
                    }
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
                let enc = self
                    .spec
                    .buffer_param(buf)
                    .map_or(QuantEncoding::F32, |(_, e, _, _)| e);
                let idx_c = emit_index_expr(index);
                emit_scalar_load_expr(buf, enc, &idx_c)
            }
            TileExpr::LoadScalarOpt {
                buf,
                index,
                default,
            } => {
                let enc = self
                    .spec
                    .buffer_param(buf)
                    .map_or(QuantEncoding::F32, |(_, e, _, _)| e);
                let idx_c = emit_index_expr(index);
                let loaded = emit_scalar_load_expr(buf, enc, &idx_c);
                let def = self.emit_scalar_expr(default);
                format!("(({buf} != nullptr) ? ({loaded}) : ({def}))")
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
            TileExpr::Param(name) => format!("static_cast<float>({name})"),
            TileExpr::Var(name) => name.clone(),
            TileExpr::ConstF32(v) => format_cuda_f32(*v),
            TileExpr::ConstI32(v) => format!("{v}.0f"),
            TileExpr::IndexAsF32(idx) => format!("static_cast<float>({})", emit_index_expr(idx)),
            TileExpr::Unary { op, operand } => {
                emit_unary_cuda(*op, &self.emit_scalar_expr(operand))
            }
            TileExpr::Binary { op, lhs, rhs } => emit_binary_cuda(
                *op,
                &self.emit_scalar_expr(lhs),
                &self.emit_scalar_expr(rhs),
            ),
            TileExpr::Fma { a, b, c } => format!(
                "fmaf({}, {}, {})",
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
        reason = "Dispatches all TileExpr variants including indirect pointer tiles and scalar/vector loads."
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
                let enc = self
                    .spec
                    .buffer_param(buf)
                    .map_or(QuantEncoding::F32, |(_, e, _, _)| e);
                let base_c = self.base_c(base);
                let elem_c = if vec_elems == 1 {
                    format!("static_cast<uint64_t>({vec_idx_expr})")
                } else {
                    format!("static_cast<uint64_t>({vec_idx_expr}) * {vec_elems} + ({j_expr})")
                };
                let full_idx = format!("static_cast<uint64_t>({base_c}) + {elem_c}");
                emit_scalar_load_expr(buf, enc, &full_idx)
            }
            TileExpr::LoadPtrTile {
                ptr,
                encoding,
                base,
            } => {
                let ptr_c = emit_index_expr_with_elem(ptr, vec_idx_expr);
                let buf_expr = format!(
                    "reinterpret_cast<const {}*>(static_cast<uintptr_t>({ptr_c}))",
                    encoding.cuda_storage_type()
                );
                let base_c = self.base_c(base);
                let elem_c = if vec_elems == 1 {
                    format!("static_cast<uint64_t>({vec_idx_expr})")
                } else {
                    format!("static_cast<uint64_t>({vec_idx_expr}) * {vec_elems} + ({j_expr})")
                };
                let full_idx = format!("static_cast<uint64_t>({base_c}) + {elem_c}");
                emit_scalar_load_expr(&buf_expr, *encoding, &full_idx)
            }
            TileExpr::LoadScalar { buf, index } => {
                let enc = self
                    .spec
                    .buffer_param(buf)
                    .map_or(QuantEncoding::F32, |(_, e, _, _)| e);
                let elem_c = if vec_elems == 1 {
                    vec_idx_expr.to_owned()
                } else {
                    format!("(({vec_idx_expr}) * {vec_elems} + ({j_expr}))")
                };
                let idx_c = emit_index_expr_with_elem(index, &elem_c);
                emit_scalar_load_expr(buf, enc, &idx_c)
            }
            TileExpr::LoadScalarOpt {
                buf,
                index,
                default,
            } => {
                let enc = self
                    .spec
                    .buffer_param(buf)
                    .map_or(QuantEncoding::F32, |(_, e, _, _)| e);
                let elem_c = if vec_elems == 1 {
                    vec_idx_expr.to_owned()
                } else {
                    format!("(({vec_idx_expr}) * {vec_elems} + ({j_expr}))")
                };
                let idx_c = emit_index_expr_with_elem(index, &elem_c);
                let loaded = emit_scalar_load_expr(buf, enc, &idx_c);
                let def = self.emit_elem_expr(default, j_expr, vec_elems, vec_idx_expr);
                format!("(({buf} != nullptr) ? ({loaded}) : ({def}))")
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
            TileExpr::Param(name) => format!("static_cast<float>({name})"),
            TileExpr::Var(name) => {
                if self.kinds.get(name).copied() == Some(ValueKind::Tile) {
                    format!("{name}[{j_expr}]")
                } else {
                    name.clone()
                }
            }
            TileExpr::ConstF32(v) => format_cuda_f32(*v),
            TileExpr::ConstI32(v) => format!("{v}.0f"),
            TileExpr::IndexAsF32(idx) => {
                let elem_c = if vec_elems == 1 {
                    vec_idx_expr.to_owned()
                } else {
                    format!("(({vec_idx_expr}) * {vec_elems} + ({j_expr}))")
                };
                format!(
                    "static_cast<float>({})",
                    emit_index_expr_with_elem(idx, &elem_c)
                )
            }
            TileExpr::Unary { op, operand } => emit_unary_cuda(
                *op,
                &self.emit_elem_expr(operand, j_expr, vec_elems, vec_idx_expr),
            ),
            TileExpr::Binary { op, lhs, rhs } => emit_binary_cuda(
                *op,
                &self.emit_elem_expr(lhs, j_expr, vec_elems, vec_idx_expr),
                &self.emit_elem_expr(rhs, j_expr, vec_elems, vec_idx_expr),
            ),
            TileExpr::Fma { a, b, c } => format!(
                "fmaf({}, {}, {})",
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

fn emit_unpack_packed_bf16(
    out: &mut String,
    indent: &str,
    name: &str,
    enc: QuantEncoding,
    vec_elems: usize,
) {
    if enc == QuantEncoding::Bf16 && vec_elems == 8 {
        let _ = writeln!(out, "{indent}float {name}[8];");
        let _ = writeln!(
            out,
            "{indent}{name}[0] = siphon_dsl::bf16_lo({name}_raw.x); {name}[1] = siphon_dsl::bf16_hi({name}_raw.x);"
        );
        let _ = writeln!(
            out,
            "{indent}{name}[2] = siphon_dsl::bf16_lo({name}_raw.y); {name}[3] = siphon_dsl::bf16_hi({name}_raw.y);"
        );
        let _ = writeln!(
            out,
            "{indent}{name}[4] = siphon_dsl::bf16_lo({name}_raw.z); {name}[5] = siphon_dsl::bf16_hi({name}_raw.z);"
        );
        let _ = writeln!(
            out,
            "{indent}{name}[6] = siphon_dsl::bf16_lo({name}_raw.w); {name}[7] = siphon_dsl::bf16_hi({name}_raw.w);"
        );
    } else if enc == QuantEncoding::Bf16 && vec_elems == 4 {
        let _ = writeln!(out, "{indent}float {name}[4];");
        let _ = writeln!(
            out,
            "{indent}{name}[0] = siphon_dsl::bf16_lo({name}_raw.x); {name}[1] = siphon_dsl::bf16_hi({name}_raw.x);"
        );
        let _ = writeln!(
            out,
            "{indent}{name}[2] = siphon_dsl::bf16_lo({name}_raw.y); {name}[3] = siphon_dsl::bf16_hi({name}_raw.y);"
        );
    }
}

fn emit_scalar_load_expr(buf: &str, enc: QuantEncoding, idx_c: &str) -> String {
    let elem = format!("{buf}[static_cast<uint64_t>({idx_c})]");
    match enc {
        QuantEncoding::Bf16 => format!("siphon_dsl::bf16_to_f32({elem})"),
        QuantEncoding::F16 => format!("__half2float({elem})"),
        QuantEncoding::Fp8E4m3 => format!("siphon_dsl::e4m3_to_f32({elem})"),
        QuantEncoding::F32 => elem,
        _ => format!("static_cast<float>({elem})"),
    }
}

fn emit_f32_to_storage(val: &str, enc: QuantEncoding) -> String {
    match enc {
        QuantEncoding::Bf16 => format!("siphon_dsl::f32_to_bf16({val})"),
        QuantEncoding::F16 => format!("__float2half_rn({val})"),
        QuantEncoding::Fp8E4m3 => format!("siphon_dsl::f32_to_fp8_e4m3_bits({val})"),
        QuantEncoding::F32 => val.to_owned(),
        other => format!("static_cast<{}>({val})", other.cuda_storage_type()),
    }
}

fn emit_unary_cuda(op: TileUnaryOp, x: &str) -> String {
    match op {
        TileUnaryOp::Neg => format!("(-({x}))"),
        TileUnaryOp::Abs => format!("fabsf({x})"),
        TileUnaryOp::Sqrt => format!("sqrtf({x})"),
        TileUnaryOp::Rsqrt => format!("rsqrtf({x})"),
        TileUnaryOp::Exp => format!("expf({x})"),
        TileUnaryOp::Sigmoid => format!("siphon_dsl::sigmoidf_fast({x})"),
        TileUnaryOp::Silu => format!("siphon_dsl::siluf({x})"),
        TileUnaryOp::Tanh => format!("tanhf({x})"),
        TileUnaryOp::GeluTanh => format!("siphon_dsl::gelu_tanh_f32({x})"),
        TileUnaryOp::GeluErf => {
            format!("(0.5f * ({x}) * (1.0f + erff(({x}) * 0.70710678118654752f)))")
        }
        TileUnaryOp::Log => format!("__logf({x})"),
        TileUnaryOp::Relu2 => format!("siphon_dsl::relu2_f32({x})"),
        TileUnaryOp::Sign => format!("siphon_dsl::sign_f32({x})"),
        TileUnaryOp::RoundTo(QuantEncoding::Bf16) => {
            format!("siphon_dsl::bf16_to_f32(siphon_dsl::f32_to_bf16({x}))")
        }
        TileUnaryOp::RoundTo(QuantEncoding::F16) => format!("__half2float(__float2half_rn({x}))"),
        TileUnaryOp::RoundTo(QuantEncoding::Fp8E4m3) => {
            format!("siphon_dsl::e4m3_to_f32(siphon_dsl::f32_to_fp8_e4m3_bits({x}))")
        }
        TileUnaryOp::RoundTo(_) => x.to_owned(),
    }
}

fn emit_binary_cuda(op: TileBinaryOp, lhs: &str, rhs: &str) -> String {
    match op {
        TileBinaryOp::Add => format!("({lhs} + {rhs})"),
        TileBinaryOp::Sub => format!("({lhs} - {rhs})"),
        TileBinaryOp::Mul => format!("({lhs} * {rhs})"),
        TileBinaryOp::Div => format!("({lhs} / {rhs})"),
        TileBinaryOp::Max => format!("fmaxf({lhs}, {rhs})"),
        TileBinaryOp::Min => format!("fminf({lhs}, {rhs})"),
    }
}

const fn reduce_identity(kind: TileReduceKind) -> &'static str {
    match kind {
        TileReduceKind::Sum => "0.0f",
        TileReduceKind::Max => "-3.402823466e+38f",
        TileReduceKind::Min => "3.402823466e+38f",
    }
}

fn format_cuda_f32(v: f32) -> String {
    if v.fract() == 0.0 && v.abs() < 1e7 {
        format!("{v:.1}f")
    } else {
        format!("{v:.8e}f")
    }
}

fn emit_index_cond_with_elem(cond: &IndexCond, elem_c: &str) -> String {
    match cond {
        IndexCond::NonNull(buf) => format!("({buf} != nullptr)"),
        IndexCond::Cmp { op, lhs, rhs } => format!(
            "({} {} {})",
            emit_index_expr_with_elem(lhs, elem_c),
            op.as_str(),
            emit_index_expr_with_elem(rhs, elem_c)
        ),
        IndexCond::And(a, b) => format!(
            "({} && {})",
            emit_index_cond_with_elem(a, elem_c),
            emit_index_cond_with_elem(b, elem_c)
        ),
        IndexCond::Or(a, b) => format!(
            "({} || {})",
            emit_index_cond_with_elem(a, elem_c),
            emit_index_cond_with_elem(b, elem_c)
        ),
    }
}

fn emit_index_cond_with_loop_const(cond: &IndexCond, loop_val: i64) -> String {
    match cond {
        IndexCond::NonNull(buf) => format!("({buf} != nullptr)"),
        IndexCond::Cmp { op, lhs, rhs } => format!(
            "({} {} {})",
            emit_index_expr_with_loop_const(lhs, loop_val),
            op.as_str(),
            emit_index_expr_with_loop_const(rhs, loop_val)
        ),
        IndexCond::And(a, b) => format!(
            "({} && {})",
            emit_index_cond_with_loop_const(a, loop_val),
            emit_index_cond_with_loop_const(b, loop_val)
        ),
        IndexCond::Or(a, b) => format!(
            "({} || {})",
            emit_index_cond_with_loop_const(a, loop_val),
            emit_index_cond_with_loop_const(b, loop_val)
        ),
    }
}

fn emit_index_expr(expr: &IndexExpr) -> String {
    emit_index_expr_with_elem(expr, "0")
}

fn emit_index_expr_u64(expr: &IndexExpr) -> String {
    match expr {
        IndexExpr::Const(v) => format!("{v}ULL"),
        IndexExpr::Param(name) | IndexExpr::LoopVar(name) => {
            format!("static_cast<uint64_t>({name})")
        }
        IndexExpr::GridRows => "static_cast<uint64_t>(gridDim.x)".to_owned(),
        IndexExpr::GridGroups => "static_cast<uint64_t>(gridDim.y)".to_owned(),
        IndexExpr::Row => "static_cast<uint64_t>(row)".to_owned(),
        IndexExpr::Group => "static_cast<uint64_t>(group)".to_owned(),
        IndexExpr::Elem => "0ULL".to_owned(),
        IndexExpr::LoadInt { buf, index } => {
            let idx_c = emit_index_expr_with_elem(index, "0");
            format!(
                "static_cast<uint64_t>(static_cast<int64_t>({buf}[static_cast<uint64_t>({idx_c})]))"
            )
        }
        IndexExpr::LoadPtrInt {
            ptr,
            encoding,
            index,
        } => {
            let ptr_c = emit_index_expr_with_elem(ptr, "0");
            let idx_c = emit_index_expr_with_elem(index, "0");
            let c_ty = encoding.cuda_storage_type();
            format!(
                "static_cast<uint64_t>(reinterpret_cast<const {c_ty}*>(static_cast<uintptr_t>({ptr_c}))[static_cast<uint64_t>({idx_c})])"
            )
        }
        IndexExpr::Select {
            cond,
            then_val,
            else_val,
        } => format!(
            "({} ? {} : {})",
            emit_index_cond_with_elem(cond, "0"),
            emit_index_expr_u64(then_val),
            emit_index_expr_u64(else_val)
        ),
        IndexExpr::Add(a, b) => {
            format!("({} + {})", emit_index_expr_u64(a), emit_index_expr_u64(b))
        }
        IndexExpr::Sub(a, b) => {
            format!("({} - {})", emit_index_expr_u64(a), emit_index_expr_u64(b))
        }
        IndexExpr::Mul(a, b) => {
            format!("({} * {})", emit_index_expr_u64(a), emit_index_expr_u64(b))
        }
        IndexExpr::Div(a, b) => {
            format!("({} / {})", emit_index_expr_u64(a), emit_index_expr_u64(b))
        }
        IndexExpr::Mod(a, b) => {
            format!("({} % {})", emit_index_expr_u64(a), emit_index_expr_u64(b))
        }
    }
}

fn emit_index_expr_with_elem(expr: &IndexExpr, elem_c: &str) -> String {
    match expr {
        IndexExpr::Const(v) => format!("{v}LL"),
        IndexExpr::Param(name) | IndexExpr::LoopVar(name) => {
            format!("static_cast<int64_t>({name})")
        }
        IndexExpr::GridRows => "static_cast<int64_t>(gridDim.x)".to_owned(),
        IndexExpr::GridGroups => "static_cast<int64_t>(gridDim.y)".to_owned(),
        IndexExpr::Row => "static_cast<int64_t>(row)".to_owned(),
        IndexExpr::Group => "static_cast<int64_t>(group)".to_owned(),
        IndexExpr::Elem => format!("static_cast<int64_t>({elem_c})"),
        IndexExpr::LoadInt { buf, index } => {
            let idx_c = emit_index_expr_with_elem(index, elem_c);
            format!("static_cast<int64_t>({buf}[static_cast<uint64_t>({idx_c})])")
        }
        IndexExpr::LoadPtrInt {
            ptr,
            encoding,
            index,
        } => {
            let ptr_c = emit_index_expr_with_elem(ptr, elem_c);
            let idx_c = emit_index_expr_with_elem(index, elem_c);
            let c_ty = encoding.cuda_storage_type();
            format!(
                "static_cast<int64_t>(reinterpret_cast<const {c_ty}*>(static_cast<uintptr_t>({ptr_c}))[static_cast<uint64_t>({idx_c})])"
            )
        }
        IndexExpr::Select {
            cond,
            then_val,
            else_val,
        } => format!(
            "({} ? {} : {})",
            emit_index_cond_with_elem(cond, elem_c),
            emit_index_expr_with_elem(then_val, elem_c),
            emit_index_expr_with_elem(else_val, elem_c)
        ),
        IndexExpr::Add(a, b) => format!(
            "({} + {})",
            emit_index_expr_with_elem(a, elem_c),
            emit_index_expr_with_elem(b, elem_c)
        ),
        IndexExpr::Sub(a, b) => format!(
            "({} - {})",
            emit_index_expr_with_elem(a, elem_c),
            emit_index_expr_with_elem(b, elem_c)
        ),
        IndexExpr::Mul(a, b) => format!(
            "({} * {})",
            emit_index_expr_with_elem(a, elem_c),
            emit_index_expr_with_elem(b, elem_c)
        ),
        IndexExpr::Div(a, b) => format!(
            "({} / {})",
            emit_index_expr_with_elem(a, elem_c),
            emit_index_expr_with_elem(b, elem_c)
        ),
        IndexExpr::Mod(a, b) => format!(
            "({} % {})",
            emit_index_expr_with_elem(a, elem_c),
            emit_index_expr_with_elem(b, elem_c)
        ),
    }
}

fn emit_index_expr_with_loop_const(expr: &IndexExpr, loop_val: i64) -> String {
    match expr {
        IndexExpr::Const(v) => format!("{v}LL"),
        IndexExpr::Param(name) => format!("static_cast<int64_t>({name})"),
        IndexExpr::GridRows => "static_cast<int64_t>(gridDim.x)".to_owned(),
        IndexExpr::GridGroups => "static_cast<int64_t>(gridDim.y)".to_owned(),
        IndexExpr::Row => "static_cast<int64_t>(row)".to_owned(),
        IndexExpr::Group => "static_cast<int64_t>(group)".to_owned(),
        IndexExpr::Elem => "0LL".to_owned(),
        IndexExpr::LoopVar(_) => format!("{loop_val}LL"),
        IndexExpr::LoadInt { buf, index } => {
            let idx_c = emit_index_expr_with_loop_const(index, loop_val);
            format!("static_cast<int64_t>({buf}[static_cast<uint64_t>({idx_c})])")
        }
        IndexExpr::LoadPtrInt {
            ptr,
            encoding,
            index,
        } => {
            let ptr_c = emit_index_expr_with_loop_const(ptr, loop_val);
            let idx_c = emit_index_expr_with_loop_const(index, loop_val);
            let c_ty = encoding.cuda_storage_type();
            format!(
                "static_cast<int64_t>(reinterpret_cast<const {c_ty}*>(static_cast<uintptr_t>({ptr_c}))[static_cast<uint64_t>({idx_c})])"
            )
        }
        IndexExpr::Select {
            cond,
            then_val,
            else_val,
        } => format!(
            "({} ? {} : {})",
            emit_index_cond_with_loop_const(cond, loop_val),
            emit_index_expr_with_loop_const(then_val, loop_val),
            emit_index_expr_with_loop_const(else_val, loop_val)
        ),
        IndexExpr::Add(a, b) => format!(
            "({} + {})",
            emit_index_expr_with_loop_const(a, loop_val),
            emit_index_expr_with_loop_const(b, loop_val)
        ),
        IndexExpr::Sub(a, b) => format!(
            "({} - {})",
            emit_index_expr_with_loop_const(a, loop_val),
            emit_index_expr_with_loop_const(b, loop_val)
        ),
        IndexExpr::Mul(a, b) => format!(
            "({} * {})",
            emit_index_expr_with_loop_const(a, loop_val),
            emit_index_expr_with_loop_const(b, loop_val)
        ),
        IndexExpr::Div(a, b) => format!(
            "({} / {})",
            emit_index_expr_with_loop_const(a, loop_val),
            emit_index_expr_with_loop_const(b, loop_val)
        ),
        IndexExpr::Mod(a, b) => format!(
            "({} % {})",
            emit_index_expr_with_loop_const(a, loop_val),
            emit_index_expr_with_loop_const(b, loop_val)
        ),
    }
}

fn index_uses_load_int(expr: &IndexExpr) -> bool {
    match expr {
        IndexExpr::LoadInt { .. } | IndexExpr::LoadPtrInt { .. } => true,
        IndexExpr::Add(a, b)
        | IndexExpr::Sub(a, b)
        | IndexExpr::Mul(a, b)
        | IndexExpr::Div(a, b)
        | IndexExpr::Mod(a, b) => index_uses_load_int(a) || index_uses_load_int(b),
        IndexExpr::Select {
            then_val, else_val, ..
        } => index_uses_load_int(then_val) || index_uses_load_int(else_val),
        _ => false,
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
