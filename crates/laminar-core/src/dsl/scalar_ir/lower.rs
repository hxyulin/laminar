//! Unified `ScalarKernelSpec -> BlockKernel` lowering onto Laminar's 4-pass-verified `BlockIr`.
//!
//! Uses a single [`StmtSink`] abstraction so expression, index, and bound lowering is shared
//! identically between CTA-level (`BlockStmt`) and lane-level (`LaneStmt`) scopes, and uses
//! generic AST visitors for reduction hoisting and column-dependency analysis.

use std::collections::{HashMap, HashSet};

use anyhow::{Context as _, bail, ensure};

use crate::dsl::{
    abi::KernelAbi,
    block_dsl::{
        bdim_x, bid_x, bid_y, block_reduce, bool_lit, early_return_if, f32_lit, fma, gdim_x,
        gdim_y, grid_stride_for, i32_lit, l_add_assign, l_assign, l_fma_assign, l_for_u32, l_if,
        l_let, l_store_bf16, l_store_f16, l_store_global, lane_id, lane_pred, let_bool, let_u32,
        let_u64, load_bf16, load_e4m3, load_f16, load_global, mk_kernel, row_reduce_1d, select,
        tid_x, u32_lit, u64_lit, uniform_if, var, warp_id, warp_reduce,
    },
    block_ir::{
        AtomicOp, BlockBinaryOp, BlockExpr, BlockKernel, BlockReduceOp, BlockStmt, BlockType,
        LaneStmt, LaunchGeometry, MemSpace, PdlOp, ScalarType, SharedAlloc,
    },
    epilogue_expr::TileParam,
    schedule::{OccupancyContract, PdlPolicy, PdlTrigger, ReduceScope, TileSchedule},
    spec::QuantEncoding,
};

use super::{
    ScalarBinaryOp, ScalarBound, ScalarDomain, ScalarExpr, ScalarIndex, ScalarKernelSpec,
    ScalarReduceOp, ScalarStmt, ScalarUnaryOp,
};

/// Lowers a validated [`ScalarKernelSpec`] directly into a [`BlockKernel`] using default schedule.
///
/// # Errors
/// Returns an error if validation fails or an expression has an incompatible type.
pub fn lower_scalar_kernel_to_block_ir(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &ScalarKernelSpec,
) -> anyhow::Result<BlockKernel> {
    let default_sched = spec.default_schedule(PdlPolicy::disabled(), OccupancyContract::default());
    lower_scalar_kernel_to_block_ir_with_schedule(name, abi, launch, spec, &default_sched)
}

/// Lowers a validated [`ScalarKernelSpec`] directly into a [`BlockKernel`], honoring
/// `schedule.reduce_scope` (`Block` vs `Warp`), `schedule.pdl`, 2D group axes, expression/grid
/// bounds, `fp8_e4m3`, `erf`/`relu2`/`sign`, and `once`.
///
/// # Errors
/// Returns an error if validation fails or an expression has an incompatible type.
pub fn lower_scalar_kernel_to_block_ir_with_schedule(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &ScalarKernelSpec,
    schedule: &TileSchedule,
) -> anyhow::Result<BlockKernel> {
    spec.validate()?;

    let mut ctx = LowerCtx::new(&spec.params);
    let mut kernel = match &spec.domain {
        ScalarDomain::Map {
            var: idx_var,
            bound,
        } => {
            let threads = launch.block_dim[0];
            ctx.var_types.insert(idx_var.clone(), ScalarType::U32);
            let mut body = Vec::new();
            emit_pdl_head(&mut body, schedule.pdl);
            let bound_u32 = ctx.lower_bound_u32(bound, &mut body)?;
            let mut lane_body = Vec::new();
            for stmt in &spec.stmts {
                ctx.lower_lane_stmt(stmt, &mut lane_body)?;
            }
            body.push(grid_stride_for(
                idx_var,
                bid_x() * u32_lit(threads) + tid_x(),
                bound_u32,
                gdim_x() * u32_lit(threads),
                lane_body,
            ));
            emit_pdl_tail(&mut body, schedule.pdl);
            mk_kernel(name, abi, launch, Vec::new(), body)
        }
        ScalarDomain::ReduceRows {
            group_var,
            groups_bound,
            row_var,
            rows_bound,
            col_var,
            cols_bound,
        } => lower_reduce_rows(
            name,
            abi,
            launch,
            spec,
            schedule,
            &mut ctx,
            group_var.as_deref(),
            groups_bound.as_ref(),
            row_var,
            rows_bound,
            col_var,
            cols_bound,
        )?,
    };

    if schedule.pdl.enabled {
        kernel.pdl = schedule.pdl;
        kernel.populate_pdl_readonly_from_abi();
    }
    Ok(kernel)
}

fn emit_pdl_head(body: &mut Vec<BlockStmt>, pdl: PdlPolicy) {
    if pdl.enabled {
        body.push(BlockStmt::Pdl(PdlOp::Wait));
        if matches!(pdl.trigger, PdlTrigger::EarlyStage(_)) {
            body.push(BlockStmt::Pdl(PdlOp::Trigger));
        }
    }
}

fn emit_pdl_tail(body: &mut Vec<BlockStmt>, pdl: PdlPolicy) {
    if pdl.enabled
        && matches!(
            pdl.trigger,
            PdlTrigger::BeforeEpilogue | PdlTrigger::AfterStore
        )
    {
        body.push(BlockStmt::Pdl(PdlOp::Trigger));
    }
}

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Unpacks ReduceRows domain bounds (optional 2D group axis, block/warp reduce modes, PDL, once) and lowers multi-pass reductions."
)]
fn lower_reduce_rows(
    name: &str,
    abi: KernelAbi,
    launch: LaunchGeometry,
    spec: &ScalarKernelSpec,
    schedule: &TileSchedule,
    ctx: &mut LowerCtx,
    group_var: Option<&str>,
    groups_bound: Option<&ScalarBound>,
    row_var: &str,
    rows_bound: &ScalarBound,
    col_var: &str,
    cols_bound: &ScalarBound,
) -> anyhow::Result<BlockKernel> {
    let threads = launch.block_dim[0];
    let warp_mode = schedule.reduce_scope == ReduceScope::Warp;
    ensure!(
        !(warp_mode && matches!(rows_bound, ScalarBound::GridX)),
        "kernel `{name}`: `grid_rows` runs one row per block, add `reduce: block` to its schedule"
    );
    let total_reductions = count_reductions_stmts(&spec.stmts);
    let shared_allocs = if !warp_mode && total_reductions > 0 {
        vec![SharedAlloc::new(
            "s_red",
            ScalarType::F32,
            threads as usize,
            0,
        )]
    } else {
        Vec::new()
    };

    if let Some(gv) = group_var {
        ctx.var_types.insert(gv.to_owned(), ScalarType::U32);
    }
    ctx.var_types.insert(row_var.to_owned(), ScalarType::U32);
    ctx.var_types.insert(col_var.to_owned(), ScalarType::U32);

    let use_row_reduce_combinator = !warp_mode
        && group_var.is_none()
        && !schedule.pdl.enabled
        && matches!(
            (rows_bound, cols_bound),
            (ScalarBound::Param(_), ScalarBound::Param(_))
        )
        && !ctx.has_param("row")
        && !ctx.has_param("row_base");

    let row_base_name = if use_row_reduce_combinator {
        "row_base"
    } else {
        "l_row_base"
    };

    let mut prologue: Vec<BlockStmt> = Vec::new();
    let cols_u32_expr = match cols_bound {
        ScalarBound::Param(p) => {
            let ty = ctx.var_types.get(p).copied().unwrap_or(ScalarType::U32);
            coerce_expr(var(p), ty, ScalarType::U32)?
        }
        ScalarBound::Lit(n) => u32_lit(*n),
        other => {
            let e = ctx.lower_bound_u32(other, &mut prologue)?;
            prologue.push(let_u32("l_cols_bound", e));
            ctx.var_types
                .insert("l_cols_bound".to_owned(), ScalarType::U32);
            var("l_cols_bound")
        }
    };

    ctx.row_context = Some(RowContext {
        row_var: row_var.to_owned(),
        cols_expr_u32: cols_u32_expr.clone(),
        row_base_name: row_base_name.to_owned(),
    });

    let leader_cond = || {
        if warp_mode {
            var("l_r_valid").and(lane_id().eq_val(u32_lit(0)))
        } else {
            tid_x().eq_val(u32_lit(0))
        }
    };

    let emit_col_loop = |cta_body: &mut Vec<BlockStmt>, lane_body: Vec<LaneStmt>| {
        if warp_mode {
            cta_body.push(lane_pred(
                var("l_r_valid"),
                vec![l_for_u32(
                    col_var,
                    lane_id(),
                    cols_u32_expr.clone(),
                    u32_lit(32),
                    lane_body,
                )],
            ));
        } else {
            cta_body.push(grid_stride_for(
                col_var,
                tid_x(),
                cols_u32_expr.clone(),
                u32_lit(threads),
                lane_body,
            ));
        }
    };

    let lower_col_stmts_with_defs = |stmts: &[ScalarStmt],
                                     col_defs: &[ColDefEntry],
                                     stale: &HashSet<String>,
                                     ctx: &mut LowerCtx|
     -> anyhow::Result<Vec<LaneStmt>> {
        let needed = collect_needed_col_defs_stmts(stmts, col_defs);
        check_not_stale(&needed, stale)?;
        let saved_types = ctx.var_types.clone();
        let mut lane_body = Vec::new();
        for entry in &needed {
            ctx.lower_lane_stmt(&entry.stmt, &mut lane_body)?;
        }
        for s in stmts {
            ctx.lower_lane_stmt(s, &mut lane_body)?;
        }
        ctx.var_types = saved_types;
        Ok(lane_body)
    };

    let mut cta_body: Vec<BlockStmt> = Vec::new();
    let mut col_defs: Vec<ColDefEntry> = Vec::new();
    let mut col_def_names: HashSet<String> = HashSet::new();
    let mut stale_col_defs: HashSet<String> = HashSet::new();
    let mut pending_col_stmts: Vec<ScalarStmt> = Vec::new();
    let mut pending_written_bufs: HashSet<String> = HashSet::new();
    let mut next_red_id = 0usize;
    let mut remaining_reductions = total_reductions;

    let flush_pending_col = |pending: &mut Vec<ScalarStmt>,
                             pending_written: &mut HashSet<String>,
                             stale: &mut HashSet<String>,
                             cta_body: &mut Vec<BlockStmt>,
                             col_defs: &[ColDefEntry],
                             ctx: &mut LowerCtx|
     -> anyhow::Result<()> {
        if pending.is_empty() {
            return Ok(());
        }
        let stmts = std::mem::take(pending);
        let written = std::mem::take(pending_written);
        let lane_body = lower_col_stmts_with_defs(&stmts, col_defs, stale, ctx)?;
        emit_col_loop(cta_body, lane_body);
        mark_stale_col_defs_for_writes(col_defs, &written, stale);
        Ok(())
    };

    for orig_stmt in &spec.stmts {
        let mut stmt = orig_stmt.clone();

        if count_reductions_stmt(&stmt) > 0 {
            flush_pending_col(
                &mut pending_col_stmts,
                &mut pending_written_bufs,
                &mut stale_col_defs,
                &mut cta_body,
                &col_defs,
                ctx,
            )?;
            let mut extracted = Vec::new();
            hoist_reductions_in_stmt(&mut stmt, cols_bound, &mut next_red_id, &mut extracted);

            for (red_op, arg_expr, red_name) in extracted {
                remaining_reductions = remaining_reductions.saturating_sub(1);
                let acc_name = format!("l_acc_{red_name}");
                let (init_val, block_op) = match red_op {
                    ScalarReduceOp::Sum | ScalarReduceOp::Mean => (0.0_f32, BlockReduceOp::Sum),
                    ScalarReduceOp::Max => (-3.402_823_5e38_f32, BlockReduceOp::Max),
                    ScalarReduceOp::Min => (3.402_823_5e38_f32, BlockReduceOp::Min),
                };
                cta_body.push(BlockStmt::Let {
                    name: acc_name.clone(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: f32_lit(init_val),
                });

                let needed = collect_needed_col_defs_expr(&arg_expr, &col_defs);
                check_not_stale(&needed, &stale_col_defs)?;
                let saved_types = ctx.var_types.clone();
                let mut lane_body = Vec::new();
                for entry in &needed {
                    ctx.lower_lane_stmt(&entry.stmt, &mut lane_body)?;
                }
                if let (
                    ScalarReduceOp::Sum | ScalarReduceOp::Mean,
                    ScalarExpr::Binary {
                        op: ScalarBinaryOp::Mul,
                        lhs,
                        rhs,
                    },
                ) = (&red_op, &arg_expr)
                {
                    let (a_e, a_t) = ctx.lower_expr(lhs, &mut lane_body)?;
                    let (b_e, b_t) = ctx.lower_expr(rhs, &mut lane_body)?;
                    lane_body.push(l_fma_assign(
                        &acc_name,
                        coerce_expr(a_e, a_t, ScalarType::F32)?,
                        coerce_expr(b_e, b_t, ScalarType::F32)?,
                    ));
                } else {
                    let (v_e, v_t) = ctx.lower_expr(&arg_expr, &mut lane_body)?;
                    let v_f = coerce_expr(v_e, v_t, ScalarType::F32)?;
                    let update = match red_op {
                        ScalarReduceOp::Sum | ScalarReduceOp::Mean => l_add_assign(&acc_name, v_f),
                        ScalarReduceOp::Max => l_assign(&acc_name, var(&acc_name).max(v_f)),
                        ScalarReduceOp::Min => l_assign(&acc_name, var(&acc_name).min(v_f)),
                    };
                    lane_body.push(update);
                }
                ctx.var_types = saved_types;

                emit_col_loop(&mut cta_body, lane_body);
                if warp_mode {
                    cta_body.push(BlockStmt::Let {
                        name: red_name.clone(),
                        ty: BlockType::scalar(ScalarType::F32),
                        expr: warp_reduce(block_op, var(&acc_name)),
                    });
                } else {
                    cta_body.push(block_reduce(
                        &red_name,
                        block_op,
                        var(&acc_name),
                        "s_red",
                        threads,
                        remaining_reductions > 0,
                    ));
                }
                ctx.var_types.insert(red_name, ScalarType::F32);
            }
        }

        match stmt {
            ScalarStmt::Let {
                name: var_name,
                expr,
            } if expr_depends_on_col(&expr, col_var, &col_def_names) => {
                if !pending_written_bufs.is_empty()
                    && loaded_bufs_expr(&expr)
                        .iter()
                        .any(|b| pending_written_bufs.contains(b))
                {
                    flush_pending_col(
                        &mut pending_col_stmts,
                        &mut pending_written_bufs,
                        &mut stale_col_defs,
                        &mut cta_body,
                        &col_defs,
                        ctx,
                    )?;
                }
                let ty = ctx.infer_expr_type(&expr)?;
                ctx.var_types.insert(var_name.clone(), ty);
                col_def_names.insert(var_name.clone());
                stale_col_defs.remove(&var_name);
                col_defs.push(ColDefEntry {
                    targets: vec![var_name.clone()],
                    stmt: ScalarStmt::Let {
                        name: var_name,
                        expr,
                    },
                });
            }
            ScalarStmt::Let {
                name: var_name,
                expr,
            } => {
                flush_pending_col(
                    &mut pending_col_stmts,
                    &mut pending_written_bufs,
                    &mut stale_col_defs,
                    &mut cta_body,
                    &col_defs,
                    ctx,
                )?;
                if warp_mode && !loaded_bufs_expr(&expr).is_empty() {
                    let ty = ctx.infer_expr_type(&expr)?;
                    cta_body.push(BlockStmt::Let {
                        name: var_name.clone(),
                        ty: BlockType::scalar(ty),
                        expr: zero_lit_for_scalar_type(ty),
                    });
                    let mut lane_body = Vec::new();
                    let (be, ety) = ctx.lower_expr(&expr, &mut lane_body)?;
                    lane_body.push(l_assign(&var_name, coerce_expr(be, ety, ty)?));
                    cta_body.push(lane_pred(var("l_r_valid"), lane_body));
                    ctx.var_types.insert(var_name, ty);
                } else {
                    let (be, ty) = ctx.lower_expr(&expr, &mut cta_body)?;
                    cta_body.push(BlockStmt::Let {
                        name: var_name.clone(),
                        ty: BlockType::scalar(ty),
                        expr: be,
                    });
                    ctx.var_types.insert(var_name, ty);
                }
            }
            ScalarStmt::LetMut {
                name: var_name,
                expr,
            } => {
                if !pending_written_bufs.is_empty()
                    && loaded_bufs_expr(&expr)
                        .iter()
                        .any(|b| pending_written_bufs.contains(b))
                {
                    flush_pending_col(
                        &mut pending_col_stmts,
                        &mut pending_written_bufs,
                        &mut stale_col_defs,
                        &mut cta_body,
                        &col_defs,
                        ctx,
                    )?;
                }
                let ty = ctx.infer_expr_type(&expr)?;
                ctx.var_types.insert(var_name.clone(), ty);
                col_def_names.insert(var_name.clone());
                stale_col_defs.remove(&var_name);
                col_defs.push(ColDefEntry {
                    targets: vec![var_name.clone()],
                    stmt: ScalarStmt::LetMut {
                        name: var_name,
                        expr,
                    },
                });
            }
            ref pure_stmt
                if matches!(
                    pure_stmt,
                    ScalarStmt::Assign { .. } | ScalarStmt::For { .. } | ScalarStmt::If { .. }
                ) && is_pure_col_mutating_stmt(pure_stmt, &col_def_names) =>
            {
                if !pending_written_bufs.is_empty()
                    && loaded_bufs_stmt(pure_stmt)
                        .iter()
                        .any(|b| pending_written_bufs.contains(b))
                {
                    flush_pending_col(
                        &mut pending_col_stmts,
                        &mut pending_written_bufs,
                        &mut stale_col_defs,
                        &mut cta_body,
                        &col_defs,
                        ctx,
                    )?;
                }
                col_defs.push(ColDefEntry {
                    targets: collect_mutated_vars_stmt(pure_stmt),
                    stmt: stmt.clone(),
                });
            }
            ScalarStmt::Once { body } => {
                flush_pending_col(
                    &mut pending_col_stmts,
                    &mut pending_written_bufs,
                    &mut stale_col_defs,
                    &mut cta_body,
                    &col_defs,
                    ctx,
                )?;
                let mut written = HashSet::new();
                let saved_types = ctx.var_types.clone();
                let mut lane_body = Vec::new();
                for s in &body {
                    collect_written_bufs_stmt(s, &mut written);
                    ctx.lower_lane_stmt(s, &mut lane_body)?;
                }
                ctx.var_types = saved_types;
                cta_body.push(lane_pred(leader_cond(), lane_body));
                mark_stale_col_defs_for_writes(&col_defs, &written, &mut stale_col_defs);
            }
            ScalarStmt::Store {
                ref buf,
                ref index,
                ref value,
            } if !index_depends_on_col(index, col_var, &col_def_names)
                && !expr_depends_on_col(value, col_var, &col_def_names) =>
            {
                flush_pending_col(
                    &mut pending_col_stmts,
                    &mut pending_written_bufs,
                    &mut stale_col_defs,
                    &mut cta_body,
                    &col_defs,
                    ctx,
                )?;
                let mut lane_body = Vec::new();
                ctx.lower_store_lane(buf, index, value, &mut lane_body)?;
                cta_body.push(lane_pred(leader_cond(), lane_body));
                mark_stale_col_defs_for_writes(
                    &col_defs,
                    &HashSet::from([buf.clone()]),
                    &mut stale_col_defs,
                );
            }
            ScalarStmt::AtomicAdd {
                ref buf,
                ref index,
                ref value,
            } if !index_depends_on_col(index, col_var, &col_def_names)
                && !expr_depends_on_col(value, col_var, &col_def_names) =>
            {
                flush_pending_col(
                    &mut pending_col_stmts,
                    &mut pending_written_bufs,
                    &mut stale_col_defs,
                    &mut cta_body,
                    &col_defs,
                    ctx,
                )?;
                let mut lane_body = Vec::new();
                ctx.lower_atomic_add_lane(buf, index, value, &mut lane_body)?;
                cta_body.push(lane_pred(leader_cond(), lane_body));
                mark_stale_col_defs_for_writes(
                    &col_defs,
                    &HashSet::from([buf.clone()]),
                    &mut stale_col_defs,
                );
            }
            ScalarStmt::If {
                cond,
                then_stmts,
                else_stmts,
            } if !expr_depends_on_col(&cond, col_var, &col_def_names) => {
                flush_pending_col(
                    &mut pending_col_stmts,
                    &mut pending_written_bufs,
                    &mut stale_col_defs,
                    &mut cta_body,
                    &col_defs,
                    ctx,
                )?;
                let mut branch_written = HashSet::new();
                for s in then_stmts.iter().chain(&else_stmts) {
                    collect_written_bufs_stmt(s, &mut branch_written);
                }
                let then_lane = if then_stmts.is_empty() {
                    Vec::new()
                } else {
                    lower_col_stmts_with_defs(&then_stmts, &col_defs, &stale_col_defs, ctx)?
                };
                let else_lane = if else_stmts.is_empty() {
                    Vec::new()
                } else {
                    lower_col_stmts_with_defs(&else_stmts, &col_defs, &stale_col_defs, ctx)?
                };
                if warp_mode {
                    let mut outer_lane = Vec::new();
                    let (cond_e, cond_t) = ctx.lower_expr(&cond, &mut outer_lane)?;
                    ensure!(
                        cond_t == ScalarType::Bool,
                        "`if` condition must be boolean, got {cond_t:?}"
                    );
                    let wrap = |lb: Vec<LaneStmt>| {
                        if lb.is_empty() {
                            Vec::new()
                        } else {
                            vec![l_for_u32(
                                col_var,
                                lane_id(),
                                cols_u32_expr.clone(),
                                u32_lit(32),
                                lb,
                            )]
                        }
                    };
                    outer_lane.push(l_if(cond_e, wrap(then_lane), wrap(else_lane)));
                    cta_body.push(lane_pred(var("l_r_valid"), outer_lane));
                } else {
                    let (cond_e, cond_t) = ctx.lower_expr(&cond, &mut cta_body)?;
                    ensure!(
                        cond_t == ScalarType::Bool,
                        "`if` condition must be boolean, got {cond_t:?}"
                    );
                    let wrap = |lb: Vec<LaneStmt>| {
                        if lb.is_empty() {
                            Vec::new()
                        } else {
                            vec![grid_stride_for(
                                col_var,
                                tid_x(),
                                cols_u32_expr.clone(),
                                u32_lit(threads),
                                lb,
                            )]
                        }
                    };
                    cta_body.push(uniform_if(cond_e, wrap(then_lane), wrap(else_lane)));
                }
                mark_stale_col_defs_for_writes(&col_defs, &branch_written, &mut stale_col_defs);
            }
            other => {
                collect_written_bufs_stmt(&other, &mut pending_written_bufs);
                pending_col_stmts.push(other);
            }
        }
    }

    flush_pending_col(
        &mut pending_col_stmts,
        &mut pending_written_bufs,
        &mut stale_col_defs,
        &mut cta_body,
        &col_defs,
        ctx,
    )?;
    emit_pdl_tail(&mut cta_body, schedule.pdl);

    if use_row_reduce_combinator
        && let (ScalarBound::Param(rows_p), ScalarBound::Param(cols_p)) = (rows_bound, cols_bound)
    {
        return Ok(row_reduce_1d(
            name,
            abi,
            launch,
            rows_p,
            cols_p,
            shared_allocs,
            |row, _row_base| {
                let mut body = Vec::with_capacity(cta_body.len() + 1);
                if row_var != "row" {
                    body.push(let_u32(row_var, row));
                }
                body.extend(cta_body);
                body
            },
        ));
    }

    let mut full_body: Vec<BlockStmt> = Vec::new();
    // Emit Pdl(Wait) before any UniformEarlyReturn so every exit path is dominated by PDL wait (#5088).
    emit_pdl_head(&mut full_body, schedule.pdl);
    if let (Some(gv), Some(gb)) = (group_var, groups_bound) {
        full_body.push(let_u32(gv, bid_y()));
        if !matches!(gb, ScalarBound::GridY) {
            let gb_u32 = ctx.lower_bound_u32(gb, &mut full_body)?;
            full_body.push(early_return_if(var(gv).ge(gb_u32)));
        }
    }
    if warp_mode {
        full_body.push(let_u32(
            row_var,
            bid_x() * (bdim_x() >> u32_lit(5)) + warp_id(),
        ));
        let r_valid_expr = if matches!(rows_bound, ScalarBound::GridX) {
            bool_lit(true)
        } else {
            let rb_u32 = ctx.lower_bound_u32(rows_bound, &mut full_body)?;
            var(row_var).lt(rb_u32)
        };
        full_body.push(let_bool("l_r_valid", r_valid_expr));
        full_body.extend(prologue);
        full_body.push(let_u64(
            row_base_name,
            select(
                var("l_r_valid"),
                var(row_var).to_u64() * cols_u32_expr.to_u64(),
                u64_lit(0),
            ),
        ));
    } else {
        full_body.push(let_u32(row_var, bid_x()));
        if !matches!(rows_bound, ScalarBound::GridX) {
            let rb_u32 = ctx.lower_bound_u32(rows_bound, &mut full_body)?;
            full_body.push(early_return_if(var(row_var).ge(rb_u32)));
        }
        full_body.extend(prologue);
        full_body.push(let_u64(
            row_base_name,
            var(row_var).to_u64() * cols_u32_expr.to_u64(),
        ));
    }
    full_body.extend(cta_body);
    Ok(mk_kernel(name, abi, launch, shared_allocs, full_body))
}

fn zero_lit_for_scalar_type(ty: ScalarType) -> BlockExpr {
    match ty {
        ScalarType::Bool => bool_lit(false),
        ScalarType::F32 => f32_lit(0.0),
        ScalarType::F64 => BlockExpr::FloatLit(0.0, ScalarType::F64),
        ScalarType::F16 => BlockExpr::FloatLit(0.0, ScalarType::F16),
        ScalarType::Bf16 => BlockExpr::FloatLit(0.0, ScalarType::Bf16),
        ScalarType::I64 => BlockExpr::IntLit(0, ScalarType::I64),
        ScalarType::U64 => u64_lit(0),
        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 => i32_lit(0).cast(ty),
        ScalarType::U8 | ScalarType::Fp8E4m3 | ScalarType::U16 | ScalarType::U32 => {
            u32_lit(0).cast(ty)
        }
    }
}

/// Abstracts emitting a temporary `let` binding into either `Vec<LaneStmt>` or `Vec<BlockStmt>`,
/// eliminating duplicate CTA vs lane expression/index/bound lowering paths.
trait StmtSink {
    const USE_ROW_BASE_FAST_PATH: bool;
    const SCOPE_NAME: &'static str;
    fn push_let(&mut self, name: String, ty: ScalarType, expr: BlockExpr);
}

impl StmtSink for Vec<LaneStmt> {
    const USE_ROW_BASE_FAST_PATH: bool = true;
    const SCOPE_NAME: &'static str = "lane";
    fn push_let(&mut self, name: String, ty: ScalarType, expr: BlockExpr) {
        self.push(l_let(&name, ty, expr));
    }
}

impl StmtSink for Vec<BlockStmt> {
    const USE_ROW_BASE_FAST_PATH: bool = false;
    const SCOPE_NAME: &'static str = "CTA";
    fn push_let(&mut self, name: String, ty: ScalarType, expr: BlockExpr) {
        self.push(BlockStmt::Let {
            name,
            ty: BlockType::scalar(ty),
            expr,
        });
    }
}

struct RowContext {
    row_var: String,
    cols_expr_u32: BlockExpr,
    row_base_name: String,
}

struct LowerCtx {
    buffers: HashMap<String, QuantEncoding>,
    var_types: HashMap<String, ScalarType>,
    param_names: HashSet<String>,
    row_context: Option<RowContext>,
    temp_counter: usize,
}

impl LowerCtx {
    fn new(params: &[TileParam]) -> Self {
        let mut buffers = HashMap::new();
        let mut var_types = HashMap::new();
        let mut param_names = HashSet::new();
        for p in params {
            match p {
                TileParam::Buffer { name, encoding, .. } => {
                    param_names.insert(name.clone());
                    buffers.insert(name.clone(), *encoding);
                }
                TileParam::Scalar { name, encoding } => {
                    param_names.insert(name.clone());
                    var_types.insert(name.clone(), ScalarType::from_quant_encoding(*encoding));
                }
            }
        }
        Self {
            buffers,
            var_types,
            param_names,
            row_context: None,
            temp_counter: 0,
        }
    }

    fn has_param(&self, name: &str) -> bool {
        self.param_names.contains(name)
    }

    fn fresh_temp(&mut self, prefix: &str) -> String {
        let id = self.temp_counter;
        self.temp_counter += 1;
        format!("l_{prefix}_{id}")
    }

    fn lower_bound_u32<S: StmtSink>(
        &mut self,
        bound: &ScalarBound,
        out: &mut S,
    ) -> anyhow::Result<BlockExpr> {
        match bound {
            ScalarBound::Lit(n) => Ok(u32_lit(*n)),
            ScalarBound::GridX => Ok(gdim_x()),
            ScalarBound::GridY => Ok(gdim_y()),
            ScalarBound::Param(p) => {
                let ty = *self
                    .var_types
                    .get(p)
                    .with_context(|| format!("unknown bound parameter `{p}`"))?;
                ensure!(ty.is_int(), "bound `{p}` must be an integer, got {ty:?}");
                coerce_expr(var(p), ty, ScalarType::U32)
            }
            ScalarBound::Expr(expr) => {
                let (e, ty) = self.lower_expr(expr, out)?;
                ensure!(
                    ty.is_int(),
                    "bound expression must be an integer, got {ty:?}"
                );
                coerce_expr(e, ty, ScalarType::U32)
            }
        }
    }

    fn loaded_scalar_type(&self, buf: &str) -> anyhow::Result<ScalarType> {
        let enc = *self
            .buffers
            .get(buf)
            .with_context(|| format!("unknown buffer `{buf}`"))?;
        Ok(match enc {
            QuantEncoding::Bf16
            | QuantEncoding::F16
            | QuantEncoding::F32
            | QuantEncoding::Fp8E4m3 => ScalarType::F32,
            other => ScalarType::from_quant_encoding(other),
        })
    }

    fn infer_expr_type(&self, expr: &ScalarExpr) -> anyhow::Result<ScalarType> {
        match expr {
            ScalarExpr::Float(_) | ScalarExpr::Fma { .. } | ScalarExpr::Reduce { .. } => {
                Ok(ScalarType::F32)
            }
            ScalarExpr::Int(v) => Ok(if *v > u64::from(u32::MAX) {
                ScalarType::U64
            } else {
                ScalarType::U32
            }),
            ScalarExpr::Bool(_) => Ok(ScalarType::Bool),
            ScalarExpr::Var(name) => {
                if let Some(&ty) = self.var_types.get(name) {
                    Ok(ty)
                } else if name == "grid_rows" || name == "grid_groups" {
                    Ok(ScalarType::U32)
                } else {
                    bail!("unknown variable `{name}`")
                }
            }
            ScalarExpr::Load { buf, .. } => self.loaded_scalar_type(buf),
            ScalarExpr::Unary { op, expr } => {
                let inner = self.infer_expr_type(expr)?;
                Ok(match op {
                    ScalarUnaryOp::Neg => {
                        if inner.is_float() || inner.is_signed_int() {
                            inner
                        } else if inner == ScalarType::U64 {
                            ScalarType::I64
                        } else {
                            ScalarType::I32
                        }
                    }
                    ScalarUnaryOp::Not => ScalarType::Bool,
                    ScalarUnaryOp::CastU32 => ScalarType::U32,
                    ScalarUnaryOp::CastI32 => ScalarType::I32,
                    ScalarUnaryOp::CastU64 => ScalarType::U64,
                    ScalarUnaryOp::CastI64 => ScalarType::I64,
                    _ => ScalarType::F32,
                })
            }
            ScalarExpr::Binary { op, lhs, rhs } => {
                let lt = self.infer_expr_type(lhs)?;
                let rt = self.infer_expr_type(rhs)?;
                Ok(match op {
                    ScalarBinaryOp::Eq
                    | ScalarBinaryOp::Ne
                    | ScalarBinaryOp::Lt
                    | ScalarBinaryOp::Le
                    | ScalarBinaryOp::Gt
                    | ScalarBinaryOp::Ge
                    | ScalarBinaryOp::And
                    | ScalarBinaryOp::Or => ScalarType::Bool,
                    ScalarBinaryOp::Pow => ScalarType::F32,
                    ScalarBinaryOp::BitAnd | ScalarBinaryOp::BitOr | ScalarBinaryOp::BitXor => {
                        ensure!(
                            lt.is_int() && rt.is_int(),
                            "bitwise operator requires integer operands, got {lt:?} and {rt:?}"
                        );
                        common_numeric_type(lt, rt)
                    }
                    ScalarBinaryOp::Shl | ScalarBinaryOp::Shr => {
                        ensure!(
                            lt.is_int() && rt.is_int(),
                            "shift operator requires integer operands, got {lt:?} and {rt:?}"
                        );
                        shift_lhs_type(lt)
                    }
                    _ => common_numeric_type(lt, rt),
                })
            }
            ScalarExpr::Clamp { x, lo, hi } => Ok(common_numeric_type(
                common_numeric_type(self.infer_expr_type(x)?, self.infer_expr_type(lo)?),
                self.infer_expr_type(hi)?,
            )),
            ScalarExpr::Select {
                then_val, else_val, ..
            } => Ok(common_numeric_type(
                self.infer_expr_type(then_val)?,
                self.infer_expr_type(else_val)?,
            )),
        }
    }

    fn lower_lane_stmt(
        &mut self,
        stmt: &ScalarStmt,
        out: &mut Vec<LaneStmt>,
    ) -> anyhow::Result<()> {
        match stmt {
            ScalarStmt::Let { name, expr } | ScalarStmt::LetMut { name, expr } => {
                let (be, ty) = self.lower_expr(expr, out)?;
                out.push(l_let(name, ty, be));
                self.var_types.insert(name.clone(), ty);
            }
            ScalarStmt::Assign { name, expr } => {
                let target_ty = *self
                    .var_types
                    .get(name)
                    .with_context(|| format!("assignment to unknown variable `{name}`"))?;
                let (be, ty) = self.lower_expr(expr, out)?;
                out.push(l_assign(name, coerce_expr(be, ty, target_ty)?));
            }
            ScalarStmt::Store { buf, index, value } => {
                self.lower_store_lane(buf, index, value, out)?;
            }
            ScalarStmt::AtomicAdd { buf, index, value } => {
                self.lower_atomic_add_lane(buf, index, value, out)?;
            }
            ScalarStmt::If {
                cond,
                then_stmts,
                else_stmts,
            } => {
                let (cond_e, cond_t) = self.lower_expr(cond, out)?;
                ensure!(
                    cond_t == ScalarType::Bool,
                    "`if` condition must be boolean, got {cond_t:?}"
                );
                let saved = self.var_types.clone();
                let mut then_body = Vec::new();
                for s in then_stmts {
                    self.lower_lane_stmt(s, &mut then_body)?;
                }
                self.var_types = saved.clone();
                let mut else_body = Vec::new();
                for s in else_stmts {
                    self.lower_lane_stmt(s, &mut else_body)?;
                }
                self.var_types = saved;
                out.push(l_if(cond_e, then_body, else_body));
            }
            ScalarStmt::Once { .. } => {
                bail!(
                    "internal error: `once` block cannot be nested inside lane-level control flow"
                )
            }
            ScalarStmt::For {
                var: loop_var,
                bound,
                body,
            } => {
                let end_expr = self.lower_bound_u32(bound, out)?;
                let saved = self.var_types.clone();
                self.var_types.insert(loop_var.clone(), ScalarType::U32);
                let mut loop_body = Vec::new();
                for s in body {
                    self.lower_lane_stmt(s, &mut loop_body)?;
                }
                self.var_types = saved;
                out.push(l_for_u32(
                    loop_var,
                    u32_lit(0),
                    end_expr,
                    u32_lit(1),
                    loop_body,
                ));
            }
        }
        Ok(())
    }

    fn lower_store_lane(
        &mut self,
        buf: &str,
        index: &ScalarIndex,
        value: &ScalarExpr,
        out: &mut Vec<LaneStmt>,
    ) -> anyhow::Result<()> {
        let idx_u64 = self.lower_index(index, out)?;
        let (rhs_e, rhs_t) = self.lower_expr(value, out)?;
        let enc = *self
            .buffers
            .get(buf)
            .with_context(|| format!("unknown store buffer `{buf}`"))?;
        let stmt = match enc {
            QuantEncoding::Bf16 => {
                l_store_bf16(buf, idx_u64, coerce_expr(rhs_e, rhs_t, ScalarType::F32)?)
            }
            QuantEncoding::F16 => {
                l_store_f16(buf, idx_u64, coerce_expr(rhs_e, rhs_t, ScalarType::F32)?)
            }
            QuantEncoding::Fp8E4m3 => l_store_global(
                buf,
                ScalarType::U8,
                idx_u64,
                coerce_expr(rhs_e, rhs_t, ScalarType::F32)?.f32_to_e4m3(),
            ),
            other => {
                let elem_ty = ScalarType::from_quant_encoding(other);
                l_store_global(buf, elem_ty, idx_u64, coerce_expr(rhs_e, rhs_t, elem_ty)?)
            }
        };
        out.push(stmt);
        Ok(())
    }

    fn lower_atomic_add_lane(
        &mut self,
        buf: &str,
        index: &ScalarIndex,
        value: &ScalarExpr,
        out: &mut Vec<LaneStmt>,
    ) -> anyhow::Result<()> {
        let idx_u64 = self.lower_index(index, out)?;
        let (rhs_e, rhs_t) = self.lower_expr(value, out)?;
        let enc = *self
            .buffers
            .get(buf)
            .with_context(|| format!("unknown atomic_add buffer `{buf}`"))?;
        let elem_ty = ScalarType::from_quant_encoding(enc);
        out.push(LaneStmt::AtomicRmw {
            space: MemSpace::Global,
            buf: buf.to_owned(),
            elem_ty,
            index: idx_u64,
            op: AtomicOp::Add,
            value: coerce_expr(rhs_e, rhs_t, elem_ty)?,
            dst: None,
        });
        Ok(())
    }

    fn lower_index<S: StmtSink>(
        &mut self,
        index: &ScalarIndex,
        out: &mut S,
    ) -> anyhow::Result<BlockExpr> {
        match index {
            ScalarIndex::Idx1(e) => {
                let (be, ty) = self.lower_expr(e, out)?;
                coerce_to_u64_index(be, ty)
            }
            ScalarIndex::Idx2(r_expr, c_expr) => {
                if S::USE_ROW_BASE_FAST_PATH
                    && let Some(rc) = &self.row_context
                    && matches!(r_expr.as_ref(), ScalarExpr::Var(v) if v == &rc.row_var)
                {
                    let row_base = var(&rc.row_base_name);
                    let (ce, ct) = self.lower_expr(c_expr, out)?;
                    return Ok(row_base + coerce_to_u64_index(ce, ct)?);
                }
                let cols_u64 = self
                    .row_context
                    .as_ref()
                    .context("2D index requires reduce_rows context")?
                    .cols_expr_u32
                    .clone()
                    .to_u64();
                let (re, rt) = self.lower_expr(r_expr, out)?;
                let (ce, ct) = self.lower_expr(c_expr, out)?;
                Ok(coerce_to_u64_index(re, rt)? * cols_u64 + coerce_to_u64_index(ce, ct)?)
            }
        }
    }

    fn lower_load(&self, buf: &str, idx_u64: BlockExpr) -> anyhow::Result<(BlockExpr, ScalarType)> {
        let enc = *self
            .buffers
            .get(buf)
            .with_context(|| format!("unknown load buffer `{buf}`"))?;
        Ok(match enc {
            QuantEncoding::Bf16 => (load_bf16(buf, idx_u64), ScalarType::F32),
            QuantEncoding::F16 => (load_f16(buf, idx_u64), ScalarType::F32),
            QuantEncoding::Fp8E4m3 => (load_e4m3(buf, idx_u64), ScalarType::F32),
            QuantEncoding::F32 => (load_global(buf, ScalarType::F32, idx_u64), ScalarType::F32),
            other => {
                let elem_ty = ScalarType::from_quant_encoding(other);
                (load_global(buf, elem_ty, idx_u64), elem_ty)
            }
        })
    }

    fn spill_if_not_var<S: StmtSink>(
        &mut self,
        prefix: &str,
        expr: BlockExpr,
        out: &mut S,
    ) -> BlockExpr {
        if matches!(expr, BlockExpr::Var(_)) {
            expr
        } else {
            let tmp = self.fresh_temp(prefix);
            out.push_let(tmp.clone(), ScalarType::F32, expr);
            var(&tmp)
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Lowers all ScalarExpr variants into typed BlockIr expressions."
    )]
    fn lower_expr<S: StmtSink>(
        &mut self,
        expr: &ScalarExpr,
        out: &mut S,
    ) -> anyhow::Result<(BlockExpr, ScalarType)> {
        match expr {
            ScalarExpr::Float(v) => Ok((f32_lit(*v as f32), ScalarType::F32)),
            ScalarExpr::Int(v) => {
                if *v > u64::from(u32::MAX) {
                    Ok((u64_lit(*v), ScalarType::U64))
                } else {
                    Ok((u32_lit(*v as u32), ScalarType::U32))
                }
            }
            ScalarExpr::Bool(b) => Ok((BlockExpr::BoolLit(*b), ScalarType::Bool)),
            ScalarExpr::Var(name) => {
                if let Some(&ty) = self.var_types.get(name) {
                    Ok((var(name), ty))
                } else if name == "grid_rows" {
                    Ok((gdim_x(), ScalarType::U32))
                } else if name == "grid_groups" {
                    Ok((gdim_y(), ScalarType::U32))
                } else {
                    bail!("unknown variable `{name}`")
                }
            }
            ScalarExpr::Load { buf, index } => {
                let idx = self.lower_index(index, out)?;
                self.lower_load(buf, idx)
            }
            ScalarExpr::Unary {
                op: ScalarUnaryOp::Gelu,
                expr: inner,
            } => {
                let (x_e, x_t) = self.lower_expr(inner, out)?;
                let x_v =
                    self.spill_if_not_var("gelu", coerce_expr(x_e, x_t, ScalarType::F32)?, out);
                Ok((gelu_tanh_expr(&x_v), ScalarType::F32))
            }
            ScalarExpr::Unary {
                op: ScalarUnaryOp::Relu2,
                expr: inner,
            } => {
                let (x_e, x_t) = self.lower_expr(inner, out)?;
                let tmp = self.fresh_temp("relu2");
                out.push_let(
                    tmp.clone(),
                    ScalarType::F32,
                    coerce_expr(x_e, x_t, ScalarType::F32)?.max(f32_lit(0.0)),
                );
                Ok((var(&tmp) * var(&tmp), ScalarType::F32))
            }
            ScalarExpr::Unary {
                op: ScalarUnaryOp::Sign,
                expr: inner,
            } => {
                let (x_e, x_t) = self.lower_expr(inner, out)?;
                let x_v =
                    self.spill_if_not_var("sign", coerce_expr(x_e, x_t, ScalarType::F32)?, out);
                Ok((sign_expr(&x_v), ScalarType::F32))
            }
            ScalarExpr::Unary {
                op: ScalarUnaryOp::Erf,
                expr: inner,
            } => {
                let (x_e, x_t) = self.lower_expr(inner, out)?;
                let x_v =
                    self.spill_if_not_var("erfx", coerce_expr(x_e, x_t, ScalarType::F32)?, out);
                let ax_name = self.fresh_temp("erfax");
                out.push_let(ax_name.clone(), ScalarType::F32, x_v.clone().abs());
                let t_name = self.fresh_temp("erft");
                out.push_let(
                    t_name.clone(),
                    ScalarType::F32,
                    f32_lit(1.0) / fma(f32_lit(0.327_591_1), var(&ax_name), f32_lit(1.0)),
                );
                let y_name = self.fresh_temp("erfy");
                out.push_let(
                    y_name.clone(),
                    ScalarType::F32,
                    erf_mag_expr(&var(&ax_name), &var(&t_name)),
                );
                Ok((
                    select(x_v.lt(f32_lit(0.0)), -var(&y_name), var(&y_name)),
                    ScalarType::F32,
                ))
            }
            ScalarExpr::Unary { op, expr: inner } => {
                let (e, t) = self.lower_expr(inner, out)?;
                lower_unary_op(*op, e, t)
            }
            ScalarExpr::Binary { op, lhs, rhs } => {
                let (le, lt) = self.lower_expr(lhs, out)?;
                let (re, rt) = self.lower_expr(rhs, out)?;
                lower_binary_op(*op, le, lt, re, rt)
            }
            ScalarExpr::Clamp { x, lo, hi } => {
                let (xe, xt) = self.lower_expr(x, out)?;
                let (loe, lot) = self.lower_expr(lo, out)?;
                let (hie, hit) = self.lower_expr(hi, out)?;
                let ty = common_numeric_type(common_numeric_type(xt, lot), hit);
                Ok((
                    coerce_expr(xe, xt, ty)?
                        .clamp(coerce_expr(loe, lot, ty)?, coerce_expr(hie, hit, ty)?),
                    ty,
                ))
            }
            ScalarExpr::Fma { a, b, c } => {
                let (ae, at) = self.lower_expr(a, out)?;
                let (be, bt) = self.lower_expr(b, out)?;
                let (ce, ct) = self.lower_expr(c, out)?;
                Ok((
                    fma(
                        coerce_expr(ae, at, ScalarType::F32)?,
                        coerce_expr(be, bt, ScalarType::F32)?,
                        coerce_expr(ce, ct, ScalarType::F32)?,
                    ),
                    ScalarType::F32,
                ))
            }
            ScalarExpr::Select {
                cond,
                then_val,
                else_val,
            } => {
                let (ce, ct) = self.lower_expr(cond, out)?;
                ensure!(
                    ct == ScalarType::Bool,
                    "`select` condition must be boolean, got {ct:?}"
                );
                let (te, tt) = self.lower_expr(then_val, out)?;
                let (ee, et) = self.lower_expr(else_val, out)?;
                let ty = common_numeric_type(tt, et);
                Ok((
                    select(ce, coerce_expr(te, tt, ty)?, coerce_expr(ee, et, ty)?),
                    ty,
                ))
            }
            ScalarExpr::Reduce { op, .. } => {
                bail!(
                    "internal error: unhoisted reduction `{}` reached {} lowering",
                    op.fn_name(),
                    S::SCOPE_NAME
                )
            }
        }
    }
}

fn gelu_tanh_expr(x: &BlockExpr) -> BlockExpr {
    let x3 = x * x * x;
    let inner = f32_lit(0.797_884_6) * (x + f32_lit(0.044_715) * x3);
    f32_lit(0.5) * x * (f32_lit(1.0) + inner.tanh())
}

fn sign_expr(x: &BlockExpr) -> BlockExpr {
    select(
        x.clone().gt(f32_lit(0.0)),
        f32_lit(1.0),
        select(x.clone().lt(f32_lit(0.0)), f32_lit(-1.0), f32_lit(0.0)),
    )
}

fn erf_mag_expr(ax: &BlockExpr, t: &BlockExpr) -> BlockExpr {
    let p = fma(t.clone(), f32_lit(1.061_405_4), f32_lit(-1.453_152));
    let p = fma(p, t.clone(), f32_lit(1.421_413_7));
    let p = fma(p, t.clone(), f32_lit(-0.284_496_74));
    let p = fma(p, t.clone(), f32_lit(0.254_829_6));
    f32_lit(1.0) - (p * t.clone()) * (-(ax * ax)).exp()
}

#[expect(
    clippy::too_many_lines,
    reason = "Lowers all ScalarUnaryOp variants into BlockIr unary/math expressions."
)]
fn lower_unary_op(
    op: ScalarUnaryOp,
    expr: BlockExpr,
    ty: ScalarType,
) -> anyhow::Result<(BlockExpr, ScalarType)> {
    Ok(match op {
        ScalarUnaryOp::Neg => {
            if ty.is_float() || ty.is_signed_int() {
                (-expr, ty)
            } else if ty == ScalarType::U64 {
                let signed = match expr {
                    BlockExpr::UIntLit(n, _) => BlockExpr::IntLit(n.cast_signed(), ScalarType::I64),
                    other => other.cast(ScalarType::I64),
                };
                (-signed, ScalarType::I64)
            } else {
                let signed = match expr {
                    BlockExpr::UIntLit(n, _) => i32_lit((n as u32).cast_signed()),
                    other => other.to_i32(),
                };
                (-signed, ScalarType::I32)
            }
        }
        ScalarUnaryOp::Not => {
            ensure!(ty == ScalarType::Bool, "`!` requires boolean operand");
            (!expr, ScalarType::Bool)
        }
        ScalarUnaryOp::Silu => (
            coerce_expr(expr, ty, ScalarType::F32)?.silu(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Sigmoid => (
            coerce_expr(expr, ty, ScalarType::F32)?.sigmoid(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Relu => (
            coerce_expr(expr, ty, ScalarType::F32)?.max(f32_lit(0.0)),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Relu2 => {
            let r = coerce_expr(expr, ty, ScalarType::F32)?.max(f32_lit(0.0));
            (r.clone() * r, ScalarType::F32)
        }
        ScalarUnaryOp::Sign => (
            sign_expr(&coerce_expr(expr, ty, ScalarType::F32)?),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Erf => {
            let x = coerce_expr(expr, ty, ScalarType::F32)?;
            let ax = x.clone().abs();
            let t = f32_lit(1.0) / fma(f32_lit(0.327_591_1), ax.clone(), f32_lit(1.0));
            let y = erf_mag_expr(&ax, &t);
            (select(x.lt(f32_lit(0.0)), -y.clone(), y), ScalarType::F32)
        }
        ScalarUnaryOp::Exp => (
            coerce_expr(expr, ty, ScalarType::F32)?.exp(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Log => (
            coerce_expr(expr, ty, ScalarType::F32)?.log(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Sqrt => (
            coerce_expr(expr, ty, ScalarType::F32)?.sqrt(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Rsqrt => (
            coerce_expr(expr, ty, ScalarType::F32)?.rsqrt(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Abs => (
            coerce_expr(expr, ty, ScalarType::F32)?.abs(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Tanh => (
            coerce_expr(expr, ty, ScalarType::F32)?.tanh(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Floor => (
            coerce_expr(expr, ty, ScalarType::F32)?.floor(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Ceil => (
            coerce_expr(expr, ty, ScalarType::F32)?.ceil(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Sin => (
            coerce_expr(expr, ty, ScalarType::F32)?.sin(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Cos => (
            coerce_expr(expr, ty, ScalarType::F32)?.cos(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::Gelu => (
            gelu_tanh_expr(&coerce_expr(expr, ty, ScalarType::F32)?),
            ScalarType::F32,
        ),
        ScalarUnaryOp::CastF32 => (coerce_expr(expr, ty, ScalarType::F32)?, ScalarType::F32),
        ScalarUnaryOp::CastU32 => (coerce_expr(expr, ty, ScalarType::U32)?, ScalarType::U32),
        ScalarUnaryOp::CastI32 => (coerce_expr(expr, ty, ScalarType::I32)?, ScalarType::I32),
        ScalarUnaryOp::CastU64 => (coerce_expr(expr, ty, ScalarType::U64)?, ScalarType::U64),
        ScalarUnaryOp::CastI64 => (coerce_expr(expr, ty, ScalarType::I64)?, ScalarType::I64),
        ScalarUnaryOp::RoundToBf16 => (
            coerce_expr(expr, ty, ScalarType::F32)?
                .f32_to_bf16()
                .bf16_to_f32(),
            ScalarType::F32,
        ),
        ScalarUnaryOp::RoundToF16 => (
            coerce_expr(expr, ty, ScalarType::F32)?
                .f32_to_f16()
                .f16_to_f32(),
            ScalarType::F32,
        ),
    })
}

const fn shift_lhs_type(lt: ScalarType) -> ScalarType {
    match lt {
        ScalarType::I64 => ScalarType::I64,
        ScalarType::U64 => ScalarType::U64,
        ScalarType::I8 | ScalarType::I16 | ScalarType::I32 => ScalarType::I32,
        _ => ScalarType::U32,
    }
}

fn lower_binary_op(
    op: ScalarBinaryOp,
    lhs: BlockExpr,
    lt: ScalarType,
    rhs: BlockExpr,
    rt: ScalarType,
) -> anyhow::Result<(BlockExpr, ScalarType)> {
    let bop = match op {
        ScalarBinaryOp::Add => BlockBinaryOp::Add,
        ScalarBinaryOp::Sub => BlockBinaryOp::Sub,
        ScalarBinaryOp::Mul => BlockBinaryOp::Mul,
        ScalarBinaryOp::Div => BlockBinaryOp::Div,
        ScalarBinaryOp::Rem => BlockBinaryOp::Rem,
        ScalarBinaryOp::Max => BlockBinaryOp::Max,
        ScalarBinaryOp::Min => BlockBinaryOp::Min,
        ScalarBinaryOp::Eq => BlockBinaryOp::Eq,
        ScalarBinaryOp::Ne => BlockBinaryOp::Ne,
        ScalarBinaryOp::Lt => BlockBinaryOp::Lt,
        ScalarBinaryOp::Le => BlockBinaryOp::Le,
        ScalarBinaryOp::Gt => BlockBinaryOp::Gt,
        ScalarBinaryOp::Ge => BlockBinaryOp::Ge,
        ScalarBinaryOp::And => BlockBinaryOp::And,
        ScalarBinaryOp::Or => BlockBinaryOp::Or,
        ScalarBinaryOp::BitAnd => BlockBinaryOp::BitAnd,
        ScalarBinaryOp::BitOr => BlockBinaryOp::BitOr,
        ScalarBinaryOp::BitXor => BlockBinaryOp::BitXor,
        ScalarBinaryOp::Shl => BlockBinaryOp::Shl,
        ScalarBinaryOp::Shr => BlockBinaryOp::Shr,
        ScalarBinaryOp::Pow => {
            return Ok((
                coerce_expr(lhs, lt, ScalarType::F32)?.pow(coerce_expr(rhs, rt, ScalarType::F32)?),
                ScalarType::F32,
            ));
        }
    };
    match op {
        ScalarBinaryOp::And | ScalarBinaryOp::Or => {
            ensure!(
                lt == ScalarType::Bool && rt == ScalarType::Bool,
                "logical operator requires boolean operands, got {lt:?} and {rt:?}"
            );
            Ok((lhs.bin(bop, rhs), ScalarType::Bool))
        }
        ScalarBinaryOp::BitAnd | ScalarBinaryOp::BitOr | ScalarBinaryOp::BitXor => {
            ensure!(
                lt.is_int() && rt.is_int(),
                "bitwise operator `{}` requires integer operands, got {lt:?} and {rt:?}",
                op.infix_token().unwrap_or("?")
            );
            let ty = common_numeric_type(lt, rt);
            Ok((
                coerce_expr(lhs, lt, ty)?.bin(bop, coerce_expr(rhs, rt, ty)?),
                ty,
            ))
        }
        ScalarBinaryOp::Shl | ScalarBinaryOp::Shr => {
            ensure!(
                lt.is_int() && rt.is_int(),
                "shift operator `{}` requires integer operands, got {lt:?} and {rt:?}",
                op.infix_token().unwrap_or("?")
            );
            let ty = shift_lhs_type(lt);
            Ok((
                coerce_expr(lhs, lt, ty)?.bin(bop, coerce_expr(rhs, rt, ty)?),
                ty,
            ))
        }
        ScalarBinaryOp::Eq
        | ScalarBinaryOp::Ne
        | ScalarBinaryOp::Lt
        | ScalarBinaryOp::Le
        | ScalarBinaryOp::Gt
        | ScalarBinaryOp::Ge => {
            let ty = common_numeric_type(lt, rt);
            Ok((
                coerce_expr(lhs, lt, ty)?.bin(bop, coerce_expr(rhs, rt, ty)?),
                ScalarType::Bool,
            ))
        }
        _ => {
            let ty = common_numeric_type(lt, rt);
            Ok((
                coerce_expr(lhs, lt, ty)?.bin(bop, coerce_expr(rhs, rt, ty)?),
                ty,
            ))
        }
    }
}

const fn common_numeric_type(a: ScalarType, b: ScalarType) -> ScalarType {
    if matches!(a, ScalarType::F64) || matches!(b, ScalarType::F64) {
        ScalarType::F64
    } else if a.is_float() || b.is_float() {
        ScalarType::F32
    } else if matches!(a, ScalarType::U64) || matches!(b, ScalarType::U64) {
        ScalarType::U64
    } else if matches!(a, ScalarType::I64) || matches!(b, ScalarType::I64) {
        ScalarType::I64
    } else if a.is_signed_int() || b.is_signed_int() {
        ScalarType::I32
    } else if matches!(a, ScalarType::Bool) && matches!(b, ScalarType::Bool) {
        ScalarType::Bool
    } else {
        ScalarType::U32
    }
}

fn coerce_expr(expr: BlockExpr, from: ScalarType, to: ScalarType) -> anyhow::Result<BlockExpr> {
    if from == to {
        return Ok(expr);
    }
    ensure!(
        from != ScalarType::Bool && to != ScalarType::Bool,
        "cannot implicitly cast between {from:?} and {to:?}"
    );
    match (&expr, to) {
        (BlockExpr::UIntLit(n, _), ScalarType::F32) => return Ok(f32_lit(*n as f32)),
        (BlockExpr::IntLit(n, _), ScalarType::F32) => return Ok(f32_lit(*n as f32)),
        (BlockExpr::UIntLit(n, _), ScalarType::I32) => {
            return Ok(i32_lit((*n as u32).cast_signed()));
        }
        (BlockExpr::UIntLit(n, _), ScalarType::I64) => {
            return Ok(BlockExpr::IntLit((*n).cast_signed(), ScalarType::I64));
        }
        (BlockExpr::UIntLit(n, _), ScalarType::U64) => return Ok(BlockExpr::u64_lit(*n)),
        _ => {}
    }
    Ok(expr.cast(to))
}

fn coerce_to_u64_index(expr: BlockExpr, ty: ScalarType) -> anyhow::Result<BlockExpr> {
    ensure!(
        ty.is_int(),
        "buffer index must have an integer type, got {ty:?}"
    );
    coerce_expr(expr, ty, ScalarType::U64)
}

// ============================================================================
// Generic AST Visitors & Column-Dependency Analysis
// ============================================================================

fn visit_expr(expr: &ScalarExpr, f: &mut impl FnMut(&ScalarExpr)) {
    f(expr);
    match expr {
        ScalarExpr::Float(_) | ScalarExpr::Int(_) | ScalarExpr::Bool(_) | ScalarExpr::Var(_) => {}
        ScalarExpr::Load { index, .. } => visit_index(index, f),
        ScalarExpr::Unary { expr, .. } | ScalarExpr::Reduce { expr, .. } => visit_expr(expr, f),
        ScalarExpr::Binary { lhs, rhs, .. } => {
            visit_expr(lhs, f);
            visit_expr(rhs, f);
        }
        ScalarExpr::Clamp { x, lo, hi } => {
            visit_expr(x, f);
            visit_expr(lo, f);
            visit_expr(hi, f);
        }
        ScalarExpr::Fma { a, b, c } => {
            visit_expr(a, f);
            visit_expr(b, f);
            visit_expr(c, f);
        }
        ScalarExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            visit_expr(cond, f);
            visit_expr(then_val, f);
            visit_expr(else_val, f);
        }
    }
}

fn visit_index(index: &ScalarIndex, f: &mut impl FnMut(&ScalarExpr)) {
    match index {
        ScalarIndex::Idx1(e) => visit_expr(e, f),
        ScalarIndex::Idx2(r, c) => {
            visit_expr(r, f);
            visit_expr(c, f);
        }
    }
}

fn visit_stmt(stmt: &ScalarStmt, f: &mut impl FnMut(&ScalarStmt)) {
    f(stmt);
    match stmt {
        ScalarStmt::If {
            then_stmts,
            else_stmts,
            ..
        } => {
            for s in then_stmts.iter().chain(else_stmts) {
                visit_stmt(s, f);
            }
        }
        ScalarStmt::Once { body } | ScalarStmt::For { body, .. } => {
            for s in body {
                visit_stmt(s, f);
            }
        }
        ScalarStmt::Let { .. }
        | ScalarStmt::LetMut { .. }
        | ScalarStmt::Assign { .. }
        | ScalarStmt::Store { .. }
        | ScalarStmt::AtomicAdd { .. } => {}
    }
}

fn visit_stmt_exprs(stmt: &ScalarStmt, f: &mut impl FnMut(&ScalarExpr)) {
    visit_stmt(stmt, &mut |s| match s {
        ScalarStmt::Let { expr, .. }
        | ScalarStmt::LetMut { expr, .. }
        | ScalarStmt::Assign { expr, .. } => visit_expr(expr, f),
        ScalarStmt::Store { index, value, .. } | ScalarStmt::AtomicAdd { index, value, .. } => {
            visit_index(index, f);
            visit_expr(value, f);
        }
        ScalarStmt::If { cond, .. } => visit_expr(cond, f),
        ScalarStmt::For {
            bound: ScalarBound::Expr(e),
            ..
        } => visit_expr(e, f),
        ScalarStmt::For { .. } | ScalarStmt::Once { .. } => {}
    });
}

pub(super) fn count_reductions_stmts(stmts: &[ScalarStmt]) -> usize {
    stmts.iter().map(count_reductions_stmt).sum()
}

fn count_reductions_stmt(stmt: &ScalarStmt) -> usize {
    let mut n = 0usize;
    visit_stmt_exprs(stmt, &mut |e| {
        if matches!(e, ScalarExpr::Reduce { .. }) {
            n += 1;
        }
    });
    n
}

fn hoist_reductions_in_stmt(
    stmt: &mut ScalarStmt,
    cols_bound: &ScalarBound,
    next_id: &mut usize,
    out: &mut Vec<(ScalarReduceOp, ScalarExpr, String)>,
) {
    match stmt {
        ScalarStmt::Let { expr, .. }
        | ScalarStmt::LetMut { expr, .. }
        | ScalarStmt::Assign { expr, .. } => {
            hoist_reductions_in_expr(expr, cols_bound, next_id, out);
        }
        ScalarStmt::Store { index, value, .. } | ScalarStmt::AtomicAdd { index, value, .. } => {
            match index {
                ScalarIndex::Idx1(e) => hoist_reductions_in_expr(e, cols_bound, next_id, out),
                ScalarIndex::Idx2(r, c) => {
                    hoist_reductions_in_expr(r, cols_bound, next_id, out);
                    hoist_reductions_in_expr(c, cols_bound, next_id, out);
                }
            }
            hoist_reductions_in_expr(value, cols_bound, next_id, out);
        }
        ScalarStmt::If {
            cond,
            then_stmts,
            else_stmts,
        } => {
            hoist_reductions_in_expr(cond, cols_bound, next_id, out);
            for s in then_stmts.iter_mut().chain(else_stmts) {
                hoist_reductions_in_stmt(s, cols_bound, next_id, out);
            }
        }
        ScalarStmt::Once { body } | ScalarStmt::For { body, .. } => {
            for s in body {
                hoist_reductions_in_stmt(s, cols_bound, next_id, out);
            }
        }
    }
}

fn hoist_reductions_in_expr(
    expr: &mut ScalarExpr,
    cols_bound: &ScalarBound,
    next_id: &mut usize,
    out: &mut Vec<(ScalarReduceOp, ScalarExpr, String)>,
) {
    match expr {
        ScalarExpr::Float(_) | ScalarExpr::Int(_) | ScalarExpr::Bool(_) | ScalarExpr::Var(_) => {}
        ScalarExpr::Load { index, .. } => match index {
            ScalarIndex::Idx1(e) => hoist_reductions_in_expr(e, cols_bound, next_id, out),
            ScalarIndex::Idx2(r, c) => {
                hoist_reductions_in_expr(r, cols_bound, next_id, out);
                hoist_reductions_in_expr(c, cols_bound, next_id, out);
            }
        },
        ScalarExpr::Unary { expr: inner, .. } => {
            hoist_reductions_in_expr(inner, cols_bound, next_id, out);
        }
        ScalarExpr::Binary { lhs, rhs, .. } => {
            hoist_reductions_in_expr(lhs, cols_bound, next_id, out);
            hoist_reductions_in_expr(rhs, cols_bound, next_id, out);
        }
        ScalarExpr::Clamp { x, lo, hi } => {
            hoist_reductions_in_expr(x, cols_bound, next_id, out);
            hoist_reductions_in_expr(lo, cols_bound, next_id, out);
            hoist_reductions_in_expr(hi, cols_bound, next_id, out);
        }
        ScalarExpr::Fma { a, b, c } => {
            hoist_reductions_in_expr(a, cols_bound, next_id, out);
            hoist_reductions_in_expr(b, cols_bound, next_id, out);
            hoist_reductions_in_expr(c, cols_bound, next_id, out);
        }
        ScalarExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            hoist_reductions_in_expr(cond, cols_bound, next_id, out);
            hoist_reductions_in_expr(then_val, cols_bound, next_id, out);
            hoist_reductions_in_expr(else_val, cols_bound, next_id, out);
        }
        ScalarExpr::Reduce { op, expr: inner } => {
            hoist_reductions_in_expr(inner, cols_bound, next_id, out);
            let id = *next_id;
            *next_id += 1;
            let red_name = format!("l_red_{id}");
            let op_copy = *op;
            out.push((op_copy, inner.as_ref().clone(), red_name.clone()));
            *expr = if op_copy == ScalarReduceOp::Mean {
                ScalarExpr::Binary {
                    op: ScalarBinaryOp::Div,
                    lhs: Box::new(ScalarExpr::Var(red_name)),
                    rhs: Box::new(cols_bound.to_scalar_expr()),
                }
            } else {
                ScalarExpr::Var(red_name)
            };
        }
    }
}

fn expr_depends_on_col(expr: &ScalarExpr, col_var: &str, col_def_names: &HashSet<String>) -> bool {
    let mut depends = false;
    visit_expr(expr, &mut |e| {
        if let ScalarExpr::Var(v) = e
            && (v == col_var || col_def_names.contains(v))
        {
            depends = true;
        }
    });
    depends
}

fn index_depends_on_col(
    index: &ScalarIndex,
    col_var: &str,
    col_def_names: &HashSet<String>,
) -> bool {
    let mut depends = false;
    visit_index(index, &mut |e| {
        if let ScalarExpr::Var(v) = e
            && (v == col_var || col_def_names.contains(v))
        {
            depends = true;
        }
    });
    depends
}

fn collect_free_vars_expr(expr: &ScalarExpr, out: &mut HashSet<String>) {
    visit_expr(expr, &mut |e| {
        if let ScalarExpr::Var(v) = e {
            out.insert(v.clone());
        }
    });
}

fn collect_free_vars_stmts(stmts: &[ScalarStmt], out: &mut HashSet<String>) {
    for stmt in stmts {
        visit_stmt(stmt, &mut |s| match s {
            ScalarStmt::Assign { name, .. } => {
                out.insert(name.clone());
            }
            ScalarStmt::For {
                bound: ScalarBound::Param(p),
                ..
            } => {
                out.insert(p.clone());
            }
            _ => {}
        });
        visit_stmt_exprs(stmt, &mut |e| {
            if let ScalarExpr::Var(v) = e {
                out.insert(v.clone());
            }
        });
    }
}

fn loaded_bufs_expr(expr: &ScalarExpr) -> HashSet<String> {
    let mut out = HashSet::new();
    visit_expr(expr, &mut |e| {
        if let ScalarExpr::Load { buf, .. } = e {
            out.insert(buf.clone());
        }
    });
    out
}

fn loaded_bufs_stmt(stmt: &ScalarStmt) -> HashSet<String> {
    let mut out = HashSet::new();
    visit_stmt_exprs(stmt, &mut |e| {
        if let ScalarExpr::Load { buf, .. } = e {
            out.insert(buf.clone());
        }
    });
    out
}

fn collect_written_bufs_stmt(stmt: &ScalarStmt, out: &mut HashSet<String>) {
    visit_stmt(stmt, &mut |s| {
        if let ScalarStmt::Store { buf, .. } | ScalarStmt::AtomicAdd { buf, .. } = s {
            out.insert(buf.clone());
        }
    });
}

fn collect_mutated_vars_stmt(stmt: &ScalarStmt) -> Vec<String> {
    let mut out = Vec::new();
    visit_stmt(stmt, &mut |s| {
        if let ScalarStmt::Assign { name, .. } = s
            && !out.contains(name)
        {
            out.push(name.clone());
        }
    });
    out
}

fn is_pure_col_mutating_stmt(stmt: &ScalarStmt, col_def_names: &HashSet<String>) -> bool {
    let mut written = HashSet::new();
    collect_written_bufs_stmt(stmt, &mut written);
    written.is_empty()
        && collect_mutated_vars_stmt(stmt)
            .iter()
            .any(|v| col_def_names.contains(v))
}

#[derive(Clone)]
struct ColDefEntry {
    targets: Vec<String>,
    stmt: ScalarStmt,
}

fn resolve_transitive_col_defs(
    initial_vars: HashSet<String>,
    col_defs: &[ColDefEntry],
) -> Vec<ColDefEntry> {
    let mut needed_names = initial_vars;
    let mut keep = vec![false; col_defs.len()];
    for idx in (0..col_defs.len()).rev() {
        let entry = &col_defs[idx];
        if entry.targets.iter().any(|t| needed_names.contains(t)) {
            keep[idx] = true;
            collect_free_vars_stmts(std::slice::from_ref(&entry.stmt), &mut needed_names);
        }
    }
    col_defs
        .iter()
        .enumerate()
        .filter(|&(i, _)| keep[i])
        .map(|(_, def)| def.clone())
        .collect()
}

fn mark_stale_col_defs_for_writes(
    col_defs: &[ColDefEntry],
    written_bufs: &HashSet<String>,
    stale: &mut HashSet<String>,
) {
    if written_bufs.is_empty() {
        return;
    }
    for entry in col_defs {
        let loaded = loaded_bufs_stmt(&entry.stmt);
        let mut vars = HashSet::new();
        collect_free_vars_stmts(std::slice::from_ref(&entry.stmt), &mut vars);
        if loaded.iter().any(|b| written_bufs.contains(b)) || vars.iter().any(|v| stale.contains(v))
        {
            for name in &entry.targets {
                stale.insert(name.clone());
            }
        }
    }
}

fn check_not_stale(needed: &[ColDefEntry], stale: &HashSet<String>) -> anyhow::Result<()> {
    for entry in needed {
        for name in &entry.targets {
            if stale.contains(name) {
                bail!(
                    "column binding `{name}` depends on a buffer mutated by an earlier pass in `reduce_rows`; reload from the mutated buffer (e.g. `let v = buf[r, c];`) after storing"
                );
            }
        }
    }
    Ok(())
}

fn collect_needed_col_defs_expr(expr: &ScalarExpr, col_defs: &[ColDefEntry]) -> Vec<ColDefEntry> {
    let mut vars = HashSet::new();
    collect_free_vars_expr(expr, &mut vars);
    resolve_transitive_col_defs(vars, col_defs)
}

fn collect_needed_col_defs_stmts(
    stmts: &[ScalarStmt],
    col_defs: &[ColDefEntry],
) -> Vec<ColDefEntry> {
    let mut vars = HashSet::new();
    collect_free_vars_stmts(stmts, &mut vars);
    resolve_transitive_col_defs(vars, col_defs)
}
