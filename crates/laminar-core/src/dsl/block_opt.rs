//! Modular `BlockIr` optimization passes executed before backend emission and verified by
//! Passes 1–4 (`run_block_passes`).
//!
//! Currently implements:
//! 1. **Automatic Multi-Stage `cp.async` Pipeline Pass** (`pipeline_cp_async_loops`):
//!    Detects ring-buffered `UniformFor` K-loops containing `AsyncCopy(Copy)` +
//!    `AsyncCopy(CommitGroup)` + `AsyncCopy(WaitGroup { pending: 0 })` with `stages >= 3`
//!    and rewrites them to emit overlapped `WaitGroup { pending: stages - 2 }` with a
//!    bounds-guarded prologue and post-loop drain, keeping Pass 2 barrier synthesis and
//!    Pass 4 shared-memory epoch verification 100% sound.
//! 2. **Vectorized `CopyTile` Alignment Annotation Pass** (`annotate_copy_tile_alignment`):
//!    Uses Pass-3-compatible static divisibility proofs to upgrade aligned 16B-multiple
//!    `CopyTile` operations from `AlignProof::Unaligned` to `AlignProof::StaticMultiple(16)`,
//!    unlocking 128-bit `cp.async.cg 16B` / `uint4` / `half4` lowering across CUDA, Metal,
//!    and ROCm emitters.

use std::collections::BTreeMap;

use crate::dsl::block_ir::{
    AlignProof, AsyncCopyOp, BlockBinaryOp, BlockExpr, BlockKernel, BlockStmt, CopyTileOp, ForStep,
    MemSpace, ScalarType, SwizzleMode, SyncOp,
};

/// Summary statistics from [`optimize_block_kernel`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockOptReport {
    /// Number of ring-buffered `cp.async` K-loops pipelined.
    pub pipelined_loops: usize,
    /// Number of `WaitGroup { pending: 0 }` operations upgraded to overlapped `pending > 0`.
    pub overlapped_wait_groups: usize,
    /// Number of `CopyTile` operations annotated with `AlignProof::StaticMultiple(16)`.
    pub vectorized_copy_tiles: usize,
}

/// Runs all modular `BlockIr` optimization passes over `kernel` in-place.
///
/// Every transformation preserves CTA uniformity (Pass 1), shared-memory epoch safety
/// (Passes 2 & 4), and alignment proof soundness (Pass 3).
pub fn optimize_block_kernel(kernel: &mut BlockKernel) -> BlockOptReport {
    let mut report = BlockOptReport::default();

    let shared_info: BTreeMap<String, (usize, usize, usize)> = kernel
        .shared_allocs
        .iter()
        .map(|a| {
            (
                a.name.clone(),
                (a.count, a.offset_bytes, a.elem_ty.byte_size()),
            )
        })
        .collect();

    pipeline_cp_async_stmts(&mut kernel.body, &shared_info, &mut report);
    let mut upgraded_shared = std::collections::BTreeSet::new();
    annotate_copy_tile_stmts(
        &mut kernel.body,
        &shared_info,
        &mut upgraded_shared,
        &mut report,
    );
    for alloc in &mut kernel.shared_allocs {
        if upgraded_shared.contains(&alloc.name) && alloc.offset_bytes.is_multiple_of(16) {
            alloc.align_bytes = alloc.align_bytes.max(16);
        }
    }

    report
}

// ============================================================================
// Pass A: Automatic Multi-Stage cp.async Pipeline Pass
// ============================================================================

fn pipeline_cp_async_stmts(
    stmts: &mut Vec<BlockStmt>,
    shared_info: &BTreeMap<String, (usize, usize, usize)>,
    report: &mut BlockOptReport,
) {
    let mut i = 0usize;
    let mut preceding_commits = 0usize;

    while i < stmts.len() {
        match &mut stmts[i] {
            BlockStmt::AsyncCopy(AsyncCopyOp::CommitGroup) => {
                preceding_commits += 1;
                i += 1;
            }
            BlockStmt::AsyncCopy(AsyncCopyOp::WaitGroup { pending: 0 }) => {
                preceding_commits = 0;
                i += 1;
            }
            BlockStmt::UniformIf {
                then_body,
                else_body,
                ..
            } => {
                pipeline_cp_async_stmts(then_body, shared_info, report);
                pipeline_cp_async_stmts(else_body, shared_info, report);
                i += 1;
            }
            BlockStmt::UniformFor { .. } => {
                // First optimize any nested loops inside this loop.
                if let BlockStmt::UniformFor { body, .. } = &mut stmts[i] {
                    pipeline_cp_async_stmts(body, shared_info, report);
                }

                // Check if this loop itself is an eligible ring-buffered cp.async K-loop.
                if let Some(plan) = analyze_cp_async_loop(&stmts[i], shared_info) {
                    let target_pending = plan.target_pending;
                    if preceding_commits >= (target_pending as usize) {
                        // Loop already has a sufficient prologue before it: upgrade WaitGroup in-place
                        // and ensure a post-loop drain exists.
                        if let BlockStmt::UniformFor { body, .. } = &mut stmts[i] {
                            upgrade_loop_wait_group(body, target_pending, report);
                        }
                        report.pipelined_loops += 1;
                        if !has_immediate_drain(&stmts[i + 1..]) {
                            stmts.insert(
                                i + 1,
                                BlockStmt::AsyncCopy(AsyncCopyOp::WaitGroup { pending: 0 }),
                            );
                            stmts.insert(i + 2, BlockStmt::Sync(SyncOp::cta_shared()));
                            i += 2;
                        }
                        preceding_commits = 0;
                        i += 1;
                    } else if let Some(wrapped) =
                        wrap_loop_with_prologue_and_drain(&stmts[i], &plan, report)
                    {
                        stmts[i] = wrapped;
                        report.pipelined_loops += 1;
                        preceding_commits = 0;
                        i += 1;
                    } else {
                        i += 1;
                    }
                } else {
                    i += 1;
                }
            }
            _ => {
                i += 1;
            }
        }
    }
}

struct CpAsyncLoopPlan {
    target_pending: u32,
    prologue_copies: Vec<BlockStmt>,
    loop_var: String,
    loop_start: BlockExpr,
    loop_end: BlockExpr,
    loop_step: BlockExpr,
}

fn analyze_cp_async_loop(
    stmt: &BlockStmt,
    shared_info: &BTreeMap<String, (usize, usize, usize)>,
) -> Option<CpAsyncLoopPlan> {
    let BlockStmt::UniformFor {
        var,
        start,
        end,
        step: ForStep::Add(step_expr),
        body,
        ..
    } = stmt
    else {
        return None;
    };

    // Collect local Let bindings inside the loop body to trace ring-stage modulo expressions.
    let mut local_lets: BTreeMap<String, &BlockExpr> = BTreeMap::new();
    let mut copy_indices = Vec::new();
    let mut commit_idx = None;
    let mut wait0_idx = None;
    let mut inferred_stages = 0u32;

    for (idx, s) in body.iter().enumerate() {
        match s {
            BlockStmt::Let { name, expr, .. } => {
                local_lets.insert(name.clone(), expr);
            }
            BlockStmt::AsyncCopy(AsyncCopyOp::Copy {
                dst_shared,
                dst_index,
                bytes,
                ..
            }) => {
                if commit_idx.is_none() {
                    copy_indices.push(idx);
                }
                if let Some(st) = infer_ring_stages(dst_index, &local_lets) {
                    inferred_stages = inferred_stages.max(st);
                } else if let Some(&(count, _, elem_bytes)) = shared_info.get(dst_shared) {
                    let alloc_bytes = count.saturating_mul(elem_bytes);
                    let copy_bytes = (*bytes).max(16);
                    // Only infer from capacity if dst_index depends on the loop variable.
                    if expr_references_var(dst_index, var, &local_lets)
                        && alloc_bytes >= copy_bytes * 3
                        && expr_has_stage_indexing(dst_index, &local_lets)
                    {
                        inferred_stages = inferred_stages.max(3);
                    }
                }
            }
            BlockStmt::AsyncCopy(AsyncCopyOp::CommitGroup) => {
                if !copy_indices.is_empty() && commit_idx.is_none() {
                    commit_idx = Some(idx);
                }
            }
            BlockStmt::AsyncCopy(AsyncCopyOp::WaitGroup { pending: 0 }) => {
                if commit_idx.is_some() && wait0_idx.is_none() {
                    wait0_idx = Some(idx);
                }
            }
            BlockStmt::AsyncCopy(AsyncCopyOp::WaitGroup { pending }) if *pending > 0 => {
                // Already pipelined.
                return None;
            }
            _ => {}
        }
    }

    let c_idx = commit_idx?;
    let w_idx = wait0_idx?;
    if copy_indices.is_empty() || w_idx <= c_idx || inferred_stages < 3 {
        return None;
    }

    let target_pending = (inferred_stages - 2).min(6);
    if target_pending == 0 {
        return None;
    }

    // Prologue needs all Let definitions appearing before commit_idx that feed the AsyncCopy ops,
    // plus the AsyncCopy ops themselves and CommitGroup.
    let mut prologue_copies = Vec::new();
    for s in &body[..=c_idx] {
        match s {
            BlockStmt::Let { .. }
            | BlockStmt::AsyncCopy(AsyncCopyOp::Copy { .. } | AsyncCopyOp::CommitGroup) => {
                prologue_copies.push(s.clone());
            }
            _ => {}
        }
    }

    Some(CpAsyncLoopPlan {
        target_pending,
        prologue_copies,
        loop_var: var.clone(),
        loop_start: start.clone(),
        loop_end: end.clone(),
        loop_step: step_expr.clone(),
    })
}

fn upgrade_loop_wait_group(
    body: &mut [BlockStmt],
    target_pending: u32,
    report: &mut BlockOptReport,
) {
    for stmt in body.iter_mut() {
        if let BlockStmt::AsyncCopy(AsyncCopyOp::WaitGroup { pending }) = stmt
            && *pending == 0
        {
            *pending = target_pending;
            report.overlapped_wait_groups += 1;
            break;
        }
    }
}

fn wrap_loop_with_prologue_and_drain(
    orig_loop: &BlockStmt,
    plan: &CpAsyncLoopPlan,
    report: &mut BlockOptReport,
) -> Option<BlockStmt> {
    let mut pipelined_loop = orig_loop.clone();
    if let BlockStmt::UniformFor { body, .. } = &mut pipelined_loop {
        upgrade_loop_wait_group(body, plan.target_pending, report);
    } else {
        return None;
    }

    let mut then_body = Vec::new();
    // Emit `target_pending` prologue commit groups at `loop_start` (guaranteed in-bounds by
    // the enclosing `UniformIf { cond: loop_start < loop_end }`).
    for stage_idx in 0..(plan.target_pending as usize) {
        let stage_val = if stage_idx == 0 {
            plan.loop_start.clone()
        } else {
            let offset = BlockExpr::Binary {
                op: BlockBinaryOp::Mul,
                lhs: Box::new(plan.loop_step.clone()),
                rhs: Box::new(BlockExpr::u32_lit(stage_idx as u32)),
            };
            let cand = BlockExpr::Binary {
                op: BlockBinaryOp::Add,
                lhs: Box::new(plan.loop_start.clone()),
                rhs: Box::new(offset),
            };
            BlockExpr::Select {
                cond: Box::new(BlockExpr::Binary {
                    op: BlockBinaryOp::Lt,
                    lhs: Box::new(cand.clone()),
                    rhs: Box::new(plan.loop_end.clone()),
                }),
                then_val: Box::new(cand),
                else_val: Box::new(plan.loop_start.clone()),
            }
        };
        let mut renamed_lets: BTreeMap<String, String> = BTreeMap::new();
        for s in &plan.prologue_copies {
            match s {
                BlockStmt::Let { name, ty, expr } => {
                    let unique = format!("__lam_pre_{stage_idx}_{name}");
                    let mut subst = substitute_var_expr(expr, &plan.loop_var, &stage_val);
                    for (old, new_name) in &renamed_lets {
                        subst = substitute_var_expr(&subst, old, &BlockExpr::Var(new_name.clone()));
                    }
                    renamed_lets.insert(name.clone(), unique.clone());
                    then_body.push(BlockStmt::Let {
                        name: unique,
                        ty: *ty,
                        expr: subst,
                    });
                }
                BlockStmt::AsyncCopy(AsyncCopyOp::Copy {
                    label,
                    dst_shared,
                    dst_index,
                    src_global,
                    src_index,
                    bytes,
                    align,
                }) => {
                    let mut d_idx = substitute_var_expr(dst_index, &plan.loop_var, &stage_val);
                    let mut s_idx = substitute_var_expr(src_index, &plan.loop_var, &stage_val);
                    for (old, new_name) in &renamed_lets {
                        let v = BlockExpr::Var(new_name.clone());
                        d_idx = substitute_var_expr(&d_idx, old, &v);
                        s_idx = substitute_var_expr(&s_idx, old, &v);
                    }
                    then_body.push(BlockStmt::AsyncCopy(AsyncCopyOp::Copy {
                        label: format!("{label}_pre{stage_idx}"),
                        dst_shared: dst_shared.clone(),
                        dst_index: d_idx,
                        src_global: src_global.clone(),
                        src_index: s_idx,
                        bytes: *bytes,
                        align: align.clone(),
                    }));
                }
                BlockStmt::AsyncCopy(AsyncCopyOp::CommitGroup) => {
                    then_body.push(BlockStmt::AsyncCopy(AsyncCopyOp::CommitGroup));
                }
                _ => {}
            }
        }
    }

    then_body.push(pipelined_loop);
    then_body.push(BlockStmt::AsyncCopy(AsyncCopyOp::WaitGroup { pending: 0 }));
    then_body.push(BlockStmt::Sync(SyncOp::cta_shared()));

    Some(BlockStmt::UniformIf {
        cond: BlockExpr::Binary {
            op: BlockBinaryOp::Lt,
            lhs: Box::new(plan.loop_start.clone()),
            rhs: Box::new(plan.loop_end.clone()),
        },
        then_body,
        else_body: Vec::new(),
    })
}

fn has_immediate_drain(rest: &[BlockStmt]) -> bool {
    matches!(
        rest.first(),
        Some(BlockStmt::AsyncCopy(AsyncCopyOp::WaitGroup { pending: 0 }))
    )
}

fn infer_ring_stages(expr: &BlockExpr, lets: &BTreeMap<String, &BlockExpr>) -> Option<u32> {
    match expr {
        BlockExpr::Binary {
            op: BlockBinaryOp::Rem,
            rhs,
            ..
        } => const_u32_val(rhs).filter(|&s| (2..=8).contains(&s)),
        BlockExpr::Binary {
            op: BlockBinaryOp::BitAnd,
            rhs,
            ..
        } => const_u32_val(rhs).and_then(|mask| {
            let s = mask.checked_add(1)?;
            (s.is_power_of_two() && (2..=8).contains(&s)).then_some(s)
        }),
        BlockExpr::Binary { lhs, rhs, .. } => {
            infer_ring_stages(lhs, lets).or_else(|| infer_ring_stages(rhs, lets))
        }
        BlockExpr::Cast { expr, .. } | BlockExpr::Unary { expr, .. } => {
            infer_ring_stages(expr, lets)
        }
        BlockExpr::Var(name) => lets
            .get(name)
            .and_then(|bound| infer_ring_stages(bound, lets)),
        _ => None,
    }
}

fn expr_has_stage_indexing(expr: &BlockExpr, lets: &BTreeMap<String, &BlockExpr>) -> bool {
    match expr {
        BlockExpr::Binary {
            op: BlockBinaryOp::Rem | BlockBinaryOp::BitAnd,
            ..
        } => true,
        BlockExpr::Binary { lhs, rhs, .. } => {
            expr_has_stage_indexing(lhs, lets) || expr_has_stage_indexing(rhs, lets)
        }
        BlockExpr::Cast { expr, .. } | BlockExpr::Unary { expr, .. } => {
            expr_has_stage_indexing(expr, lets)
        }
        BlockExpr::Var(name) => lets
            .get(name)
            .is_some_and(|bound| expr_has_stage_indexing(bound, lets)),
        _ => false,
    }
}

fn expr_references_var(
    expr: &BlockExpr,
    target: &str,
    lets: &BTreeMap<String, &BlockExpr>,
) -> bool {
    match expr {
        BlockExpr::Var(name) => {
            name == target
                || lets
                    .get(name)
                    .is_some_and(|bound| expr_references_var(bound, target, lets))
        }
        BlockExpr::Binary { lhs, rhs, .. } => {
            expr_references_var(lhs, target, lets) || expr_references_var(rhs, target, lets)
        }
        BlockExpr::Cast { expr, .. } | BlockExpr::Unary { expr, .. } => {
            expr_references_var(expr, target, lets)
        }
        BlockExpr::Select {
            cond,
            then_val,
            else_val,
        } => {
            expr_references_var(cond, target, lets)
                || expr_references_var(then_val, target, lets)
                || expr_references_var(else_val, target, lets)
        }
        _ => false,
    }
}

fn substitute_var_expr(expr: &BlockExpr, target: &str, replacement: &BlockExpr) -> BlockExpr {
    match expr {
        BlockExpr::Var(name) if name == target => replacement.clone(),
        BlockExpr::Binary { op, lhs, rhs } => BlockExpr::Binary {
            op: *op,
            lhs: Box::new(substitute_var_expr(lhs, target, replacement)),
            rhs: Box::new(substitute_var_expr(rhs, target, replacement)),
        },
        BlockExpr::Unary { op, expr } => BlockExpr::Unary {
            op: *op,
            expr: Box::new(substitute_var_expr(expr, target, replacement)),
        },
        BlockExpr::Cast { expr, to } => BlockExpr::Cast {
            expr: Box::new(substitute_var_expr(expr, target, replacement)),
            to: *to,
        },
        BlockExpr::Select {
            cond,
            then_val,
            else_val,
        } => BlockExpr::Select {
            cond: Box::new(substitute_var_expr(cond, target, replacement)),
            then_val: Box::new(substitute_var_expr(then_val, target, replacement)),
            else_val: Box::new(substitute_var_expr(else_val, target, replacement)),
        },
        BlockExpr::Fma { a, b, c } => BlockExpr::Fma {
            a: Box::new(substitute_var_expr(a, target, replacement)),
            b: Box::new(substitute_var_expr(b, target, replacement)),
            c: Box::new(substitute_var_expr(c, target, replacement)),
        },
        other => other.clone(),
    }
}

// ============================================================================
// Pass B: Vectorized CopyTile Alignment Annotation
// ============================================================================

fn annotate_copy_tile_stmts(
    stmts: &mut [BlockStmt],
    shared_info: &BTreeMap<String, (usize, usize, usize)>,
    upgraded_shared: &mut std::collections::BTreeSet<String>,
    report: &mut BlockOptReport,
) {
    for stmt in stmts.iter_mut() {
        match stmt {
            BlockStmt::CopyTile(ct) => {
                if try_annotate_copy_tile_16b(ct, shared_info, upgraded_shared) {
                    report.vectorized_copy_tiles += 1;
                }
            }
            BlockStmt::UniformIf {
                then_body,
                else_body,
                ..
            } => {
                annotate_copy_tile_stmts(then_body, shared_info, upgraded_shared, report);
                annotate_copy_tile_stmts(else_body, shared_info, upgraded_shared, report);
            }
            BlockStmt::UniformFor { body, .. } => {
                annotate_copy_tile_stmts(body, shared_info, upgraded_shared, report);
            }
            _ => {}
        }
    }
}

/// Returns `true` when `ct` is proven 16-byte aligned and upgraded from `AlignProof::Unaligned`
/// to `AlignProof::StaticMultiple(16)`.
fn try_annotate_copy_tile_16b(
    ct: &mut CopyTileOp,
    shared_info: &BTreeMap<String, (usize, usize, usize)>,
    upgraded_shared: &mut std::collections::BTreeSet<String>,
) -> bool {
    if !matches!(ct.align, AlignProof::Unaligned) {
        return false;
    }
    let elem_bytes = ct.elem_ty.byte_size();
    if !matches!(elem_bytes, 1 | 2 | 4) {
        return false;
    }
    let elems_per_16b = 16usize / elem_bytes;
    if !(ct.cols as usize).is_multiple_of(elems_per_16b) {
        return false;
    }
    if !swizzle_compatible_with_16b(ct.swizzle, elem_bytes) {
        return false;
    }
    // Check shared buffer base offset alignment if present.
    let shared_buf = if ct.dst_space == MemSpace::Shared {
        Some(&ct.dst_buf)
    } else if ct.src_space == MemSpace::Shared {
        Some(&ct.src_buf)
    } else {
        None
    };
    if let Some(sb) = shared_buf
        && let Some(&(_, offset_bytes, _)) = shared_info.get(sb)
        && !offset_bytes.is_multiple_of(16)
    {
        return false;
    }

    // Match Pass 3's `verify_copy_tile_pass3` contract: the global-side offset must be a static
    // multiple of `16 / elem_bytes` for `AlignProof::StaticMultiple(16)` to verify cleanly.
    let global_offset = if ct.src_space == MemSpace::Global {
        &ct.src_offset
    } else {
        &ct.dst_offset
    };
    if expr_is_static_multiple_of(global_offset, elems_per_16b as u64) {
        ct.align = AlignProof::StaticMultiple(16);
        if let Some(sb) = shared_buf {
            upgraded_shared.insert(sb.clone());
        }
        return true;
    }
    false
}

/// Returns `true` if `swizzle` preserves contiguity and 16-byte alignment of every 16B chunk.
#[must_use]
pub const fn swizzle_compatible_with_16b(swizzle: SwizzleMode, elem_bytes: usize) -> bool {
    match swizzle {
        SwizzleMode::None => true,
        SwizzleMode::Xor { shift, .. } => match 16usize.checked_div(elem_bytes) {
            Some(elems_per_16b) => (1usize << (shift as u32)) >= elems_per_16b,
            None => false,
        },
    }
}

/// Conservative static divisibility proof matching Pass 3 `verify_scalar_align`.
fn expr_is_static_multiple_of(expr: &BlockExpr, divisor: u64) -> bool {
    if divisor <= 1 {
        return true;
    }
    match expr {
        BlockExpr::UIntLit(v, _) => v.is_multiple_of(divisor),
        BlockExpr::IntLit(v, _) => *v >= 0 && (*v).cast_unsigned().is_multiple_of(divisor),
        BlockExpr::Cast {
            expr,
            to: ScalarType::U32 | ScalarType::U64 | ScalarType::I32 | ScalarType::I64,
        } => expr_is_static_multiple_of(expr, divisor),
        BlockExpr::Binary {
            op: BlockBinaryOp::Mul,
            lhs,
            rhs,
        } => expr_is_static_multiple_of(lhs, divisor) || expr_is_static_multiple_of(rhs, divisor),
        BlockExpr::Binary {
            op: BlockBinaryOp::Add | BlockBinaryOp::Sub,
            lhs,
            rhs,
        } => expr_is_static_multiple_of(lhs, divisor) && expr_is_static_multiple_of(rhs, divisor),
        BlockExpr::Binary {
            op: BlockBinaryOp::Shl,
            rhs,
            ..
        } => const_u32_val(rhs).is_some_and(|sh| sh < 63 && (1u64 << sh).is_multiple_of(divisor)),
        _ => false,
    }
}

fn const_u32_val(expr: &BlockExpr) -> Option<u32> {
    match expr {
        BlockExpr::UIntLit(v, _) => u32::try_from(*v).ok(),
        BlockExpr::IntLit(v, _) if *v >= 0 => u32::try_from(*v).ok(),
        BlockExpr::Cast { expr, .. } => const_u32_val(expr),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::dsl::{
        abi::{KernelAbi, KernelAbiParam, ScalarParam},
        block_ir::{BlockBuiltin, BlockType, LaunchGeometry, SharedAlloc},
        block_passes::run_block_passes,
        memory_model::AccessScope,
        schedule::PdlPolicy,
        spec::{ArgRole, KernelArgSpec, MemLayout, QuantEncoding},
    };

    fn walk_wait(stmts: &[BlockStmt], found: &mut bool) {
        for s in stmts {
            match s {
                BlockStmt::AsyncCopy(AsyncCopyOp::WaitGroup { pending: 1 }) => *found = true,
                BlockStmt::UniformIf {
                    then_body,
                    else_body,
                    ..
                } => {
                    walk_wait(then_body, found);
                    walk_wait(else_body, found);
                }
                BlockStmt::UniformFor { body, .. } => walk_wait(body, found),
                _ => {}
            }
        }
    }

    #[test]
    fn block_opt_pipelines_ring_buffered_cp_async_loop_and_passes_all_4_passes() {
        let mut kernel = BlockKernel {
            name: "pipelined_ring_test".to_owned(),
            abi: KernelAbi {
                params: vec![
                    KernelAbiParam::Buffer(KernelArgSpec {
                        name: "w".to_owned(),
                        role: ArgRole::ReadOnlyWeight,
                        encoding: QuantEncoding::Bf16,
                        read_only: true,
                        layout: MemLayout::RowMajor,
                        shape: None,
                    }),
                    KernelAbiParam::Buffer(KernelArgSpec {
                        name: "out".to_owned(),
                        role: ArgRole::Output,
                        encoding: QuantEncoding::F32,
                        read_only: false,
                        layout: MemLayout::RowMajor,
                        shape: None,
                    }),
                    KernelAbiParam::Scalar(ScalarParam {
                        name: "k_tiles".to_owned(),
                        encoding: QuantEncoding::U32,
                    }),
                ],
            },
            launch: LaunchGeometry {
                block_dim: [32, 1, 1],
                default_grid: [1, 1, 1],
                min_blocks_per_sm: 2,
                cluster_size: 0,
            },
            pdl: PdlPolicy::disabled(),
            pdl_readonly_buffers: BTreeSet::new(),
            shared_allocs: vec![SharedAlloc::new("s_ring", ScalarType::Bf16, 3 * 512, 0)],
            body: vec![BlockStmt::UniformFor {
                var: "kt".to_owned(),
                ty: ScalarType::U32,
                start: BlockExpr::u32_lit(0),
                end: BlockExpr::var("k_tiles"),
                step: ForStep::Add(BlockExpr::u32_lit(1)),
                unroll: None,
                body: vec![
                    BlockStmt::Let {
                        name: "stage".to_owned(),
                        ty: BlockType::scalar(ScalarType::U32),
                        expr: BlockExpr::var("kt").bin(BlockBinaryOp::Rem, BlockExpr::u32_lit(3)),
                    },
                    BlockStmt::AsyncCopy(AsyncCopyOp::Copy {
                        label: "cp_ring_tile".to_owned(),
                        dst_shared: "s_ring".to_owned(),
                        dst_index: BlockExpr::var("stage")
                            .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(512))
                            .bin(
                                BlockBinaryOp::Add,
                                BlockExpr::Builtin(BlockBuiltin::ThreadIdxX)
                                    .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(16)),
                            ),
                        src_global: "w".to_owned(),
                        src_index: BlockExpr::var("kt")
                            .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(512))
                            .bin(
                                BlockBinaryOp::Add,
                                BlockExpr::Builtin(BlockBuiltin::ThreadIdxX)
                                    .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(16)),
                            ),
                        bytes: 16,
                        align: AlignProof::StaticMultiple(16),
                    }),
                    BlockStmt::AsyncCopy(AsyncCopyOp::CommitGroup),
                    BlockStmt::AsyncCopy(AsyncCopyOp::WaitGroup { pending: 0 }),
                    BlockStmt::Sync(SyncOp::cta_shared()),
                    BlockStmt::Let {
                        name: "val".to_owned(),
                        ty: BlockType::scalar(ScalarType::Bf16),
                        expr: BlockExpr::load_shared(
                            "s_ring",
                            ScalarType::Bf16,
                            BlockExpr::var("stage")
                                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(512)),
                            AccessScope::CrossWarp,
                        ),
                    },
                    BlockStmt::Sync(SyncOp::cta_shared()),
                ],
            }],
            scalar_source: None,
        };

        let opt = optimize_block_kernel(&mut kernel);
        assert_eq!(opt.pipelined_loops, 1);
        assert_eq!(opt.overlapped_wait_groups, 1);

        // Verify WaitGroup { pending: 1 } (= stages - 2 = 3 - 2) was emitted inside the loop.
        let mut found_wait1 = false;
        walk_wait(&kernel.body, &mut found_wait1);
        assert!(
            found_wait1,
            "expected overlapped WaitGroup {{ pending: 1 }}"
        );

        // Must pass all 4 BlockIr verification passes cleanly!
        let report =
            run_block_passes(&mut kernel).expect("pipelined cp.async kernel must pass Passes 1-4");
        assert_eq!(report.verified_backends.len(), 4);
    }

    #[test]
    fn block_opt_annotates_aligned_copy_tile_for_vectorization() {
        let mut kernel = BlockKernel {
            name: "vec_copy_tile_opt".to_owned(),
            abi: KernelAbi {
                params: vec![KernelAbiParam::Buffer(KernelArgSpec {
                    name: "a".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: QuantEncoding::Bf16,
                    read_only: true,
                    layout: MemLayout::RowMajor,
                    shape: None,
                })],
            },
            launch: LaunchGeometry {
                block_dim: [32, 1, 1],
                default_grid: [1, 1, 1],
                min_blocks_per_sm: 2,
                cluster_size: 0,
            },
            pdl: PdlPolicy::disabled(),
            pdl_readonly_buffers: BTreeSet::new(),
            shared_allocs: vec![SharedAlloc::new("s_a", ScalarType::Bf16, 16 * 16, 0)],
            body: vec![
                BlockStmt::CopyTile(CopyTileOp {
                    label: "load_a".to_owned(),
                    src_space: MemSpace::Global,
                    src_buf: "a".to_owned(),
                    src_offset: BlockExpr::u32_lit(0),
                    src_stride: BlockExpr::u32_lit(16),
                    dst_space: MemSpace::Shared,
                    dst_buf: "s_a".to_owned(),
                    dst_offset: BlockExpr::u32_lit(0),
                    dst_stride: BlockExpr::u32_lit(16),
                    elem_ty: ScalarType::Bf16,
                    rows: 16,
                    cols: 16,
                    swizzle: SwizzleMode::Xor {
                        bits: 3,
                        base: 0,
                        shift: 3,
                    },
                    align: AlignProof::Unaligned,
                    row_limit: None,
                    col_limit: None,
                }),
                BlockStmt::Sync(SyncOp::cta_shared()),
            ],
            scalar_source: None,
        };

        let opt = optimize_block_kernel(&mut kernel);
        assert_eq!(opt.vectorized_copy_tiles, 1);
        let BlockStmt::CopyTile(ct) = &kernel.body[0] else {
            panic!("expected CopyTile");
        };
        assert_eq!(ct.align, AlignProof::StaticMultiple(16));
        run_block_passes(&mut kernel).expect("annotated CopyTile must pass Passes 1-4");
    }
}
