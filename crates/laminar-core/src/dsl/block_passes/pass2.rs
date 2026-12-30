//! Pass 2 — Memory-Model & Barrier Synthesis.

use std::collections::{BTreeMap, BTreeSet};

use crate::dsl::{
    block_ir::{
        AsyncCopyOp, BlockExpr, BlockKernel, BlockStmt, CommonLeafStmtRef, ForStep, LaneStmt,
        MemSpace, MmaSourceKind, MmaTailGuard, PdlOp, SyncKind, SyncOp, SyncScope,
    },
    memory_model::{MetalMemFlags, VulkanMemoryBarrier},
};

use super::BlockPassError;

/// The operation that reads memory in a [`BarrierIssue`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryRead {
    /// A scalar load.
    Load,
    /// `vec_load`
    VecLoad,
    /// The data of `quant_read`.
    QuantData,
    /// The scales of `quant_read`.
    QuantScale,
    /// An atomic operation of the whole block.
    Atomic,
    /// An atomic operation inside a lane statement.
    LaneAtomic,
    /// `async_copy`
    AsyncCopy,
    /// `mma_tile`
    MmaTile,
    /// `copy_tile`
    CopyTile,
    /// `mma_accum`
    MmaAccum,
}

/// The reason a block kernel breaks the memory rules of Pass 2.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BarrierIssue {
    /// An earlier kernel may still change a buffer that is read before the wait.
    MutableRead {
        /// The operation that reads the buffer.
        read: MemoryRead,
        /// Label of the operation, or the buffer if it has none.
        label: String,
        /// Name of the buffer.
        buf: String,
    },
    /// Shared memory is read while an asynchronous copy may still change it.
    PendingCopy {
        /// The operation that reads shared memory.
        read: MemoryRead,
        /// Label of the operation, or the buffer if it has none.
        label: String,
    },
    /// A kernel that writes memory can return before the wait.
    EarlyReturn {
        /// Name of the kernel.
        kernel: String,
    },
    /// The kernel ends while an asynchronous copy is pending.
    UnfinishedCopy {
        /// Name of the kernel.
        kernel: String,
    },
}

impl From<BarrierIssue> for BlockPassError {
    fn from(issue: BarrierIssue) -> Self {
        match issue {
            BarrierIssue::MutableRead { read, label, buf } => {
                let detail = match read {
                    MemoryRead::Load => {
                        format!("global read of mutable buffer `{buf}` occurs before Pdl(Wait)")
                    }
                    MemoryRead::VecLoad => format!(
                        "vector global load `{label}` of mutable buffer `{buf}` occurs before Pdl(Wait)"
                    ),
                    MemoryRead::QuantData => format!(
                        "BlockQuantAccess `{label}` reads mutable data buffer `{buf}` before Pdl(Wait)"
                    ),
                    MemoryRead::QuantScale => format!(
                        "BlockQuantAccess `{label}` reads mutable scale buffer `{buf}` before Pdl(Wait)"
                    ),
                    MemoryRead::Atomic => format!(
                        "global AtomicRmw on mutable buffer `{buf}` occurs before Pdl(Wait)"
                    ),
                    MemoryRead::LaneAtomic => format!(
                        "lane global AtomicRmw on mutable buffer `{buf}` occurs before Pdl(Wait)"
                    ),
                    MemoryRead::AsyncCopy => {
                        format!("cp.async reads mutable buffer `{buf}` before Pdl(Wait)")
                    }
                    MemoryRead::MmaTile => format!(
                        "MmaTile `{label}` reads mutable device tensor `{buf}` before Pdl(Wait)"
                    ),
                    MemoryRead::CopyTile => format!(
                        "CopyTile `{label}` reads mutable global buffer `{buf}` before Pdl(Wait)"
                    ),
                    MemoryRead::MmaAccum => {
                        format!("MmaAccum `{label}` reads mutable buffer `{buf}` before Pdl(Wait)")
                    }
                };
                Self::PdlPreWaitMutableRead { buf, detail }
            }
            BarrierIssue::PendingCopy { read, label } => {
                let pending = "while cp.async copies are still pending";
                let unwaited = "observes cp.async write without wait_group(0) + CTA Sync";
                let detail = match read {
                    MemoryRead::Load => format!("generic shared load from `{label}` {unwaited}"),
                    MemoryRead::VecLoad => format!("vector shared load `{label}` {unwaited}"),
                    MemoryRead::Atomic => format!("shared AtomicRmw on `{label}` {unwaited}"),
                    MemoryRead::LaneAtomic => {
                        format!("lane shared AtomicRmw on `{label}` {unwaited}")
                    }
                    MemoryRead::MmaTile => format!("MmaTile reads shared tile {pending}"),
                    MemoryRead::CopyTile => format!("CopyTile reads shared tile {pending}"),
                    MemoryRead::MmaAccum => format!("MmaAccum reads shared tiles {pending}"),
                    MemoryRead::QuantData | MemoryRead::QuantScale | MemoryRead::AsyncCopy => {
                        format!("`{label}` reads shared memory {pending}")
                    }
                };
                Self::UnwaitedAsyncCopy { label, detail }
            }
            BarrierIssue::EarlyReturn { kernel } => Self::PdlEarlyReturnBeforeWait {
                kernel,
                detail:
                    "UniformEarlyReturn executes before Pdl(Wait) on a non-read-only PDL kernel; \
                         Pdl(Wait) must dominate every early-return exit path (#5088)"
                        .to_owned(),
            },
            BarrierIssue::UnfinishedCopy { kernel } => Self::UnwaitedAsyncCopy {
                label: kernel,
                detail: "kernel exits with uncommitted or in-flight cp.async copies".to_owned(),
            },
        }
    }
}

#[derive(Clone, Debug, Default)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Tracks orthogonal memory-visibility and async-proxy state flags in Pass 2."
)]
struct MemFlowState {
    dirty_shared: bool,
    dirty_global: bool,
    async_uncommitted: bool,
    async_in_flight: bool,
    async_committed_groups: usize,
    async_waited_needs_sync: bool,
    pdl_waited: bool,
    reduce_scratch_seen: BTreeSet<String>,
}

impl MemFlowState {
    const fn has_pending_async_for_shared_read(&self) -> bool {
        self.async_uncommitted || self.async_in_flight || self.async_waited_needs_sync
    }

    fn mark_dirty(&mut self, space: MemSpace) {
        match space {
            MemSpace::Shared => self.dirty_shared = true,
            MemSpace::Global => self.dirty_global = true,
            MemSpace::Register | MemSpace::Constant => {}
        }
    }

    fn join_from(&mut self, other: &Self) {
        self.dirty_shared |= other.dirty_shared;
        self.dirty_global |= other.dirty_global;
        self.async_uncommitted |= other.async_uncommitted;
        self.async_in_flight |= other.async_in_flight;
        self.async_committed_groups = self
            .async_committed_groups
            .max(other.async_committed_groups);
        self.async_waited_needs_sync |= other.async_waited_needs_sync;
        self.pdl_waited &= other.pdl_waited;
        for s in &other.reduce_scratch_seen {
            self.reduce_scratch_seen.insert(s.clone());
        }
    }
}

struct SynthCtx<'a> {
    kernel_name: &'a str,
    has_shared: bool,
    pdl_enabled: bool,
    is_read_only: bool,
    pdl_ro: &'a BTreeSet<String>,
    reduce_counts: &'a BTreeMap<String, usize>,
    barriers_synthesized: usize,
    trailing_barriers_inserted: usize,
}

impl SynthCtx<'_> {
    fn check_pdl_read(
        &self,
        state: &MemFlowState,
        read: MemoryRead,
        label: &str,
        buf: &str,
    ) -> Result<(), BlockPassError> {
        if self.pdl_enabled && !state.pdl_waited && !self.pdl_ro.contains(buf) {
            return Err(BarrierIssue::MutableRead {
                read,
                label: label.to_owned(),
                buf: buf.to_owned(),
            }
            .into());
        }
        Ok(())
    }

    fn check_shared_async_ready(
        state: &MemFlowState,
        read: MemoryRead,
        label: &str,
    ) -> Result<(), BlockPassError> {
        if state.has_pending_async_for_shared_read() {
            let label = label.to_owned();
            return Err(BarrierIssue::PendingCopy { read, label }.into());
        }
        Ok(())
    }

    fn check_expr(&self, expr: &BlockExpr, state: &MemFlowState) -> Result<(), BlockPassError> {
        match expr {
            BlockExpr::IntLit(..)
            | BlockExpr::UIntLit(..)
            | BlockExpr::FloatLit(..)
            | BlockExpr::BoolLit(_)
            | BlockExpr::Var(_)
            | BlockExpr::Builtin(_) => Ok(()),
            BlockExpr::Cast { expr, .. }
            | BlockExpr::CodecConvert { expr, .. }
            | BlockExpr::Unary { expr, .. }
            | BlockExpr::WarpReduce { value: expr, .. }
            | BlockExpr::VecExtract { vec: expr, .. } => self.check_expr(expr, state),
            BlockExpr::Binary { lhs, rhs, .. }
            | BlockExpr::WarpShuffleXor {
                value: lhs,
                mask: rhs,
            } => {
                self.check_expr(lhs, state)?;
                self.check_expr(rhs, state)
            }
            BlockExpr::Fma { a, b, c }
            | BlockExpr::Dot4I8 { a, b, acc: c }
            | BlockExpr::Select {
                cond: a,
                then_val: b,
                else_val: c,
            } => {
                self.check_expr(a, state)?;
                self.check_expr(b, state)?;
                self.check_expr(c, state)
            }
            BlockExpr::Load {
                space, buf, index, ..
            } => {
                self.check_expr(index, state)?;
                if *space == MemSpace::Global {
                    self.check_pdl_read(state, MemoryRead::Load, buf, buf)?;
                }
                if *space == MemSpace::Shared {
                    Self::check_shared_async_ready(state, MemoryRead::Load, buf)?;
                }
                Ok(())
            }
            BlockExpr::VecLoad(vl) => {
                self.check_expr(&vl.index, state)?;
                if vl.space == MemSpace::Global {
                    self.check_pdl_read(state, MemoryRead::VecLoad, &vl.label, &vl.buf)?;
                }
                if vl.space == MemSpace::Shared {
                    Self::check_shared_async_ready(state, MemoryRead::VecLoad, &vl.label)?;
                }
                Ok(())
            }
            BlockExpr::QuantRead(q) => {
                for e in [
                    Some(&*q.data_base),
                    Some(&*q.scale_base),
                    Some(&*q.block_index),
                    Some(&*q.n_blocks),
                    Some(&*q.elem_in_block),
                    q.outer_scale.as_deref(),
                ]
                .into_iter()
                .flatten()
                {
                    self.check_expr(e, state)?;
                }
                self.check_pdl_read(state, MemoryRead::QuantData, &q.label, &q.data_buf)?;
                self.check_pdl_read(state, MemoryRead::QuantScale, &q.label, &q.scale_buf)
            }
        }
    }

    fn synth_common_leaf(
        &self,
        leaf: CommonLeafStmtRef<'_>,
        state: &mut MemFlowState,
        read: MemoryRead,
    ) -> Result<(), BlockPassError> {
        match leaf {
            CommonLeafStmtRef::Let { expr, .. } | CommonLeafStmtRef::Assign { expr, .. } => {
                self.check_expr(expr, state)?;
            }
            CommonLeafStmtRef::LocalArray { .. } | CommonLeafStmtRef::Comment(_) => {}
            CommonLeafStmtRef::AtomicRmw {
                space,
                buf,
                index,
                value,
                ..
            } => {
                self.check_expr(index, state)?;
                self.check_expr(value, state)?;
                if space == MemSpace::Global {
                    self.check_pdl_read(state, read, buf, buf)?;
                }
                if space == MemSpace::Shared {
                    Self::check_shared_async_ready(state, read, buf)?;
                }
                state.mark_dirty(space);
            }
            CommonLeafStmtRef::Store {
                space,
                index,
                value,
                ..
            } => {
                self.check_expr(index, state)?;
                self.check_expr(value, state)?;
                state.mark_dirty(space);
            }
            CommonLeafStmtRef::VecStore(vs) => {
                self.check_expr(&vs.index, state)?;
                if let Some(val) = &vs.value {
                    self.check_expr(val, state)?;
                }
                state.mark_dirty(vs.space);
            }
        }
        Ok(())
    }

    fn synth_lane_stmts(
        &self,
        stmts: &[LaneStmt],
        state: &mut MemFlowState,
    ) -> Result<(), BlockPassError> {
        for stmt in stmts {
            if let Some(leaf) = stmt.as_common_leaf() {
                self.synth_common_leaf(leaf, state, MemoryRead::LaneAtomic)?;
                continue;
            }
            match stmt {
                LaneStmt::ComptimeIf { .. } | LaneStmt::ComptimeFor { .. } => {
                    return Err(BlockPassError::UnspecializedComptime {
                        detail:
                            "LaneStmt ComptimeIf/ComptimeFor must be specialized by Pass 0 before Passes 2-4"
                                .to_owned(),
                    });
                }
                LaneStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    self.check_expr(cond, state)?;
                    let mut ts = state.clone();
                    self.synth_lane_stmts(then_body, &mut ts)?;
                    let mut es = state.clone();
                    self.synth_lane_stmts(else_body, &mut es)?;
                    *state = ts;
                    state.join_from(&es);
                }
                LaneStmt::For {
                    start,
                    end,
                    step,
                    body,
                    ..
                } => {
                    self.check_expr(start, state)?;
                    self.check_expr(end, state)?;
                    if let ForStep::Add(s) = step {
                        self.check_expr(s, state)?;
                    }
                    let mut ls = state.clone();
                    self.synth_lane_stmts(body, &mut ls)?;
                    state.join_from(&ls);
                }
                LaneStmt::Let { .. }
                | LaneStmt::LocalArray { .. }
                | LaneStmt::Assign { .. }
                | LaneStmt::Store { .. }
                | LaneStmt::VecStore(_)
                | LaneStmt::AtomicRmw { .. }
                | LaneStmt::Comment(_) => unreachable!("handled by as_common_leaf"),
            }
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Tracks shared/global dirty bits, async copy proxy phases, PDL wait ordering, and BlockReduce scratch reuse."
    )]
    fn synth_block_stmts(
        &mut self,
        stmts: &mut [BlockStmt],
        state: &mut MemFlowState,
        in_loop: bool,
    ) -> Result<(), BlockPassError> {
        for stmt in stmts {
            if let Some(leaf) = stmt.as_common_leaf() {
                self.synth_common_leaf(leaf, state, MemoryRead::Atomic)?;
                continue;
            }
            match stmt {
                BlockStmt::Pdl(PdlOp::Trigger) | BlockStmt::FragZero { .. } => {}
                BlockStmt::UniformEarlyReturn { cond } => {
                    self.check_expr(cond, state)?;
                    if self.pdl_enabled && !self.is_read_only && !state.pdl_waited {
                        let kernel = self.kernel_name.to_owned();
                        return Err(BarrierIssue::EarlyReturn { kernel }.into());
                    }
                }
                BlockStmt::Pdl(PdlOp::Wait) => {
                    state.pdl_waited = true;
                }
                BlockStmt::AsyncCopy(op) => match op {
                    AsyncCopyOp::Copy {
                        label,
                        src_global,
                        dst_index,
                        src_index,
                        ..
                    } => {
                        self.check_expr(dst_index, state)?;
                        self.check_expr(src_index, state)?;
                        self.check_pdl_read(state, MemoryRead::AsyncCopy, label, src_global)?;
                        state.dirty_shared = true;
                        state.async_uncommitted = true;
                    }
                    AsyncCopyOp::CommitGroup => {
                        if state.async_uncommitted {
                            state.async_uncommitted = false;
                            state.async_in_flight = true;
                            state.async_committed_groups += 1;
                        }
                    }
                    AsyncCopyOp::WaitGroup { pending } => {
                        if *pending == 0 {
                            state.async_committed_groups = 0;
                            state.async_in_flight = false;
                            state.async_waited_needs_sync = true;
                        } else if state.async_committed_groups > (*pending as usize) {
                            // The newest groups are still in flight.
                            state.async_committed_groups = *pending as usize;
                            state.async_waited_needs_sync = true;
                        }
                    }
                },
                BlockStmt::Sync(op) => {
                    synthesize_one_sync(op, state, self.has_shared);
                    self.barriers_synthesized += 1;
                }
                BlockStmt::BlockReduce {
                    value,
                    scratch,
                    trailing_barrier,
                    ..
                } => {
                    self.check_expr(value, state)?;
                    let total_uses = self.reduce_counts.get(scratch).copied().unwrap_or(1);
                    if (in_loop || total_uses > 1 || state.reduce_scratch_seen.contains(scratch))
                        && !*trailing_barrier
                    {
                        *trailing_barrier = true;
                        self.trailing_barriers_inserted += 1;
                    }
                    state.reduce_scratch_seen.insert(scratch.clone());
                    if *trailing_barrier {
                        state.dirty_shared = false;
                    }
                }
                BlockStmt::UniformIf {
                    cond,
                    then_body,
                    else_body,
                } => {
                    self.check_expr(cond, state)?;
                    let mut then_state = state.clone();
                    self.synth_block_stmts(then_body, &mut then_state, in_loop)?;
                    let mut else_state = state.clone();
                    self.synth_block_stmts(else_body, &mut else_state, in_loop)?;
                    *state = then_state;
                    state.join_from(&else_state);
                }
                BlockStmt::UniformFor {
                    start,
                    end,
                    step,
                    body,
                    ..
                } => {
                    self.check_expr(start, state)?;
                    self.check_expr(end, state)?;
                    if let ForStep::Add(s) = step {
                        self.check_expr(s, state)?;
                    }
                    // 2-pass loop fixed-point so back-edge dirty bits & scratch reuse synthesize properly.
                    let saved_barriers = self.barriers_synthesized;
                    let mut iter_state = state.clone();
                    self.synth_block_stmts(body, &mut iter_state, true)?;
                    self.barriers_synthesized = saved_barriers;
                    let mut pass2_state = state.clone();
                    pass2_state.join_from(&iter_state);
                    self.synth_block_stmts(body, &mut pass2_state, true)?;
                    state.join_from(&pass2_state);
                }
                BlockStmt::LanePredicated { cond, body } => {
                    self.check_expr(cond, state)?;
                    self.synth_lane_stmts(body, state)?;
                }
                BlockStmt::LaneIf {
                    cond,
                    then_body,
                    else_body,
                } => {
                    self.check_expr(cond, state)?;
                    let mut ts = state.clone();
                    self.synth_lane_stmts(then_body, &mut ts)?;
                    let mut es = state.clone();
                    self.synth_lane_stmts(else_body, &mut es)?;
                    *state = ts;
                    state.join_from(&es);
                }
                BlockStmt::LaneFor {
                    start,
                    end,
                    step,
                    body,
                    ..
                } => {
                    self.check_expr(start, state)?;
                    self.check_expr(end, state)?;
                    if let ForStep::Add(s) = step {
                        self.check_expr(s, state)?;
                    }
                    let mut ls = state.clone();
                    self.synth_lane_stmts(body, &mut ls)?;
                    state.join_from(&ls);
                }
                BlockStmt::MmaTile(mma) => {
                    for (src, buf) in [(mma.a_src, &mma.a_buf), (mma.b_src, &mma.b_buf)] {
                        if src == MmaSourceKind::DeviceTensor {
                            self.check_pdl_read(state, MemoryRead::MmaTile, &mma.label, buf)?;
                        }
                    }
                    if mma.a_src == MmaSourceKind::SharedTile
                        || mma.b_src == MmaSourceKind::SharedTile
                    {
                        Self::check_shared_async_ready(state, MemoryRead::MmaTile, &mma.label)?;
                    }
                    if let Some(comp) = &mma.compute {
                        for e in [
                            &comp.lda,
                            &comp.ldb,
                            &comp.a_offset,
                            &comp.b_offset,
                            &comp.m_valid,
                            &comp.n_valid,
                        ] {
                            self.check_expr(e, state)?;
                        }
                        if let Some(d) = &comp.direct_dst {
                            self.check_expr(&d.ldc, state)?;
                            self.check_expr(&d.c_offset, state)?;
                            state.dirty_global = true;
                        } else {
                            state.dirty_shared = true;
                        }
                    }
                    if !mma.fast_body.is_empty() {
                        let mut fast_state = state.clone();
                        self.synth_block_stmts(&mut mma.fast_body, &mut fast_state, in_loop)?;
                        state.join_from(&fast_state);
                    }
                    if let MmaTailGuard::UniformGuarded {
                        guard_cond,
                        tail_fallback,
                    } = &mut mma.tail_guard
                    {
                        self.check_expr(guard_cond, state)?;
                        let mut fb_state = state.clone();
                        self.synth_block_stmts(tail_fallback, &mut fb_state, in_loop)?;
                        state.join_from(&fb_state);
                    }
                }
                BlockStmt::CopyTile(ct) => {
                    for e in [
                        Some(&ct.src_offset),
                        Some(&ct.src_stride),
                        Some(&ct.dst_offset),
                        Some(&ct.dst_stride),
                        ct.row_limit.as_ref(),
                        ct.col_limit.as_ref(),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        self.check_expr(e, state)?;
                    }
                    if ct.src_space == MemSpace::Global {
                        self.check_pdl_read(state, MemoryRead::CopyTile, &ct.label, &ct.src_buf)?;
                    }
                    if ct.src_space == MemSpace::Shared {
                        Self::check_shared_async_ready(state, MemoryRead::CopyTile, &ct.label)?;
                    }
                    state.mark_dirty(ct.dst_space);
                }
                BlockStmt::MmaAccum(ma) => {
                    for e in [&ma.a_offset, &ma.a_stride, &ma.b_offset, &ma.b_stride] {
                        self.check_expr(e, state)?;
                    }
                    Self::check_shared_async_ready(state, MemoryRead::MmaAccum, &ma.label)?;
                }
                BlockStmt::FragStore(fs) => {
                    for e in [
                        Some(&fs.dst_offset),
                        Some(&fs.dst_stride),
                        fs.row_limit.as_ref(),
                        fs.col_limit.as_ref(),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        self.check_expr(e, state)?;
                    }
                    state.mark_dirty(fs.dst_space);
                    if let Some(MmaTailGuard::UniformGuarded {
                        guard_cond,
                        tail_fallback,
                    }) = &mut fs.guard
                    {
                        self.check_expr(guard_cond, state)?;
                        let mut fb_state = state.clone();
                        self.synth_block_stmts(tail_fallback, &mut fb_state, in_loop)?;
                        state.join_from(&fb_state);
                    }
                }
                BlockStmt::ComptimeIf { .. } | BlockStmt::ComptimeFor { .. } => {
                    return Err(BlockPassError::UnspecializedComptime {
                        detail:
                            "ComptimeIf/ComptimeFor must be specialized by Pass 0 before Pass 2"
                                .to_owned(),
                    });
                }
                BlockStmt::Let { .. }
                | BlockStmt::LocalArray { .. }
                | BlockStmt::Assign { .. }
                | BlockStmt::Store { .. }
                | BlockStmt::VecStore(_)
                | BlockStmt::AtomicRmw { .. }
                | BlockStmt::Comment(_) => unreachable!("handled by as_common_leaf"),
            }
        }
        Ok(())
    }
}

/// Runs Pass 2 (memory-model tracking and barrier synthesis) on `kernel`, mutating `SyncOp`
/// and `BlockReduce` flags in place.
///
/// # Errors
/// Rejects unwaited `AsyncCopy` consumption and mutable global loads ahead of `Pdl(Wait)`.
pub fn synthesize_memory_barriers(
    kernel: &mut BlockKernel,
) -> Result<(usize, usize), BlockPassError> {
    let mut reduce_counts: BTreeMap<String, usize> = BTreeMap::new();
    count_block_reduces(&kernel.body, &mut reduce_counts);

    let mut state = MemFlowState {
        pdl_waited: !kernel.pdl.enabled,
        ..MemFlowState::default()
    };
    let pdl_ro = kernel.pdl_readonly_buffers.clone();
    let is_read_only = is_read_only_kernel(kernel);
    let mut ctx = SynthCtx {
        kernel_name: &kernel.name,
        has_shared: !kernel.shared_allocs.is_empty(),
        pdl_enabled: kernel.pdl.enabled,
        is_read_only,
        pdl_ro: &pdl_ro,
        reduce_counts: &reduce_counts,
        barriers_synthesized: 0,
        trailing_barriers_inserted: 0,
    };

    ctx.synth_block_stmts(&mut kernel.body, &mut state, false)?;

    if state.async_uncommitted || state.async_in_flight {
        let kernel = kernel.name.clone();
        return Err(BarrierIssue::UnfinishedCopy { kernel }.into());
    }

    Ok((ctx.barriers_synthesized, ctx.trailing_barriers_inserted))
}

fn is_read_only_kernel(kernel: &BlockKernel) -> bool {
    let mut buffers = kernel.abi.buffers().peekable();
    if buffers.peek().is_some() {
        buffers.all(|b| b.read_only)
    } else {
        !body_has_global_write(&kernel.body)
    }
}

fn lane_has_global_write(stmts: &[LaneStmt]) -> bool {
    stmts.iter().any(|stmt| match stmt {
        LaneStmt::Store { space, .. } | LaneStmt::AtomicRmw { space, .. } => {
            *space == MemSpace::Global
        }
        LaneStmt::VecStore(vs) => vs.space == MemSpace::Global,
        LaneStmt::If {
            then_body,
            else_body,
            ..
        } => lane_has_global_write(then_body) || lane_has_global_write(else_body),
        LaneStmt::For { body, .. } => lane_has_global_write(body),
        _ => false,
    })
}

fn body_has_global_write(stmts: &[BlockStmt]) -> bool {
    stmts.iter().any(|stmt| match stmt {
        BlockStmt::Store { space, .. } | BlockStmt::AtomicRmw { space, .. } => {
            *space == MemSpace::Global
        }
        BlockStmt::VecStore(vs) => vs.space == MemSpace::Global,
        BlockStmt::CopyTile(ct) => ct.dst_space == MemSpace::Global,
        BlockStmt::FragStore(fs) => {
            fs.dst_space == MemSpace::Global
                || matches!(
                    &fs.guard,
                    Some(MmaTailGuard::UniformGuarded { tail_fallback, .. })
                        if body_has_global_write(tail_fallback)
                )
        }
        BlockStmt::MmaTile(mma) => {
            mma.compute.as_ref().is_some_and(|c| c.direct_dst.is_some())
                || body_has_global_write(&mma.fast_body)
                || matches!(
                    &mma.tail_guard,
                    MmaTailGuard::UniformGuarded { tail_fallback, .. }
                        if body_has_global_write(tail_fallback)
                )
        }
        BlockStmt::UniformIf {
            then_body,
            else_body,
            ..
        } => body_has_global_write(then_body) || body_has_global_write(else_body),
        BlockStmt::UniformFor { body, .. } => body_has_global_write(body),
        BlockStmt::LanePredicated { body, .. } | BlockStmt::LaneFor { body, .. } => {
            lane_has_global_write(body)
        }
        BlockStmt::LaneIf {
            then_body,
            else_body,
            ..
        } => lane_has_global_write(then_body) || lane_has_global_write(else_body),
        _ => false,
    })
}

fn count_block_reduces(stmts: &[BlockStmt], counts: &mut BTreeMap<String, usize>) {
    for stmt in stmts {
        match stmt {
            BlockStmt::BlockReduce { scratch, .. } => {
                *counts.entry(scratch.clone()).or_insert(0) += 1;
            }
            BlockStmt::UniformIf {
                then_body,
                else_body,
                ..
            } => {
                count_block_reduces(then_body, counts);
                count_block_reduces(else_body, counts);
            }
            BlockStmt::UniformFor { body, .. } => count_block_reduces(body, counts),
            BlockStmt::MmaTile(mma) => {
                count_block_reduces(&mma.fast_body, counts);
                if let MmaTailGuard::UniformGuarded { tail_fallback, .. } = &mma.tail_guard {
                    count_block_reduces(tail_fallback, counts);
                }
            }
            BlockStmt::FragStore(fs) => {
                if let Some(MmaTailGuard::UniformGuarded { tail_fallback, .. }) = &fs.guard {
                    count_block_reduces(tail_fallback, counts);
                }
            }
            _ => {}
        }
    }
}

fn synthesize_one_sync(op: &mut SyncOp, state: &mut MemFlowState, has_shared: bool) {
    let need_shared =
        state.dirty_shared || (op.mem_space == MemSpace::Shared && op.kind != SyncKind::ExecOnly);
    let need_global =
        state.dirty_global || (op.mem_space == MemSpace::Global && op.kind != SyncKind::ExecOnly);

    op.synthesized.vulkan_mem = match (need_shared, need_global) {
        (true, true) => VulkanMemoryBarrier::Group,
        (true, false) => VulkanMemoryBarrier::Shared,
        (false, true) => VulkanMemoryBarrier::Buffer,
        (false, false) => {
            if has_shared && matches!(op.scope, SyncScope::Cta) {
                VulkanMemoryBarrier::Shared
            } else {
                VulkanMemoryBarrier::None
            }
        }
    };

    op.synthesized.metal_flags = match (need_shared, need_global) {
        (true, true) => MetalMemFlags::DeviceAndThreadgroup,
        (true, false) => MetalMemFlags::Threadgroup,
        (false, true) => MetalMemFlags::Device,
        (false, false) => {
            if has_shared && matches!(op.scope, SyncScope::Cta) {
                MetalMemFlags::Threadgroup
            } else {
                MetalMemFlags::None
            }
        }
    };

    if matches!(op.scope, SyncScope::Cta | SyncScope::Cluster) {
        if state.async_uncommitted || state.async_in_flight {
            op.synthesized.cuda_drain_async_groups = Some(0);
            state.async_uncommitted = false;
            state.async_in_flight = false;
            state.async_committed_groups = 0;
            state.async_waited_needs_sync = false;
        } else if state.async_waited_needs_sync {
            state.async_waited_needs_sync = false;
        }
        state.dirty_shared = false;
        if need_global {
            state.dirty_global = false;
        }
    }
}
