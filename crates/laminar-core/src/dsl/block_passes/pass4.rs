//! Pass 4 — Shared-Memory Lifetime & Epoch Race Verification across all 4 backends.

use std::collections::{BTreeMap, BTreeSet};

use crate::dsl::{
    block_ir::{
        AlignProof, AsyncCopyOp, BlockExpr, BlockKernel, BlockStmt, CommonLeafStmtRef, ForStep,
        LaneStmt, MemSpace, MmaSourceKind, MmaTailGuard, PdlOp, SyncKind, SyncOp, SyncScope,
    },
    memory_model::{
        AccessKind, AccessScope, BackendMemoryModel, BackendSyncOp, CtaMemoryModel, MetalMemFlags,
        SharedAccess, VulkanMemoryBarrier,
    },
    schedule::{CUDA_MAX_SMEM_BYTES, METAL_MAX_SMEM_BYTES, VULKAN_MAX_SMEM_BYTES},
};

use super::BlockPassError;

/// Minimum number of shared-memory scratch slots required by [`BlockStmt::BlockReduce`] of
/// `width` lanes on `backend`.
#[must_use]
pub const fn required_reduce_slots(width: u32, backend: BackendMemoryModel) -> usize {
    match backend {
        BackendMemoryModel::Cuda | BackendMemoryModel::Metal => {
            let w = if width < 32 { 32 } else { width };
            w.div_ceil(32) as usize
        }
        BackendMemoryModel::Vulkan => {
            let w = if width < 2 { 2 } else { width };
            w as usize
        }
        BackendMemoryModel::Cpu => 1,
    }
}

/// Runs Pass 4: constructs [`CtaMemoryModel`] and `Vec<BackendSyncOp>` directly from
/// `kernel.shared_allocs` and `kernel.body`, checks SMEM capacity limits and `BlockReduce`
/// scratch sizing, and runs [`BackendMemoryModel::verify_ops`] across all 4 backends
/// (`Cuda`, `Metal`, `Vulkan`, `Cpu`).
///
/// # Errors
/// Returns [`BlockPassError::SmemCapacityExceeded`], [`BlockPassError::UndeclaredSharedAlloc`],
/// [`BlockPassError::ReduceScratchTooSmall`], or [`BlockPassError::MemoryModelViolation`] if any
/// backend detects a race, capacity overflow, or scratch-size hazard.
pub fn verify_shared_memory_epochs(
    kernel: &BlockKernel,
) -> Result<(usize, Vec<BackendMemoryModel>), BlockPassError> {
    let mut model = CtaMemoryModel::new();
    let mut region_map: BTreeMap<String, usize> = BTreeMap::new();
    let mut alloc_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut init_regions = Vec::new();
    for alloc in &kernel.shared_allocs {
        if let Some(vals) = &alloc.init_values
            && vals.len() > alloc.count
        {
            return Err(BlockPassError::InvalidSharedInit {
                name: alloc.name.clone(),
                detail: format!(
                    "init_values has {} elements, exceeding declared count {}",
                    vals.len(),
                    alloc.count
                ),
            });
        }
        let id = model.add_region(&alloc.name, alloc.offset_bytes, alloc.size_bytes());
        region_map.insert(alloc.name.clone(), id);
        alloc_counts.insert(alloc.name.clone(), alloc.count);
        if alloc.init_values.is_some() {
            init_regions.push((alloc.name.clone(), id));
        }
    }

    let total_smem = kernel.total_shared_bytes();
    let backends = [
        (BackendMemoryModel::Cuda, CUDA_MAX_SMEM_BYTES),
        (BackendMemoryModel::Metal, METAL_MAX_SMEM_BYTES),
        (BackendMemoryModel::Vulkan, VULKAN_MAX_SMEM_BYTES),
        (BackendMemoryModel::Cpu, usize::MAX),
    ];

    let mut verified = Vec::with_capacity(4);
    for (backend, limit) in backends {
        if total_smem > limit {
            return Err(BlockPassError::SmemCapacityExceeded {
                used_bytes: total_smem,
                limit_bytes: limit,
                backend,
            });
        }
        let mut ops = Vec::new();
        if !init_regions.is_empty() {
            for (name, region) in &init_regions {
                ops.push(BackendSyncOp::GenericAccess(SharedAccess {
                    label: format!("shared_init_{name}"),
                    region: *region,
                    kind: AccessKind::Write,
                    scope: AccessScope::CrossWarp,
                }));
            }
            push_cta_shared_barrier(backend, &mut ops);
        }
        let ctx = EpochCtx {
            backend,
            regions: &region_map,
            alloc_counts: &alloc_counts,
            pdl_enabled: kernel.pdl.enabled,
            pdl_ro: &kernel.pdl_readonly_buffers,
        };
        ctx.collect_block(&kernel.body, &mut ops)?;
        if let Err(violations) = backend.verify_ops(&model, &ops) {
            return Err(BlockPassError::MemoryModelViolation {
                backend,
                violations,
            });
        }
        verified.push(backend);
    }

    Ok((total_smem, verified))
}

struct EpochCtx<'a> {
    backend: BackendMemoryModel,
    regions: &'a BTreeMap<String, usize>,
    alloc_counts: &'a BTreeMap<String, usize>,
    pdl_enabled: bool,
    pdl_ro: &'a BTreeSet<String>,
}

impl EpochCtx<'_> {
    fn region(&self, name: &str) -> Result<usize, BlockPassError> {
        self.regions
            .get(name)
            .copied()
            .ok_or_else(|| BlockPassError::UndeclaredSharedAlloc {
                name: name.to_owned(),
            })
    }

    fn require_shared_slots(
        &self,
        op: &str,
        label: &str,
        buf: &str,
        required: usize,
        dims: (usize, usize),
    ) -> Result<usize, BlockPassError> {
        let reg = self.region(buf)?;
        let count = self.alloc_counts.get(buf).copied().unwrap_or(0);
        if count < required {
            return Err(BlockPassError::InvalidSharedInit {
                name: buf.to_owned(),
                detail: format!(
                    "{op} `{label}` requires at least {required} ({}x{}) slots in `{buf}`, found {count}",
                    dims.0, dims.1
                ),
            });
        }
        Ok(reg)
    }

    fn collect_common_leaf(
        &self,
        leaf: CommonLeafStmtRef<'_>,
        is_lane: bool,
        out: &mut Vec<BackendSyncOp>,
    ) -> Result<(), BlockPassError> {
        let pfx = if is_lane { "lane_" } else { "" };
        match leaf {
            CommonLeafStmtRef::Let { name, expr, .. }
            | CommonLeafStmtRef::Assign { name, expr } => {
                self.collect_expr(expr, name, out)?;
            }
            CommonLeafStmtRef::LocalArray { .. } | CommonLeafStmtRef::Comment(_) => {}
            CommonLeafStmtRef::AtomicRmw {
                space,
                buf,
                index,
                value,
                ..
            } => {
                self.collect_expr(index, buf, out)?;
                self.collect_expr(value, buf, out)?;
                if space == MemSpace::Shared {
                    let region = self.region(buf)?;
                    out.push(BackendSyncOp::GenericAccess(SharedAccess {
                        label: format!("{pfx}atomic_rmw_{buf}"),
                        region,
                        kind: AccessKind::AtomicCommutative,
                        scope: AccessScope::CrossWarp,
                    }));
                } else if space == MemSpace::Global
                    && self.backend == BackendMemoryModel::Cuda
                    && self.pdl_enabled
                {
                    out.push(BackendSyncOp::CudaGlobalLoad {
                        label: format!("{pfx}global_atomic_{buf}"),
                        is_read_only: self.pdl_ro.contains(buf),
                    });
                }
            }
            CommonLeafStmtRef::Store {
                space,
                buf,
                index,
                value,
                scope,
                ..
            } => {
                self.collect_expr(index, buf, out)?;
                self.collect_expr(value, buf, out)?;
                if space == MemSpace::Shared {
                    let region = self.region(buf)?;
                    out.push(BackendSyncOp::GenericAccess(SharedAccess {
                        label: format!("{pfx}store_{buf}"),
                        region,
                        kind: AccessKind::Write,
                        scope,
                    }));
                }
            }
            CommonLeafStmtRef::VecStore(vs) => {
                self.collect_expr(&vs.index, &vs.label, out)?;
                if let Some(val) = &vs.value {
                    self.collect_expr(val, &vs.label, out)?;
                }
                if vs.space == MemSpace::Shared {
                    let region = self.region(&vs.buf)?;
                    out.push(BackendSyncOp::GenericAccess(SharedAccess {
                        label: format!("{pfx}vec_store_{}", vs.label),
                        region,
                        kind: AccessKind::Write,
                        scope: AccessScope::CrossWarp,
                    }));
                }
            }
        }
        Ok(())
    }

    fn collect_lane(
        &self,
        stmts: &[LaneStmt],
        out: &mut Vec<BackendSyncOp>,
    ) -> Result<(), BlockPassError> {
        for stmt in stmts {
            if let Some(leaf) = stmt.as_common_leaf() {
                self.collect_common_leaf(leaf, true, out)?;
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
                    self.collect_expr(cond, "lane_if", out)?;
                    self.collect_lane(then_body, out)?;
                    self.collect_lane(else_body, out)?;
                }
                LaneStmt::For {
                    var,
                    start,
                    end,
                    step,
                    body,
                    ..
                } => {
                    self.collect_expr(start, var, out)?;
                    self.collect_expr(end, var, out)?;
                    if let ForStep::Add(s) = step {
                        self.collect_expr(s, var, out)?;
                    }
                    let mut loop_ops = Vec::new();
                    self.collect_lane(body, &mut loop_ops)?;
                    if !loop_ops.is_empty() {
                        out.push(BackendSyncOp::Loop {
                            label: format!("lane_for_{var}"),
                            body: loop_ops,
                        });
                    }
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
        reason = "Projects every BlockStmt into exact per-backend BackendSyncOp sequences for Cuda, Metal, Vulkan, and Cpu."
    )]
    fn collect_block(
        &self,
        stmts: &[BlockStmt],
        out: &mut Vec<BackendSyncOp>,
    ) -> Result<(), BlockPassError> {
        for stmt in stmts {
            if let Some(leaf) = stmt.as_common_leaf() {
                self.collect_common_leaf(leaf, false, out)?;
                continue;
            }
            match stmt {
                BlockStmt::Pdl(PdlOp::Trigger) | BlockStmt::FragZero { .. } => {}
                BlockStmt::Pdl(PdlOp::Wait) => {
                    if self.backend == BackendMemoryModel::Cuda {
                        out.push(BackendSyncOp::CudaPdlWait);
                    }
                }
                BlockStmt::UniformEarlyReturn { cond } => {
                    self.collect_expr(cond, "early_return", out)?;
                }
                BlockStmt::UniformIf {
                    cond,
                    then_body,
                    else_body,
                } => {
                    self.collect_expr(cond, "uniform_if", out)?;
                    self.collect_block(then_body, out)?;
                    self.collect_block(else_body, out)?;
                }
                BlockStmt::UniformFor {
                    var,
                    start,
                    end,
                    step,
                    body,
                    ..
                } => {
                    self.collect_expr(start, var, out)?;
                    self.collect_expr(end, var, out)?;
                    if let ForStep::Add(s) = step {
                        self.collect_expr(s, var, out)?;
                    }
                    let mut loop_ops = Vec::new();
                    self.collect_block(body, &mut loop_ops)?;
                    out.push(BackendSyncOp::Loop {
                        label: format!("uniform_for_{var}"),
                        body: loop_ops,
                    });
                }
                BlockStmt::LanePredicated { cond, body } => {
                    self.collect_expr(cond, "lane_pred", out)?;
                    self.collect_lane(body, out)?;
                }
                BlockStmt::LaneIf {
                    cond,
                    then_body,
                    else_body,
                } => {
                    self.collect_expr(cond, "lane_if", out)?;
                    self.collect_lane(then_body, out)?;
                    self.collect_lane(else_body, out)?;
                }
                BlockStmt::LaneFor {
                    var,
                    start,
                    end,
                    step,
                    body,
                    ..
                } => {
                    self.collect_expr(start, var, out)?;
                    self.collect_expr(end, var, out)?;
                    if let ForStep::Add(s) = step {
                        self.collect_expr(s, var, out)?;
                    }
                    let mut loop_ops = Vec::new();
                    self.collect_lane(body, &mut loop_ops)?;
                    out.push(BackendSyncOp::Loop {
                        label: format!("lane_for_{var}"),
                        body: loop_ops,
                    });
                }
                BlockStmt::Sync(op) => push_backend_sync_op(self.backend, op, out),
                BlockStmt::BlockReduce {
                    dst,
                    value,
                    scratch,
                    width,
                    trailing_barrier,
                    ..
                } => {
                    self.collect_expr(value, dst, out)?;
                    let region = self.region(scratch)?;
                    let allocated_slots =
                        self.alloc_counts.get(scratch).copied().ok_or_else(|| {
                            BlockPassError::UndeclaredSharedAlloc {
                                name: scratch.clone(),
                            }
                        })?;
                    let required_slots = required_reduce_slots(*width, self.backend);
                    if allocated_slots < required_slots {
                        return Err(BlockPassError::ReduceScratchTooSmall {
                            scratch: scratch.clone(),
                            allocated_slots,
                            required_slots,
                            width: *width,
                            backend: self.backend,
                        });
                    }
                    out.push(BackendSyncOp::GenericAccess(SharedAccess {
                        label: format!("reduce_{dst}_write_slot"),
                        region,
                        kind: AccessKind::Write,
                        scope: AccessScope::DisjointPerLane,
                    }));
                    push_cta_shared_barrier(self.backend, out);
                    out.push(BackendSyncOp::GenericAccess(SharedAccess {
                        label: format!("reduce_{dst}_t0_reduce"),
                        region,
                        kind: AccessKind::Write,
                        scope: AccessScope::SingleThread,
                    }));
                    push_cta_shared_barrier(self.backend, out);
                    out.push(BackendSyncOp::GenericAccess(SharedAccess {
                        label: format!("reduce_{dst}_broadcast"),
                        region,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }));
                    if *trailing_barrier {
                        push_cta_shared_barrier(self.backend, out);
                    }
                }
                BlockStmt::AsyncCopy(op) => match op {
                    AsyncCopyOp::Copy {
                        label,
                        dst_shared,
                        bytes,
                        align,
                        ..
                    } => {
                        let region = self.region(dst_shared)?;
                        if self.backend == BackendMemoryModel::Cuda {
                            out.push(BackendSyncOp::CudaAsyncCopyWrite {
                                label: label.clone(),
                                region,
                                bytes: *bytes,
                                aligned_16b: !matches!(align, AlignProof::Unaligned),
                            });
                        } else {
                            out.push(BackendSyncOp::GenericAccess(SharedAccess {
                                label: label.clone(),
                                region,
                                kind: AccessKind::Write,
                                scope: AccessScope::DisjointPerLane,
                            }));
                        }
                    }
                    AsyncCopyOp::CommitGroup => {
                        if self.backend == BackendMemoryModel::Cuda {
                            out.push(BackendSyncOp::CudaAsyncCommitGroup);
                        }
                    }
                    AsyncCopyOp::WaitGroup { pending } => {
                        if self.backend == BackendMemoryModel::Cuda {
                            out.push(BackendSyncOp::CudaAsyncWaitGroup {
                                pending: *pending as usize,
                            });
                        }
                    }
                },
                BlockStmt::MmaTile(mma) => {
                    if self.backend == BackendMemoryModel::Metal {
                        let has_guard = matches!(
                            mma.tail_guard,
                            MmaTailGuard::UniformGuarded { ref tail_fallback, .. }
                            if !tail_fallback.is_empty()
                        ) || (mma.a_src == MmaSourceKind::SharedTile
                            && mma.b_src == MmaSourceKind::SharedTile);
                        out.push(BackendSyncOp::MetalMatmul2d {
                            label: mma.label.clone(),
                            has_tail_guard: has_guard,
                            uses_16384h_scale: false,
                        });
                    }
                    if let Some(comp) = &mma.compute {
                        for expr in [
                            &comp.lda,
                            &comp.ldb,
                            &comp.a_offset,
                            &comp.b_offset,
                            &comp.m_valid,
                            &comp.n_valid,
                        ] {
                            self.collect_expr(expr, &mma.label, out)?;
                        }
                        if mma.a_src == MmaSourceKind::SharedTile {
                            let region = self.region(&mma.a_buf)?;
                            out.push(BackendSyncOp::GenericAccess(SharedAccess {
                                label: format!("mma_read_a_{}", mma.label),
                                region,
                                kind: AccessKind::Read,
                                scope: AccessScope::CrossWarp,
                            }));
                        }
                        if mma.b_src == MmaSourceKind::SharedTile {
                            let region = self.region(&mma.b_buf)?;
                            out.push(BackendSyncOp::GenericAccess(SharedAccess {
                                label: format!("mma_read_b_{}", mma.label),
                                region,
                                kind: AccessKind::Read,
                                scope: AccessScope::CrossWarp,
                            }));
                        }
                        if let Some(d) = &comp.direct_dst {
                            self.collect_expr(&d.ldc, &mma.label, out)?;
                            self.collect_expr(&d.c_offset, &mma.label, out)?;
                        } else {
                            let (m, n) = (mma.m as usize, mma.n as usize);
                            let c_reg = self.require_shared_slots(
                                "MmaTile",
                                &mma.label,
                                &comp.c_shared,
                                m * n,
                                (m, n),
                            )?;
                            out.push(BackendSyncOp::GenericAccess(SharedAccess {
                                label: format!("mma_write_c_{}", mma.label),
                                region: c_reg,
                                kind: AccessKind::Write,
                                scope: AccessScope::CrossWarp,
                            }));
                        }
                    }
                    if !mma.fast_body.is_empty() {
                        self.collect_block(&mma.fast_body, out)?;
                    }
                    if let MmaTailGuard::UniformGuarded { tail_fallback, .. } = &mma.tail_guard {
                        self.collect_block(tail_fallback, out)?;
                    }
                }
                BlockStmt::CopyTile(ct) => {
                    for expr in [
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
                        self.collect_expr(expr, &ct.label, out)?;
                    }
                    if ct.src_space == MemSpace::Global
                        && self.backend == BackendMemoryModel::Cuda
                        && self.pdl_enabled
                    {
                        out.push(BackendSyncOp::CudaGlobalLoad {
                            label: format!("copy_tile_src_{}", ct.label),
                            is_read_only: self.pdl_ro.contains(&ct.src_buf),
                        });
                    }
                    if ct.src_space == MemSpace::Shared {
                        let region = self.region(&ct.src_buf)?;
                        out.push(BackendSyncOp::GenericAccess(SharedAccess {
                            label: format!("copy_tile_read_{}", ct.label),
                            region,
                            kind: AccessKind::Read,
                            scope: AccessScope::CrossWarp,
                        }));
                    }
                    if ct.dst_space == MemSpace::Shared {
                        let (r, c) = (ct.rows as usize, ct.cols as usize);
                        let dst_reg = self.require_shared_slots(
                            "CopyTile",
                            &ct.label,
                            &ct.dst_buf,
                            r * c,
                            (r, c),
                        )?;
                        out.push(BackendSyncOp::GenericAccess(SharedAccess {
                            label: format!("copy_tile_write_{}", ct.label),
                            region: dst_reg,
                            kind: AccessKind::Write,
                            scope: AccessScope::CrossWarp,
                        }));
                    }
                }
                BlockStmt::MmaAccum(ma) => {
                    for expr in [&ma.a_offset, &ma.a_stride, &ma.b_offset, &ma.b_stride] {
                        self.collect_expr(expr, &ma.label, out)?;
                    }
                    let (m, n, k) = (usize::from(ma.m), usize::from(ma.n), usize::from(ma.k));
                    let a_reg =
                        self.require_shared_slots("MmaAccum", &ma.label, &ma.a_buf, m * k, (m, k))?;
                    let b_reg =
                        self.require_shared_slots("MmaAccum", &ma.label, &ma.b_buf, n * k, (n, k))?;
                    out.push(BackendSyncOp::GenericAccess(SharedAccess {
                        label: format!("mma_accum_read_a_{}", ma.label),
                        region: a_reg,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }));
                    out.push(BackendSyncOp::GenericAccess(SharedAccess {
                        label: format!("mma_accum_read_b_{}", ma.label),
                        region: b_reg,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }));
                }
                BlockStmt::FragStore(fs) => {
                    for expr in [
                        Some(&fs.dst_offset),
                        Some(&fs.dst_stride),
                        fs.row_limit.as_ref(),
                        fs.col_limit.as_ref(),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        self.collect_expr(expr, &fs.label, out)?;
                    }
                    if fs.dst_space == MemSpace::Shared {
                        let (m, n) = (usize::from(fs.m), usize::from(fs.n));
                        let dst_reg = self.require_shared_slots(
                            "FragStore",
                            &fs.label,
                            &fs.dst_buf,
                            m * n,
                            (m, n),
                        )?;
                        out.push(BackendSyncOp::GenericAccess(SharedAccess {
                            label: format!("frag_store_write_{}", fs.label),
                            region: dst_reg,
                            kind: AccessKind::Write,
                            scope: AccessScope::CrossWarp,
                        }));
                    }
                    if let Some(MmaTailGuard::UniformGuarded {
                        guard_cond,
                        tail_fallback,
                    }) = &fs.guard
                    {
                        self.collect_expr(guard_cond, &fs.label, out)?;
                        self.collect_block(tail_fallback, out)?;
                    }
                }
                BlockStmt::ComptimeIf { .. } | BlockStmt::ComptimeFor { .. } => {
                    return Err(BlockPassError::UnspecializedComptime {
                        detail:
                            "ComptimeIf/ComptimeFor must be specialized by Pass 0 before Pass 4"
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

    #[expect(
        clippy::too_many_lines,
        reason = "Projects every BlockExpr memory read into per-backend BackendSyncOp sequences."
    )]
    fn collect_expr(
        &self,
        expr: &BlockExpr,
        ctx_label: &str,
        out: &mut Vec<BackendSyncOp>,
    ) -> Result<(), BlockPassError> {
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
            | BlockExpr::VecExtract { vec: expr, .. } => self.collect_expr(expr, ctx_label, out),
            BlockExpr::Binary { lhs, rhs, .. }
            | BlockExpr::WarpShuffleXor {
                value: lhs,
                mask: rhs,
            } => {
                self.collect_expr(lhs, ctx_label, out)?;
                self.collect_expr(rhs, ctx_label, out)
            }
            BlockExpr::Fma { a, b, c }
            | BlockExpr::Dot4I8 { a, b, acc: c }
            | BlockExpr::Select {
                cond: a,
                then_val: b,
                else_val: c,
            } => {
                self.collect_expr(a, ctx_label, out)?;
                self.collect_expr(b, ctx_label, out)?;
                self.collect_expr(c, ctx_label, out)
            }
            BlockExpr::Load {
                space,
                buf,
                index,
                scope,
                ..
            } => {
                self.collect_expr(index, ctx_label, out)?;
                if *space == MemSpace::Shared {
                    let region = self.region(buf)?;
                    out.push(BackendSyncOp::GenericAccess(SharedAccess {
                        label: format!("load_{buf}_in_{ctx_label}"),
                        region,
                        kind: AccessKind::Read,
                        scope: *scope,
                    }));
                } else if *space == MemSpace::Global
                    && self.backend == BackendMemoryModel::Cuda
                    && self.pdl_enabled
                {
                    out.push(BackendSyncOp::CudaGlobalLoad {
                        label: format!("global_load_{buf}"),
                        is_read_only: self.pdl_ro.contains(buf),
                    });
                }
                Ok(())
            }
            BlockExpr::VecLoad(vl) => {
                self.collect_expr(&vl.index, &vl.label, out)?;
                if vl.space == MemSpace::Shared {
                    let region = self.region(&vl.buf)?;
                    out.push(BackendSyncOp::GenericAccess(SharedAccess {
                        label: format!("vec_load_{}", vl.label),
                        region,
                        kind: AccessKind::Read,
                        scope: AccessScope::CrossWarp,
                    }));
                } else if vl.space == MemSpace::Global
                    && self.backend == BackendMemoryModel::Cuda
                    && self.pdl_enabled
                {
                    out.push(BackendSyncOp::CudaGlobalLoad {
                        label: vl.label.clone(),
                        is_read_only: self.pdl_ro.contains(&vl.buf),
                    });
                }
                Ok(())
            }
            BlockExpr::QuantRead(q) => {
                for e in [
                    &q.data_base,
                    &q.scale_base,
                    &q.block_index,
                    &q.elem_in_block,
                ] {
                    self.collect_expr(e, &q.label, out)?;
                }
                if self.backend == BackendMemoryModel::Cuda && self.pdl_enabled {
                    out.push(BackendSyncOp::CudaGlobalLoad {
                        label: format!("quant_data_{}", q.label),
                        is_read_only: self.pdl_ro.contains(&q.data_buf),
                    });
                    out.push(BackendSyncOp::CudaGlobalLoad {
                        label: format!("quant_scale_{}", q.label),
                        is_read_only: self.pdl_ro.contains(&q.scale_buf),
                    });
                }
                Ok(())
            }
        }
    }
}

fn push_backend_sync_op(backend: BackendMemoryModel, op: &SyncOp, out: &mut Vec<BackendSyncOp>) {
    match backend {
        BackendMemoryModel::Cuda => {
            if let Some(pending) = op.synthesized.cuda_drain_async_groups {
                out.push(BackendSyncOp::CudaAsyncCommitGroup);
                out.push(BackendSyncOp::CudaAsyncWaitGroup {
                    pending: pending as usize,
                });
            }
            match op.scope {
                SyncScope::Cta | SyncScope::Device => out.push(BackendSyncOp::CudaCtaBarrier),
                SyncScope::Cluster => out.push(BackendSyncOp::CudaClusterBarrier),
                SyncScope::Warp => {}
            }
        }
        BackendMemoryModel::Metal => match op.scope {
            SyncScope::Warp => {
                out.push(BackendSyncOp::MetalSimdgroupBarrier(
                    op.synthesized.metal_flags,
                ));
            }
            SyncScope::Cta | SyncScope::Cluster | SyncScope::Device => {
                out.push(BackendSyncOp::MetalThreadgroupBarrier(
                    op.synthesized.metal_flags,
                ));
            }
        },
        BackendMemoryModel::Vulkan => {
            if op.synthesized.vulkan_mem != VulkanMemoryBarrier::None {
                out.push(BackendSyncOp::VulkanMemoryBarrier(
                    op.synthesized.vulkan_mem,
                ));
            }
            if !matches!(op.kind, SyncKind::MemOnly) {
                out.push(BackendSyncOp::VulkanExecBarrier);
            }
        }
        BackendMemoryModel::Cpu => out.push(BackendSyncOp::VulkanExecBarrier),
    }
}

fn push_cta_shared_barrier(backend: BackendMemoryModel, out: &mut Vec<BackendSyncOp>) {
    match backend {
        BackendMemoryModel::Cuda => out.push(BackendSyncOp::CudaCtaBarrier),
        BackendMemoryModel::Metal => {
            out.push(BackendSyncOp::MetalThreadgroupBarrier(
                MetalMemFlags::Threadgroup,
            ));
        }
        BackendMemoryModel::Vulkan => {
            out.push(BackendSyncOp::VulkanMemoryBarrier(
                VulkanMemoryBarrier::Shared,
            ));
            out.push(BackendSyncOp::VulkanExecBarrier);
        }
        BackendMemoryModel::Cpu => out.push(BackendSyncOp::VulkanExecBarrier),
    }
}
