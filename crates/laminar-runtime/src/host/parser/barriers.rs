//! Version 38 adds the memory flags that each barrier in a block kernel needs.
//! It rejects reads that a pending copy or an earlier kernel could still change.
//! The reply has one word for each barrier and block reduction.

use std::collections::BTreeMap;

use laminar_core::{
    dsl::{
        AsyncCopyOp, BarrierIssue as Issue, BlockExpr, BlockKernel, BlockStmt, BlockSyncOp,
        CopyTileOp, ForStep, FragStoreOp, LaneStmt, MemSpace, MemoryRead, MetalMemFlags,
        MmaSourceKind, MmaTailGuard, MmaTileOp, PdlOp, VecLoadStore, VulkanMemoryBarrier,
    },
    lang::ParseError,
};

use super::{WordExecutable, invalid, typecheck::size, uniform::unspecialized};

#[derive(Clone, Copy)]
enum Step<'a> {
    /// A read of global memory.
    Read {
        read: MemoryRead,
        label: &'a str,
        buf: &'a str,
        mutable: bool,
    },
    /// A read of shared memory.
    Shared {
        read: MemoryRead,
        label: &'a str,
    },
    Write(MemSpace),
    /// Start an asynchronous copy to shared memory.
    Copy,
    Commit,
    /// Wait until at most this many groups of copies are pending.
    Drain(u32),
    /// Wait for the kernels that this one depends on.
    Wait,
    Return,
    Sync(&'a BlockSyncOp),
    Reduce {
        scratch: &'a str,
        barrier: bool,
    },
    If,
    For,
    /// A body that runs at most once, or a lane loop.
    Once,
    Else,
    End,
}

impl WordExecutable {
    /// Add memory flags and trailing barriers to a kernel that has passed the
    /// uniformity check. An invalid kernel stays unchanged.
    ///
    /// # Errors
    ///
    /// Returns an error if the parser fails or its reply does not fit the kernel.
    pub fn synthesize_barriers(
        &self,
        kernel: &mut BlockKernel,
    ) -> Result<Result<(), Issue>, ParseError> {
        let steps = steps(kernel)?;
        let output = self.run_parser(&encode(kernel, &steps)?)?;
        let [38, 10, code, site, ref effects @ ..] = *output.as_slice() else {
            return Err(invalid("invalid barrier plan"));
        };
        let unfit = || invalid("barrier plan does not fit the kernel");
        if code != 0 {
            let issue = issue(code, site as usize, &steps, &kernel.name);
            return issue
                .filter(|_| effects.is_empty())
                .map(Err)
                .ok_or_else(unfit);
        }
        let mut slots = steps
            .iter()
            .filter(|step| matches!(step, Step::Sync(_) | Step::Reduce { .. }));
        let fits = effects.iter().all(|effect| match slots.next() {
            Some(Step::Reduce { barrier, .. }) => (u32::from(*barrier)..2).contains(effect),
            Some(_) => *effect < 8,
            None => false,
        });
        if site != 0 || !fits || slots.next().is_some() {
            return Err(unfit());
        }
        apply(&mut kernel.body, &mut effects.iter().copied());
        Ok(Ok(()))
    }
}

fn steps(kernel: &BlockKernel) -> Result<Vec<Step<'_>>, ParseError> {
    let mut encoder = Encoder {
        kernel,
        steps: Vec::new(),
    };
    encoder.block(&kernel.body)?;
    Ok(encoder.steps)
}

/// Describe the issue at a step, or return `None` when it cannot occur there.
fn issue(code: u32, site: usize, steps: &[Step<'_>], kernel: &str) -> Option<Issue> {
    let kernel = || kernel.to_owned();
    match (code, steps.get(site)) {
        (
            1,
            Some(Step::Read {
                read,
                label,
                buf,
                mutable: true,
            }),
        ) => Some(Issue::MutableRead {
            read: *read,
            label: (*label).to_owned(),
            buf: (*buf).to_owned(),
        }),
        (2, Some(Step::Shared { read, label })) => Some(Issue::PendingCopy {
            read: *read,
            label: (*label).to_owned(),
        }),
        (3, Some(Step::Return)) => Some(Issue::EarlyReturn { kernel: kernel() }),
        (4, None) if site == steps.len() => Some(Issue::UnfinishedCopy { kernel: kernel() }),
        _ => None,
    }
}

fn encode(kernel: &BlockKernel, steps: &[Step<'_>]) -> Result<Vec<u8>, ParseError> {
    let mut buffers = kernel.abi.buffers().peekable();
    let access = if buffers.peek().is_none() {
        2
    } else {
        u32::from(!buffers.all(|buffer| buffer.read_only))
    };
    let shared = !kernel.shared_allocs.is_empty();
    let mut scratches = BTreeMap::new();
    let mut words = vec![kernel.pdl.enabled.into(), shared.into(), access, 0];
    for step in steps {
        words.extend(match *step {
            Step::Read { mutable, .. } => [0, mutable.into()],
            Step::Shared { .. } => [1, 0],
            Step::Write(space) => [2, space as u32],
            Step::Copy => [3, 0],
            Step::Commit => [4, 0],
            Step::Drain(pending) => [5, pending],
            Step::Wait => [6, 0],
            Step::Return => [7, 0],
            Step::Sync(op) => {
                let kind = 4 * (op.mem_space as u32 + 4 * op.kind as u32);
                [8, op.scope as u32 + kind]
            }
            Step::Reduce { scratch, barrier } => {
                let next = size(scratches.len())?;
                let slot = *scratches.entry(scratch).or_insert(next);
                [9, 2 * slot + u32::from(barrier)]
            }
            Step::If => [10, 0],
            Step::For => [11, 0],
            Step::Once => [12, 0],
            Step::Else => [13, 0],
            Step::End => [14, 0],
        });
    }
    words[3] = size(scratches.len())?;
    let mut input = vec![255, 86, 10];
    input.extend(words.into_iter().flat_map(u32::to_le_bytes));
    Ok(input)
}

/// Store the effects in the order in which the encoder visits the statements.
fn apply(stmts: &mut [BlockStmt], effects: &mut impl Iterator<Item = u32>) {
    for stmt in stmts {
        match stmt {
            BlockStmt::Sync(op) => {
                let effect = effects.next().expect("the plan has an effect per barrier");
                let flags = &mut op.synthesized;
                (flags.vulkan_mem, flags.metal_flags) = match effect % 4 {
                    0 => (VulkanMemoryBarrier::None, MetalMemFlags::None),
                    1 => (VulkanMemoryBarrier::Shared, MetalMemFlags::Threadgroup),
                    2 => (VulkanMemoryBarrier::Buffer, MetalMemFlags::Device),
                    _ => (
                        VulkanMemoryBarrier::Group,
                        MetalMemFlags::DeviceAndThreadgroup,
                    ),
                };
                if effect >= 4 {
                    flags.cuda_drain_async_groups = Some(0);
                }
            }
            BlockStmt::BlockReduce {
                trailing_barrier, ..
            } => {
                let effect = effects
                    .next()
                    .expect("the plan has an effect per reduction");
                *trailing_barrier = effect == 1;
            }
            BlockStmt::UniformIf {
                then_body,
                else_body,
                ..
            } => {
                apply(then_body, effects);
                apply(else_body, effects);
            }
            BlockStmt::UniformFor { body, .. } => apply(body, effects),
            BlockStmt::MmaTile(op) => {
                apply(&mut op.fast_body, effects);
                apply_guard(&mut op.tail_guard, effects);
            }
            BlockStmt::FragStore(op) => {
                if let Some(guard) = &mut op.guard {
                    apply_guard(guard, effects);
                }
            }
            _ => {}
        }
    }
}

fn apply_guard(guard: &mut MmaTailGuard, effects: &mut impl Iterator<Item = u32>) {
    if let MmaTailGuard::UniformGuarded { tail_fallback, .. } = guard {
        apply(tail_fallback, effects);
    }
}

struct Encoder<'a> {
    kernel: &'a BlockKernel,
    steps: Vec<Step<'a>>,
}

impl<'a> Encoder<'a> {
    fn read(&mut self, read: MemoryRead, label: &'a str, space: MemSpace, buf: &'a str) {
        match space {
            MemSpace::Global => self.steps.push(Step::Read {
                read,
                label,
                buf,
                mutable: !self.kernel.pdl_readonly_buffers.contains(buf),
            }),
            MemSpace::Shared => self.steps.push(Step::Shared { read, label }),
            MemSpace::Register | MemSpace::Constant => {}
        }
    }

    fn block(&mut self, stmts: &'a [BlockStmt]) -> Result<(), ParseError> {
        for stmt in stmts {
            match stmt {
                BlockStmt::Let { expr, .. } | BlockStmt::Assign { expr, .. } => self.expr(expr),
                BlockStmt::Store {
                    space,
                    index,
                    value,
                    ..
                } => self.store(*space, index, value),
                BlockStmt::VecStore(store) => self.vec_store(store),
                BlockStmt::AtomicRmw {
                    space,
                    buf,
                    index,
                    value,
                    ..
                } => self.atomic(MemoryRead::Atomic, *space, buf, [index, value]),
                BlockStmt::Pdl(PdlOp::Wait) => self.steps.push(Step::Wait),
                BlockStmt::AsyncCopy(op) => self.async_copy(op),
                BlockStmt::Sync(op) => self.steps.push(Step::Sync(op)),
                BlockStmt::BlockReduce {
                    value,
                    scratch,
                    trailing_barrier,
                    ..
                } => {
                    self.expr(value);
                    self.steps.push(Step::Reduce {
                        scratch,
                        barrier: *trailing_barrier,
                    });
                }
                BlockStmt::UniformEarlyReturn { cond } => {
                    self.expr(cond);
                    self.steps.push(Step::Return);
                }
                BlockStmt::UniformIf {
                    cond,
                    then_body,
                    else_body,
                } => self.uniform_if(cond, then_body, else_body)?,
                BlockStmt::UniformFor {
                    start,
                    end,
                    step,
                    body,
                    ..
                } => {
                    self.bounds(start, end, step);
                    self.steps.push(Step::For);
                    self.block(body)?;
                    self.steps.push(Step::End);
                }
                BlockStmt::LanePredicated { cond, body } => {
                    self.expr(cond);
                    self.lanes(body)?;
                }
                BlockStmt::LaneIf {
                    cond,
                    then_body,
                    else_body,
                } => self.lane_if(cond, then_body, else_body)?,
                BlockStmt::LaneFor {
                    start,
                    end,
                    step,
                    body,
                    ..
                } => {
                    self.bounds(start, end, step);
                    self.lane_for(body)?;
                }
                BlockStmt::MmaTile(op) => self.matrix(op)?,
                BlockStmt::CopyTile(op) => self.copy_tile(op),
                BlockStmt::MmaAccum(op) => {
                    for expr in [&op.a_offset, &op.a_stride, &op.b_offset, &op.b_stride] {
                        self.expr(expr);
                    }
                    let read = MemoryRead::MmaAccum;
                    self.read(read, &op.label, MemSpace::Shared, &op.a_buf);
                }
                BlockStmt::FragStore(op) => self.frag_store(op)?,
                BlockStmt::ComptimeIf { .. } | BlockStmt::ComptimeFor { .. } => {
                    return Err(unspecialized());
                }
                // These never read or write memory that threads share.
                BlockStmt::LocalArray { .. }
                | BlockStmt::FragZero { .. }
                | BlockStmt::Pdl(PdlOp::Trigger)
                | BlockStmt::Comment(_) => {}
            }
        }
        Ok(())
    }

    fn uniform_if(
        &mut self,
        cond: &'a BlockExpr,
        then_body: &'a [BlockStmt],
        else_body: &'a [BlockStmt],
    ) -> Result<(), ParseError> {
        self.expr(cond);
        self.steps.push(Step::If);
        self.block(then_body)?;
        self.steps.push(Step::Else);
        self.block(else_body)?;
        self.steps.push(Step::End);
        Ok(())
    }

    fn lanes(&mut self, stmts: &'a [LaneStmt]) -> Result<(), ParseError> {
        for stmt in stmts {
            match stmt {
                LaneStmt::Let { expr, .. } | LaneStmt::Assign { expr, .. } => self.expr(expr),
                LaneStmt::Store {
                    space,
                    index,
                    value,
                    ..
                } => self.store(*space, index, value),
                LaneStmt::VecStore(store) => self.vec_store(store),
                LaneStmt::AtomicRmw {
                    space,
                    buf,
                    index,
                    value,
                    ..
                } => self.atomic(MemoryRead::LaneAtomic, *space, buf, [index, value]),
                LaneStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => self.lane_if(cond, then_body, else_body)?,
                LaneStmt::For {
                    start,
                    end,
                    step,
                    body,
                    ..
                } => {
                    self.bounds(start, end, step);
                    self.lane_for(body)?;
                }
                LaneStmt::ComptimeIf { .. } | LaneStmt::ComptimeFor { .. } => {
                    return Err(unspecialized());
                }
                LaneStmt::LocalArray { .. } | LaneStmt::Comment(_) => {}
            }
        }
        Ok(())
    }

    fn lane_if(
        &mut self,
        cond: &'a BlockExpr,
        then_body: &'a [LaneStmt],
        else_body: &'a [LaneStmt],
    ) -> Result<(), ParseError> {
        self.expr(cond);
        self.steps.push(Step::If);
        self.lanes(then_body)?;
        self.steps.push(Step::Else);
        self.lanes(else_body)?;
        self.steps.push(Step::End);
        Ok(())
    }

    fn lane_for(&mut self, body: &'a [LaneStmt]) -> Result<(), ParseError> {
        self.steps.push(Step::Once);
        self.lanes(body)?;
        self.steps.push(Step::End);
        Ok(())
    }

    fn once(&mut self, body: &'a [BlockStmt]) -> Result<(), ParseError> {
        self.steps.push(Step::Once);
        self.block(body)?;
        self.steps.push(Step::End);
        Ok(())
    }

    fn guard(&mut self, guard: &'a MmaTailGuard) -> Result<(), ParseError> {
        if let MmaTailGuard::UniformGuarded {
            guard_cond,
            tail_fallback,
        } = guard
        {
            self.expr(guard_cond);
            self.once(tail_fallback)?;
        }
        Ok(())
    }

    fn copy_tile(&mut self, op: &'a CopyTileOp) {
        let sizes = [
            &op.src_offset,
            &op.src_stride,
            &op.dst_offset,
            &op.dst_stride,
        ];
        let limits = [&op.row_limit, &op.col_limit].into_iter().flatten();
        for expr in sizes.into_iter().chain(limits) {
            self.expr(expr);
        }
        self.read(MemoryRead::CopyTile, &op.label, op.src_space, &op.src_buf);
        self.steps.push(Step::Write(op.dst_space));
    }

    fn frag_store(&mut self, op: &'a FragStoreOp) -> Result<(), ParseError> {
        let limits = [&op.row_limit, &op.col_limit].into_iter().flatten();
        for expr in [&op.dst_offset, &op.dst_stride].into_iter().chain(limits) {
            self.expr(expr);
        }
        self.steps.push(Step::Write(op.dst_space));
        op.guard.as_ref().map_or(Ok(()), |guard| self.guard(guard))
    }

    fn matrix(&mut self, op: &'a MmaTileOp) -> Result<(), ParseError> {
        for (source, buf) in [(op.a_src, &op.a_buf), (op.b_src, &op.b_buf)] {
            if source == MmaSourceKind::DeviceTensor {
                self.read(MemoryRead::MmaTile, &op.label, MemSpace::Global, buf);
            }
        }
        if [op.a_src, op.b_src].contains(&MmaSourceKind::SharedTile) {
            self.read(MemoryRead::MmaTile, &op.label, MemSpace::Shared, &op.a_buf);
        }
        if let Some(compute) = &op.compute {
            for expr in [
                &compute.lda,
                &compute.ldb,
                &compute.a_offset,
                &compute.b_offset,
                &compute.m_valid,
                &compute.n_valid,
            ] {
                self.expr(expr);
            }
            let mut space = MemSpace::Shared;
            if let Some(dst) = &compute.direct_dst {
                self.expr(&dst.ldc);
                self.expr(&dst.c_offset);
                space = MemSpace::Global;
            }
            self.steps.push(Step::Write(space));
        }
        self.once(&op.fast_body)?;
        self.guard(&op.tail_guard)
    }

    fn async_copy(&mut self, op: &'a AsyncCopyOp) {
        match op {
            AsyncCopyOp::Copy {
                label,
                src_global,
                dst_index,
                src_index,
                ..
            } => {
                self.expr(dst_index);
                self.expr(src_index);
                self.read(MemoryRead::AsyncCopy, label, MemSpace::Global, src_global);
                self.steps.push(Step::Copy);
            }
            AsyncCopyOp::CommitGroup => self.steps.push(Step::Commit),
            AsyncCopyOp::WaitGroup { pending } => self.steps.push(Step::Drain(*pending)),
        }
    }

    fn store(&mut self, space: MemSpace, index: &'a BlockExpr, value: &'a BlockExpr) {
        self.expr(index);
        self.expr(value);
        self.steps.push(Step::Write(space));
    }

    fn vec_store(&mut self, store: &'a VecLoadStore) {
        self.expr(&store.index);
        if let Some(value) = &store.value {
            self.expr(value);
        }
        self.steps.push(Step::Write(store.space));
    }

    fn atomic(
        &mut self,
        read: MemoryRead,
        space: MemSpace,
        buf: &'a str,
        operands: [&'a BlockExpr; 2],
    ) {
        for operand in operands {
            self.expr(operand);
        }
        self.read(read, buf, space, buf);
        self.steps.push(Step::Write(space));
    }

    fn bounds(&mut self, start: &'a BlockExpr, end: &'a BlockExpr, step: &'a ForStep) {
        self.expr(start);
        self.expr(end);
        if let ForStep::Add(step) = step {
            self.expr(step);
        }
    }

    fn expr(&mut self, expr: &'a BlockExpr) {
        match expr {
            BlockExpr::IntLit(..)
            | BlockExpr::UIntLit(..)
            | BlockExpr::FloatLit(..)
            | BlockExpr::BoolLit(_)
            | BlockExpr::Var(_)
            | BlockExpr::Builtin(_) => {}
            BlockExpr::Cast { expr, .. }
            | BlockExpr::CodecConvert { expr, .. }
            | BlockExpr::Unary { expr, .. }
            | BlockExpr::WarpReduce { value: expr, .. }
            | BlockExpr::VecExtract { vec: expr, .. } => self.expr(expr),
            BlockExpr::Binary { lhs, rhs, .. }
            | BlockExpr::WarpShuffleXor {
                value: lhs,
                mask: rhs,
            } => {
                self.expr(lhs);
                self.expr(rhs);
            }
            BlockExpr::Fma { a, b, c }
            | BlockExpr::Dot4I8 { a, b, acc: c }
            | BlockExpr::Select {
                cond: a,
                then_val: b,
                else_val: c,
            } => {
                for expr in [a, b, c] {
                    self.expr(expr);
                }
            }
            BlockExpr::Load {
                space, buf, index, ..
            } => {
                self.expr(index);
                self.read(MemoryRead::Load, buf, *space, buf);
            }
            BlockExpr::VecLoad(load) => {
                self.expr(&load.index);
                self.read(MemoryRead::VecLoad, &load.label, load.space, &load.buf);
            }
            BlockExpr::QuantRead(read) => {
                for expr in [
                    &read.data_base,
                    &read.scale_base,
                    &read.block_index,
                    &read.n_blocks,
                    &read.elem_in_block,
                ]
                .into_iter()
                .chain(&read.outer_scale)
                {
                    self.expr(expr);
                }
                for (kind, buf) in [
                    (MemoryRead::QuantData, &read.data_buf),
                    (MemoryRead::QuantScale, &read.scale_buf),
                ] {
                    self.read(kind, &read.label, MemSpace::Global, buf);
                }
            }
        }
    }
}
