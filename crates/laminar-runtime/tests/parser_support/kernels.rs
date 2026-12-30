//! Generate block kernels for the passes over lowered kernels.
use std::collections::BTreeSet;

use laminar_core::dsl::{
    AccessScope, AlignProof, ArgRole, AsyncCopyOp, AtomicOp, BlockBinaryOp, BlockBuiltin as B,
    BlockExpr as E, BlockKernel, BlockQuantAccess, BlockReduceOp, BlockStmt as S, BlockSyncOp,
    BlockType, BlockUnaryOp, CopyTileOp, ForStep, FragStoreOp, KernelAbi, KernelArgSpec,
    LaneStmt as L, LaunchGeometry, MemLayout, MemSpace, MmaAccumOp, MmaSourceKind, MmaTailGuard,
    MmaTileOp, PdlOp, PdlPolicy, QuantDecodeMode, QuantEncoding, ScalarParam, ScalarType as T,
    SharedAlloc, SwizzleMode, SyncKind, SyncScope, SynthesizedBarrier, TileMmaCompute,
    TileMmaDirectDst, VecLoadStore,
};

use crate::random::Random;

const BUILTINS: [B; 11] = [
    B::BlockIdxX,
    B::BlockIdxY,
    B::BlockIdxZ,
    B::ThreadIdxX,
    B::ThreadIdxY,
    B::ThreadIdxZ,
    B::BlockDimX,
    B::GridDimX,
    B::GridDimY,
    B::WarpId,
    B::LaneId,
];
/// `n` is a scalar parameter. The others may be read before a kernel declares them.
const NAMES: [&str; 6] = ["n", "a", "b", "c", "d", "e"];

/// Generates block kernels in which most values are the same for every thread.
pub struct Kernels(pub Random);

impl Kernels {
    fn name(&mut self) -> String {
        self.0.pick(&NAMES).to_owned()
    }

    fn boxed(&mut self, depth: usize) -> Box<E> {
        Box::new(self.expr(depth))
    }

    fn vector(&mut self, value: Option<E>, depth: usize) -> VecLoadStore {
        VecLoadStore {
            label: "v".to_owned(),
            space: self.space(),
            buf: self.buffer(),
            elem_ty: T::F32,
            lanes: 4,
            index: self.expr(depth),
            value,
            align: AlignProof::Unaligned,
        }
    }

    /// A buffer. A kernel that depends on others may only read `y` after a wait.
    fn buffer(&mut self) -> String {
        self.0.pick(&["x", "w", "w", "y"]).to_owned()
    }

    fn space(&mut self) -> MemSpace {
        self.0.pick(&[
            MemSpace::Global,
            MemSpace::Shared,
            MemSpace::Register,
            MemSpace::Constant,
        ])
    }

    fn expr(&mut self, depth: usize) -> E {
        if depth == 0 || self.0.one_in(3) {
            return match self.0.below(12) {
                0 => E::IntLit(-1, T::I32),
                1 => E::UIntLit(3, T::U32),
                2 => E::FloatLit(0.5, T::F32),
                3 => E::BoolLit(true),
                4 => E::Builtin(self.0.pick(&BUILTINS)),
                5 => E::Builtin(B::BlockIdxX),
                _ => E::Var(self.name()),
            };
        }
        let depth = depth - 1;
        match self.0.below(12) {
            0 => E::Cast {
                expr: self.boxed(depth),
                to: T::U32,
            },
            1 => E::Unary {
                op: BlockUnaryOp::Neg,
                expr: self.boxed(depth),
            },
            2 => E::Fma {
                a: self.boxed(depth),
                b: self.boxed(depth),
                c: self.boxed(depth),
            },
            3 => E::Dot4I8 {
                a: self.boxed(depth),
                b: self.boxed(depth),
                acc: self.boxed(depth),
            },
            4 => E::Select {
                cond: self.boxed(depth),
                then_val: self.boxed(depth),
                else_val: self.boxed(depth),
            },
            5 => E::Load {
                space: self.space(),
                buf: self.buffer(),
                elem_ty: T::F32,
                index: self.boxed(depth),
                scope: AccessScope::CrossWarp,
                align: AlignProof::Unaligned,
            },
            6 => E::VecExtract {
                vec: Box::new(E::VecLoad(Box::new(self.vector(None, depth)))),
                elem_ty: T::F32,
                lane: 0,
            },
            7 => E::QuantRead(Box::new(BlockQuantAccess {
                label: "q".to_owned(),
                format: QuantEncoding::Nvfp4,
                data_buf: self.buffer(),
                scale_buf: self.buffer(),
                outer_scale: self.0.one_in(2).then(|| self.boxed(depth)),
                data_base: self.boxed(depth),
                scale_base: self.boxed(depth),
                block_index: self.boxed(depth),
                n_blocks: self.boxed(depth),
                elem_in_block: self.boxed(depth),
                decode_mode: QuantDecodeMode::LutF32,
                predicated: true,
            })),
            8 => E::WarpShuffleXor {
                value: self.boxed(depth),
                mask: self.boxed(depth),
            },
            9 => E::WarpReduce {
                op: BlockReduceOp::Sum,
                value: self.boxed(depth),
            },
            _ => E::Binary {
                op: BlockBinaryOp::Add,
                lhs: self.boxed(depth),
                rhs: self.boxed(depth),
            },
        }
    }

    /// An operand of a collective operation. Most are the same for every thread.
    fn operand(&mut self) -> E {
        match self.0.below(8) {
            0 => self.expr(2),
            1..=3 => E::Var(self.name()),
            _ => E::Var("n".to_owned()),
        }
    }

    fn limit(&mut self) -> Option<E> {
        self.0.one_in(2).then(|| self.operand())
    }

    fn step(&mut self, step: E) -> ForStep {
        if self.0.one_in(4) {
            ForStep::Shr(1)
        } else {
            ForStep::Add(step)
        }
    }

    fn lanes(&mut self, depth: usize) -> Vec<L> {
        let count = self.0.below(4);
        (0..count).map(|_| self.lane(depth)).collect()
    }

    fn lane(&mut self, depth: usize) -> L {
        let kinds = if depth == 0 { 8 } else { 11 };
        let next = depth.saturating_sub(1);
        match self.0.below(kinds) {
            0 | 1 => L::Let {
                name: self.name(),
                ty: BlockType::Scalar(T::U32),
                expr: self.expr(2),
            },
            2 => L::Assign {
                name: self.name(),
                expr: self.expr(2),
            },
            3 => L::LocalArray {
                name: self.name(),
                elem_ty: T::F32,
                len: 4,
            },
            4 => L::AtomicRmw {
                dst: self.0.one_in(2).then(|| self.name()),
                space: self.space(),
                buf: "y".to_owned(),
                elem_ty: T::U32,
                index: self.expr(1),
                value: self.expr(1),
                op: AtomicOp::Add,
            },
            5 => {
                let value = self.expr(1);
                L::VecStore(self.vector(Some(value), 1))
            }
            6 => L::Comment("lane".to_owned()),
            7 => L::Store {
                space: self.space(),
                buf: "y".to_owned(),
                elem_ty: T::F32,
                index: self.expr(1),
                value: self.expr(1),
                scope: AccessScope::CrossWarp,
                align: AlignProof::Unaligned,
            },
            8 | 9 => L::If {
                cond: self.expr(2),
                then_body: self.lanes(next),
                else_body: self.lanes(next),
            },
            _ => {
                let step = self.expr(1);
                L::For {
                    var: self.name(),
                    ty: T::U32,
                    start: self.expr(1),
                    end: self.expr(1),
                    step: self.step(step),
                    unroll: None,
                    body: self.lanes(next),
                }
            }
        }
    }

    fn block(&mut self, depth: usize) -> Vec<S> {
        let count = self.0.below(5);
        (0..count).map(|_| self.stmt(depth)).collect()
    }

    fn guard(&mut self, depth: usize) -> MmaTailGuard {
        if self.0.one_in(2) {
            return MmaTailGuard::StaticallyFull;
        }
        MmaTailGuard::UniformGuarded {
            guard_cond: self.operand(),
            tail_fallback: self.block(depth),
        }
    }

    fn stmt(&mut self, depth: usize) -> S {
        if self.0.one_in(4) {
            return self.memory();
        }
        let kinds = if depth == 0 { 11 } else { 18 };
        let next = depth.saturating_sub(1);
        match self.0.below(kinds) {
            0..=2 => S::Let {
                name: self.name(),
                ty: BlockType::Scalar(T::U32),
                expr: self.expr(2),
            },
            3 => S::Assign {
                name: self.name(),
                expr: self.expr(2),
            },
            4 => S::LocalArray {
                name: self.name(),
                elem_ty: T::F32,
                len: 4,
            },
            5 => S::AtomicRmw {
                dst: self.0.one_in(2).then(|| self.name()),
                space: self.space(),
                buf: "y".to_owned(),
                elem_ty: T::U32,
                index: self.expr(1),
                value: self.expr(1),
                op: AtomicOp::Add,
            },
            6 | 7 => S::BlockReduce {
                dst: self.name(),
                op: BlockReduceOp::Max,
                value: self.expr(1),
                scratch: self.0.pick(&["left", "right", "rest"]).to_owned(),
                width: 64,
                trailing_barrier: self.0.one_in(4),
            },
            8 => S::UniformEarlyReturn {
                cond: self.operand(),
            },
            9 => self.tile(),
            10 => S::FragZero {
                name: self.name(),
                rows: 8,
                cols: 8,
                elem_ty: T::F32,
            },
            11 | 12 => S::UniformIf {
                cond: self.operand(),
                then_body: self.block(next),
                else_body: self.block(next),
            },
            13 => {
                let step = self.operand();
                S::UniformFor {
                    var: self.name(),
                    ty: T::U32,
                    start: self.operand(),
                    end: self.operand(),
                    step: self.step(step),
                    unroll: None,
                    body: self.block(next),
                }
            }
            14 => S::LanePredicated {
                cond: self.expr(2),
                body: self.lanes(next),
            },
            15 => S::LaneIf {
                cond: self.expr(2),
                then_body: self.lanes(next),
                else_body: self.lanes(next),
            },
            16 => {
                let step = self.expr(1);
                S::LaneFor {
                    var: self.name(),
                    ty: T::U32,
                    start: self.expr(1),
                    end: self.expr(1),
                    step: self.step(step),
                    unroll: None,
                    body: self.lanes(next),
                }
            }
            _ => self.matrix(next),
        }
    }

    /// A statement that orders memory, or a store.
    fn memory(&mut self) -> S {
        match self.0.below(8) {
            0..=2 => S::Sync(BlockSyncOp {
                scope: self.0.pick(&[
                    SyncScope::Cta,
                    SyncScope::Cta,
                    SyncScope::Cta,
                    SyncScope::Warp,
                    SyncScope::Cluster,
                    SyncScope::Device,
                ]),
                mem_space: self.space(),
                kind: self
                    .0
                    .pick(&[SyncKind::ExecOnly, SyncKind::MemOnly, SyncKind::ExecAndMem]),
                synthesized: SynthesizedBarrier::default(),
            }),
            3 => S::Pdl(self.0.pick(&[PdlOp::Wait, PdlOp::Wait, PdlOp::Trigger])),
            4 => S::Store {
                space: self.space(),
                buf: "y".to_owned(),
                elem_ty: T::F32,
                index: self.expr(1),
                value: self.expr(1),
                scope: AccessScope::CrossWarp,
                align: AlignProof::Unaligned,
            },
            5 => S::AsyncCopy(AsyncCopyOp::Copy {
                label: "async".to_owned(),
                dst_shared: "tile".to_owned(),
                dst_index: self.expr(1),
                src_global: self.buffer(),
                src_index: self.expr(1),
                bytes: 4,
                align: AlignProof::Unaligned,
            }),
            6 => S::AsyncCopy(AsyncCopyOp::CommitGroup),
            _ => S::AsyncCopy(AsyncCopyOp::WaitGroup {
                pending: self.0.pick(&[0, 0, 1, 2]),
            }),
        }
    }

    fn source(&mut self) -> MmaSourceKind {
        self.0
            .pick(&[MmaSourceKind::SharedTile, MmaSourceKind::DeviceTensor])
    }

    /// A tile operation without a body.
    fn tile(&mut self) -> S {
        if self.0.one_in(2) {
            return S::CopyTile(CopyTileOp {
                label: "copy".to_owned(),
                src_space: self.space(),
                src_buf: self.buffer(),
                src_offset: self.operand(),
                src_stride: self.operand(),
                dst_space: self.space(),
                dst_buf: "tile".to_owned(),
                dst_offset: self.operand(),
                dst_stride: self.operand(),
                elem_ty: T::F32,
                rows: 8,
                cols: 8,
                swizzle: SwizzleMode::None,
                align: AlignProof::Unaligned,
                row_limit: self.limit(),
                col_limit: self.limit(),
            });
        }
        S::MmaAccum(MmaAccumOp {
            label: "accum".to_owned(),
            acc: "acc".to_owned(),
            a_buf: "tile".to_owned(),
            a_offset: self.operand(),
            a_stride: self.operand(),
            a_swizzle: SwizzleMode::None,
            a_ty: T::F32,
            b_buf: "tile".to_owned(),
            b_offset: self.operand(),
            b_stride: self.operand(),
            b_swizzle: SwizzleMode::None,
            b_ty: T::F32,
            b_transposed: false,
            m: 8,
            n: 8,
            k: 8,
        })
    }

    /// A tile operation with nested statements.
    fn matrix(&mut self, depth: usize) -> S {
        if self.0.one_in(2) {
            return S::FragStore(FragStoreOp {
                label: "store".to_owned(),
                src: "acc".to_owned(),
                dst_space: self.space(),
                dst_buf: "y".to_owned(),
                dst_offset: self.operand(),
                dst_stride: self.operand(),
                m: 8,
                n: 8,
                dst_ty: T::F32,
                row_limit: self.limit(),
                col_limit: self.limit(),
                guard: self.0.one_in(2).then(|| self.guard(depth)),
            });
        }
        let compute = self.0.one_in(2).then(|| {
            Box::new(TileMmaCompute {
                c_shared: "tile".to_owned(),
                direct_dst: self.0.one_in(2).then(|| TileMmaDirectDst {
                    dst_buf: "y".to_owned(),
                    dst_ty: T::F32,
                    ldc: self.operand(),
                    c_offset: self.operand(),
                    add_inplace: false,
                }),
                a_ty: T::F32,
                b_ty: T::F32,
                transpose_b: false,
                lda: self.operand(),
                ldb: self.operand(),
                a_offset: self.operand(),
                b_offset: self.operand(),
                m_valid: self.operand(),
                n_valid: self.operand(),
                zero_init_c: true,
            })
        });
        S::MmaTile(MmaTileOp {
            label: "mma".to_owned(),
            m: 8,
            n: 8,
            k: 8,
            a_src: self.source(),
            b_src: self.source(),
            a_buf: self.buffer(),
            b_buf: self.buffer(),
            in_dynamic_loop: false,
            compute,
            fast_body: self.block(depth),
            tail_guard: self.guard(depth),
        })
    }

    pub fn kernel(&mut self) -> BlockKernel {
        let args = match self.0.below(3) {
            0 => Vec::new(),
            1 => vec![argument("x", true)],
            _ => vec![argument("x", true), argument("y", false)],
        };
        let mut pdl = PdlPolicy::disabled();
        pdl.enabled = self.0.one_in(2);
        let mut body: Vec<_> = (0..3).flat_map(|_| self.block(3)).collect();
        if pdl.enabled && !self.0.one_in(4) {
            body.insert(0, S::Pdl(PdlOp::Wait));
        }
        let tile = SharedAlloc {
            name: "tile".to_owned(),
            elem_ty: T::F32,
            count: 64,
            offset_bytes: 0,
            align_bytes: 4,
            init_values: None,
        };
        BlockKernel {
            name: "k".to_owned(),
            abi: KernelAbi::from_parts(&args, &[ScalarParam::new("n", QuantEncoding::U32)], &[]),
            pdl_readonly_buffers: BTreeSet::from(["x", "w"].map(str::to_owned)),
            launch: LaunchGeometry::default(),
            pdl,
            shared_allocs: self.0.one_in(2).then_some(tile).into_iter().collect(),
            body,
            grid_exprs: None,
            scalar_source: None,
        }
    }
}

fn argument(name: &str, read_only: bool) -> KernelArgSpec {
    KernelArgSpec {
        name: name.to_owned(),
        role: ArgRole::ActivationIn,
        encoding: QuantEncoding::F32,
        layout: MemLayout::RowMajor,
        read_only,
        shape: None,
    }
}
