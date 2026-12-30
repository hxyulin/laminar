//! Version 37 checks which values in a block kernel are the same for every thread.
use std::collections::BTreeSet;

use laminar_core::{
    dsl::{
        AccessScope, AlignProof, AtomicOp, BlockBinaryOp, BlockBuiltin as B, BlockExpr as E,
        BlockKernel, BlockPassError, BlockQuantAccess, BlockReduceOp, BlockStmt as S, BlockType,
        BlockUnaryOp, CopyTileOp, ForStep, FragStoreOp, KernelAbi, LaneStmt as L, LaunchGeometry,
        MemSpace, MmaAccumOp, MmaSourceKind, MmaTailGuard, MmaTileOp, PdlPolicy, QuantDecodeMode,
        QuantEncoding, ScalarParam, ScalarType as T, SwizzleMode, TileMmaCompute, TileMmaDirectDst,
        VecLoadStore, canonical_core_programs, try_lower_to_block_ir, verify_uniformity,
    },
    lang::parser::{SpecIssue, SpecRequest},
};
use laminar_runtime::host::WordExecutable;

mod parser_support;
#[path = "parser_support/random.rs"]
mod random;
use parser_support::{PARSER, compile};
use random::Random;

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
struct Kernels(Random);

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
            buf: "x".to_owned(),
            elem_ty: T::F32,
            lanes: 4,
            index: self.expr(depth),
            value,
            align: AlignProof::Unaligned,
        }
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
                buf: "x".to_owned(),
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
                data_buf: "w".to_owned(),
                scale_buf: "s".to_owned(),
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
        let kinds = if depth == 0 { 7 } else { 10 };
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
                space: MemSpace::Global,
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
            7 | 8 => L::If {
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
                space: MemSpace::Global,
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
                scratch: "scratch".to_owned(),
                width: 64,
                trailing_barrier: false,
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

    /// A tile operation without a body.
    fn tile(&mut self) -> S {
        if self.0.one_in(2) {
            return S::CopyTile(CopyTileOp {
                label: "copy".to_owned(),
                src_space: MemSpace::Global,
                src_buf: "x".to_owned(),
                src_offset: self.operand(),
                src_stride: self.operand(),
                dst_space: MemSpace::Shared,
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
                dst_space: MemSpace::Global,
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
            a_src: MmaSourceKind::SharedTile,
            b_src: MmaSourceKind::SharedTile,
            a_buf: "tile".to_owned(),
            b_buf: "tile".to_owned(),
            in_dynamic_loop: false,
            compute,
            fast_body: self.block(depth),
            tail_guard: self.guard(depth),
        })
    }

    fn kernel(&mut self) -> BlockKernel {
        BlockKernel {
            name: "k".to_owned(),
            abi: KernelAbi::from_parts(&[], &[ScalarParam::new("n", QuantEncoding::U32)], &[]),
            pdl_readonly_buffers: BTreeSet::new(),
            launch: LaunchGeometry::default(),
            pdl: PdlPolicy::disabled(),
            shared_allocs: Vec::new(),
            body: (0..3).flat_map(|_| self.block(3)).collect(),
            grid_exprs: None,
            scalar_source: None,
        }
    }
}

/// Check a kernel with both checkers and return the shared result.
fn compare(
    parser: &WordExecutable,
    kernel: &BlockKernel,
) -> anyhow::Result<Option<BlockPassError>> {
    let expected = verify_uniformity(kernel).err();
    let actual = parser.check_spec(SpecRequest::Block(kernel))?;
    let issue = expected.clone().map(SpecIssue::Block);
    assert_eq!(actual.err(), issue, "{:#?}", kernel.body);
    Ok(expected)
}

#[test]
fn generated_kernels_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let mut kernels = Kernels(Random(37));
    let mut seen = BTreeSet::new();
    let mut valid = 0;
    for _ in 0..12_000 {
        match compare(&parser, &kernels.kernel())? {
            None => valid += 1,
            Some(BlockPassError::DivergentEarlyReturn { .. }) => {
                seen.insert("return".to_owned());
            }
            Some(BlockPassError::NonUniformControlFlow { construct, .. }) => {
                seen.insert(construct);
            }
            Some(other) => anyhow::bail!("unexpected error {other}"),
        }
    }
    assert!((2_000..10_000).contains(&valid), "{valid} valid kernels");
    let expected = [
        "CopyTile::col_limit",
        "CopyTile::dst_offset",
        "CopyTile::dst_stride",
        "CopyTile::row_limit",
        "CopyTile::src_offset",
        "CopyTile::src_stride",
        "FragStore::UniformGuarded",
        "FragStore::col_limit",
        "FragStore::dst_offset",
        "FragStore::dst_stride",
        "FragStore::row_limit",
        "MmaAccum::a_offset",
        "MmaAccum::a_stride",
        "MmaAccum::b_offset",
        "MmaAccum::b_stride",
        "MmaTile::UniformGuarded",
        "MmaTile::compute::a_offset",
        "MmaTile::compute::b_offset",
        "MmaTile::compute::direct_dst::c_offset",
        "MmaTile::compute::direct_dst::ldc",
        "MmaTile::compute::lda",
        "MmaTile::compute::ldb",
        "MmaTile::compute::m_valid",
        "MmaTile::compute::n_valid",
        "UniformFor",
        "UniformIf",
        "return",
    ];
    assert_eq!(
        seen.iter().map(String::as_str).collect::<Vec<_>>(),
        expected
    );
    Ok(())
}

#[test]
fn standard_kernels_match_rust() -> anyhow::Result<()> {
    let parser = compile(PARSER)?;
    let mut count = 0;
    for program in canonical_core_programs() {
        let Some(lowered) = try_lower_to_block_ir(&program) else {
            continue;
        };
        let (mut kernel, _) = lowered?;
        assert_eq!(compare(&parser, &kernel)?, None, "{}", program.name);
        // The same kernel must fail with an early return that differs between lanes.
        kernel.body.push(S::UniformEarlyReturn {
            cond: E::Builtin(B::LaneId),
        });
        assert!(compare(&parser, &kernel)?.is_some(), "{}", program.name);
        count += 1;
    }
    assert!(count > 20, "{count} kernels");
    Ok(())
}
