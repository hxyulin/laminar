//! Unit tests and Kani formal proofs for `BlockIr` Passes 1–4.

#[cfg(test)]
mod unit {
    use std::collections::BTreeSet;

    use crate::dsl::{
        abi::{KernelAbi, ScalarParam},
        block_ir::{
            AlignProof, AsyncCopyOp, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel,
            BlockQuantAccess, BlockReduceOp, BlockStmt, BlockType, ForStep, LaneStmt,
            LaunchGeometry, MemSpace, MmaSourceKind, MmaTailGuard, MmaTileOp, PdlOp,
            QuantDecodeMode, ScalarType, SharedAlloc, SyncOp, VecLoadStore,
        },
        block_passes::{BlockPassError, run_block_passes},
        memory_model::{
            AccessScope, BackendMemoryModel, BackendViolationKind, HazardKind, MetalMemFlags,
            VulkanMemoryBarrier,
        },
        schedule::PdlPolicy,
        spec::{ArgRole, KernelArgSpec, MemLayout, QuantEncoding},
    };

    fn base_kernel(name: &str) -> BlockKernel {
        let abi = KernelAbi::from_parts(
            &[
                KernelArgSpec {
                    name: "x".to_owned(),
                    role: ArgRole::ActivationIn,
                    encoding: QuantEncoding::Bf16,
                    layout: MemLayout::RowMajor,
                    read_only: true,
                    shape: None,
                },
                KernelArgSpec {
                    name: "w".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: QuantEncoding::Nvfp4,
                    layout: MemLayout::RowMajor,
                    read_only: true,
                    shape: None,
                },
                KernelArgSpec {
                    name: "s".to_owned(),
                    role: ArgRole::ReadOnlyWeight,
                    encoding: QuantEncoding::Fp8E4m3,
                    layout: MemLayout::RowMajor,
                    read_only: true,
                    shape: None,
                },
                KernelArgSpec {
                    name: "y".to_owned(),
                    role: ArgRole::Output,
                    encoding: QuantEncoding::Bf16,
                    layout: MemLayout::RowMajor,
                    read_only: false,
                    shape: None,
                },
            ],
            &[
                ScalarParam::new("rows", QuantEncoding::U32),
                ScalarParam::new("n_blk", QuantEncoding::U32),
            ],
            &[],
        );
        let mut k = BlockKernel {
            name: name.to_owned(),
            abi,
            pdl_readonly_buffers: BTreeSet::new(),
            launch: LaunchGeometry::default(),
            pdl: PdlPolicy::disabled(),
            shared_allocs: vec![SharedAlloc::new("s_buf", ScalarType::F32, 256, 0)],
            body: Vec::new(),
            grid_exprs: None,
            scalar_source: None,
        };
        k.populate_pdl_readonly_from_abi();
        k
    }

    #[test]
    fn pass1_rejects_divergent_early_return() {
        let mut k = base_kernel("div_ret");
        k.body.push(BlockStmt::UniformEarlyReturn {
            cond: BlockExpr::Builtin(BlockBuiltin::ThreadIdxX)
                .bin(BlockBinaryOp::Ge, BlockExpr::var("n_blk")),
        });
        let err = run_block_passes(&mut k).expect_err("must reject divergent early return");
        assert!(matches!(err, BlockPassError::DivergentEarlyReturn { .. }));
    }

    #[test]
    fn pass1_rejects_tainted_uniform_if_from_lane_predicated() {
        let mut k = base_kernel("tainted_if");
        k.body.push(BlockStmt::Let {
            name: "flag".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::u32_lit(0),
        });
        k.body.push(BlockStmt::LanePredicated {
            cond: BlockExpr::Builtin(BlockBuiltin::ThreadIdxX)
                .bin(BlockBinaryOp::Lt, BlockExpr::u32_lit(16)),
            body: vec![LaneStmt::Assign {
                name: "flag".to_owned(),
                expr: BlockExpr::u32_lit(1),
            }],
        });
        k.body.push(BlockStmt::UniformIf {
            cond: BlockExpr::var("flag").bin(BlockBinaryOp::Ne, BlockExpr::u32_lit(0)),
            then_body: vec![BlockStmt::Sync(SyncOp::cta_shared())],
            else_body: Vec::new(),
        });
        let err = run_block_passes(&mut k).expect_err("must reject tainted UniformIf");
        assert!(matches!(
            err,
            BlockPassError::NonUniformControlFlow { ref construct, .. } if construct == "UniformIf"
        ));
    }

    #[test]
    fn pass2_synthesizes_vulkan_memory_barrier_shared_and_metal_threadgroup_flags() {
        let mut k = base_kernel("synth_bar");
        k.body.push(BlockStmt::Store {
            space: MemSpace::Shared,
            buf: "s_buf".to_owned(),
            elem_ty: ScalarType::F32,
            index: BlockExpr::Builtin(BlockBuiltin::ThreadIdxX),
            value: BlockExpr::f32_lit(1.0),
            scope: AccessScope::DisjointPerLane,
            align: AlignProof::Unaligned,
        });
        k.body.push(BlockStmt::Sync(SyncOp::cta_exec_only()));
        k.body.push(BlockStmt::Let {
            name: "v".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::load_shared(
                "s_buf",
                ScalarType::F32,
                BlockExpr::u32_lit(0),
                AccessScope::CrossWarp,
            ),
        });

        let report = run_block_passes(&mut k).expect("Pass 2 must auto-fix barrier flags");
        assert_eq!(report.barriers_synthesized, 1);
        assert_eq!(report.verified_backends.len(), 4);
        let BlockStmt::Sync(sync) = &k.body[1] else {
            panic!("expected Sync");
        };
        assert_eq!(sync.synthesized.vulkan_mem, VulkanMemoryBarrier::Shared);
        assert_eq!(sync.synthesized.metal_flags, MetalMemFlags::Threadgroup);
    }

    #[test]
    fn pass2_rejects_unwaited_cp_async_and_synthesizes_drain_when_synced() {
        let copy = BlockStmt::AsyncCopy(AsyncCopyOp::Copy {
            label: "copy_tile".to_owned(),
            dst_shared: "s_buf".to_owned(),
            dst_index: BlockExpr::Builtin(BlockBuiltin::ThreadIdxX)
                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(16)),
            src_global: "w".to_owned(),
            src_index: BlockExpr::Builtin(BlockBuiltin::ThreadIdxX)
                .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(16)),
            bytes: 16,
            align: AlignProof::StaticMultiple(16),
        });
        let read = BlockStmt::Let {
            name: "v".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::load_shared(
                "s_buf",
                ScalarType::F32,
                BlockExpr::u32_lit(0),
                AccessScope::CrossWarp,
            ),
        };

        let mut bad = base_kernel("unwaited_async");
        bad.body.push(copy.clone());
        bad.body.push(read.clone());
        let err = run_block_passes(&mut bad).expect_err("must reject unwaited cp.async");
        assert!(matches!(err, BlockPassError::UnwaitedAsyncCopy { .. }));

        let mut good = base_kernel("synced_async");
        good.body.push(copy.clone());
        good.body.push(BlockStmt::Sync(SyncOp::cta_shared()));
        good.body.push(read.clone());
        run_block_passes(&mut good).expect("synced cp.async must pass all 4 passes");
        let BlockStmt::Sync(sync) = &good.body[1] else {
            panic!("expected Sync");
        };
        assert_eq!(sync.synthesized.cuda_drain_async_groups, Some(0));

        // A wait that leaves the second copy pending.
        let commit = BlockStmt::AsyncCopy(AsyncCopyOp::CommitGroup);
        let mut partial = base_kernel("partial_wait");
        partial.body = vec![copy.clone(), commit.clone(), copy, commit];
        partial
            .body
            .push(BlockStmt::AsyncCopy(AsyncCopyOp::WaitGroup { pending: 1 }));
        let mut unfinished = partial.clone();
        let err = run_block_passes(&mut unfinished).expect_err("a copy is still pending");
        assert!(matches!(err, BlockPassError::UnwaitedAsyncCopy { .. }));
        partial.body.push(BlockStmt::Sync(SyncOp::cta_shared()));
        partial.body.push(read);
        run_block_passes(&mut partial).expect("the barrier waits for the second copy");
        let BlockStmt::Sync(sync) = &partial.body[5] else {
            panic!("expected Sync");
        };
        assert_eq!(sync.synthesized.cuda_drain_async_groups, Some(0));
    }

    #[test]
    fn async_copy_checks_each_element_offset_in_bytes() {
        let check = |bytes, src, dst, src_global: &str, dst_shared: &str| {
            let mut kernel = base_kernel("transfer");
            kernel.body.push(BlockStmt::AsyncCopy(AsyncCopyOp::Copy {
                label: "transfer".to_owned(),
                dst_shared: dst_shared.to_owned(),
                dst_index: BlockExpr::u32_lit(dst),
                src_global: src_global.to_owned(),
                src_index: BlockExpr::u32_lit(src),
                bytes,
                align: AlignProof::StaticMultiple(bytes),
            }));
            crate::dsl::verify_alignment_bounds_and_codecs(&kernel)
        };
        // x stores bf16, s_buf stores f32. Both starting addresses are aligned.
        for (width, src, dst) in [(4, 2, 1), (8, 4, 2), (16, 8, 4)] {
            assert_eq!(check(width, src, dst, "x", "s_buf").unwrap().0, 1);
        }
        for (src, dst) in [(7, 4), (8, 3)] {
            assert!(matches!(
                check(16, src, dst, "x", "s_buf"),
                Err(BlockPassError::AlignmentProofFailed { .. })
            ));
        }
        for (width, from, to) in [
            (0, "x", "s_buf"),
            (12, "x", "s_buf"),
            (4, "unknown", "s_buf"),
            (4, "x", "unknown"),
        ] {
            assert!(matches!(
                check(width, 0, 0, from, to),
                Err(BlockPassError::InvalidAsyncCopy { .. })
            ));
        }
    }

    #[test]
    fn pass2_rejects_pdl_pre_wait_mutable_read_and_accepts_readonly_preload() {
        let mut bad = base_kernel("pdl_bad");
        bad.pdl.enabled = true;
        bad.body.push(BlockStmt::Let {
            name: "xv".to_owned(),
            ty: BlockType::scalar(ScalarType::Bf16),
            expr: BlockExpr::load_global("x", ScalarType::Bf16, BlockExpr::u32_lit(0)),
        });
        bad.body.push(BlockStmt::Pdl(PdlOp::Wait));
        let err = run_block_passes(&mut bad).expect_err("must reject pre-wait mutable read");
        assert!(matches!(
            err,
            BlockPassError::PdlPreWaitMutableRead { ref buf, .. } if buf == "x"
        ));

        let mut good = base_kernel("pdl_good");
        good.pdl.enabled = true;
        good.body.push(BlockStmt::Let {
            name: "wv".to_owned(),
            ty: BlockType::scalar(ScalarType::U8),
            expr: BlockExpr::load_global("w", ScalarType::U8, BlockExpr::u32_lit(0)),
        });
        good.body.push(BlockStmt::Pdl(PdlOp::Wait));
        good.body.push(BlockStmt::Let {
            name: "xv".to_owned(),
            ty: BlockType::scalar(ScalarType::Bf16),
            expr: BlockExpr::load_global("x", ScalarType::Bf16, BlockExpr::u32_lit(0)),
        });
        run_block_passes(&mut good).expect("PDL readonly preload + post-wait activation must pass");
    }

    #[test]
    fn pass2_rejects_pdl_early_return_before_wait_and_accepts_dominated_or_readonly() {
        let uniform_cond = BlockExpr::Builtin(BlockBuiltin::BlockIdxX)
            .bin(BlockBinaryOp::Ge, BlockExpr::var("rows"));

        // 1. Negative: UniformEarlyReturn before Pdl(Wait) on a non-read-only PDL kernel (#5088).
        let mut bad_direct = base_kernel("pdl_early_ret_bad");
        bad_direct.pdl.enabled = true;
        bad_direct.body.push(BlockStmt::UniformEarlyReturn {
            cond: uniform_cond.clone(),
        });
        bad_direct.body.push(BlockStmt::Pdl(PdlOp::Wait));
        let err = run_block_passes(&mut bad_direct)
            .expect_err("must reject UniformEarlyReturn before Pdl(Wait)");
        assert!(matches!(
            err,
            BlockPassError::PdlEarlyReturnBeforeWait { ref kernel, .. }
                if kernel == "pdl_early_ret_bad"
        ));

        // 2. Negative: Pdl(Wait) only on one branch of UniformIf does NOT dominate early return.
        let mut bad_partial = base_kernel("pdl_early_ret_partial");
        bad_partial.pdl.enabled = true;
        bad_partial.body.push(BlockStmt::UniformIf {
            cond: BlockExpr::var("rows").bin(BlockBinaryOp::Gt, BlockExpr::u32_lit(0)),
            then_body: vec![BlockStmt::Pdl(PdlOp::Wait)],
            else_body: Vec::new(),
        });
        bad_partial.body.push(BlockStmt::UniformEarlyReturn {
            cond: uniform_cond.clone(),
        });
        let err_partial = run_block_passes(&mut bad_partial)
            .expect_err("must reject early return not dominated by Pdl(Wait) on all paths");
        assert!(matches!(
            err_partial,
            BlockPassError::PdlEarlyReturnBeforeWait { .. }
        ));

        // 3. Positive: Pdl(Wait) precedes UniformEarlyReturn -> dominates exit path.
        let mut good_dom = base_kernel("pdl_early_ret_good");
        good_dom.pdl.enabled = true;
        good_dom.body.push(BlockStmt::Pdl(PdlOp::Wait));
        good_dom.body.push(BlockStmt::UniformEarlyReturn {
            cond: uniform_cond.clone(),
        });
        run_block_passes(&mut good_dom).expect("dominated UniformEarlyReturn must pass");

        // 4. Positive: Pdl(Wait) on BOTH branches of UniformIf dominates early return.
        let mut good_both = base_kernel("pdl_early_ret_both_branches");
        good_both.pdl.enabled = true;
        good_both.body.push(BlockStmt::UniformIf {
            cond: BlockExpr::var("rows").bin(BlockBinaryOp::Gt, BlockExpr::u32_lit(0)),
            then_body: vec![BlockStmt::Pdl(PdlOp::Wait)],
            else_body: vec![BlockStmt::Pdl(PdlOp::Wait)],
        });
        good_both.body.push(BlockStmt::UniformEarlyReturn {
            cond: uniform_cond.clone(),
        });
        run_block_passes(&mut good_both)
            .expect("Pdl(Wait) on both branches dominates early return");

        // 5. Positive: Read-only PDL kernel is exempt.
        let ro_abi = KernelAbi::from_parts(
            &[KernelArgSpec {
                name: "w".to_owned(),
                role: ArgRole::ReadOnlyWeight,
                encoding: QuantEncoding::Nvfp4,
                layout: MemLayout::RowMajor,
                read_only: true,
                shape: None,
            }],
            &[ScalarParam::new("rows", QuantEncoding::U32)],
            &[],
        );
        let mut good_ro = BlockKernel {
            name: "pdl_early_ret_readonly".to_owned(),
            abi: ro_abi,
            pdl_readonly_buffers: BTreeSet::from(["w".to_owned()]),
            launch: LaunchGeometry::default(),
            pdl: PdlPolicy {
                enabled: true,
                ..PdlPolicy::disabled()
            },
            shared_allocs: Vec::new(),
            body: vec![
                BlockStmt::UniformEarlyReturn {
                    cond: uniform_cond.clone(),
                },
                BlockStmt::Pdl(PdlOp::Wait),
            ],
            grid_exprs: None,
            scalar_source: None,
        };
        run_block_passes(&mut good_ro).expect("read-only PDL kernel early return is exempt");

        // 6. Positive: Non-PDL kernel with UniformEarlyReturn passes unaffected.
        let mut good_nopdl = base_kernel("no_pdl_early_ret");
        good_nopdl.pdl.enabled = false;
        good_nopdl
            .body
            .push(BlockStmt::UniformEarlyReturn { cond: uniform_cond });
        run_block_passes(&mut good_nopdl).expect("non-PDL early return must pass");
    }

    #[test]
    fn pass3_catches_odd_n_blk_misaligned_uint4_and_accepts_runtime_guard() {
        let mk_vec_let = |align: AlignProof| BlockStmt::Let {
            name: "v".to_owned(),
            ty: BlockType::Vector {
                elem: ScalarType::U32,
                lanes: 4,
            },
            expr: BlockExpr::VecLoad(Box::new(VecLoadStore {
                label: "load_u4".to_owned(),
                space: MemSpace::Global,
                buf: "w".to_owned(),
                elem_ty: ScalarType::U32,
                lanes: 4,
                index: BlockExpr::Builtin(BlockBuiltin::BlockIdxX)
                    .bin(BlockBinaryOp::Mul, BlockExpr::var("n_blk")),
                value: None,
                align,
            })),
        };

        let mut bad = base_kernel("odd_nblk_bad");
        bad.body.push(mk_vec_let(AlignProof::StaticMultiple(16)));
        assert!(matches!(
            run_block_passes(&mut bad),
            Err(BlockPassError::AlignmentProofFailed { .. })
        ));

        let rt_align = AlignProof::RuntimeGuarded {
            alignment: 16,
            guard_expr: "n_blk".to_owned(),
        };
        let mut unguarded = base_kernel("odd_nblk_unguarded");
        unguarded.body.push(mk_vec_let(rt_align.clone()));
        assert!(matches!(
            run_block_passes(&mut unguarded),
            Err(BlockPassError::MissingRuntimeAlignmentGuard { .. })
        ));

        let mut guarded = base_kernel("odd_nblk_guarded");
        guarded.body.push(BlockStmt::UniformIf {
            cond: BlockExpr::var("n_blk")
                .bin(BlockBinaryOp::BitAnd, BlockExpr::u32_lit(15))
                .bin(BlockBinaryOp::Eq, BlockExpr::u32_lit(0)),
            then_body: vec![mk_vec_let(rt_align)],
            else_body: Vec::new(),
        });
        let rep = run_block_passes(&mut guarded).expect("dominating guard must verify cleanly");
        assert_eq!(rep.checked_vec_accesses, 1);
    }

    #[test]
    fn pass3_catches_unguarded_block_quant_access_and_accepts_guarded() {
        let mk_quant = |predicated: bool| {
            BlockExpr::QuantRead(Box::new(BlockQuantAccess {
                label: "mxfp4_read".to_owned(),
                format: QuantEncoding::Nvfp4,
                data_buf: "w".to_owned(),
                scale_buf: "s".to_owned(),
                outer_scale: None,
                data_base: Box::new(BlockExpr::u32_lit(0)),
                scale_base: Box::new(BlockExpr::u32_lit(0)),
                block_index: Box::new(BlockExpr::var("b")),
                n_blocks: Box::new(BlockExpr::var("n_blk")),
                elem_in_block: Box::new(BlockExpr::u32_lit(0)),
                decode_mode: QuantDecodeMode::LutF32,
                predicated,
            }))
        };

        let mut bad = base_kernel("quant_oob");
        bad.body.push(BlockStmt::Let {
            name: "b".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::ThreadIdxX),
        });
        bad.body.push(BlockStmt::Let {
            name: "q".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: mk_quant(false),
        });
        assert!(matches!(
            run_block_passes(&mut bad),
            Err(BlockPassError::UnguardedQuantAccess { .. })
        ));

        let mut good = base_kernel("quant_ok");
        good.body.push(BlockStmt::Let {
            name: "b".to_owned(),
            ty: BlockType::scalar(ScalarType::U32),
            expr: BlockExpr::Builtin(BlockBuiltin::ThreadIdxX),
        });
        good.body.push(BlockStmt::LanePredicated {
            cond: BlockExpr::var("b").bin(BlockBinaryOp::Lt, BlockExpr::var("n_blk")),
            body: vec![LaneStmt::Let {
                name: "q".to_owned(),
                ty: BlockType::scalar(ScalarType::F32),
                expr: mk_quant(false),
            }],
        });
        let rep = run_block_passes(&mut good).expect("guarded BlockQuantAccess must pass");
        assert_eq!(rep.checked_quant_accesses, 1);
    }

    #[test]
    fn pass3_catches_unchecked_metal4_matmul2d_tail_and_f16_16384_overflow() {
        let mut bad_mma = base_kernel("bad_mma");
        bad_mma.body.push(BlockStmt::MmaTile(MmaTileOp {
            label: "kv_matmul2d".to_owned(),
            m: 16,
            n: 16,
            k: 64,
            a_src: MmaSourceKind::SharedTile,
            b_src: MmaSourceKind::DeviceTensor,
            a_buf: "s_buf".to_owned(),
            b_buf: "w".to_owned(),
            in_dynamic_loop: true,
            compute: None,
            fast_body: Vec::new(),
            tail_guard: MmaTailGuard::StaticallyFull,
        }));
        assert!(matches!(
            run_block_passes(&mut bad_mma),
            Err(BlockPassError::UncheckedMmaTail { .. })
        ));

        let mut good_mma = base_kernel("good_mma");
        good_mma.body.push(BlockStmt::MmaTile(MmaTileOp {
            label: "kv_matmul2d".to_owned(),
            m: 16,
            n: 16,
            k: 64,
            a_src: MmaSourceKind::SharedTile,
            b_src: MmaSourceKind::DeviceTensor,
            a_buf: "s_buf".to_owned(),
            b_buf: "w".to_owned(),
            in_dynamic_loop: true,
            compute: None,
            fast_body: Vec::new(),
            tail_guard: MmaTailGuard::UniformGuarded {
                guard_cond: BlockExpr::var("n_blk").bin(BlockBinaryOp::Ge, BlockExpr::u32_lit(64)),
                tail_fallback: vec![BlockStmt::Comment("scalar tail fallback".to_owned())],
            },
        }));
        let rep = run_block_passes(&mut good_mma).expect("UniformGuarded matmul2d must pass");
        assert_eq!(rep.checked_mma_ops, 1);

        let mut bad_f16 = base_kernel("bad_f16");
        bad_f16.body.push(BlockStmt::Let {
            name: "scaled".to_owned(),
            ty: BlockType::scalar(ScalarType::F16),
            expr: BlockExpr::f16_lit(1.5).bin(BlockBinaryOp::Mul, BlockExpr::f16_lit(16384.0)),
        });
        assert!(matches!(
            run_block_passes(&mut bad_f16),
            Err(BlockPassError::Fp16FastMathOverflow { .. })
        ));
    }

    #[test]
    fn pass4_catches_loop_backedge_war_race_and_overlapping_shared_alloc_race() {
        let mut backedge_race = base_kernel("backedge_war");
        backedge_race.body.push(BlockStmt::UniformFor {
            var: "iter".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::u32_lit(0),
            end: BlockExpr::var("rows"),
            step: ForStep::Add(BlockExpr::u32_lit(1)),
            unroll: None,
            body: vec![
                BlockStmt::Store {
                    space: MemSpace::Shared,
                    buf: "s_buf".to_owned(),
                    elem_ty: ScalarType::F32,
                    index: BlockExpr::Builtin(BlockBuiltin::ThreadIdxX),
                    value: BlockExpr::f32_lit(1.0),
                    scope: AccessScope::DisjointPerLane,
                    align: AlignProof::Unaligned,
                },
                BlockStmt::Sync(SyncOp::cta_shared()),
                BlockStmt::Let {
                    name: "bcast".to_owned(),
                    ty: BlockType::scalar(ScalarType::F32),
                    expr: BlockExpr::load_shared(
                        "s_buf",
                        ScalarType::F32,
                        BlockExpr::u32_lit(0),
                        AccessScope::CrossWarp,
                    ),
                },
            ],
        });
        match run_block_passes(&mut backedge_race) {
            Err(BlockPassError::MemoryModelViolation { violations, .. }) => {
                assert!(
                    violations
                        .iter()
                        .any(|v| v.kind == BackendViolationKind::SharedMemoryRace(HazardKind::War)),
                    "expected WAR race, got {violations:?}"
                );
            }
            other => panic!("expected MemoryModelViolation, got {other:?}"),
        }

        let mut overlap_race = base_kernel("overlap_smem");
        overlap_race.shared_allocs = vec![
            SharedAlloc::new("s_a", ScalarType::F32, 16, 0),
            SharedAlloc::new("s_b", ScalarType::F32, 16, 32),
        ];
        overlap_race.body.push(BlockStmt::Store {
            space: MemSpace::Shared,
            buf: "s_a".to_owned(),
            elem_ty: ScalarType::F32,
            index: BlockExpr::u32_lit(0),
            value: BlockExpr::f32_lit(2.0),
            scope: AccessScope::SingleThread,
            align: AlignProof::Unaligned,
        });
        overlap_race.body.push(BlockStmt::Let {
            name: "x".to_owned(),
            ty: BlockType::scalar(ScalarType::F32),
            expr: BlockExpr::load_shared(
                "s_b",
                ScalarType::F32,
                BlockExpr::u32_lit(0),
                AccessScope::CrossWarp,
            ),
        });
        assert!(matches!(
            run_block_passes(&mut overlap_race),
            Err(BlockPassError::MemoryModelViolation { .. })
        ));

        let mut reduce_loop = base_kernel("reduce_loop_ok");
        reduce_loop.body.push(BlockStmt::UniformFor {
            var: "iter".to_owned(),
            ty: ScalarType::U32,
            start: BlockExpr::u32_lit(0),
            end: BlockExpr::var("rows"),
            step: ForStep::Add(BlockExpr::u32_lit(1)),
            unroll: None,
            body: vec![BlockStmt::BlockReduce {
                dst: "tot".to_owned(),
                op: BlockReduceOp::Sum,
                value: BlockExpr::f32_lit(1.0),
                scratch: "s_buf".to_owned(),
                width: 256,
                trailing_barrier: false,
            }],
        });
        let report = run_block_passes(&mut reduce_loop)
            .expect("Pass 2 trailing_barrier must satisfy Pass 4");
        assert_eq!(report.trailing_barriers_inserted, 1);
        assert_eq!(report.verified_backends.len(), 4);
    }

    #[test]
    fn pass4_rejects_undersized_block_reduce_scratch() {
        let mut small_scratch = base_kernel("reduce_scratch_too_small");
        small_scratch.shared_allocs = vec![SharedAlloc::new("s_small", ScalarType::F32, 8, 0)];
        small_scratch.body.push(BlockStmt::BlockReduce {
            dst: "tot".to_owned(),
            op: BlockReduceOp::Sum,
            value: BlockExpr::f32_lit(1.0),
            scratch: "s_small".to_owned(),
            width: 256,
            trailing_barrier: false,
        });
        assert!(matches!(
            run_block_passes(&mut small_scratch),
            Err(BlockPassError::ReduceScratchTooSmall {
                allocated_slots: 8,
                required_slots: 256,
                width: 256,
                backend: BackendMemoryModel::Vulkan,
                ..
            })
        ));
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::super::{pass3::gcd_usize, required_reduce_slots};
    use crate::dsl::{block_ir::Uniformity, memory_model::BackendMemoryModel};

    fn any_uniformity() -> Uniformity {
        match kani::any::<u8>() % 3 {
            0 => Uniformity::CtaUniform,
            1 => Uniformity::WarpUniform,
            _ => Uniformity::LaneVarying,
        }
    }

    fn any_backend() -> BackendMemoryModel {
        match kani::any::<u8>() & 3 {
            0 => BackendMemoryModel::Cuda,
            1 => BackendMemoryModel::Metal,
            2 => BackendMemoryModel::Vulkan,
            _ => BackendMemoryModel::Cpu,
        }
    }

    #[kani::proof]
    fn proof_uniformity_lattice_laws_and_monotonicity() {
        let a = any_uniformity();
        let b = any_uniformity();
        let c = any_uniformity();
        assert!(a.join(a) == a);
        assert!(a.join(b) == b.join(a));
        assert!(a.join(b).join(c) == a.join(b.join(c)));
        assert!(Uniformity::CtaUniform.join(a) == a);
        assert!(Uniformity::LaneVarying.join(a) == Uniformity::LaneVarying);
        assert!(a <= a.join(b));
        assert!(b <= a.join(b));
        if a <= b {
            assert!(a.join(c) <= b.join(c));
        }
    }

    #[kani::proof]
    #[kani::unwind(9)]
    fn proof_gcd_and_static_multiple_align_soundness() {
        let f0 = usize::from((kani::any::<u8>() & 0x1F).max(1));
        let f1 = usize::from((kani::any::<u8>() & 0x1F).max(1));
        let x = usize::from(kani::any::<u8>() & 0x07);
        let y = usize::from(kani::any::<u8>() & 0x07);
        let elem_bytes: usize = 1usize << (kani::any::<u8>() % 5);
        let req_bytes: usize = 1usize << (kani::any::<u8>() % 5);

        assert!(gcd_usize(0, f0) == f0);
        assert!(gcd_usize(f0, 0) == f0);
        let g = gcd_usize(f0, f1);
        assert!(g == gcd_usize(f1, f0));
        assert!(g > 0 && g <= f0 && g <= f1);
        assert!(f0 % g == 0);
        assert!(f1 % g == 0);

        let idx0 = f0 * x;
        let idx1 = f1 * y;
        let sum_idx = idx0 + idx1;
        let diff_idx = idx0.abs_diff(idx1);
        assert!(sum_idx % g == 0);
        assert!(diff_idx % g == 0);

        let byte_factor = g.saturating_mul(elem_bytes);
        if byte_factor.is_multiple_of(req_bytes) {
            assert!((sum_idx * elem_bytes).is_multiple_of(req_bytes));
            assert!((diff_idx * elem_bytes).is_multiple_of(req_bytes));
        }

        let mul_factor = f0.saturating_mul(f1).saturating_mul(elem_bytes);
        if mul_factor.is_multiple_of(req_bytes) {
            assert!((idx0 * idx1 * elem_bytes).is_multiple_of(req_bytes));
        }
    }

    #[kani::proof]
    fn proof_block_reduce_scratch_bounds_safety() {
        let width: u32 = u32::from((kani::any::<u16>() & 0x03FF).max(1));
        let backend = any_backend();
        let alloc_slots = usize::from(kani::any::<u16>() & 0x07FF);

        let req = required_reduce_slots(width, backend);
        assert!(req >= 1);
        assert!(
            required_reduce_slots(width, BackendMemoryModel::Vulkan)
                >= required_reduce_slots(width, BackendMemoryModel::Cuda)
        );
        assert!(
            required_reduce_slots(width, BackendMemoryModel::Cuda)
                == required_reduce_slots(width, BackendMemoryModel::Metal)
        );
        assert!(
            required_reduce_slots(width, BackendMemoryModel::Cuda)
                >= required_reduce_slots(width, BackendMemoryModel::Cpu)
        );

        let width2: u32 = u32::from((kani::any::<u16>() & 0x03FF).max(1));
        if width <= width2 {
            assert!(
                required_reduce_slots(width, backend) <= required_reduce_slots(width2, backend)
            );
        }

        kani::assume(alloc_slots >= req);
        assert!(0 < alloc_slots);

        let tid: u32 = u32::from(kani::any::<u16>() & 0x03FF);
        kani::assume(tid < width);

        match backend {
            BackendMemoryModel::Cuda | BackendMemoryModel::Metal => {
                let sg = (tid >> 5) as usize;
                assert!(sg < alloc_slots);
                let groups = width.max(32).div_ceil(32);
                let g = u32::from(kani::any::<u8>());
                kani::assume(g < groups);
                assert!((g as usize) < alloc_slots);
            }
            BackendMemoryModel::Vulkan => {
                assert!((tid as usize) < alloc_slots);
                let half = width.max(2) / 2;
                let stride: u32 = u32::from((kani::any::<u16>() & 0x03FF).max(1));
                kani::assume(stride <= half);
                if tid < stride {
                    assert!((tid as usize) < alloc_slots);
                    assert!(((tid + stride) as usize) < alloc_slots);
                }
            }
            BackendMemoryModel::Cpu => {
                assert!(alloc_slots >= 1);
            }
        }
    }
}
