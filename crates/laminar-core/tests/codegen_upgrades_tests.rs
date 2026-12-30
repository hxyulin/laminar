//! Comprehensive verification suite for Laminar Codegen Upgrades (#1–#6) and
//! full datacenter GPU support (`sm_80` Ampere, `sm_90a` Hopper, `sm_100a` B200/GB200/B300,
//! `sm_120a` RTX 5090/PRO 6000, `sm_121a` DGX Spark).

use std::collections::BTreeSet;

use laminar_core::{
    dsl::{
        AlignProof, ArgRole, BlockBinaryOp, BlockExpr, BlockKernel, BlockStmt, BlockSyncOp,
        CopyTileOp, EvalPrecision, EvalScalar, ForStep, FragStoreOp, KernelAbi, KernelAbiParam,
        KernelArgSpec, LaunchGeometry, MemLayout, MemSpace, MmaAccumOp, PdlPolicy, QuantEncoding,
        ScalarParam, ScalarType, ScheduleTransform, SharedAlloc, StageCopyKind, SwizzleMode,
        TargetArch, TiledGemmSwizzle, apply_schedule_transforms,
        canonical::canonical_core_programs,
        emit_block_kernel_cuda, emit_block_kernel_metal,
        emit_block_rocm::emit_block_kernel_rocm,
        emit_cuda, emit_metal, emit_rocm, eval_block_ir,
        lower_to_block_ir::try_lower_to_block_ir,
        run_block_passes,
        scalar_codec::{f64_to_fp8_e4m3, fp8_e4m3_to_f64},
    },
    graph::BackendProfile,
    target::TargetSpec,
};

#[test]
fn datacenter_gpu_targets_and_strict_ptx_capability_gates() {
    // 1. Verify B200 / GB200 / B300 sm_100a presets and BackendProfile::CudaSm100.
    let b200 = TargetSpec::from_preset("b200").expect("b200 preset");
    assert_eq!(b200.id, "b200-sxm");
    assert_eq!(b200.arch, TargetArch::CudaSm100a);
    assert_eq!(b200.arch.cuda_arch_flag(), Some("sm_100a"));
    assert_eq!(b200.arch.cuda_sm_num(), Some(100));
    assert!((b200.vram_gib - 180.0).abs() < 1e-6);
    assert!((b200.hbm_bw_gbs - 8000.0).abs() < 1e-6);
    assert_eq!(b200.max_smem_per_block, 228 * 1024);
    assert!(b200.pdl_overlap && b200.tma && b200.native_fp4_mma && b200.native_fp8_mma);
    assert_eq!(b200.backend_profile(), BackendProfile::CudaSm100);
    assert_eq!(
        "cuda-sm100".parse::<BackendProfile>().unwrap(),
        BackendProfile::CudaSm100
    );

    let gb200 = TargetSpec::from_preset("gb200").expect("gb200 preset");
    assert_eq!(gb200.arch, TargetArch::CudaSm100a);
    let b300 = TargetSpec::from_preset("b300").expect("b300 preset");
    assert_eq!(b300.arch, TargetArch::CudaSm100a);
    assert!((b300.vram_gib - 288.0).abs() < 1e-6);

    // 2. Empirically verified PTX hardware gates across sm_80, sm_89, sm_90a, sm_100a, sm_120a, sm_121a.
    // PDL (griddepcontrol): sm_90a+ ONLY
    assert!(!TargetArch::CudaSm80.supports_pdl());
    assert!(!TargetArch::CudaSm89.supports_pdl());
    assert!(TargetArch::CudaSm90a.supports_pdl());
    assert!(TargetArch::CudaSm100a.supports_pdl());
    assert!(TargetArch::CudaSm120a.supports_pdl());
    assert!(TargetArch::CudaSm121a.supports_pdl());

    // FP8 m16n8k32 MMA: sm_89+ (and gfx1201)
    assert!(!TargetArch::CudaSm80.supports_fp8_mma());
    assert!(TargetArch::CudaSm89.supports_fp8_mma());
    assert!(TargetArch::CudaSm90a.supports_fp8_mma());
    assert!(TargetArch::CudaSm100a.supports_fp8_mma());
    assert!(TargetArch::CudaSm120a.supports_fp8_mma());
    assert!(TargetArch::RocmGfx1201.supports_fp8_mma());

    // WGMMA: sm_90a ONLY (ptxas rejects on sm_100a and sm_120a!)
    assert!(TargetArch::CudaSm90a.supports_wgmma());
    assert!(!TargetArch::CudaSm100a.supports_wgmma());
    assert!(!TargetArch::CudaSm120a.supports_wgmma());

    // TMEM / tcgen05: sm_100a ONLY
    assert!(!TargetArch::CudaSm90a.supports_tmem_tcgen05());
    assert!(TargetArch::CudaSm100a.supports_tmem_tcgen05());
    assert!(!TargetArch::CudaSm120a.supports_tmem_tcgen05());

    // Block-scaled mma.sync (mxf4nvf4): sm_120a / sm_121a ONLY (ptxas rejects on sm_100a!)
    assert!(!TargetArch::CudaSm90a.supports_block_scaled_mma_sync());
    assert!(!TargetArch::CudaSm100a.supports_block_scaled_mma_sync());
    assert!(TargetArch::CudaSm120a.supports_block_scaled_mma_sync());
    assert!(TargetArch::CudaSm121a.supports_block_scaled_mma_sync());

    // 3. Emit CUDA header for sm_80, sm_90a, sm_100a, sm_120a and verify strict PTX guards.
    let progs = canonical_core_programs();
    let prog = progs
        .iter()
        .find(|p| {
            p.entry_symbol.as_deref() == Some("laminar_gqa_attn_bf16")
                || p.name == "laminar_gqa_attn_bf16"
        })
        .expect("canonical GQA kernel");
    for (arch, expected_flag) in [
        (TargetArch::CudaSm80, "sm_80"),
        (TargetArch::CudaSm90a, "sm_90a"),
        (TargetArch::CudaSm100a, "sm_100a"),
        (TargetArch::CudaSm120a, "sm_120a"),
    ] {
        assert_eq!(arch.cuda_arch_flag(), Some(expected_flag));
        let emitted = emit_cuda(&prog.adapted_for(arch), arch)
            .unwrap_or_else(|e| panic!("emit_cuda failed for {arch}: {e:#}"));
        assert!(emitted.source.contains("SIPHON_HAS_TCGEN05"));
        assert!(emitted.source.contains("tmem_alloc_cta1"));
        assert!(emitted.source.contains("tmem_dealloc_cta1"));
        assert!(emitted.source.contains("tcgen05_fence_after_thread_sync"));
        assert!(emitted.source.contains("__CUDA_ARCH__ == 1000"));
        assert!(emitted.source.contains("wgmma_fence_sync"));
        assert!(emitted.source.contains("wgmma_commit_group"));
        assert!(emitted.source.contains("wgmma_wait_group"));
        assert!(emitted.source.contains("__CUDA_ARCH__ == 900"));
        assert!(emitted.source.contains("mma_m16n8k64_nvfp4_scale4x"));
        assert!(
            emitted
                .source
                .contains("__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210")
        );
    }
}

#[test]
fn stage_to_3_stages_emits_overlapped_wait_group_and_passes_4_passes() {
    let mut kernel = BlockKernel {
        name: "stage3_cp_async".to_owned(),
        abi: KernelAbi {
            params: vec![KernelAbiParam::Buffer(KernelArgSpec {
                name: "w".to_owned(),
                role: ArgRole::ReadOnlyWeight,
                encoding: QuantEncoding::Bf16,
                read_only: true,
                layout: MemLayout::RowMajor,
                shape: None,
            })],
        },
        launch: LaunchGeometry {
            block_dim: [128, 1, 1],
            default_grid: [1, 1, 1],
            min_blocks_per_sm: 2,
            cluster_size: 0,
        },
        pdl: PdlPolicy::disabled(),
        pdl_readonly_buffers: BTreeSet::new(),
        shared_allocs: Vec::new(),
        body: Vec::new(),
        grid_exprs: None,
        scalar_source: None,
    };
    let transforms = vec![
        ScheduleTransform::Tile {
            m: 16,
            n: 16,
            k: 16,
        },
        ScheduleTransform::StageTo {
            space: MemSpace::Shared,
            buf: "w".to_owned(),
            copy: StageCopyKind::CpAsync,
            stages: 3,
            swizzle: TiledGemmSwizzle::Xor128B,
        },
    ];
    let report = apply_schedule_transforms(&mut kernel, &transforms)
        .expect("3-stage cp.async StageTo must pass Passes 1-4");
    assert_eq!(report.verified_backends.len(), 4);
    assert!(
        kernel.body.iter().any(|s| matches!(
            s,
            BlockStmt::AsyncCopy(laminar_core::dsl::AsyncCopyOp::WaitGroup { pending: 1 })
        )),
        "expected WaitGroup {{ pending: 1 }} for 3-stage cp.async pipeline"
    );
}

#[expect(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "Builds parameterized tiled GEMM BlockKernel for BF16/F16/FP8 codegen and parity tests."
)]
fn make_tiled_gemm_kernel(
    name: &str,
    elem_ty: ScalarType,
    quant_enc: QuantEncoding,
    m: u8,
    n: u8,
    k: u8,
    block_threads: u32,
    swizzle: SwizzleMode,
) -> BlockKernel {
    let m32 = u32::from(m);
    let n32 = u32::from(n);
    let k32 = u32::from(k);
    let a_elems = (m32 * k32) as usize;
    let b_elems = (n32 * k32) as usize;
    let a_bytes = a_elems * elem_ty.byte_size();
    let b_off_bytes = a_bytes.next_multiple_of(16);

    BlockKernel {
        name: name.to_owned(),
        abi: KernelAbi {
            params: vec![
                KernelAbiParam::Buffer(KernelArgSpec {
                    name: "a".to_owned(),
                    encoding: quant_enc,
                    layout: MemLayout::RowMajor,
                    read_only: true,
                    role: ArgRole::ActivationIn,
                    shape: None,
                }),
                KernelAbiParam::Buffer(KernelArgSpec {
                    name: "b".to_owned(),
                    encoding: quant_enc,
                    layout: MemLayout::RowMajor,
                    read_only: true,
                    role: ArgRole::ReadOnlyWeight,
                    shape: None,
                }),
                KernelAbiParam::Buffer(KernelArgSpec {
                    name: "c".to_owned(),
                    encoding: QuantEncoding::F32,
                    layout: MemLayout::RowMajor,
                    read_only: false,
                    role: ArgRole::Output,
                    shape: None,
                }),
                KernelAbiParam::Scalar(ScalarParam {
                    name: "n_dim".to_owned(),
                    encoding: QuantEncoding::U32,
                }),
                KernelAbiParam::Scalar(ScalarParam {
                    name: "k_dim".to_owned(),
                    encoding: QuantEncoding::U32,
                }),
                KernelAbiParam::Scalar(ScalarParam {
                    name: "k_tiles".to_owned(),
                    encoding: QuantEncoding::U32,
                }),
            ],
        },
        launch: LaunchGeometry {
            block_dim: [block_threads, 1, 1],
            default_grid: [1, 1, 1],
            min_blocks_per_sm: 2,
            cluster_size: 0,
        },
        pdl: PdlPolicy::disabled(),
        pdl_readonly_buffers: BTreeSet::new(),
        shared_allocs: vec![
            SharedAlloc::new("s_a", elem_ty, a_elems, 0),
            SharedAlloc::new("s_b", elem_ty, b_elems, b_off_bytes),
        ],
        body: vec![
            BlockStmt::FragZero {
                name: "acc_frag".to_owned(),
                rows: m,
                cols: n,
                elem_ty: ScalarType::F32,
            },
            BlockStmt::UniformFor {
                var: "k_tile".to_owned(),
                ty: ScalarType::U32,
                start: BlockExpr::u32_lit(0),
                end: BlockExpr::var("k_tiles"),
                step: ForStep::Add(BlockExpr::u32_lit(1)),
                unroll: None,
                body: vec![
                    BlockStmt::CopyTile(CopyTileOp {
                        label: "load_a".to_owned(),
                        src_space: MemSpace::Global,
                        src_buf: "a".to_owned(),
                        src_offset: BlockExpr::var("k_tile")
                            .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(k32)),
                        src_stride: BlockExpr::var("k_dim"),
                        dst_space: MemSpace::Shared,
                        dst_buf: "s_a".to_owned(),
                        dst_offset: BlockExpr::u32_lit(0),
                        dst_stride: BlockExpr::u32_lit(k32),
                        elem_ty,
                        rows: m32,
                        cols: k32,
                        swizzle,
                        align: AlignProof::Unaligned,
                        row_limit: None,
                        col_limit: None,
                    }),
                    BlockStmt::CopyTile(CopyTileOp {
                        label: "load_b".to_owned(),
                        src_space: MemSpace::Global,
                        src_buf: "b".to_owned(),
                        src_offset: BlockExpr::var("k_tile")
                            .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(k32)),
                        src_stride: BlockExpr::var("k_dim"),
                        dst_space: MemSpace::Shared,
                        dst_buf: "s_b".to_owned(),
                        dst_offset: BlockExpr::u32_lit(0),
                        dst_stride: BlockExpr::u32_lit(k32),
                        elem_ty,
                        rows: n32,
                        cols: k32,
                        swizzle,
                        align: AlignProof::Unaligned,
                        row_limit: None,
                        col_limit: None,
                    }),
                    BlockStmt::Sync(BlockSyncOp::cta_shared()),
                    BlockStmt::MmaAccum(MmaAccumOp {
                        label: "mma_step".to_owned(),
                        acc: "acc_frag".to_owned(),
                        a_buf: "s_a".to_owned(),
                        a_offset: BlockExpr::u32_lit(0),
                        a_stride: BlockExpr::u32_lit(k32),
                        a_swizzle: swizzle,
                        a_ty: elem_ty,
                        b_buf: "s_b".to_owned(),
                        b_offset: BlockExpr::u32_lit(0),
                        b_stride: BlockExpr::u32_lit(k32),
                        b_swizzle: swizzle,
                        b_ty: elem_ty,
                        b_transposed: true,
                        m,
                        n,
                        k,
                    }),
                    BlockStmt::Sync(BlockSyncOp::cta_shared()),
                ],
            },
            BlockStmt::FragStore(FragStoreOp {
                label: "store_c".to_owned(),
                src: "acc_frag".to_owned(),
                dst_space: MemSpace::Global,
                dst_buf: "c".to_owned(),
                dst_offset: BlockExpr::u32_lit(0),
                dst_stride: BlockExpr::var("n_dim"),
                m,
                n,
                dst_ty: ScalarType::F32,
                row_limit: None,
                col_limit: None,
                guard: None,
            }),
        ],
        grid_exprs: None,
        scalar_source: None,
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Exercises CUDA ldmatrix.x4 + 2x2 + FP8 MMA, ROCm gfx1201 FP8 WMMA + paired-K, FP64 eval parity, and Metal 4 matmul2d + simdgroup."
)]
fn cuda_ldmatrix_2x2_tiling_and_fp8_mma_and_rocm_fp8_wmma_and_metal4_matmul2d() {
    // 1. BF16 64x64x32 (4 warps) with XOR swizzle: CUDA ldmatrix.x4 + 2x2 outer-product + cp.async.cg 16B!
    let mut bf16_64 = make_tiled_gemm_kernel(
        "gemm_bf16_64x64x32",
        ScalarType::Bf16,
        QuantEncoding::Bf16,
        64,
        64,
        32,
        128,
        SwizzleMode::Xor {
            bits: 3,
            base: 0,
            shift: 3,
        },
    );
    run_block_passes(&mut bf16_64).expect("bf16 64x64x32 must pass Passes 1-4");

    let mut cuda_bf16 = String::new();
    emit_block_kernel_cuda(&mut cuda_bf16, &bf16_64, false, false);
    assert!(cuda_bf16.contains("cp.async.cg.shared.global"));
    assert!(cuda_bf16.contains("ldmatrix.sync.aligned.m8n8.x4.shared.b16"));
    assert!(cuda_bf16.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"));
    assert!(cuda_bf16.contains("2x2=true"));
    assert!(cuda_bf16.contains("_sbase + 24u"));

    // 2. FP8 E4M3 32x32x32 (1 warp): CUDA native FP8 m16n8k32 + ROCm gfx1201 FP8 WMMA + paired-K + eval_block_ir FP64 parity!
    let mut fp8_32 = make_tiled_gemm_kernel(
        "gemm_fp8_32x32x32",
        ScalarType::Fp8E4m3,
        QuantEncoding::Fp8E4m3,
        32,
        32,
        32,
        32,
        SwizzleMode::None,
    );
    run_block_passes(&mut fp8_32).expect("fp8 32x32x32 must pass Passes 1-4");

    let mut cuda_fp8 = String::new();
    emit_block_kernel_cuda(&mut cuda_fp8, &fp8_32, false, false);
    assert!(cuda_fp8.contains("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32"));
    assert!(cuda_fp8.contains("__CUDA_ARCH__ >= 890"));
    assert!(cuda_fp8.contains("2x2=true"));

    let mut rocm_fp8 = String::new();
    emit_block_kernel_rocm(&mut rocm_fp8, &fp8_32);
    assert!(rocm_fp8.contains("laminar_rocm::wmma_fp8_16x16x16"));
    assert!(rocm_fp8.contains("reinterpret_cast<uint4*>"));
    assert!(rocm_fp8.contains("2x2=true"));
    assert!(rocm_fp8.contains("_ks + 16u"));

    // Verify FP64 numerical oracle parity for FP8 MmaAccum via eval_block_ir!
    let (m, n, k) = (32usize, 32usize, 32usize);
    let mut a_bytes = vec![0u8; m * k];
    let mut b_bytes = vec![0u8; n * k];
    let mut a_q = vec![0.0_f64; m * k];
    let mut b_q = vec![0.0_f64; n * k];
    for i in 0..(m * k) {
        let v = (((i * 19 + 5) % 17) as f64 - 8.0) * 0.25;
        let bits = f64_to_fp8_e4m3(v);
        a_bytes[i] = bits;
        a_q[i] = fp8_e4m3_to_f64(bits);
    }
    for i in 0..(n * k) {
        let v = (((i * 23 + 11) % 15) as f64 - 7.0) * 0.25;
        let bits = f64_to_fp8_e4m3(v);
        b_bytes[i] = bits;
        b_q[i] = fp8_e4m3_to_f64(bits);
    }
    let mut c_bytes = vec![0u8; m * n * 4];
    eval_block_ir(
        &fp8_32,
        &mut [
            a_bytes.as_mut_slice(),
            b_bytes.as_mut_slice(),
            c_bytes.as_mut_slice(),
        ],
        &[
            EvalScalar::U32(n as u32),
            EvalScalar::U32(k as u32),
            EvalScalar::U32(1),
        ],
        [1, 1, 1],
        [32, 1, 1],
        EvalPrecision::F64,
    )
    .expect("FP8 eval_block_ir must succeed");
    for r in 0..m {
        for c in 0..n {
            let expected: f64 = (0..k).map(|kk| a_q[r * k + kk] * b_q[c * k + kk]).sum();
            let got = f32::from_le_bytes(
                c_bytes[(r * n + c) * 4..(r * n + c + 1) * 4]
                    .try_into()
                    .unwrap(),
            );
            assert!(
                (f64::from(got) - expected).abs() < 1e-4,
                "FP8 MmaAccum mismatch at ({r},{c}): got {got}, expected {expected}"
            );
        }
    }

    // 3. F16 32x32x16 unswizzled: Metal 4 matmul2d + MSL 3.1 simdgroup_half8x8/simdgroup_multiply_accumulate + vectorized CopyTile!
    let mut half_tile_kernel = make_tiled_gemm_kernel(
        "gemm_f16_32x32x16",
        ScalarType::F16,
        QuantEncoding::F16,
        32,
        32,
        16,
        128,
        SwizzleMode::None,
    );
    run_block_passes(&mut half_tile_kernel).expect("f16 32x32x16 must pass Passes 1-4");

    let mut msl = String::new();
    emit_block_kernel_metal(&mut msl, &half_tile_kernel);
    assert!(msl.contains("mpp::tensor_ops::matmul2d_descriptor"));
    assert!(msl.contains("__METAL_VERSION__ >= 400"));
    assert!(msl.contains("simdgroup_half8x8"));
    assert!(msl.contains("simdgroup_float8x8"));
    assert!(msl.contains("simdgroup_multiply_accumulate"));
    assert!(msl.contains("uint4"));
}

#[test]
fn fa4_conditional_output_rescaling_and_fast_exp2_in_attention_kernels() {
    let progs = canonical_core_programs();
    for name in [
        "laminar_gqa_attn_bf16",
        "laminar_gqa_attn_bf16_splitk",
        "laminar_dflash_attn_bf16",
        "laminar_gqa_attn_sink_bf16",
        "laminar_sparse_kv_attn_sink_bf16",
    ] {
        let prog = progs
            .iter()
            .find(|p| p.entry_symbol.as_deref() == Some(name) || p.name == name)
            .unwrap_or_else(|| panic!("missing canonical kernel {name}"));

        // Verify BlockIr lowering emits FA4 conditional rescaling + fast_exp2_f32 across all 3 GPU emitters.
        let (bk, _rep) = try_lower_to_block_ir(prog)
            .unwrap_or_else(|| panic!("{name} must lower to BlockIr"))
            .unwrap_or_else(|e| panic!("BlockIr lowering failed for {name}: {e:#}"));

        let mut cuda_bk = String::new();
        emit_block_kernel_cuda(&mut cuda_bk, &bk, false, false);
        assert!(
            cuda_bk.contains("need_rescale"),
            "{name} BlockIr CUDA must emit FA4 conditional rescaling guard"
        );
        assert!(
            cuda_bk.contains("siphon_dsl::fast_exp2_f32"),
            "{name} BlockIr CUDA must use fast_exp2_f32"
        );

        let mut metal_bk = String::new();
        emit_block_kernel_metal(&mut metal_bk, &bk);
        assert!(
            metal_bk.contains("need_rescale"),
            "{name} BlockIr Metal must emit FA4 conditional rescaling guard"
        );
        assert!(
            metal_bk.contains("laminar_metal::fast_exp2_f32"),
            "{name} BlockIr Metal must use laminar_metal::fast_exp2_f32"
        );

        let rocm = emit_rocm(
            &prog.adapted_for(TargetArch::RocmGfx1201),
            TargetArch::RocmGfx1201,
        )
        .unwrap_or_else(|e| panic!("ROCm emit failed for {name}: {e:#}"));
        assert!(
            rocm.source.contains("need_rescale"),
            "{name} ROCm source must emit FA4 conditional rescaling guard"
        );
        assert!(
            rocm.source.contains("laminar_rocm::fast_exp2_f32"),
            "{name} ROCm source must use laminar_rocm::fast_exp2_f32"
        );
    }

    // Verify full end-to-end CUDA/Metal/ROCm module headers + BlockIr lowering on GqaAttnSink.
    let sink_prog = progs
        .iter()
        .find(|p| {
            p.entry_symbol.as_deref() == Some("laminar_gqa_attn_sink_bf16")
                || p.name == "laminar_gqa_attn_sink_bf16"
        })
        .expect("laminar_gqa_attn_sink_bf16");
    let cuda = emit_cuda(
        &sink_prog.adapted_for(TargetArch::CudaSm120a),
        TargetArch::CudaSm120a,
    )
    .expect("CUDA emit for sink");
    assert!(cuda.source.contains("need_rescale"));
    assert!(cuda.source.contains("siphon_dsl::fast_exp2_f32"));

    let metal = emit_metal(&sink_prog.adapted_for(TargetArch::Metal)).expect("Metal emit for sink");
    assert!(metal.source.contains("need_rescale"));
    assert!(metal.source.contains("laminar_metal::fast_exp2_f32"));
    assert!(metal.source.contains("apply_quant_plane_scale_m4"));
}
