//! Integration tests for first-class register-resident [`BlockType::TileFragment`],
//! XOR-swizzled [`BlockStmt::CopyTile`], and persistent-accumulator [`BlockStmt::FragZero`] /
//! [`BlockStmt::MmaAccum`] / [`BlockStmt::FragStore`] across:
//! 1. All 4 memory-model verification passes (positive + negative race/swizzle/dim/uniformity tests).
//! 2. `eval_block_ir` FP64 & F32 exact numerical parity against an independent FP64 matmul oracle.
//! 3. All 8 backend emitters (CUDA PTX `mma.sync.aligned.m16n8k16`, ROCm RDNA4 `wmma_bf16_16x16x16`,
//!    Metal, Vulkan GLSL, Level Zero OpenCL, C++20 CPU, Keel SSA IR, and WebGPU WGSL).

use std::collections::BTreeSet;

use laminar_core::dsl::{
    AlignProof, ArgRole, BlockBinaryOp, BlockBuiltin, BlockExpr, BlockKernel, BlockPassError,
    BlockStmt, BlockSyncOp, BlockType, CopyTileOp, EvalPrecision, EvalScalar, ForStep, FragStoreOp,
    KernelAbi, KernelAbiParam, KernelArgSpec, LaunchGeometry, MemLayout, MemSpace, MmaAccumOp,
    PdlPolicy, QuantEncoding, ScalarParam, ScalarType, SharedAlloc, SwizzleMode,
    emit_block_kernel_cpu, emit_block_kernel_cuda, emit_block_kernel_keel, emit_block_kernel_l0,
    emit_block_kernel_metal, emit_block_kernel_vulkan,
    emit_block_rocm::emit_block_kernel_rocm,
    emit_block_wgsl::emit_block_kernel_wgsl,
    eval_block_ir, run_block_passes,
    scalar_codec::{bf16_to_f64, f64_to_bf16},
};

#[expect(
    clippy::too_many_lines,
    reason = "Builds a full K-loop tiled BF16 GEMM BlockKernel with ABI, shared tiles, and FragZero/CopyTile/MmaAccum/FragStore."
)]
fn build_tiled_bf16_gemm_kernel(
    swizzle: SwizzleMode,
    b_transposed: bool,
    include_load_sync: bool,
    include_loop_sync: bool,
    row_limit: Option<BlockExpr>,
    col_limit: Option<BlockExpr>,
) -> BlockKernel {
    let mut loop_body = vec![
        // Cooperatively load A[16, 16] slice for k_tile into XOR-swizzled shared memory s_a.
        BlockStmt::CopyTile(CopyTileOp {
            label: "load_a_tile".to_owned(),
            src_space: MemSpace::Global,
            src_buf: "a".to_owned(),
            src_offset: BlockExpr::var("k_tile").bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(16)),
            src_stride: BlockExpr::var("k_dim"),
            dst_space: MemSpace::Shared,
            dst_buf: "s_a".to_owned(),
            dst_offset: BlockExpr::u32_lit(0),
            dst_stride: BlockExpr::u32_lit(16),
            elem_ty: ScalarType::Bf16,
            rows: 16,
            cols: 16,
            swizzle,
            align: AlignProof::Unaligned,
            row_limit: row_limit.clone(),
            col_limit: None,
        }),
        // Cooperatively load B[16, 16] slice for k_tile into XOR-swizzled shared memory s_b.
        BlockStmt::CopyTile(CopyTileOp {
            label: "load_b_tile".to_owned(),
            src_space: MemSpace::Global,
            src_buf: "b".to_owned(),
            src_offset: if b_transposed {
                BlockExpr::var("k_tile").bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(16))
            } else {
                BlockExpr::var("k_tile")
                    .bin(BlockBinaryOp::Mul, BlockExpr::u32_lit(16))
                    .bin(BlockBinaryOp::Mul, BlockExpr::var("n_dim"))
            },
            src_stride: if b_transposed {
                BlockExpr::var("k_dim")
            } else {
                BlockExpr::var("n_dim")
            },
            dst_space: MemSpace::Shared,
            dst_buf: "s_b".to_owned(),
            dst_offset: BlockExpr::u32_lit(0),
            dst_stride: BlockExpr::u32_lit(16),
            elem_ty: ScalarType::Bf16,
            rows: 16,
            cols: 16,
            swizzle,
            align: AlignProof::Unaligned,
            row_limit: if b_transposed {
                col_limit.clone()
            } else {
                None
            },
            col_limit: if b_transposed {
                None
            } else {
                col_limit.clone()
            },
        }),
    ];

    if include_load_sync {
        loop_body.push(BlockStmt::Sync(BlockSyncOp::cta_shared()));
    }

    // Persistent register-resident MMA accumulate across K iterations (zero shared round-trip!).
    loop_body.push(BlockStmt::MmaAccum(MmaAccumOp {
        label: "bf16_mma_16x16x16".to_owned(),
        acc: "acc_frag".to_owned(),
        a_buf: "s_a".to_owned(),
        a_offset: BlockExpr::u32_lit(0),
        a_stride: BlockExpr::u32_lit(16),
        a_swizzle: swizzle,
        a_ty: ScalarType::Bf16,
        b_buf: "s_b".to_owned(),
        b_offset: BlockExpr::u32_lit(0),
        b_stride: BlockExpr::u32_lit(16),
        b_swizzle: swizzle,
        b_ty: ScalarType::Bf16,
        b_transposed,
        m: 16,
        n: 16,
        k: 16,
    }));

    if include_loop_sync {
        loop_body.push(BlockStmt::Sync(BlockSyncOp::cta_shared()));
    }

    BlockKernel {
        name: "tiled_bf16_gemm_frag".to_owned(),
        abi: KernelAbi {
            params: vec![
                KernelAbiParam::Buffer(KernelArgSpec {
                    name: "a".to_owned(),
                    encoding: QuantEncoding::Bf16,
                    layout: MemLayout::RowMajor,
                    read_only: true,
                    role: ArgRole::ActivationIn,
                    shape: None,
                }),
                KernelAbiParam::Buffer(KernelArgSpec {
                    name: "b".to_owned(),
                    encoding: QuantEncoding::Bf16,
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
        pdl_readonly_buffers: BTreeSet::new(),
        launch: LaunchGeometry {
            block_dim: [32, 1, 1],
            default_grid: [1, 1, 1],
            min_blocks_per_sm: 2,
            cluster_size: 0,
        },
        pdl: PdlPolicy::disabled(),
        shared_allocs: vec![
            SharedAlloc::new("s_a", ScalarType::Bf16, 16 * 16, 0),
            SharedAlloc::new("s_b", ScalarType::Bf16, 16 * 16, 16 * 16 * 2),
        ],
        body: vec![
            BlockStmt::FragZero {
                name: "acc_frag".to_owned(),
                rows: 16,
                cols: 16,
                elem_ty: ScalarType::F32,
            },
            BlockStmt::UniformFor {
                var: "k_tile".to_owned(),
                ty: ScalarType::U32,
                start: BlockExpr::u32_lit(0),
                end: BlockExpr::var("k_tiles"),
                step: ForStep::Add(BlockExpr::u32_lit(1)),
                unroll: None,
                body: loop_body,
            },
            BlockStmt::FragStore(FragStoreOp {
                label: "store_c_tile".to_owned(),
                src: "acc_frag".to_owned(),
                dst_space: MemSpace::Global,
                dst_buf: "c".to_owned(),
                dst_offset: BlockExpr::u32_lit(0),
                dst_stride: BlockExpr::var("n_dim"),
                m: 16,
                n: 16,
                dst_ty: ScalarType::F32,
                row_limit,
                col_limit,
                guard: None,
            }),
        ],
        grid_exprs: None,
        scalar_source: None,
    }
}

fn encode_bf16_vec(vals: &[f64]) -> (Vec<u8>, Vec<f64>) {
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    let mut quantized = Vec::with_capacity(vals.len());
    for &v in vals {
        let bits = f64_to_bf16(v);
        bytes.extend_from_slice(&bits.to_le_bytes());
        quantized.push(bf16_to_f64(bits));
    }
    (bytes, quantized)
}

#[test]
fn swizzle_mode_xor_apply_col_and_bijection() {
    let sw = SwizzleMode::Xor {
        bits: 3,
        base: 0,
        shift: 3,
    };
    assert_eq!(SwizzleMode::None.apply_col(5, 7), 7);
    assert_eq!(sw.apply_col(0, 5), 5);
    assert_eq!(sw.apply_col(1, 5), 5 ^ 8);
    assert_eq!(sw.apply_col(3, 2), 2 ^ (3 << 3));

    // Verify 100% bijectivity and strict [0, 256) bounds on a compact 16x16 tile.
    let mut seen = BTreeSet::new();
    for r in 0..16 {
        for c in 0..16 {
            let off = sw.apply_offset(r, c, 16);
            assert!(
                off < 256,
                "swizzled offset {off} out of bounds for ({r},{c})"
            );
            assert!(seen.insert(off), "swizzle collision at {off} for ({r},{c})");
        }
    }
    assert_eq!(seen.len(), 256);

    // Verify BlockType::TileFragment byte size.
    let frag_ty = BlockType::TileFragment {
        elem: ScalarType::F32,
        rows: 16,
        cols: 16,
    };
    assert_eq!(frag_ty.byte_size(), 16 * 16 * 4);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end test covering 4-pass verification, FP64/F32 eval parity, and all 8 backend emitters."
)]
fn k_loop_tiled_bf16_gemm_passes_eval_and_all_8_backends() {
    let swizzle = SwizzleMode::Xor {
        bits: 3,
        base: 0,
        shift: 3,
    };
    let mut kernel = build_tiled_bf16_gemm_kernel(swizzle, true, true, true, None, None);

    // 1. All 4 memory-model passes must succeed.
    let report =
        run_block_passes(&mut kernel).expect("4-pass verifier must accept valid K-loop GEMM");
    assert_eq!(report.verified_backends.len(), 4);
    assert_eq!(report.checked_mma_ops, 1);
    assert!(report.barriers_synthesized >= 2);

    // 2. FP64 & F32 eval_block_ir parity on M=16, N=16, K=64 (4 K-tiles of 16) vs naive FP64 oracle.
    let (m, n, k) = (16usize, 16usize, 64usize);
    let a_raw: Vec<f64> = (0..m * k)
        .map(|i| (((i * 37 + 13) % 29) as f64 - 14.0) * 0.125)
        .collect();
    let b_raw: Vec<f64> = (0..n * k)
        .map(|i| (((i * 53 + 7) % 31) as f64 - 15.0) * 0.125)
        .collect();
    let (mut a_bytes, a_q) = encode_bf16_vec(&a_raw);
    let (mut b_bytes, b_q) = encode_bf16_vec(&b_raw);

    let mut expected = vec![0.0_f64; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut sum = 0.0_f64;
            for kk in 0..k {
                sum += a_q[r * k + kk] * b_q[c * k + kk];
            }
            expected[r * n + c] = sum;
        }
    }

    for prec in [EvalPrecision::F64, EvalPrecision::F32] {
        let mut c_bytes = vec![0u8; m * n * 4];
        let mut bufs: [&mut [u8]; 3] = [&mut a_bytes, &mut b_bytes, &mut c_bytes];
        let scalars = [
            EvalScalar::U32(n as u32),
            EvalScalar::U32(k as u32),
            EvalScalar::U32((k / 16) as u32),
        ];
        eval_block_ir(&kernel, &mut bufs, &scalars, [1, 1, 1], [32, 1, 1], prec)
            .expect("eval_block_ir must succeed");

        let mut max_err = 0.0_f64;
        for (i, &exp) in expected.iter().enumerate() {
            let got = f64::from(f32::from_le_bytes(
                c_bytes[i * 4..(i + 1) * 4].try_into().unwrap(),
            ));
            let err = (got - exp).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(
            max_err < 1e-5,
            "precision {prec:?} max abs diff {max_err} exceeded 1e-5"
        );
    }

    // 3. Emit all 8 backends and verify hardware-native instructions & XOR swizzle!
    let mut cuda = String::new();
    emit_block_kernel_cuda(&mut cuda, &kernel, false, false);
    assert!(
        cuda.contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"),
        "CUDA must emit native PTX mma.sync.aligned.m16n8k16:\n{cuda}"
    );
    assert!(cuda.contains('^'), "CUDA must emit XOR swizzle");

    let mut rocm = String::new();
    emit_block_kernel_rocm(&mut rocm, &kernel);
    assert!(
        rocm.contains("wmma_bf16_16x16x16"),
        "ROCm must emit native RDNA 4 wmma_bf16_16x16x16:\n{rocm}"
    );
    assert!(rocm.contains('^'), "ROCm must emit XOR swizzle");

    let mut metal = String::new();
    emit_block_kernel_metal(&mut metal, &kernel);
    assert!(
        metal.contains("float acc_frag["),
        "Metal must declare register accumulator"
    );
    assert!(metal.contains('^'), "Metal must emit XOR swizzle");

    let mut vulkan = String::new();
    emit_block_kernel_vulkan(&mut vulkan, &kernel);
    assert!(
        vulkan.contains("float acc_frag["),
        "Vulkan must declare register accumulator"
    );
    assert!(vulkan.contains('^'), "Vulkan must emit XOR swizzle");

    let mut l0 = String::new();
    emit_block_kernel_l0(&mut l0, &kernel);
    assert!(
        l0.contains("float acc_frag["),
        "Level Zero must declare register accumulator"
    );
    assert!(l0.contains('^'), "Level Zero must emit XOR swizzle");

    let mut cpu = String::new();
    emit_block_kernel_cpu(&mut cpu, &kernel, ["1u", "1u", "1u"]);
    assert!(
        cpu.contains("float acc_frag["),
        "CPU must declare tile accumulator"
    );
    assert!(cpu.contains('^'), "CPU must emit XOR swizzle");

    let keel = emit_block_kernel_keel(&kernel, &report);
    assert!(keel.contains("xor "), "Keel SSA IR must emit XOR swizzle");
    assert!(keel.contains("fmul "), "Keel SSA IR must emit FMA multiply");

    let mut wgsl = String::new();
    emit_block_kernel_wgsl(&mut wgsl, &kernel);
    assert!(
        wgsl.contains("var acc_frag:"),
        "WGSL must declare register accumulator"
    );
    assert!(wgsl.contains('^'), "WGSL must emit XOR swizzle");
}

#[test]
fn non_transposed_b_and_oob_zero_fill_bounds_guard_eval() {
    // M=12 valid rows, N=10 valid cols inside a 16x16 tile, K=32 (2 tiles), B=[K, N] (b_transposed=false).
    let swizzle = SwizzleMode::Xor {
        bits: 3,
        base: 0,
        shift: 3,
    };
    let mut kernel = build_tiled_bf16_gemm_kernel(
        swizzle,
        false,
        true,
        true,
        Some(BlockExpr::u32_lit(12)),
        Some(BlockExpr::u32_lit(10)),
    );
    run_block_passes(&mut kernel).expect("bounded CopyTile + FragStore must pass verifier");

    let (m_valid, n_valid, k) = (12usize, 10usize, 32usize);
    let a_raw: Vec<f64> = (0..m_valid * k)
        .map(|i| (((i * 19 + 5) % 17) as f64 - 8.0) * 0.25)
        .collect();
    let b_raw: Vec<f64> = (0..k * n_valid)
        .map(|i| (((i * 23 + 3) % 13) as f64 - 6.0) * 0.25)
        .collect();
    let (mut a_bytes, a_q) = encode_bf16_vec(&a_raw);
    let (mut b_bytes, b_q) = encode_bf16_vec(&b_raw);
    let mut c_bytes = vec![0u8; m_valid * n_valid * 4];

    let mut bufs: [&mut [u8]; 3] = [&mut a_bytes, &mut b_bytes, &mut c_bytes];
    let scalars = [
        EvalScalar::U32(n_valid as u32),
        EvalScalar::U32(k as u32),
        EvalScalar::U32((k / 16) as u32),
    ];
    eval_block_ir(
        &kernel,
        &mut bufs,
        &scalars,
        [1, 1, 1],
        [32, 1, 1],
        EvalPrecision::F64,
    )
    .expect("eval_block_ir with OOB zero-fill must succeed");

    for r in 0..m_valid {
        for c in 0..n_valid {
            let mut exp = 0.0_f64;
            for kk in 0..k {
                exp += a_q[r * k + kk] * b_q[kk * n_valid + c];
            }
            let idx = r * n_valid + c;
            let got = f64::from(f32::from_le_bytes(
                c_bytes[idx * 4..(idx + 1) * 4].try_into().unwrap(),
            ));
            assert!(
                (got - exp).abs() < 1e-5,
                "mismatch at ({r},{c}): got={got}, exp={exp}"
            );
        }
    }
}

#[test]
fn missing_sync_between_copy_tile_and_mma_accum_rejected_by_pass4() {
    let swizzle = SwizzleMode::Xor {
        bits: 3,
        base: 0,
        shift: 3,
    };
    let mut bad_kernel = build_tiled_bf16_gemm_kernel(swizzle, true, false, true, None, None);
    let err = run_block_passes(&mut bad_kernel)
        .expect_err("missing Sync between CopyTile and MmaAccum must fail Pass 4");
    assert!(
        matches!(err, BlockPassError::MemoryModelViolation { .. }),
        "expected Pass 4 MemoryModelViolation, got: {err}"
    );
}

#[test]
fn invalid_swizzle_fragment_and_uniformity_rejected() {
    // 1. Invalid swizzle (bits > 4)
    let mut bad_swizzle = build_tiled_bf16_gemm_kernel(
        SwizzleMode::Xor {
            bits: 5,
            base: 0,
            shift: 3,
        },
        true,
        true,
        true,
        None,
        None,
    );
    assert!(matches!(
        run_block_passes(&mut bad_swizzle),
        Err(BlockPassError::InvalidSwizzle { .. })
    ));

    // 2. Invalid swizzle (shift == 0)
    let mut bad_shift = build_tiled_bf16_gemm_kernel(
        SwizzleMode::Xor {
            bits: 3,
            base: 0,
            shift: 0,
        },
        true,
        true,
        true,
        None,
        None,
    );
    assert!(matches!(
        run_block_passes(&mut bad_shift),
        Err(BlockPassError::InvalidSwizzle { .. })
    ));

    // 3. Mismatched TileFragment dimensions (FragZero 8x8 vs MmaAccum 16x16)
    let mut bad_dims =
        build_tiled_bf16_gemm_kernel(SwizzleMode::None, true, true, true, None, None);
    bad_dims.body[0] = BlockStmt::FragZero {
        name: "acc_frag".to_owned(),
        rows: 8,
        cols: 8,
        elem_ty: ScalarType::F32,
    };
    assert!(matches!(
        run_block_passes(&mut bad_dims),
        Err(BlockPassError::InvalidTileFragment { .. })
    ));

    // 4. Non-CTA-uniform CopyTile offset rejected by Pass 1
    let mut bad_uniform =
        build_tiled_bf16_gemm_kernel(SwizzleMode::None, true, true, true, None, None);
    if let BlockStmt::UniformFor { body, .. } = &mut bad_uniform.body[1]
        && let BlockStmt::CopyTile(ct) = &mut body[0]
    {
        ct.src_offset = BlockExpr::Builtin(BlockBuiltin::ThreadIdxX);
    }
    assert!(matches!(
        run_block_passes(&mut bad_uniform),
        Err(BlockPassError::NonUniformControlFlow { .. })
    ));
}
