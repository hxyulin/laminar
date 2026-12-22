//! Live Apple Silicon Metal 4 (`MTLLanguageVersion4_0`, `mpp::tensor_ops::matmul2d`) and
//! MSL 3.1 fallback parity test for Phase 3 `BlockIr`:
//! - Pillar 1: `BlockStmt::{ComptimeIf, ComptimeFor}` + `LaneStmt::{ComptimeIf, ComptimeFor}`
//!   specialized by Pass 0 (`specialize_block_kernel`)
//! - Pillar 2: Statically initialized `threadgroup half tg_lut[16]` (`SharedAlloc::with_init_values`)
//! - Pillar 3: First-class `MmaTileOp::compute` (`TileMmaCompute`) lowered natively to Apple10
//!   Metal 4 `mpp::tensor_ops::matmul2d` with automatic MSL 3.1 cooperative tiled FMA fallback
//!
//! Verifies live GPU execution under BOTH `MetalLanguageVersion::Auto` (Metal 4.0) and
//! `MetalLanguageVersion::Msl31` (MSL 3.1 fallback) against `eval_block_ir(EvalPrecision::F64)`.

#![cfg(target_os = "macos")]

use std::collections::BTreeMap;

use laminar_core::dsl::memory_model::AccessScope;
use laminar_core::dsl::{
    ArgRole, BlockComptimeValue, EvalPrecision, EvalScalar, KernelAbi, KernelAbiParam,
    KernelArgSpec, LaunchGeometry, MemLayout, QuantEncoding, ScalarParam, ScalarType, SharedAlloc,
    block_dsl::{
        comptime_for, comptime_if, l_assign, l_comptime_for, l_comptime_if, l_let_f32, l_let_u32,
        l_store_global, l_store_shared, lane_pred, let_u32, load_global, load_shared, mk_kernel,
        shared_lut_f16, sync_cta, tid_x, tile_mma_shared, u32_lit, var,
    },
    emit_block_kernel_metal, eval_block_ir, f64_to_f16, run_block_passes, specialize_block_kernel,
};
use laminar_runtime::{KernelCache, MetalBuffer, MetalLanguageVersion, MetalRuntime};

const NVFP4_LUT: [f64; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

const METAL_PRELUDE: &str = r"
#include <metal_stdlib>
#include <metal_simdgroup>
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;
";

#[repr(C)]
#[derive(Clone, Copy)]
struct Phase3Params {
    k_dim: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TailParams {
    lda_in: u32,
    m_val: u32,
    n_val: u32,
}

fn upload_bytes(rt: &MetalRuntime, data: &[u8]) -> MetalBuffer {
    let mut buf = rt.alloc_buffer(data.len().max(4)).expect("alloc_buffer");
    if !data.is_empty() {
        buf.as_bytes_mut()[..data.len()].copy_from_slice(data);
    }
    buf
}

fn read_f32s(buf: &MetalBuffer, len: usize) -> Vec<f32> {
    let bytes = buf.as_bytes();
    (0..len)
        .map(|i| {
            f32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ])
        })
        .collect()
}

#[expect(
    clippy::too_many_lines,
    reason = "Builds a realistic NVFP4 tile GEMM BlockKernel combining all three Phase 3 pillars."
)]
fn build_phase3_nvfp4_tile_gemm() -> laminar_core::dsl::BlockKernel {
    let mk_buf = |name: &str, role: ArgRole, encoding: QuantEncoding, read_only: bool| {
        KernelAbiParam::Buffer(KernelArgSpec {
            name: name.to_owned(),
            role,
            encoding,
            layout: MemLayout::RowMajor,
            read_only,
            shape: None,
        })
    };
    let abi = KernelAbi {
        params: vec![
            mk_buf("a_in", ArgRole::ActivationIn, QuantEncoding::F16, true),
            mk_buf("w_packed", ArgRole::ReadOnlyWeight, QuantEncoding::U8, true),
            mk_buf("bias", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
            mk_buf("c_out", ArgRole::Output, QuantEncoding::F32, false),
            KernelAbiParam::Scalar(ScalarParam::new("k_dim", QuantEncoding::U32)),
        ],
    };

    let shared = vec![
        shared_lut_f16("tg_lut", 0, NVFP4_LUT),
        SharedAlloc::new("s_a", ScalarType::F16, 16 * 32, 64),
        SharedAlloc::new("s_b", ScalarType::F16, 16 * 32, 1088),
        SharedAlloc::new("s_c", ScalarType::F32, 16 * 16, 2112),
    ];

    let body = vec![
        let_u32("t", tid_x()),
        comptime_for(
            "kt",
            u32_lit(0),
            var("K_TILES"),
            vec![
                lane_pred(
                    var("t").lt(u32_lit(128)),
                    vec![l_comptime_for(
                        "s",
                        u32_lit(0),
                        u32_lit(4),
                        vec![
                            l_let_u32("idx", var("t") + var("s") * u32_lit(128)),
                            l_let_u32("r", var("idx") / u32_lit(32)),
                            l_let_u32("c", var("idx") % u32_lit(32)),
                            l_let_u32("k_col", var("kt") * u32_lit(32) + var("c")),
                            l_store_shared(
                                "s_a",
                                ScalarType::F16,
                                var("idx"),
                                load_global(
                                    "a_in",
                                    ScalarType::F16,
                                    var("r") * var("k_dim") + var("k_col"),
                                ),
                                AccessScope::DisjointPerLane,
                            ),
                            l_let_u32(
                                "b_byte",
                                load_global(
                                    "w_packed",
                                    ScalarType::U8,
                                    var("r") * (var("k_dim") >> u32_lit(1))
                                        + (var("k_col") >> u32_lit(1)),
                                )
                                .to_u32(),
                            ),
                            l_let_u32(
                                "nib",
                                (var("b_byte") >> ((var("k_col") & u32_lit(1)) << u32_lit(2)))
                                    & u32_lit(15),
                            ),
                            l_store_shared(
                                "s_b",
                                ScalarType::F16,
                                var("idx"),
                                load_shared(
                                    "tg_lut",
                                    ScalarType::F16,
                                    var("nib"),
                                    AccessScope::CrossWarp,
                                ),
                                AccessScope::DisjointPerLane,
                            ),
                        ],
                    )],
                ),
                sync_cta(),
                comptime_if(
                    var("kt").eq_val(u32_lit(0)),
                    vec![tile_mma_shared(
                        "nvfp4_m4_init",
                        16,
                        16,
                        32,
                        "s_a",
                        ScalarType::F16,
                        "s_b",
                        ScalarType::F16,
                        "s_c",
                        true,
                        true,
                    )],
                    vec![tile_mma_shared(
                        "nvfp4_m4_acc",
                        16,
                        16,
                        32,
                        "s_a",
                        ScalarType::F16,
                        "s_b",
                        ScalarType::F16,
                        "s_c",
                        true,
                        false,
                    )],
                ),
                sync_cta(),
            ],
        ),
        lane_pred(
            var("t").lt(u32_lit(128)),
            vec![l_comptime_for(
                "out_s",
                u32_lit(0),
                u32_lit(2),
                vec![
                    l_let_u32("oi", var("t") + var("out_s") * u32_lit(128)),
                    l_let_f32(
                        "val",
                        load_shared("s_c", ScalarType::F32, var("oi"), AccessScope::CrossWarp),
                    ),
                    l_comptime_if(
                        var("ADD_BIAS"),
                        vec![l_assign(
                            "val",
                            var("val")
                                + load_global("bias", ScalarType::F32, var("oi") % u32_lit(16)),
                        )],
                        vec![],
                    ),
                    l_store_global("c_out", ScalarType::F32, var("oi"), var("val")),
                ],
            )],
        ),
    ];

    mk_kernel(
        "laminar_block_ir_phase3_nvfp4_gemm",
        abi,
        LaunchGeometry {
            block_dim: [128, 1, 1],
            default_grid: [1, 1, 1],
            cluster_size: 1,
            min_blocks_per_sm: 1,
        },
        shared,
        body,
    )
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::many_single_char_names,
    reason = "Live Metal 4.0 and MSL 3.1 parity test using standard matrix dimensions (m, n, k, r, c)."
)]
fn test_live_metal4_and_msl31_block_ir_phase3_fp64_parity() {
    let dir = tempfile::tempdir().expect("tempdir");
    let cache = KernelCache::new(dir.path().to_path_buf()).expect("KernelCache::new");
    if !MetalRuntime::is_available(&cache) {
        eprintln!("skipping live BlockIr Phase 3 Metal test (no Metal GPU)");
        return;
    }
    let rt = MetalRuntime::new(&cache).expect("MetalRuntime::new");

    let raw = build_phase3_nvfp4_tile_gemm();
    let mut env = BTreeMap::new();
    env.insert("K_TILES".to_owned(), BlockComptimeValue::U32(4));
    env.insert("ADD_BIAS".to_owned(), BlockComptimeValue::Bool(true));

    let mut kernel = specialize_block_kernel(&raw, &env).expect("Pass 0 specialize");
    let report = run_block_passes(&mut kernel).expect("Passes 1-4 verify");
    assert_eq!(report.checked_mma_ops, 4);

    // Prepare test tensors: M=16, N=16, K=128 (4 K-tiles of 32).
    let (m, n, k) = (16usize, 16usize, 128usize);
    let mut a_bytes = vec![0u8; m * k * 2];
    for r in 0..m {
        for c in 0..k {
            let v = (((r * 13 + c * 5 + 3) % 19) as f64 - 9.0) * 0.125;
            let h = f64_to_f16(v);
            a_bytes[(r * k + c) * 2..(r * k + c) * 2 + 2].copy_from_slice(&h.to_le_bytes());
        }
    }
    let mut w_bytes = vec![0u8; n * (k / 2)];
    for r in 0..n {
        for kb in 0..(k / 2) {
            let lo = ((r * 7 + kb * 3 + 2) % 16) as u8;
            let hi = ((r * 11 + kb * 5 + 9) % 16) as u8;
            w_bytes[r * (k / 2) + kb] = lo | (hi << 4);
        }
    }
    let mut bias_bytes = Vec::with_capacity(n * 4);
    for c in 0..n {
        let b = (c as f32) * 0.25 - 1.75;
        bias_bytes.extend_from_slice(&b.to_le_bytes());
    }

    // Ground-truth FP64 reference via eval_block_ir!
    let mut expected_bytes = vec![0u8; m * n * 4];
    eval_block_ir(
        &kernel,
        &mut [
            &mut a_bytes.clone(),
            &mut w_bytes.clone(),
            &mut bias_bytes.clone(),
            &mut expected_bytes,
        ],
        &[EvalScalar::U32(k as u32)],
        [1, 1, 1],
        [128, 1, 1],
        EvalPrecision::F64,
    )
    .expect("eval_block_ir F64 oracle");
    let expected: Vec<f32> = (0..m * n)
        .map(|i| {
            f32::from_le_bytes([
                expected_bytes[i * 4],
                expected_bytes[i * 4 + 1],
                expected_bytes[i * 4 + 2],
                expected_bytes[i * 4 + 3],
            ])
        })
        .collect();

    // Emit Metal MSL directly from BlockIr!
    let mut msl = String::from(METAL_PRELUDE);
    emit_block_kernel_metal(&mut msl, &kernel);

    let b_a = upload_bytes(&rt, &a_bytes);
    let b_w = upload_bytes(&rt, &w_bytes);
    let b_bias = upload_bytes(&rt, &bias_bytes);
    let params = Phase3Params { k_dim: k as u32 };
    // SAFETY: `Phase3Params` is a `#[repr(C)]` `Copy` POD struct.
    let params_bytes = unsafe {
        std::slice::from_raw_parts(
            std::ptr::from_ref(&params).cast::<u8>(),
            size_of::<Phase3Params>(),
        )
    };

    // Verify BOTH Metal 4.0 (`mpp::tensor_ops::matmul2d`) AND MSL 3.1 fallback on live GPU!
    for (label, ver) in [
        (
            "Metal 4.0 Auto (mpp::tensor_ops::matmul2d)",
            MetalLanguageVersion::Auto,
        ),
        (
            "MSL 3.1 fallback (cooperative tiled FMA)",
            MetalLanguageVersion::Msl31,
        ),
    ] {
        let lib = rt
            .compile_library_with_version(&msl, ver)
            .unwrap_or_else(|e| panic!("compile {label} failed:\n{e}\n--- MSL ---\n{msl}"));
        let pso = rt
            .library_pipeline(&lib, "laminar_block_ir_phase3_nvfp4_gemm")
            .unwrap_or_else(|e| panic!("pipeline {label} failed: {e}"));
        let b_out = rt.alloc_buffer(m * n * 4).expect("alloc b_out");
        rt.dispatch_device_buffers(
            &pso,
            &[&b_a, &b_w, &b_bias, &b_out],
            params_bytes,
            [1, 1, 1],
            [128, 1, 1],
            1,
        )
        .unwrap_or_else(|e| panic!("dispatch {label} failed: {e}"));

        let got = read_f32s(&b_out, m * n);
        let mut max_err = 0.0f32;
        for i in 0..m * n {
            let err = (got[i] - expected[i]).abs();
            max_err = max_err.max(err);
            assert!(
                err < 1e-3,
                "{label} mismatch at idx={i}: got={} expected={} (err={err})",
                got[i],
                expected[i]
            );
        }
        eprintln!("[PASS] {label}: 16x16x128 BlockIr NVFP4 GEMM max_err={max_err:.6e}");
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Live Metal 4.0 and MSL 3.1 partial-tail DeviceTensor x SharedTile parity test."
)]
fn test_live_metal4_and_msl31_device_tensor_partial_tail_mma() {
    use laminar_core::dsl::{MmaSourceKind, MmaTailGuard, MmaTileOp, TileMmaCompute};

    let dir = tempfile::tempdir().expect("tempdir");
    let cache = KernelCache::new(dir.path().to_path_buf()).expect("KernelCache::new");
    if !MetalRuntime::is_available(&cache) {
        eprintln!("skipping live BlockIr Phase 3 tail Metal test (no Metal GPU)");
        return;
    }
    let rt = MetalRuntime::new(&cache).expect("MetalRuntime::new");

    let mk_buf = |name: &str, role: ArgRole, encoding: QuantEncoding, read_only: bool| {
        KernelAbiParam::Buffer(KernelArgSpec {
            name: name.to_owned(),
            role,
            encoding,
            layout: MemLayout::RowMajor,
            read_only,
            shape: None,
        })
    };
    let abi = KernelAbi {
        params: vec![
            mk_buf("a_dev", ArgRole::ActivationIn, QuantEncoding::F16, true),
            mk_buf("b_dev", ArgRole::ReadOnlyWeight, QuantEncoding::F16, true),
            mk_buf("c_out", ArgRole::Output, QuantEncoding::F32, false),
            KernelAbiParam::Scalar(ScalarParam::new("lda_in", QuantEncoding::U32)),
            KernelAbiParam::Scalar(ScalarParam::new("m_val", QuantEncoding::U32)),
            KernelAbiParam::Scalar(ScalarParam::new("n_val", QuantEncoding::U32)),
        ],
    };

    // DeviceTensor A [m_val, 32] (row stride lda_in = 48 > K=32) @ SharedTile B [32, 16] (non-transposed!)
    // into s_c [16, 16] with partial m_val=11, n_val=13 tail clamping.
    let shared = vec![
        SharedAlloc::new("s_b", ScalarType::F16, 32 * 16, 0),
        SharedAlloc::new("s_c", ScalarType::F32, 16 * 16, 1024),
    ];

    let body = vec![
        let_u32("t", tid_x()),
        lane_pred(
            var("t").lt(u32_lit(128)),
            vec![l_comptime_for(
                "s",
                u32_lit(0),
                u32_lit(4),
                vec![
                    l_let_u32("idx", var("t") + var("s") * u32_lit(128)),
                    l_store_shared(
                        "s_b",
                        ScalarType::F16,
                        var("idx"),
                        load_global("b_dev", ScalarType::F16, var("idx")),
                        AccessScope::DisjointPerLane,
                    ),
                ],
            )],
        ),
        sync_cta(),
        laminar_core::dsl::BlockStmt::MmaTile(MmaTileOp {
            label: "dev_x_shared_tail".to_owned(),
            m: 16,
            n: 16,
            k: 32,
            a_src: MmaSourceKind::DeviceTensor,
            b_src: MmaSourceKind::SharedTile,
            a_buf: "a_dev".to_owned(),
            b_buf: "s_b".to_owned(),
            in_dynamic_loop: false,
            compute: Some(Box::new(TileMmaCompute {
                c_shared: "s_c".to_owned(),
                direct_dst: None,
                a_ty: ScalarType::F16,
                b_ty: ScalarType::F16,
                transpose_b: false,
                lda: var("lda_in"),
                ldb: u32_lit(16),
                a_offset: u32_lit(0),
                b_offset: u32_lit(0),
                m_valid: var("m_val"),
                n_valid: var("n_val"),
                zero_init_c: true,
            })),
            fast_body: Vec::new(),
            tail_guard: MmaTailGuard::UniformGuarded {
                guard_cond: var("m_val").gt(u32_lit(0)),
                tail_fallback: vec![laminar_core::dsl::BlockStmt::Comment(
                    "empty tile".to_owned(),
                )],
            },
        }),
        sync_cta(),
        lane_pred(
            var("t").lt(u32_lit(128)),
            vec![l_comptime_for(
                "o",
                u32_lit(0),
                u32_lit(2),
                vec![
                    l_let_u32("oi", var("t") + var("o") * u32_lit(128)),
                    l_store_global(
                        "c_out",
                        ScalarType::F32,
                        var("oi"),
                        load_shared("s_c", ScalarType::F32, var("oi"), AccessScope::CrossWarp),
                    ),
                ],
            )],
        ),
    ];

    let raw = mk_kernel(
        "laminar_block_ir_phase3_dev_tail_mma",
        abi,
        LaunchGeometry {
            block_dim: [128, 1, 1],
            default_grid: [1, 1, 1],
            cluster_size: 1,
            min_blocks_per_sm: 1,
        },
        shared,
        body,
    );

    let mut kernel = specialize_block_kernel(&raw, &BTreeMap::new()).expect("Pass 0");
    run_block_passes(&mut kernel).expect("Passes 1-4");

    let (m_val, n_val, k, lda) = (11usize, 13usize, 32usize, 48usize);
    let mut a_bytes = vec![0u8; m_val * lda * 2];
    for r in 0..m_val {
        for c in 0..lda {
            let v = if c < k {
                (((r * 7 + c * 3 + 1) % 15) as f64 - 7.0) * 0.25
            } else {
                99.0 // poison padding beyond K to verify strided lda slicing!
            };
            let h = f64_to_f16(v);
            a_bytes[(r * lda + c) * 2..(r * lda + c) * 2 + 2].copy_from_slice(&h.to_le_bytes());
        }
    }
    let mut b_bytes = vec![0u8; k * 16 * 2];
    for kk in 0..k {
        for c in 0..16 {
            let v = (((kk * 5 + c * 11 + 2) % 13) as f64 - 6.0) * 0.25;
            let h = f64_to_f16(v);
            b_bytes[(kk * 16 + c) * 2..(kk * 16 + c) * 2 + 2].copy_from_slice(&h.to_le_bytes());
        }
    }

    let mut expected_bytes = vec![0u8; 16 * 16 * 4];
    eval_block_ir(
        &kernel,
        &mut [
            &mut a_bytes.clone(),
            &mut b_bytes.clone(),
            &mut expected_bytes,
        ],
        &[
            EvalScalar::U32(lda as u32),
            EvalScalar::U32(m_val as u32),
            EvalScalar::U32(n_val as u32),
        ],
        [1, 1, 1],
        [128, 1, 1],
        EvalPrecision::F64,
    )
    .expect("eval_block_ir F64 oracle");
    let expected: Vec<f32> = (0..256)
        .map(|i| {
            f32::from_le_bytes([
                expected_bytes[i * 4],
                expected_bytes[i * 4 + 1],
                expected_bytes[i * 4 + 2],
                expected_bytes[i * 4 + 3],
            ])
        })
        .collect();

    let params = TailParams {
        lda_in: lda as u32,
        m_val: m_val as u32,
        n_val: n_val as u32,
    };
    // SAFETY: `TailParams` is a `#[repr(C)]` `Copy` POD struct.
    let params_bytes = unsafe {
        std::slice::from_raw_parts(
            std::ptr::from_ref(&params).cast::<u8>(),
            size_of::<TailParams>(),
        )
    };

    let mut msl = String::from(METAL_PRELUDE);
    emit_block_kernel_metal(&mut msl, &kernel);

    let b_a = upload_bytes(&rt, &a_bytes);
    let b_b = upload_bytes(&rt, &b_bytes);

    for (label, ver) in [
        (
            "Metal 4.0 Auto (DeviceTensor x SharedTile tail)",
            MetalLanguageVersion::Auto,
        ),
        (
            "MSL 3.1 fallback (DeviceTensor x SharedTile tail)",
            MetalLanguageVersion::Msl31,
        ),
    ] {
        let lib = rt
            .compile_library_with_version(&msl, ver)
            .unwrap_or_else(|e| panic!("compile {label} failed:\n{e}\n--- MSL ---\n{msl}"));
        let pso = rt
            .library_pipeline(&lib, "laminar_block_ir_phase3_dev_tail_mma")
            .unwrap_or_else(|e| panic!("pipeline {label} failed: {e}"));
        let b_out = rt.alloc_buffer(256 * 4).expect("alloc b_out");
        rt.dispatch_device_buffers(
            &pso,
            &[&b_a, &b_b, &b_out],
            params_bytes,
            [1, 1, 1],
            [128, 1, 1],
            1,
        )
        .unwrap_or_else(|e| panic!("dispatch {label} failed: {e}"));

        let got = read_f32s(&b_out, 256);
        let mut max_err = 0.0f32;
        for i in 0..256 {
            let err = (got[i] - expected[i]).abs();
            max_err = max_err.max(err);
            assert!(
                err < 1e-3,
                "{label} mismatch at idx={i} (r={},c={}): got={} expected={}",
                i / 16,
                i % 16,
                got[i],
                expected[i]
            );
        }
        eprintln!("[PASS] {label}: 11x13x32 (lda=48, transpose_b=false) max_err={max_err:.6e}");
    }
}
