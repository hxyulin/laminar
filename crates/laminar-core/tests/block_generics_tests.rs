//! Integration tests for generic `.lam` `block { ... }` templates (`lang/generics.rs`)
//! and target-arch / backend `comptime_if` / `comptime if` specialization
//! (`lang/block_parser.rs`, `lang/block_printer.rs`, `dsl/block_comptime.rs`).

use std::collections::BTreeMap;

use laminar_core::{
    dsl::{
        BlockKernel, EvalPrecision, EvalScalar, KernelBody, ScalarType, TargetArch,
        block_comptime::{
            BlockComptimeValue, ComptimePredicate, TargetBackend, has_unspecialized_comptime,
            specialize_block_kernel, specialize_block_kernel_for_target, target_comptime_env,
        },
        block_passes::run_block_passes,
        eval_block_ir,
        scalar_codec::{bf16_to_f64, f16_to_f64, f64_to_bf16, f64_to_f16},
    },
    lang::{
        DimExpr, format_lam, format_lam_module, parse_block_kernel_source, parse_lam_module,
        parse_lam_module_unresolved, parse_lam_single, print_block_kernel_source,
    },
};

fn emit_all_five_backends(kernel: &BlockKernel) -> BTreeMap<&'static str, String> {
    let mut out = BTreeMap::new();

    #[cfg(feature = "backend-cuda")]
    {
        let mut cuda = String::new();
        laminar_core::dsl::emit_block_kernel_cuda(&mut cuda, kernel, false, kernel.pdl.enabled);
        assert!(
            cuda.contains(&kernel.name),
            "CUDA source missing kernel name `{}`",
            kernel.name
        );
        out.insert("cuda", cuda);
    }

    #[cfg(feature = "backend-rocm")]
    {
        let mut rocm = String::new();
        laminar_core::dsl::emit_block_rocm::emit_block_kernel_rocm(&mut rocm, kernel);
        assert!(
            rocm.contains(&kernel.name),
            "ROCm source missing kernel name `{}`",
            kernel.name
        );
        out.insert("rocm", rocm);
    }

    #[cfg(feature = "backend-metal")]
    {
        let mut metal = String::new();
        laminar_core::dsl::emit_block_kernel_metal(&mut metal, kernel);
        assert!(
            metal.contains(&kernel.name),
            "Metal source missing kernel name `{}`",
            kernel.name
        );
        out.insert("metal", metal);
    }

    #[cfg(feature = "backend-vulkan")]
    {
        let mut vk = String::new();
        laminar_core::dsl::emit_block_kernel_vulkan(&mut vk, kernel);
        assert!(
            vk.contains("layout(local_size_x"),
            "Vulkan source missing workgroup size for `{}`",
            kernel.name
        );
        out.insert("vulkan", vk);
    }

    #[cfg(feature = "backend-cpu-cpp")]
    {
        let mut cpu = String::new();
        laminar_core::dsl::emit_block_kernel_cpu(&mut cpu, kernel, ["1u", "1u", "1u"]);
        assert!(
            cpu.contains(&kernel.name),
            "CPU source missing kernel name `{}`",
            kernel.name
        );
        out.insert("cpu", cpu);
    }

    out
}

fn encode_values(values: &[f64], ty: ScalarType) -> Vec<u8> {
    let mut bytes = Vec::new();
    for &v in values {
        match ty {
            ScalarType::Bf16 => bytes.extend_from_slice(&f64_to_bf16(v).to_le_bytes()),
            ScalarType::F16 => bytes.extend_from_slice(&f64_to_f16(v).to_le_bytes()),
            ScalarType::F32 => bytes.extend_from_slice(&(v as f32).to_le_bytes()),
            other => panic!("unsupported test encoding {other:?}"),
        }
    }
    bytes
}

fn decode_values(bytes: &[u8], ty: ScalarType) -> Vec<f64> {
    match ty {
        ScalarType::Bf16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| bf16_to_f64(u16::from_le_bytes(c)))
            .collect(),
        ScalarType::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16_to_f64(u16::from_le_bytes(c)))
            .collect(),
        ScalarType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f64::from(f32::from_le_bytes(c)))
            .collect(),
        other => panic!("unsupported test decoding {other:?}"),
    }
}

fn quantize_ref(v: f64, ty: ScalarType) -> f64 {
    match ty {
        ScalarType::Bf16 => bf16_to_f64(f64_to_bf16(v)),
        ScalarType::F16 => f16_to_f64(f64_to_f16(v)),
        ScalarType::F32 => f64::from(v as f32),
        other => panic!("unsupported test dtype {other:?}"),
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "End-to-end test covering generic block template parsing, 4-pass verification, FP64 parity, and 5-backend emission."
)]
fn generic_block_template_export_and_for_comptime_monomorphization() {
    let src = r#"
#[doc("Generic tiled block kernel ({T}, TILE={TILE}, swizzle={USE_SWIZZLE}).")]
kernel my_op<T: dtype, comptime TILE: u32 = 128, comptime USE_SWIZZLE: bool = true>(
    act x: T[N],
    out y: T[N],
    param N: i32,
) {
    block {
        shared s_buf: [T; TILE];
        shared s_pad: [f32; TILE + 16];
        local reg: [f32; 4];

        let tid: u32 = tid_x();
        let n_u32: u32 = u32(N);

        lane_if (tid < n_u32) {
            let raw: T = x[tid];
            comptime if USE_SWIZZLE {
                let swiz: u32 = tid ^ 1u;
                store<T>(shared, s_buf, swiz, raw, scope = cross_warp);
            } else {
                s_buf[tid] = raw;
            }
            comptime if T == bf16 {
                s_pad[tid] = bf16_to_f32(raw);
            } else if T == f16 {
                s_pad[tid] = f16_to_f32(raw);
            } else {
                s_pad[tid] = f32(raw);
            }
        }
        sync(cta, shared);

        lane_if (tid < n_u32) {
            comptime if USE_SWIZZLE {
                let swiz: u32 = tid ^ 1u;
                let staged: T = load<T>(shared, s_buf, swiz, scope = cross_warp);
                comptime if T == bf16 {
                    reg[0u] = bf16_to_f32(staged) + s_pad[tid] * 0.5;
                    y[tid] = f32_to_bf16(reg[0u]);
                } else if T == f16 {
                    reg[0u] = f16_to_f32(staged) + s_pad[tid] * 0.5;
                    y[tid] = f32_to_f16(reg[0u]);
                } else {
                    reg[0u] = f32(staged) + s_pad[tid] * 0.5;
                    y[tid] = T(reg[0u]);
                }
            } else {
                let staged: T = s_buf[tid];
                comptime if T == bf16 {
                    reg[0u] = bf16_to_f32(staged) + s_pad[tid];
                    y[tid] = f32_to_bf16(reg[0u]);
                } else if T == f16 {
                    reg[0u] = f16_to_f32(staged) + s_pad[tid];
                    y[tid] = f32_to_f16(reg[0u]);
                } else {
                    reg[0u] = f32(staged) + s_pad[tid];
                    y[tid] = T(reg[0u]);
                }
            }
        }
    }
    schedule {
        threads: TILE;
    }
}

export my_op<bf16, 128> as my_op_bf16_128;
export my_op<f32, 64, false> as my_op_f32_64_plain;

for comptime T in [bf16, f16, f32] {
    export my_op<T, 256> as ident("my_op_{T}");
}
"#;

    let module = parse_lam_module(src).expect("parse generic block module");
    assert_eq!(module.kernel_templates.len(), 1);
    assert_eq!(module.exports.len(), 3);
    assert_eq!(module.kernels.len(), 5);

    let expected: [(&str, ScalarType, u32, bool); 5] = [
        ("my_op_bf16_128", ScalarType::Bf16, 128, true),
        ("my_op_f32_64_plain", ScalarType::F32, 64, false),
        ("my_op_bf16", ScalarType::Bf16, 256, true),
        ("my_op_f16", ScalarType::F16, 256, true),
        ("my_op_f32", ScalarType::F32, 256, true),
    ];

    for (prog, &(exp_name, exp_ty, exp_tile, swizzle)) in module.kernels.iter().zip(&expected) {
        assert_eq!(prog.name, exp_name);
        let KernelBody::BlockKernel(bk) = &prog.body else {
            panic!("expected BlockKernel for `{exp_name}`");
        };

        // Verify LaunchGeometry, SharedAlloc substitution, and shaped buffer ABI (`T[N]`).
        assert_eq!(bk.launch.block_dim, [exp_tile, 1, 1]);
        assert_eq!(bk.shared_allocs.len(), 2);
        assert_eq!(bk.shared_allocs[0].name, "s_buf");
        assert_eq!(bk.shared_allocs[0].elem_ty, exp_ty);
        assert_eq!(bk.shared_allocs[0].count, exp_tile as usize);
        assert_eq!(bk.shared_allocs[1].name, "s_pad");
        assert_eq!(bk.shared_allocs[1].count, exp_tile as usize + 16);

        let bufs: Vec<_> = bk.abi.buffers().collect();
        assert_eq!(bufs.len(), 2);
        assert_eq!(bufs[0].shape, Some(vec![DimExpr::sym("N")]));
        assert_eq!(bufs[1].shape, Some(vec![DimExpr::sym("N")]));

        // Full 4-pass verification.
        let mut verified = (**bk).clone();
        assert!(!has_unspecialized_comptime(&verified));
        run_block_passes(&mut verified)
            .unwrap_or_else(|e| panic!("run_block_passes failed for `{exp_name}`: {e}"));

        // FP64 oracle parity check.
        let n = exp_tile as usize;
        let x_vals: Vec<f64> = (0..n).map(|i| ((i % 11) as f64 - 5.0) * 0.5).collect();
        let mut x_bytes = encode_values(&x_vals, exp_ty);
        let mut y_bytes = vec![0u8; x_bytes.len()];
        eval_block_ir(
            &verified,
            &mut [&mut x_bytes, &mut y_bytes],
            &[EvalScalar::I32(i32::try_from(n).expect("n fits i32"))],
            [1, 1, 1],
            [exp_tile, 1, 1],
            EvalPrecision::F64,
        )
        .unwrap_or_else(|e| panic!("eval_block_ir(F64) failed for `{exp_name}`: {e}"));

        let got = decode_values(&y_bytes, exp_ty);
        let factor = if swizzle { 1.5 } else { 2.0 };
        for (i, &g) in got.iter().enumerate() {
            let x_q = quantize_ref(x_vals[i], exp_ty);
            let want = quantize_ref(x_q * factor, exp_ty);
            assert!(
                (g - want).abs() < 1e-3,
                "`{exp_name}`[{i}]: got={g} want={want}"
            );
        }

        // Emit across CUDA, ROCm, Metal, Vulkan, CPU.
        let emitted = emit_all_five_backends(&verified);
        assert!(emitted.len() >= 4, "expected multi-backend emission");
        for (backend, code) in &emitted {
            assert!(
                !code.contains("comptime"),
                "`{exp_name}` ({backend}) leaked `comptime` token"
            );
        }
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Exercises target-arch/backend ComptimeIf specialization across CudaSm120a, RocmGfx1201, Metal, Vulkan, and CPU."
)]
fn target_arch_and_backend_comptime_if_specializes_cuda_rocm_metal() {
    let src = r#"
kernel target_spec_op<T: dtype, comptime K: u32, comptime B: bool = true>(
    act x: T[N],
    out y: T[N],
    param N: u32,
) {
    block {
        shared s_work: [f32; K * 16];
        local acc: [f32; K];

        let tid: u32 = tid_x();

        // Target-arch capability specialization using `comptime if` (space) inside a generic template.
        comptime if (has_pdl && arch == "cuda_sm120a") {
            comment("blackwell_pdl_wait");
            pdl_wait();
        }

        lane_if (tid < N) {
            let mut v: f32 = 0.0;
            comptime if T == bf16 {
                v = bf16_to_f32(x[tid]);
            } else if T == f16 {
                v = f16_to_f32(x[tid]);
            } else {
                v = f32(x[tid]);
            }

            // Monomorphization-time generic boolean param `B`.
            comptime if B {
                v = v + 1.0;
            }

            // Target-arch / backend specialization inside a lane region (`LaneStmt::ComptimeIf`).
            comptime_if (arch == "cuda_sm120a") {
                comment("lane_cuda_sm120a");
                v = v * 2.0;
            } else comptime_if (backend == "rocm") {
                comment("lane_rocm_gfx1201");
                v = v * 3.0;
            } else comptime_if (arch == "metal_m5") {
                comment("lane_metal_m5");
                v = v * 5.0;
            } else {
                comment("lane_portable_fallback");
                v = v * 7.0;
            }

            // Additional numeric / capability predicate check.
            comptime_if (has_fp8_mma && warp_size == 32u) {
                v = v + 0.5;
            }

            acc[0u] = v;
            s_work[tid] = acc[0u];
        }
        sync(cta, shared);

        // Top-level `BlockStmt::ComptimeIf` using `comptime if` (space) with target predicates.
        comptime if (arch == "cuda_sm120a") {
            comment("cta_cuda_sm120a");
            lane_if (tid < N) {
                let res: f32 = s_work[tid] + 10.0;
                comptime if T == bf16 {
                    y[tid] = f32_to_bf16(res);
                } else if T == f16 {
                    y[tid] = f32_to_f16(res);
                } else {
                    y[tid] = res;
                }
            }
        } else if (arch == "rocm_gfx1201") {
            comment("cta_rocm_gfx1201");
            lane_if (tid < N) {
                let res: f32 = s_work[tid] + 20.0;
                comptime if T == bf16 {
                    y[tid] = f32_to_bf16(res);
                } else if T == f16 {
                    y[tid] = f32_to_f16(res);
                } else {
                    y[tid] = res;
                }
            }
        } else if (backend == "metal") {
            comment("cta_metal_m5");
            lane_if (tid < N) {
                let res: f32 = s_work[tid] + 30.0;
                comptime if T == bf16 {
                    y[tid] = f32_to_bf16(res);
                } else if T == f16 {
                    y[tid] = f32_to_f16(res);
                } else {
                    y[tid] = res;
                }
            }
        } else {
            comment("cta_portable_fallback");
            lane_if (tid < N) {
                let res: f32 = s_work[tid] + 40.0;
                comptime if T == bf16 {
                    y[tid] = f32_to_bf16(res);
                } else if T == f16 {
                    y[tid] = f32_to_f16(res);
                } else {
                    y[tid] = res;
                }
            }
        }
    }
    schedule {
        threads: K * 16;
        pdl: true;
    }
}

export target_spec_op<f32, 4> as target_spec_f32_k4;
export target_spec_op<bf16, 4, false> as target_spec_bf16_k4_nob;
"#;

    let module = parse_lam_module(src).expect("parse target-specialized generic block module");
    assert_eq!(module.kernels.len(), 2);

    let KernelBody::BlockKernel(bk_f32) = &module.kernels[0].body else {
        panic!("expected BlockKernel");
    };
    assert!(
        has_unspecialized_comptime(bk_f32),
        "target predicates must remain unspecialized until target arch is chosen"
    );
    assert_eq!(bk_f32.launch.block_dim, [64, 1, 1]);
    assert_eq!(bk_f32.shared_allocs[0].count, 64);

    // Verify lossless round-trip BEFORE target specialization (preserves arch/backend ComptimeIf!).
    let formatted_prog = format_lam(&module.kernels[0]);
    let reparsed_prog = parse_lam_single(&formatted_prog).unwrap_or_else(|e| {
        panic!("reparse target-predicated BlockKernel failed: {e}\n{formatted_prog}")
    });
    assert_eq!(module.kernels[0], reparsed_prog);
    assert_eq!(format_lam(&reparsed_prog), formatted_prog);

    // Specialize the same instantiated BlockKernel differently for CudaSm120a, RocmGfx1201, Metal (M5), Vulkan, CPU!
    let targets: [(TargetArch, f64, f64, &str, &str); 5] = [
        // (arch, lane_mul, total_add, expected_cta_comment, forbidden_comment)
        // CudaSm120a: (x + 1) * 2 + 0.5 (has_fp8_mma) + 10
        (
            TargetArch::CudaSm120a,
            2.0,
            10.5,
            "cta_cuda_sm120a",
            "cta_rocm_gfx1201",
        ),
        // RocmGfx1201: (x + 1) * 3 + 0.5 (has_fp8_mma) + 20
        (
            TargetArch::RocmGfx1201,
            3.0,
            20.5,
            "cta_rocm_gfx1201",
            "cta_metal_m5",
        ),
        // Metal (Apple Silicon M5): (x + 1) * 5 + 0.0 + 30
        (
            TargetArch::Metal,
            5.0,
            30.0,
            "cta_metal_m5",
            "cta_cuda_sm120a",
        ),
        // Vulkan: (x + 1) * 7 + 0.0 + 40
        (
            TargetArch::VulkanCoopMat,
            7.0,
            40.0,
            "cta_portable_fallback",
            "cta_cuda_sm120a",
        ),
        // CPU NEON: (x + 1) * 7 + 0.0 + 40
        (
            TargetArch::CpuNeon,
            7.0,
            40.0,
            "cta_portable_fallback",
            "cta_rocm_gfx1201",
        ),
    ];

    let x_vals: Vec<f64> = (0..64).map(|i| f64::from(i) * 0.25 - 4.0).collect();

    for (arch, mul, add, want_marker, forbid_marker) in targets {
        let mut specialized = specialize_block_kernel_for_target(bk_f32, arch, &BTreeMap::new())
            .unwrap_or_else(|e| panic!("Pass 0 specialize failed for {arch}: {e}"));
        assert!(!has_unspecialized_comptime(&specialized));

        // Disable PDL on non-CUDA targets so Pass 3/4 reflect real target config when PDL wait is eliminated.
        if !arch.has_hopper_isa() {
            specialized.pdl.enabled = false;
        }

        run_block_passes(&mut specialized)
            .unwrap_or_else(|e| panic!("4-pass verification failed for {arch}: {e}"));

        // Evaluate via FP64 oracle and verify exact target-specific numerical result!
        let mut x_bytes = encode_values(&x_vals, ScalarType::F32);
        let mut y_bytes = vec![0u8; x_bytes.len()];
        eval_block_ir(
            &specialized,
            &mut [&mut x_bytes, &mut y_bytes],
            &[EvalScalar::U32(64)],
            [1, 1, 1],
            [64, 1, 1],
            EvalPrecision::F64,
        )
        .unwrap_or_else(|e| panic!("eval_block_ir(F64) failed for {arch}: {e}"));

        let got = decode_values(&y_bytes, ScalarType::F32);
        for (i, &g) in got.iter().enumerate() {
            let want = (x_vals[i] + 1.0) * mul + add;
            assert!(
                (g - want).abs() < 1e-4,
                "arch={arch} idx={i}: got={g} want={want}"
            );
        }

        // Emit across all 5 backends and verify target-specialized code markers!
        let emitted = emit_all_five_backends(&specialized);
        let (want_const, want_cpu_const) = match arch {
            TargetArch::CudaSm120a => ("10.0", "1.000000000e1f"),
            TargetArch::RocmGfx1201 => ("20.0", "2.000000000e1f"),
            TargetArch::Metal => ("30.0", "3.000000000e1f"),
            _ => ("40.0", "4.000000000e1f"),
        };
        let (forbid_const, forbid_cpu_const) = match arch {
            TargetArch::CudaSm120a => ("20.0", "2.000000000e1f"),
            TargetArch::RocmGfx1201 => ("30.0", "3.000000000e1f"),
            _ => ("10.0", "1.000000000e1f"),
        };
        for (backend, code) in &emitted {
            if *backend == "cpu" {
                assert!(
                    code.contains(want_cpu_const),
                    "arch={arch} emitted cpu missing specialized constant `{want_cpu_const}`"
                );
                assert!(
                    !code.contains(forbid_cpu_const),
                    "arch={arch} emitted cpu unexpectedly contained dead branch constant `{forbid_cpu_const}`"
                );
            } else {
                assert!(
                    code.contains(want_const),
                    "arch={arch} emitted {backend} missing specialized constant `{want_const}`"
                );
                assert!(
                    !code.contains(forbid_const),
                    "arch={arch} emitted {backend} unexpectedly contained dead branch constant `{forbid_const}`"
                );
                assert!(
                    code.contains(want_marker),
                    "arch={arch} emitted {backend} missing `{want_marker}`"
                );
                assert!(
                    !code.contains(forbid_marker),
                    "arch={arch} emitted {backend} unexpectedly contained dead branch `{forbid_marker}`"
                );
            }
        }
        if arch == TargetArch::CudaSm120a
            && let Some(cu) = emitted.get("cuda")
        {
            assert!(
                cu.contains("blackwell_pdl_wait"),
                "CudaSm120a must retain Blackwell PDL wait branch"
            );
        }
        if arch == TargetArch::RocmGfx1201
            && let Some(hip) = emitted.get("rocm")
        {
            assert!(
                !hip.contains("blackwell_pdl_wait"),
                "RocmGfx1201 must eliminate Blackwell PDL wait branch"
            );
        }
        if arch == TargetArch::Metal
            && let Some(msl) = emitted.get("metal")
        {
            assert!(
                !msl.contains("blackwell_pdl_wait"),
                "Metal M5 must eliminate Blackwell PDL wait branch"
            );
        }
    }

    // Also verify the `B = false` + `T = bf16` instantiation on Metal and ROCm!
    let KernelBody::BlockKernel(bk_bf16) = &module.kernels[1].body else {
        panic!("expected BlockKernel");
    };
    let mut rocm_bf16 =
        specialize_block_kernel_for_target(bk_bf16, TargetArch::RocmGfx1201, &BTreeMap::new())
            .expect("specialize bf16 for ROCm");
    rocm_bf16.pdl.enabled = false;
    run_block_passes(&mut rocm_bf16).expect("run_block_passes bf16 ROCm");
    let mut x_bf16 = encode_values(&x_vals, ScalarType::Bf16);
    let mut y_bf16 = vec![0u8; x_bf16.len()];
    eval_block_ir(
        &rocm_bf16,
        &mut [&mut x_bf16, &mut y_bf16],
        &[EvalScalar::U32(64)],
        [1, 1, 1],
        [64, 1, 1],
        EvalPrecision::F64,
    )
    .expect("eval bf16 ROCm");
    let got_bf16 = decode_values(&y_bf16, ScalarType::Bf16);
    for (i, &g) in got_bf16.iter().enumerate() {
        let xq = quantize_ref(x_vals[i], ScalarType::Bf16);
        // B=false so no `+ 1.0`, ROCm mul=3.0 + 0.5 (has_fp8_mma) + 20.0
        let want = quantize_ref(xq * 3.0 + 20.5, ScalarType::Bf16);
        assert!(
            (g - want).abs() < 1e-2,
            "bf16 ROCm idx={i}: got={g} want={want}"
        );
    }
}

#[test]
fn generic_block_ident_param_casts_reduction_and_underscore_dtype_cmp() {
    let src = r"
kernel reduce_act<T: dtype, comptime TILE: u32 = 64, comptime ACT: ident = silu, comptime UNROLL: u32 = 2>(
    act x: T[N],
    out y: f32[1],
    param N: u32,
) {
    block {
        shared s_red: [f32; TILE];
        local tmp: [f32; UNROLL];

        let tid: u32 = tid_x();
        let mut acc: f32 = 0.0;

        comptime_for u in 0u..UNROLL {
            let idx: u32 = tid + u * TILE;
            lane_if (idx < N) {
                let mut val: f32 = 0.0;
                // Underscore `comptime_if` comparing substituted dtype `T == bf16`.
                comptime_if (T == bf16) {
                    val = bf16_to_f32(x[idx]);
                } else comptime_if (T == f16) {
                    val = f16_to_f32(x[idx]);
                } else {
                    val = f32(x[idx]);
                }
                tmp[u] = ACT(val);
            } else {
                tmp[u] = 0.0;
            }
            acc = acc + tmp[u];
        }

        let total: f32 = block_reduce_sum(acc, s_red, TILE);
        lane_if (tid == 0u) {
            y[0u] = total;
        }
    }
    schedule {
        threads: TILE;
    }
}

export reduce_act<f32, 32, silu, 2> as reduce_silu_f32;
export reduce_act<bf16, 32, abs, 2> as reduce_abs_bf16;
";

    let module = parse_lam_module(src).expect("parse generic reduce_act module");
    assert_eq!(module.kernels.len(), 2);

    let vals: Vec<f64> = (0..64).map(|i| (f64::from(i % 9) - 4.0) * 0.25).collect();

    // 1. reduce_silu_f32
    let KernelBody::BlockKernel(bk_silu) = &module.kernels[0].body else {
        panic!("expected BlockKernel");
    };
    let mut k_silu = specialize_block_kernel(bk_silu, &BTreeMap::new()).expect("Pass 0 silu");
    run_block_passes(&mut k_silu).expect("Passes 1-4 silu");
    let mut x_f32 = encode_values(&vals, ScalarType::F32);
    let mut y_f32 = vec![0u8; 4];
    eval_block_ir(
        &k_silu,
        &mut [&mut x_f32, &mut y_f32],
        &[EvalScalar::U32(64)],
        [1, 1, 1],
        [32, 1, 1],
        EvalPrecision::F64,
    )
    .expect("eval silu");
    let got_silu = decode_values(&y_f32, ScalarType::F32)[0];
    let want_silu: f64 = vals.iter().map(|&v| v / (1.0 + (-v).exp())).sum();
    assert!(
        (got_silu - want_silu).abs() < 1e-3,
        "silu reduce mismatch: got={got_silu} want={want_silu}"
    );
    emit_all_five_backends(&k_silu);

    // 2. reduce_abs_bf16
    let KernelBody::BlockKernel(bk_abs) = &module.kernels[1].body else {
        panic!("expected BlockKernel");
    };
    let mut k_abs = specialize_block_kernel(bk_abs, &BTreeMap::new()).expect("Pass 0 abs");
    run_block_passes(&mut k_abs).expect("Passes 1-4 abs");
    let mut x_bf16 = encode_values(&vals, ScalarType::Bf16);
    let mut y_bf16 = vec![0u8; 4];
    eval_block_ir(
        &k_abs,
        &mut [&mut x_bf16, &mut y_bf16],
        &[EvalScalar::U32(64)],
        [1, 1, 1],
        [32, 1, 1],
        EvalPrecision::F64,
    )
    .expect("eval abs");
    let got_abs = decode_values(&y_bf16, ScalarType::F32)[0];
    let want_abs: f64 = vals
        .iter()
        .map(|&v| quantize_ref(v, ScalarType::Bf16).abs())
        .sum();
    assert!(
        (got_abs - want_abs).abs() < 1e-3,
        "abs reduce mismatch: got={got_abs} want={want_abs}"
    );
    emit_all_five_backends(&k_abs);
}

#[test]
fn lossless_format_lam_module_and_block_printer_round_trip() {
    // 1. Generic module with block templates + for comptime + target-arch predicates.
    let module_src = r#"
kernel scale_gen<T: dtype, comptime TILE: u32 = 128, comptime EXTRA: bool = false>(
    act x: T[N],
    out y: T[N],
    param N: u32,
) {
    block {
        let tid: u32 = tid_x();
        comptime_if (arch == "cuda_sm120a" && has_pdl) {
            comment("sm120a_path");
        } else comptime_if (backend != "cpu" && arch != "metal") {
            comment("other_gpu_path");
        } else {
            comment("metal_or_cpu_path");
        }
        lane_if (tid < N) {
            let v: T = x[tid];
            comptime if EXTRA {
                y[tid] = v;
            } else {
                y[tid] = v;
            }
        }
    }
    schedule {
        threads: TILE;
    }
}

export scale_gen<bf16, 128> as scale_bf16_128;

for comptime T in [f16, f32] {
    export scale_gen<T, 256, true> as ident("scale_{T}_256");
}
"#;
    let m1 = parse_lam_module(module_src).expect("parse module");
    let fmt1 = format_lam_module(&m1);
    let m2 = parse_lam_module_unresolved(&fmt1, None).expect("reparse formatted module");
    let fmt2 = format_lam_module(&m2);
    assert_eq!(fmt1, fmt2, "format_lam_module must be idempotent");
    assert_eq!(m1.kernels, m2.kernels);
    assert_eq!(m1.kernel_templates, m2.kernel_templates);
    assert_eq!(m1.exports, m2.exports);

    // 2. Concrete BlockKernel round-trip through BOTH format_lam and print_block_kernel_source.
    for prog in &m1.kernels {
        let lam_fmt1 = format_lam(prog);
        let prog_reparsed = parse_lam_single(&lam_fmt1).unwrap_or_else(|e| {
            panic!(
                "parse_lam_single failed for `{}`: {e}\n{lam_fmt1}",
                prog.name
            )
        });
        assert_eq!(prog, &prog_reparsed, "format_lam round-trip mismatch");
        assert_eq!(
            format_lam(&prog_reparsed),
            lam_fmt1,
            "format_lam not idempotent"
        );

        let KernelBody::BlockKernel(bk) = &prog.body else {
            panic!("expected BlockKernel");
        };
        let printed1 = print_block_kernel_source(bk);
        assert!(printed1.contains(r#"arch == "cuda_sm120a""#), "{printed1}");
        assert!(printed1.contains(r#"backend != "cpu""#), "{printed1}");
        assert!(printed1.contains(r#"arch != "metal""#), "{printed1}");
        let bk_reparsed = parse_block_kernel_source(&printed1)
            .unwrap_or_else(|e| panic!("parse_block_kernel_source failed: {e}\n{printed1}"));
        assert_eq!(
            **bk, bk_reparsed,
            "print_block_kernel_source round-trip mismatch"
        );
        assert_eq!(
            print_block_kernel_source(&bk_reparsed),
            printed1,
            "print_block_kernel_source not idempotent"
        );
    }
}

#[test]
fn target_predicates_validation_and_error_diagnostics() {
    // Unknown architecture name must produce a clear parse error.
    let bad_arch = r#"
kernel bad_arch(out y: f32) {
    block {
        comptime_if (arch == "cuda_sm999") {
            y[0u] = 1.0;
        }
    }
}
"#;
    let err = parse_block_kernel_source(bad_arch).unwrap_err();
    assert!(
        err.to_string().contains("unknown target architecture"),
        "unexpected error: {err}"
    );

    // Unknown backend name must produce a clear parse error.
    let bad_backend = r#"
kernel bad_backend(out y: f32) {
    block {
        comptime_if (backend == "quantum_tpu") {
            y[0u] = 1.0;
        }
    }
}
"#;
    let err = parse_block_kernel_source(bad_backend).unwrap_err();
    assert!(
        err.to_string().contains("unknown target backend"),
        "unexpected error: {err}"
    );

    // Calling plain `specialize_block_kernel` with empty env on a target-predicated kernel must fail
    // rather than silently taking a wrong branch.
    let target_gated = r#"
kernel target_gated(out y: f32) {
    block {
        comptime_if (arch == "cuda_sm120a") {
            y[0u] = 1.0;
        } else {
            y[0u] = 2.0;
        }
    }
}
"#;
    let bk = parse_block_kernel_source(target_gated).expect("parse target_gated");
    let err = specialize_block_kernel(&bk, &BTreeMap::new()).unwrap_err();
    assert!(
        err.to_string().contains("ComptimeIf"),
        "expected ComptimeIf error for unbound target predicate, got: {err}"
    );

    // Verify ComptimePredicate evaluation & env consistency across TargetArch::ALL.
    for arch in TargetArch::ALL {
        let env = target_comptime_env(arch);
        assert!(
            ComptimePredicate::Arch(arch).eval(arch),
            "Arch({arch}) must match itself"
        );
        let backend = TargetBackend::from_target_arch(arch);
        assert!(ComptimePredicate::Backend(backend).eval(arch));
        assert_eq!(
            env.get("has_pdl"),
            Some(&BlockComptimeValue::Bool(
                ComptimePredicate::HasPdl.eval(arch)
            ))
        );
        assert_eq!(
            env.get("has_blackwell_fp4"),
            Some(&BlockComptimeValue::Bool(
                ComptimePredicate::HasBlackwellFp4.eval(arch)
            ))
        );
        assert_eq!(
            env.get("has_fp8_mma"),
            Some(&BlockComptimeValue::Bool(
                ComptimePredicate::HasFp8Mma.eval(arch)
            ))
        );
    }
}

#[test]
fn generic_block_tile_ops_swizzle_and_lossless_round_trip() {
    let src = r"
kernel tiled_mma_gen<T: dtype, comptime USE_SWIZZLE: bool = true>(
    act a: T[M, K],
    weight b: T[N, K],
    out c: f32[M, N],
    param M: u32,
    param N: u32,
    param K: u32,
) {
    block {
        shared s_a: [T; 256] align 16;
        shared s_b: [T; 256] align 16;

        frag_zero acc: frag<f32, 16, 16>;

        comptime if USE_SWIZZLE {
            copy_tile<T, 16, 16>(global, a, 0u, K, shared, s_a, 0u, 16u, swizzle = xor(3, 0, 3), align = static(16));
            copy_tile<T, 16, 16>(global, b, 0u, K, shared, s_b, 0u, 16u, swizzle = xor(3, 0, 3), align = static(16));
            sync(cta, shared);
            mma_accum<16, 16, 16>(acc, s_a, 0u, 16u, s_b, 0u, 16u, true, a_swizzle = xor(3, 0, 3), b_swizzle = xor(3, 0, 3));
        } else {
            copy_tile<T, 16, 16>(global, a, 0u, K, shared, s_a, 0u, 16u, align = static(16));
            copy_tile<T, 16, 16>(global, b, 0u, K, shared, s_b, 0u, 16u, align = static(16));
            sync(cta, shared);
            mma_accum<16, 16, 16>(acc, s_a, 0u, 16u, s_b, 0u, 16u, true);
        }

        frag_store<f32, 16, 16>(acc, global, c, 0u, N);
    }
    schedule {
        threads: 128;
    }
}

export tiled_mma_gen<f16, true> as tiled_mma_f16_swizzled;
export tiled_mma_gen<f16, false> as tiled_mma_f16_linear;
";

    let module = parse_lam_module(src).expect("parse generic tiled mma block module");
    assert_eq!(module.kernels.len(), 2);

    for prog in &module.kernels {
        let fmt1 = format_lam(prog);
        let reparsed = parse_lam_single(&fmt1)
            .unwrap_or_else(|e| panic!("reparse `{}` failed: {e}\n{fmt1}", prog.name));
        assert_eq!(prog, &reparsed);
        assert_eq!(format_lam(&reparsed), fmt1);

        let KernelBody::BlockKernel(bk) = &prog.body else {
            panic!("expected BlockKernel");
        };
        let mut verified = (**bk).clone();
        run_block_passes(&mut verified)
            .unwrap_or_else(|e| panic!("run_block_passes failed for `{}`: {e}", prog.name));
        emit_all_five_backends(&verified);
    }
}
