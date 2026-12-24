//! Phase C1 verification tests for extended `ScalarKernel`, `BlockIr` `Fwht256`,
//! `emit_block_cpu`, and `emit_block_l0`.

use laminar_core::{
    dsl::{
        BlockKernel, EvalPrecision, EvalScalar, KernelBody, TargetArch, bf16_to_f64,
        canonical_core_programs, emit_block_kernel_cpu, emit_block_kernel_cuda,
        emit_block_kernel_keel, emit_block_kernel_l0, emit_block_kernel_metal,
        emit_block_kernel_vulkan, emit_cpu, emit_cpu_bundle, emit_kernel, emit_level_zero,
        eval_block_ir, f64_to_bf16, f64_to_fp8_e4m3, fp8_e4m3_to_f64, ref_fwht256_bf16,
        ref_fwht256_bf16_to_f32, scalar_kernel_cpu_grid_exprs, try_lower_to_block_ir,
        verify_emitted_abi, verify_emitted_kernel,
    },
    lang::{format_lam, parse_lam},
    target::TargetSpec,
};

fn run_eval(
    bk: &BlockKernel,
    bufs: &mut [Vec<u8>],
    scalars: &[EvalScalar],
    grid: [u32; 3],
    block: [u32; 3],
    prec: EvalPrecision,
) {
    let mut slices: Vec<&mut [u8]> = bufs.iter_mut().map(Vec::as_mut_slice).collect();
    eval_block_ir(bk, &mut slices, scalars, grid, block, prec).expect("eval_block_ir");
}

fn f32s_to_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bytes_to_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn u16s_to_bytes(xs: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 2);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bytes_to_u16s(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect()
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verifies expression bounds, grid_rows bounds, relu2/sign/erf, and all 6 emitters in one test."
)]
fn scalar_bound_expr_and_grid_bounds_roundtrip_and_eval() {
    let src = r"
kernel expr_bound_map(
    act a: f32,
    out y: f32,
    param m: u32,
    param n: u32,
) {
    map idx in 0..m * n {
        let v = a[idx];
        y[idx] = relu2(v) + sign(v) + erf(v);
    }
}

kernel grid_rows_rmsnorm(
    act x: f32,
    weight w: f32,
    out y: f32,
    param cols: u32,
    param eps: f32,
) {
    reduce_rows r in 0..grid_rows, c in 0..cols {
        let xv = x[r, c];
        let inv = rsqrt(mean(xv * xv) + eps);
        y[r, c] = xv * inv * w[c];
    }
}
";

    let progs = parse_lam(src).expect("parse expr/grid bounds");
    assert_eq!(progs.len(), 2);

    // Format idempotence check
    for p in &progs {
        let f1 = format_lam(p);
        let p2 = parse_lam(&f1).expect("reparse formatted");
        assert_eq!(format_lam(&p2[0]), f1, "format_lam must be idempotent");
    }

    // 1. Evaluate `expr_bound_map` (`m * n`, `relu2`, `sign`, `erf`)
    let p0 = &progs[0];
    let (bk0, rep0) = try_lower_to_block_ir(p0)
        .expect("scalar lowers")
        .expect("passes 4-pass");
    let KernelBody::BlockKernel(ref bk0_body) = p0.body else {
        panic!("expected BlockKernel");
    };
    let sk0 = bk0_body.scalar_source().expect("expected scalar_source");
    let m = 3u32;
    let n = 5u32;
    let scalars = [EvalScalar::U32(m), EvalScalar::U32(n)];
    let (grid, block) = sk0
        .resolve_launch(&scalars, bk0.launch.block_dim[0])
        .expect("resolve m * n");
    let input: Vec<f32> = (-7..8).map(|i| i as f32 * 0.25).collect();
    let mut bufs_f32 = vec![f32s_to_bytes(&input), vec![0u8; input.len() * 4]];
    let mut bufs_f64 = bufs_f32.clone();
    run_eval(
        &bk0,
        &mut bufs_f32,
        &scalars,
        grid,
        block,
        EvalPrecision::F32,
    );
    run_eval(
        &bk0,
        &mut bufs_f64,
        &scalars,
        grid,
        block,
        EvalPrecision::F64,
    );
    let out_f32 = bytes_to_f32s(&bufs_f32[1]);
    let out_f64 = bytes_to_f32s(&bufs_f64[1]);
    for (i, (&x, (&y32, &y64))) in input
        .iter()
        .zip(out_f32.iter().zip(out_f64.iter()))
        .enumerate()
    {
        let r = x.max(0.0);
        let relu2 = r * r;
        let sgn = if x > 0.0 {
            1.0
        } else if x < 0.0 {
            -1.0
        } else {
            0.0
        };
        assert!((y32 - y64).abs() < 1e-5, "idx {i}: f32={y32} vs f64={y64}");
        let erf_est = y32 - relu2 - sgn;
        if x == 0.0 {
            assert!(erf_est.abs() < 1e-6, "erf(0) = {erf_est}");
        } else if x > 0.0 {
            assert!(erf_est > 0.0 && erf_est <= 1.0001, "erf({x}) = {erf_est}");
        } else {
            assert!((-1.0001..0.0).contains(&erf_est), "erf({x}) = {erf_est}");
        }
    }

    // Verify all 6 emitters succeed on `expr_bound_map`
    let mut cu = String::new();
    emit_block_kernel_cuda(&mut cu, &bk0, false, false);
    let mut msl = String::new();
    emit_block_kernel_metal(&mut msl, &bk0);
    let mut glsl = String::new();
    emit_block_kernel_vulkan(&mut glsl, &bk0);
    let keel = emit_block_kernel_keel(&bk0, &rep0);
    assert!(keel.contains("@expr_bound_map_thunk"));
    let mut l0 = String::new();
    emit_block_kernel_l0(&mut l0, &bk0);
    assert!(l0.contains("kernel void expr_bound_map"));
    let cpu_grids =
        scalar_kernel_cpu_grid_exprs(sk0, bk0.launch.block_dim[0], p0.schedule.reduce_scope);
    let mut cpp = String::new();
    emit_block_kernel_cpu(
        &mut cpp,
        &bk0,
        [&cpu_grids[0], &cpu_grids[1], &cpu_grids[2]],
    );
    assert!(cpp.contains("extern \"C\" void expr_bound_map"));

    // 2. Evaluate `grid_rows_rmsnorm` using launch grid_x = 4 (no `rows` param!)
    let p1 = &progs[1];
    let (bk1, _) = try_lower_to_block_ir(p1).unwrap().unwrap();
    let rows = 4usize;
    let cols = 16usize;
    let x_vals: Vec<f32> = (0..rows * cols).map(|i| ((i % 7) as f32) - 3.0).collect();
    let w_vals: Vec<f32> = (0..cols).map(|c| 0.5 + c as f32 * 0.1).collect();
    let mut bufs = vec![
        f32s_to_bytes(&x_vals),
        f32s_to_bytes(&w_vals),
        vec![0u8; rows * cols * 4],
    ];
    let eps = 1e-5f32;
    run_eval(
        &bk1,
        &mut bufs,
        &[EvalScalar::U32(cols as u32), EvalScalar::F32(eps)],
        [rows as u32, 1, 1],
        [256, 1, 1],
        EvalPrecision::F32,
    );
    let got = bytes_to_f32s(&bufs[2]);
    for r in 0..rows {
        let row_slice = &x_vals[r * cols..(r + 1) * cols];
        let ms: f32 = row_slice.iter().map(|v| v * v).sum::<f32>() / cols as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        for c in 0..cols {
            let exp = row_slice[c] * inv * w_vals[c];
            assert!(
                (got[r * cols + c] - exp).abs() < 1e-5,
                "row {r} col {c}: got={} exp={exp}",
                got[r * cols + c]
            );
        }
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Verifies 2D group axis, warp reduce mode, once, fp8_e4m3, meta u64, PDL, and multi-backend emission."
)]
fn reduce_rows_2d_group_axis_warp_mode_once_fp8_meta_and_pdl() {
    let src = r"
#[pdl(enabled = true, wait_after_preload = true, trigger = early_stage(0))]
#[occupancy(min_blocks = 4, max_spills = 0)]
kernel grouped_warp_norm_fp8(
    act x: fp8_e4m3,
    meta row_offsets: u64,
    out y: fp8_e4m3,
    out row_scales: f32,
    param groups: u32,
    param rows: u32,
    param cols: u32,
) {
    reduce_rows g in 0..groups, r in 0..rows, c in 0..cols {
        let base = row_offsets[g * rows + r];
        let xv = x[base + u64(c)];
        let amax = max(abs(xv));
        let sc = select(amax > 0.0, amax / 448.0, 1.0);
        once {
            row_scales[g * rows + r] = sc;
        }
        y[base + u64(c)] = xv / sc;
    }

    schedule {
        threads: 128,
        reduce: warp,
    }
}
";

    let progs = parse_lam(src).expect("parse grouped_warp_norm_fp8");
    let prog = &progs[0];
    let formatted = format_lam(prog);
    let reparsed = parse_lam(&formatted).expect("reparse grouped_warp_norm_fp8");
    assert_eq!(format_lam(&reparsed[0]), formatted);

    let (bk, rep) = try_lower_to_block_ir(prog)
        .expect("lowers to BlockIr")
        .expect("passes 4-pass verification");
    assert_eq!(bk.total_shared_bytes(), 0, "warp mode must use 0B SMEM");
    assert_eq!(bk.launch.min_blocks_per_sm, 4);

    // CUDA emission honors PDL wait/trigger + __launch_bounds__(128, 4)
    let mut cu_pdl = String::new();
    emit_block_kernel_cuda(&mut cu_pdl, &bk, false, true);
    assert!(cu_pdl.contains("__launch_bounds__(128, 4)"));
    assert!(cu_pdl.contains("siphon_dsl::pdl_wait();"));
    assert!(cu_pdl.contains("siphon_dsl::pdl_trigger();"));
    assert!(cu_pdl.contains("siphon_dsl::e4m3_to_f32"));
    assert!(cu_pdl.contains("siphon_dsl::f32_to_fp8_e4m3_bits"));

    // Non-PDL CUDA emission omits pdl_wait/trigger
    let mut cu_nopdl = String::new();
    emit_block_kernel_cuda(&mut cu_nopdl, &bk, true, false);
    assert!(!cu_nopdl.contains("siphon_dsl::pdl_wait();"));

    // All other emitters succeed
    let mut msl = String::new();
    emit_block_kernel_metal(&mut msl, &bk);
    assert!(msl.contains("simd_max"));
    let mut glsl = String::new();
    emit_block_kernel_vulkan(&mut glsl, &bk);
    assert!(glsl.contains("subgroupMax"));
    let keel = emit_block_kernel_keel(&bk, &rep);
    assert!(keel.contains("@grouped_warp_norm_fp8_thunk"));
    let mut l0 = String::new();
    emit_block_kernel_l0(&mut l0, &bk);
    assert!(l0.contains("sub_group_reduce_max"));
    assert!(l0.contains("intel_reqd_sub_group_size(32)"));

    // Execute with non-multiple-of-warps rows (5 rows with 4 warps/CTA -> 2 CTAs on X, 2 groups on Y)
    let groups = 2u32;
    let rows = 5u32;
    let cols = 40u32;
    let total_rows = (groups * rows) as usize;
    let mut x_fp8 = Vec::with_capacity(total_rows * cols as usize);
    for i in 0..(total_rows * cols as usize) {
        let v = (((i % 19) as f64) - 9.0) * 0.5;
        x_fp8.push(f64_to_fp8_e4m3(v));
    }
    let mut offsets_bytes = Vec::with_capacity(total_rows * 8);
    for idx in 0..total_rows {
        offsets_bytes.extend_from_slice(&((idx as u64) * u64::from(cols)).to_le_bytes());
    }
    let scalars = [
        EvalScalar::U32(groups),
        EvalScalar::U32(rows),
        EvalScalar::U32(cols),
    ];
    let KernelBody::BlockKernel(ref bk_body) = prog.body else {
        panic!("expected BlockKernel");
    };
    let sk = bk_body.scalar_source().expect("expected scalar_source");
    let (grid, block) = sk
        .resolve_launch_with_reduce(&scalars, bk.launch.block_dim[0], prog.schedule.reduce_scope)
        .unwrap();
    assert_eq!(grid, [2, 2, 1]);
    assert_eq!(block, [128, 1, 1]);

    let mut bufs = vec![
        x_fp8.clone(),
        offsets_bytes,
        vec![0u8; x_fp8.len()],
        vec![0u8; total_rows * 4],
    ];
    run_eval(&bk, &mut bufs, &scalars, grid, block, EvalPrecision::F32);
    let scales = bytes_to_f32s(&bufs[3]);
    for gr in 0..total_rows {
        let row_in = &x_fp8[gr * cols as usize..(gr + 1) * cols as usize];
        let max_abs = row_in
            .iter()
            .map(|&b| fp8_e4m3_to_f64(b).abs() as f32)
            .fold(0.0f32, f32::max);
        let exp_sc = if max_abs > 0.0 { max_abs / 448.0 } else { 1.0 };
        assert!(
            (scales[gr] - exp_sc).abs() < 1e-6,
            "gr {gr}: got sc={} exp={exp_sc}",
            scales[gr]
        );
        for c in 0..cols as usize {
            let xv = fp8_e4m3_to_f64(row_in[c]) as f32;
            let exp_b = f64_to_fp8_e4m3(f64::from(xv / exp_sc));
            assert_eq!(bufs[2][gr * cols as usize + c], exp_b);
        }
    }
}

#[test]
fn fwht256_block_ir_parity_and_zero_tile_program_in_stdlib_core() {
    let progs = canonical_core_programs();
    for p in &progs {
        assert!(
            !matches!(p.body, KernelBody::Custom(_)),
            "stdlib/core kernel `{}` must not use opaque Custom body",
            p.name
        );
    }

    let l0_target = TargetSpec::for_arch(TargetArch::LevelZero);
    for &sym in &["laminar_fwht256_bf16_to_f32", "laminar_fwht256_bf16"] {
        let prog = progs
            .iter()
            .find(|p| p.name == sym)
            .unwrap_or_else(|| panic!("missing `{sym}`"));
        let (bk, rep) = try_lower_to_block_ir(prog)
            .expect("fwht256 lowers to BlockIr")
            .expect("fwht256 passes 4-pass verification");

        // Multi-backend emission + ABI + static verifier
        for arch in [
            TargetArch::CudaSm120a,
            TargetArch::Metal,
            TargetArch::VulkanCoopMat,
        ] {
            let emitted = emit_kernel(prog, arch).expect("emit_kernel fwht256");
            let abi_rep = verify_emitted_abi(prog, &emitted);
            assert!(
                abi_rep.hazards.is_empty(),
                "ABI mismatch for `{sym}` on {arch:?}: {:?}",
                abi_rep.hazards
            );
            let k_rep = verify_emitted_kernel(&emitted);
            assert!(
                k_rep.hazards.is_empty(),
                "verifier hazards for `{sym}` on {arch:?}: {:?}",
                k_rep.hazards
            );
        }

        let keel = emit_block_kernel_keel(&bk, &rep);
        assert!(keel.contains(&format!("@{sym}_thunk")));

        let l0 = emit_level_zero(prog, &l0_target).expect("L0 emit fwht256");
        assert!(l0.source.contains("intel_sub_group_shuffle_xor"));

        let cpu = emit_cpu(prog, TargetArch::CpuNeon).expect("CPU emit fwht256");
        assert!(cpu.source.contains(&format!("extern \"C\" void {sym}")));

        // Numerical parity vs FP64 oracle across 2 rows x 512 cols (2 chunks per row)
        let rows = 2usize;
        let k = 512usize;
        let src: Vec<u16> = (0..rows * k)
            .map(|i| f64_to_bf16((((i * 37) % 101) as f64 - 50.0) * 0.05))
            .collect();
        let scalars = [EvalScalar::U32(rows as u32), EvalScalar::U32(k as u32)];
        let dst_bytes = if sym == "laminar_fwht256_bf16" {
            rows * k * 2
        } else {
            rows * k * 4
        };
        let mut bufs = vec![u16s_to_bytes(&src), vec![0u8; dst_bytes]];
        run_eval(
            &bk,
            &mut bufs,
            &scalars,
            [(k / 256) as u32, rows as u32, 1],
            [32, 1, 1],
            EvalPrecision::F32,
        );

        if sym == "laminar_fwht256_bf16_to_f32" {
            let expected = ref_fwht256_bf16_to_f32(&src, rows, k);
            let got = bytes_to_f32s(&bufs[1]);
            for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (g - e).abs() < 1e-4,
                    "fwht256_bf16_to_f32 idx {i}: got={g} exp={e}"
                );
            }
        } else {
            let expected = ref_fwht256_bf16(&src, rows, k);
            let got = bytes_to_u16s(&bufs[1]);
            for (i, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
                let gf = bf16_to_f64(g);
                let ef = bf16_to_f64(e);
                assert!(
                    (gf - ef).abs() <= 0.02,
                    "fwht256_bf16 idx {i}: got={gf} exp={ef}"
                );
            }
        }
    }
}

#[test]
fn emit_cpu_and_level_zero_scalar_kernels_bundle() {
    let src = r"
kernel test_cpu_l0_map(
    act a: bf16,
    act b: bf16,
    out y: bf16,
    param n: u32,
) {
    map i in 0..n {
        y[i] = a[i] + b[i];
    }
}

kernel test_cpu_l0_softmax(
    act x: f32,
    out y: f32,
    param rows: u32,
    param cols: u32,
) {
    reduce_rows r in 0..rows, c in 0..cols {
        let v = x[r, c];
        let m = max(v);
        let e = exp(v - m);
        let s = sum(e);
        y[r, c] = e / s;
    }
}
";
    let progs = parse_lam(src).expect("parse cpu/l0 scalar kernels");
    let bundle = emit_cpu_bundle("test_scalar_bundle", &progs, TargetArch::CpuNeon)
        .expect("emit_cpu_bundle for ScalarKernel");
    assert!(bundle.source.contains("extern \"C\" void test_cpu_l0_map("));
    assert!(
        bundle
            .source
            .contains("extern \"C\" void test_cpu_l0_map_thunk(")
    );
    assert!(
        bundle
            .source
            .contains("extern \"C\" void test_cpu_l0_softmax(")
    );
    assert!(
        bundle
            .source
            .contains("extern \"C\" void test_cpu_l0_softmax_thunk(")
    );

    if std::process::Command::new("clang++")
        .arg("--version")
        .output()
        .is_ok()
    {
        let tmp_cpp = std::env::temp_dir().join("laminar_c1_scalar_bundle_test.cpp");
        let tmp_o = std::env::temp_dir().join("laminar_c1_scalar_bundle_test.o");
        std::fs::write(&tmp_cpp, &bundle.source).unwrap();
        let out = std::process::Command::new("clang++")
            .args([
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Wno-unused-parameter",
                "-c",
                tmp_cpp.to_str().unwrap(),
                "-o",
                tmp_o.to_str().unwrap(),
            ])
            .output()
            .expect("invoke clang++");
        let _ = std::fs::remove_file(&tmp_cpp);
        let _ = std::fs::remove_file(&tmp_o);
        assert!(
            out.status.success(),
            "clang++ failed to compile emitted C++20 ScalarKernel bundle:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let l0_target = TargetSpec::for_arch(TargetArch::LevelZero);
    for prog in &progs {
        let l0 = emit_level_zero(prog, &l0_target).expect("emit_level_zero");
        assert!(l0.source.contains(&format!("kernel void {}", prog.name)));
    }
}

#[test]
fn tile_descriptors_stdlib_parse_roundtrip_and_emit_all_backends() {
    use laminar_core::{
        codegen_rust::{HostCodegenTarget, emit_rust_bindings},
        dsl::verify_program_memory_model,
        lang::{parse_lam_module, parse_lam_single},
    };

    let src = include_str!("../../../stdlib/tile_descriptors.lam");
    let programs = parse_lam(src).expect("parse stdlib/tile_descriptors.lam");
    assert_eq!(programs.len(), 5);

    for prog in &programs {
        assert_eq!(prog.body.kind_name(), "block_kernel");
        assert!(
            matches!(prog.body, KernelBody::BlockKernel(ref bk) if bk.scalar_source().is_some())
        );
        let formatted = format_lam(prog);
        let reparsed = parse_lam_single(&formatted).unwrap_or_else(|e| {
            panic!(
                "round-trip parse failed for {}: {e}\n{formatted}",
                prog.name
            )
        });
        assert_eq!(
            prog, &reparsed,
            "round-trip mismatch for {}:\n{formatted}",
            prog.name
        );

        verify_program_memory_model(prog)
            .unwrap_or_else(|r| panic!("memory model race in {}: {r:?}", prog.name));

        for arch in [
            TargetArch::CudaSm120a,
            TargetArch::CudaSm89,
            TargetArch::Metal,
            TargetArch::VulkanCoopMat,
            TargetArch::CpuNeon,
        ] {
            let adapted = prog.adapted_for(arch);
            let emitted = adapted
                .emit(arch)
                .unwrap_or_else(|e| panic!("emit {} for {arch} failed: {e}", prog.name));
            assert!(emitted.pdl_safe);
            assert_ne!(emitted.source, "");
        }
    }

    let module = parse_lam_module(src).expect("parse module");
    let rust_cuda = emit_rust_bindings(
        &module,
        HostCodegenTarget::CudaRust,
        TargetArch::CudaSm120a,
        "TileCuda",
    )
    .expect("rust cuda");
    assert!(rust_cuda.contains("pub fn launch_tile_qwen4_hc_inject_rms_norm_1p"));
    assert!(rust_cuda.contains("pub fn launch_tile_qwen4_rms_norm_1p"));
    assert!(rust_cuda.contains("pub fn launch_tile_qwen4_hc_inject"));
    assert!(rust_cuda.contains("pub fn launch_tile_inkling2_rms_norm_bf16_2304"));
    assert!(rust_cuda.contains("pub fn launch_tile_qwen4_hc_up_mix_bf16"));

    let rust_metal = emit_rust_bindings(
        &module,
        HostCodegenTarget::MetalRust,
        TargetArch::Metal,
        "TileMetal",
    )
    .expect("rust metal");
    assert!(rust_metal.contains("pub fn tile_qwen4_hc_up_mix_bf16_buffers"));
}
