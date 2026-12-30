//! FP64 oracle parity tests for Apple10 Metal 4 & MSL 3.1+ NVFP4 `M = 1..8` fast paths
//! (`laminar_nvfp4_gemm_fast_{u4,u2}_16l1r_t1`, `laminar_nvfp4_gemm_fast_32l{4r,2r}_t*`, and
//! `laminar_nvfp4_gemm_m4_sk{4,7,14}_8x16x64`).

use laminar_core::dsl::{
    CanonicalBundleSpec, CanonicalWeightPrecision, LaminarNvfp4Gemm4rParams,
    LaminarNvfp4GemmM4Params, emit_canonical_metal4_fast_paths_source,
};
use laminar_runtime::{KernelCache, MetalLanguageVersion, MetalPipelineOptions, MetalRuntime};

use crate::common::{
    Rng, as_bytes, assert_bf16_close, bf16_bits_to_f64, f32_to_bf16_bits, read_bf16_f64,
    upload_slice,
};

fn e4m3_to_f64(bits: u8) -> f64 {
    let sign = if (bits & 0x80) != 0 { -1.0 } else { 1.0 };
    let exp = (bits >> 3) & 0x0F;
    let mant = bits & 0x07;
    if exp == 0x0F && mant == 0x07 {
        return 0.0;
    }
    let val = if exp == 0 {
        f64::from(mant) * 2.0f64.powi(-9)
    } else {
        (1.0 + f64::from(mant) / 8.0) * 2.0f64.powi(i32::from(exp) - 7)
    };
    sign * val
}

fn e2m1_nib_to_f64(nib: u8) -> f64 {
    const LUT: [f64; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    LUT[usize::from(nib & 0x0F)]
}

struct Nvfp4Case {
    m: usize,
    gs2: f32,
    x_bf16: Vec<u16>,
    w_u8: Vec<u8>,
    sc_u8: Vec<u8>,
    y_init_bf16: Vec<u16>,
    expected_overwrite: Vec<f64>,
    expected_add: Vec<f64>,
}

fn build_nvfp4_case(m: usize, n: usize, k: usize, seed: u64) -> Nvfp4Case {
    assert_eq!(k % 16, 0, "NVFP4 requires K % 16 == 0");
    let mut rng = Rng::new(seed);
    let gs2 = 0.03125f32;
    let x_bf16: Vec<u16> = (0..m * k)
        .map(|_| f32_to_bf16_bits(rng.next_f32(-0.5, 0.5)))
        .collect();
    let w_u8: Vec<u8> = (0..n * (k / 2))
        .map(|_| (rng.next_u32() & 0xFF) as u8)
        .collect();
    let sc_u8: Vec<u8> = (0..n * (k / 16))
        .map(|_| (0x20 + (rng.next_u32() % 40)) as u8)
        .collect();
    let y_init_bf16: Vec<u16> = (0..m * n)
        .map(|_| f32_to_bf16_bits(rng.next_f32(-0.25, 0.25)))
        .collect();

    let x_f64: Vec<f64> = x_bf16.iter().map(|&b| bf16_bits_to_f64(b)).collect();
    let mut expected_overwrite = vec![0.0f64; m * n];
    let mut expected_add = vec![0.0f64; m * n];
    let half_k = k / 2;
    let n_blk = k / 16;

    for ni in 0..n {
        let mut w_row = vec![0.0f64; k];
        for blk in 0..n_blk {
            let sf = e4m3_to_f64(sc_u8[ni * n_blk + blk]) * f64::from(gs2);
            let wb = ni * half_k + blk * 8;
            let k0 = blk * 16;
            for j in 0..8 {
                let byte = w_u8[wb + j];
                w_row[k0 + j * 2] = e2m1_nib_to_f64(byte & 0x0F) * sf;
                w_row[k0 + j * 2 + 1] = e2m1_nib_to_f64(byte >> 4) * sf;
            }
        }
        for mi in 0..m {
            let mut sum = 0.0f64;
            for ki in 0..k {
                sum += x_f64[mi * k + ki] * w_row[ki];
            }
            let idx = mi * n + ni;
            expected_overwrite[idx] = sum;
            expected_add[idx] = bf16_bits_to_f64(y_init_bf16[idx]) + sum;
        }
    }

    Nvfp4Case {
        m,
        gs2,
        x_bf16,
        w_u8,
        sc_u8,
        y_init_bf16,
        expected_overwrite,
        expected_add,
    }
}

fn compile_nvfp4_fast_library(rt: &MetalRuntime) -> laminar_runtime::MetalLibrary {
    let mut spec = CanonicalBundleSpec::default();
    spec.weight_precisions.clear();
    spec.weight_precisions
        .push(CanonicalWeightPrecision::Nvfp4W4A16);
    spec.include_frontier_ops = false;
    let src = emit_canonical_metal4_fast_paths_source(&spec).expect("emit NVFP4 fast paths");
    rt.compile_library_with_version(&src, MetalLanguageVersion::Auto)
        .expect("compile NVFP4 fast-path Metal library")
}

#[test]
#[expect(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    reason = "Verifies M=1 u4/u2 decode and M=2..8 split-X 32l4r/32l2r NVFP4 fast paths vs FP64."
)]
fn nvfp4_fast_m1_and_split_x_verify_fp64_parity() {
    let cache = KernelCache::default_dir().expect("cache");
    let Ok(rt) = MetalRuntime::new(&cache) else {
        return;
    };
    let lib = compile_nvfp4_fast_library(&rt);
    let opts128 = MetalPipelineOptions {
        tg_size_multiple_of_simd: true,
        max_total_threads_per_tg: 128,
        immutable_buffer_mask: 0b0111,
        function_constants: &[],
    };

    // 1. M=1 fast decode (u4_16l1r_t1 & u2_16l1r_t1): odd multiple of 16 K + unaligned N + Hy4.1 K.
    for &(n, k, seed) in &[(77usize, 304usize, 101u64), (512, 1024, 102)] {
        let case = build_nvfp4_case(1, n, k, seed);
        let x_buf = upload_slice(&rt, &case.x_bf16);
        let w_buf = upload_slice(&rt, &case.w_u8);
        let s_buf = upload_slice(&rt, &case.sc_u8);
        for &entry in &[
            "laminar_nvfp4_gemm_fast_u4_16l1r_t1",
            "laminar_nvfp4_gemm_fast_u2_16l1r_t1",
        ] {
            let pipe = rt
                .library_pipeline_with_options(&lib, entry, &opts128)
                .expect(entry);
            for add_inplace in [0u32, 1u32] {
                let y_buf = upload_slice(&rt, &case.y_init_bf16);
                let p = LaminarNvfp4Gemm4rParams {
                    n: n as u32,
                    k: k as u32,
                    gs2: case.gs2,
                    add_inplace,
                };
                rt.dispatch_device_buffers(
                    &pipe,
                    &[&x_buf, &w_buf, &s_buf, &y_buf],
                    as_bytes(&p),
                    [(n as u32).div_ceil(8), 1, 1],
                    [128, 1, 1],
                    1,
                )
                .expect("dispatch m1 nvfp4 fast");
                let got = read_bf16_f64(&y_buf, n);
                let expected = if add_inplace != 0 {
                    &case.expected_add
                } else {
                    &case.expected_overwrite
                };
                assert_bf16_close(
                    &format!("{entry} n={n} k={k} add={add_inplace}"),
                    &got,
                    expected,
                    1.5e-2,
                    2e-2,
                );
            }
        }
    }

    // 2. M=2..6 32l4r and M=2..8 32l2r zero-TGEMEM 2-phase split-X verify kernels.
    for nt in 2u32..=8u32 {
        let (n, k) = if nt == 6 { (512, 1024) } else { (69, 528) };
        let case = build_nvfp4_case(nt as usize, n, k, 200 + u64::from(nt));
        let x_buf = upload_slice(&rt, &case.x_bf16);
        let w_buf = upload_slice(&rt, &case.w_u8);
        let s_buf = upload_slice(&rt, &case.sc_u8);

        let mut variants: Vec<(String, u32)> =
            vec![(format!("laminar_nvfp4_gemm_fast_32l2r_t{nt}"), 8)];
        if nt <= 6 {
            variants.push((format!("laminar_nvfp4_gemm_fast_32l4r_t{nt}"), 16));
        }

        for (entry, rows_per_tg) in variants {
            let pipe = rt
                .library_pipeline_with_options(&lib, &entry, &opts128)
                .expect(&entry);
            for add_inplace in [0u32, 1u32] {
                let y_buf = upload_slice(&rt, &case.y_init_bf16);
                let p = LaminarNvfp4Gemm4rParams {
                    n: n as u32,
                    k: k as u32,
                    gs2: case.gs2,
                    add_inplace,
                };
                rt.dispatch_device_buffers(
                    &pipe,
                    &[&x_buf, &w_buf, &s_buf, &y_buf],
                    as_bytes(&p),
                    [(n as u32).div_ceil(rows_per_tg), 1, 1],
                    [128, 1, 1],
                    1,
                )
                .expect("dispatch split-x nvfp4 fast");
                let got = read_bf16_f64(&y_buf, case.m * n);
                let expected = if add_inplace != 0 {
                    &case.expected_add
                } else {
                    &case.expected_overwrite
                };
                assert_bf16_close(
                    &format!("{entry} m={nt} n={n} k={k} add={add_inplace}"),
                    &got,
                    expected,
                    1.5e-2,
                    2e-2,
                );
            }
        }
    }
}

#[test]
#[expect(
    clippy::cast_possible_truncation,
    reason = "Test dimensions are small positive constants well within u32."
)]
fn nvfp4_fast_metal4_sk_8x16x64_fp64_parity() {
    let cache = KernelCache::default_dir().expect("cache");
    let Ok(rt) = MetalRuntime::new(&cache) else {
        return;
    };
    if !rt.supports_metal4_mpp() {
        return;
    }
    let lib = compile_nvfp4_fast_library(&rt);

    let configs: &[(&str, u32)] = &[
        ("laminar_nvfp4_gemm_m4_sk4_8x16x64", 128),
        ("laminar_nvfp4_gemm_m4_sk7_8x16x64", 224),
        ("laminar_nvfp4_gemm_m4_sk14_8x16x64", 448),
    ];

    // Cover unaligned N, K not divisible by 64 (tail K-tile), single-tile M=1/6/8, and multi-tile M=11.
    let shapes: &[(usize, usize, usize, u64)] = &[
        (1, 53, 144, 301),
        (6, 512, 1024, 302),
        (8, 133, 528, 303),
        (11, 80, 256, 304),
        (7, 35, 96, 305),
        (5, 49, 112, 306),
        (1, 17, 16, 307),
    ];

    for &(m, n, k, seed) in shapes {
        let mut case = build_nvfp4_case(m, n, k, seed);
        case.x_bf16.extend([0x7fc0; 64]);
        let x_buf = upload_slice(&rt, &case.x_bf16);
        let w_buf = upload_slice(&rt, &case.w_u8);
        let s_buf = upload_slice(&rt, &case.sc_u8);

        for &(entry, tg) in configs {
            let opts = MetalPipelineOptions {
                tg_size_multiple_of_simd: true,
                max_total_threads_per_tg: tg,
                immutable_buffer_mask: 0b0111,
                function_constants: &[],
            };
            let pipe = rt
                .library_pipeline_with_options(&lib, entry, &opts)
                .expect(entry);
            for add_inplace in [0u32, 1u32] {
                let y_buf = upload_slice(&rt, &case.y_init_bf16);
                let p = LaminarNvfp4GemmM4Params {
                    m: m as u32,
                    n: n as u32,
                    k: k as u32,
                    gs2: case.gs2,
                    add_inplace,
                };
                rt.dispatch_device_buffers(
                    &pipe,
                    &[&x_buf, &w_buf, &s_buf, &y_buf],
                    as_bytes(&p),
                    [(n as u32).div_ceil(16), (m as u32).div_ceil(8), 1],
                    [tg, 1, 1],
                    1,
                )
                .expect("dispatch m4 sk nvfp4");
                let got = read_bf16_f64(&y_buf, m * n);
                let expected = if add_inplace != 0 {
                    &case.expected_add
                } else {
                    &case.expected_overwrite
                };
                assert_bf16_close(
                    &format!("{entry} m={m} n={n} k={k} add={add_inplace}"),
                    &got,
                    expected,
                    1.5e-2,
                    2e-2,
                );
            }
        }
    }
}
